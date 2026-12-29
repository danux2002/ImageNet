import torch
import numpy as np
from models import *
from dataset_nexar import *
from torch.utils.data import DataLoader

import argparse

import torch.nn as nn
import torch.nn.functional as F
from torchvision.utils import save_image

from torch.optim.lr_scheduler import MultiStepLR

from torchmetrics.functional import pairwise_cosine_similarity
import scipy.io as io

import sklearn
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

import argparse

import time
from eval_utils import evaluation
from strip_crop import split_train_val

torch.manual_seed(0)  # 3407

parser = argparse.ArgumentParser()
parser.add_argument("--dataset_path", type=str, default="data/dota/obj_feat", help="Path to extracted objects data")
parser.add_argument("--img_dataset_path", type=str, default="data/dota/i3d_feat", help="Path to I3D feature data")
parser.add_argument("--obj_mapping_file", type=str, default="data/dota/obj_idx_to_labels.json",
                    help="path to object label mapping file")
parser.add_argument("--split_path", type=str, default="splits_dota/", help="Path to train/test split")
parser.add_argument("--num_epochs", type=int, default=50, help="Number of training epochs")
parser.add_argument("--batch_size", type=int, default=1, help="Size of each training batch for frames")
parser.add_argument("--video_batch_size", type=int, default=1, help="Size of each training batch for video")
parser.add_argument("--test_video_batch_size", type=int, default=1, help="Size of each test batch for video")
parser.add_argument("--input_dim", type=int, default=4096, help="input dimension")
parser.add_argument("--img_feat_dim", type=int, default=4096, help="input i3d feature dimension")
parser.add_argument("--embedding_dim", type=int, default=256, help="embedding size of the difference")
parser.add_argument("--num_classes", type=int, default=2, help="number of classes")
parser.add_argument("--test_only", type=int, default=0, help="Test the loaded model only the video 0(False)/1(True)")
parser.add_argument("--ref_interval", type=int, default=20, help="Interval size for reference frames")
parser.add_argument("--checkpoint_model", type=str, default="", help="Optional path to checkpoint model")
parser.add_argument("--fps", type=int, default=10, help="Video fps")

# --- Time-to-accident (TTA) regression. All off by default: without --tta 1 this is the
# --- original 2-class trainer.
parser.add_argument("--tta", type=int, default=0, help="1 = regress per-frame time-to-accident instead of classify")
parser.add_argument("--manifest_path", type=str, default="labels_nexar/nexar_tta_manifest.csv",
                    help="TTA manifest (tools/make_nexar_tta_manifest.py); used when --tta 1")
parser.add_argument("--horizon", type=float, default=5.0, help="Anticipation horizon H in seconds (target of safe frames)")
parser.add_argument("--censor", type=int, default=1, help="1 = safe frames get H (default), 0 = countdown-to-zero ablation")
parser.add_argument("--weight_mode", type=str, default="linear", choices=["linear", "step", "exp", "none"],
                    help="per-frame loss weighting")
parser.add_argument("--w_max", type=float, default=5.0, help="loss weight at impact")
parser.add_argument("--huber_delta", type=float, default=1.0, help="Huber loss delta (seconds)")
parser.add_argument("--causal_mask", type=int, default=0, help="1 = explicit causal mask in the TTA model")

# --- Training clips with varying end points (strip_crop.py). Off without --strip_info.
parser.add_argument("--strip_info", type=str, default="", help="strip_info.csv of the 65-frame training strips")
parser.add_argument("--train_end_offset", type=str, default="mix", choices=["zero", "mix"],
                    help="with --strip_info: zero = every clip ends at the crash, mix = some end up to 1.5 s before")
parser.add_argument("--crash_end_prob", type=float, default=0.5, help="with mix: share of clips that end at the crash")
parser.add_argument("--val_frac", type=float, default=0.0,
                    help="with --strip_info: share of training videos held out; the epoch with the lowest "
                         "validation MAE is saved as best_val")
parser.add_argument("--split_seed", type=int, default=0, help="seed of the train/validation split")
parser.add_argument("--ckpt_dir", type=str, default="model_checkpoints/dota", help="where checkpoints are written")

opt = parser.parse_args()
if opt.strip_info and not opt.tta:
    parser.error("--strip_info needs --tta 1")
if opt.val_frac and not opt.strip_info:
    parser.error("--val_frac needs --strip_info")
print(opt)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Classification criterion
cls_criterion = nn.CrossEntropyLoss().to(device)

best_ap = -1
best_ap_mtta = -1
best_val_mae = float("inf")
n_frames = 50

## Loss Taken from UString and Modified 
ce_loss_fn = nn.CrossEntropyLoss(reduction="none")    # frame-wise CE

# def exp_loss(logits, y, toa, fps, device):
#     """
#     logits: (T, 2)
#     y:      (T,) integer labels
#     toa:    scalar time of accident (int)
#     fps:    frames per second
#     """

#     T = logits.size(0)

#     # Cross-entropy loss for each frame (no reduction)
#     ce = ce_loss_fn(logits, y)   # shape (T,)

#     # Create time indices t = [0, 1, 2, ... T-1]
#     t = torch.arange(T, device=device).float()

#     # penalty = max(0, (toa - t - 1) / fps)
#     penalty = torch.clamp((toa - t - 1) / fps, min=0)

#     # exp decay weight   (higher weight → earlier penalty stronger)
#     weights = torch.exp(penalty)

#     # positive class = 1
#     pos_mask = (y == 1).float()
#     neg_mask = (y == 0).float()

#     pos_loss = weights * ce
#     neg_loss = ce

#     # final weighted loss
#     loss = (pos_loss * pos_mask + neg_loss * neg_mask).mean()
#     return loss

def exp_loss(pred, target_cls, time, toa, device, fps=20.0):
    '''
    :param pred:
    :param target: onehot codings for binary classification
    :param time:
    :param toa:
    :param fps:
    :return:
    '''
    # device = pred.device
    # convert toa & time to tensors if needed
    toa = torch.as_tensor(toa, device=device, dtype=pred.dtype)
    time = torch.as_tensor(time, device=device, dtype=pred.dtype)
  
    # positive example (exp_loss)
    # target_cls = target[:, 1]
    # target_cls = target_cls.to(torch.long)
    penalty = -torch.max(torch.zeros_like(toa), (toa - time - 1) / fps)
    coefficient_a = 0
    pos_loss = -torch.mul(torch.exp(coefficient_a*penalty), -ce_loss_fn(pred, target_cls))
    # negative example
    neg_loss = ce_loss_fn(pred, target_cls)

    loss = torch.mean(torch.add(torch.mul(pos_loss, target_cls), torch.mul(neg_loss, 1-target_cls)))
    return loss

def tta_to_score(tta_pred):
    """Map predicted time-to-accident (s) to an accident score in (0, 1] for evaluation().

    score = 1 - clip(tta, 0, H) / H. It is floored at 1e-6 on purpose: evaluation() starts its
    threshold sweep at min(score), and a score of exactly 0 makes negative videos count as true
    positives (0 * label >= 0). A softmax never reached 0, this mapping can.
    """
    return (1.0 - tta_pred.clamp(0, opt.horizon) / opt.horizon).clamp(min=1e-6)


def tta_regression_metrics(pred, target, labels):
    """MAE / RMSE / R2 on accident-clip frames with finite TTA (target < H), by range, plus
    non-accident behaviour. pred/target: (N, T) numpy, labels: (N,) numpy."""
    H = opt.horizon
    m = (labels[:, None] == 1) & (target < H - 1e-6)
    err, yt = (pred - target)[m], target[m]
    out = {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err ** 2).mean())),
           "r2": float(1 - (err ** 2).sum() / max(((yt - yt.mean()) ** 2).sum(), 1e-9))}
    for name, lo, hi in (("0-1s", 0, 1), ("1-2s", 1, 2), ("2-Hs", 2, H + 1e-6)):
        r = m & (target >= lo) & (target < hi)
        out["mae_" + name] = float(np.abs(pred - target)[r].mean()) if r.any() else float("nan")
    neg = labels == 0
    if neg.any():
        out["neg_mean_pred"] = float(pred[neg].mean())
        out["neg_frac_below_1s"] = float((pred[neg] < 1.0).mean())
    return out


def validate(model, val_dataloader):
    """Validation MAE in seconds. The TTA model reads only the image features and the frame graph."""
    model.eval()
    preds, targets, labels = [], [], []
    with torch.no_grad():
        for batch in val_dataloader:
            y_true, img_feat, video_adj_list, tta = batch[2], batch[3], batch[4], batch[11]
            pred, _ = model(None, None, img_feat.reshape(-1, img_feat.shape[2]).to(device),
                            video_adj_list.reshape(-1, video_adj_list.shape[2]).to(device))
            preds.append(pred.cpu().numpy())
            targets.append(tta.reshape(-1).numpy())
            labels.append(int(y_true.max()))
    model.train()
    reg = tta_regression_metrics(np.stack(preds), np.stack(targets), np.array(labels))
    print("Validation: " + " | ".join(f"{k} {v:.3f}" for k, v in reg.items()))
    return reg["mae"]


def test_model(epoch, model, test_dataloader, best_val=False):
    """ Function to evaluate the model on the test data
    Inputs:
    epoch: training epoch number (0 if it is only testing)
    model: trained model
    test_dataloader: Dataloader for the testset
    best_val: also save the model and its test predictions as best_val
    """

    global best_ap, best_ap_mtta
    print("")
    model.eval()
    total_correct, total, all_toa = 0, 0, []
    file_names_list = []
    all_tta_pred, all_tta_true = [], []

    for batch_i, (
    X, edge_index, y_true, img_feat, video_adj_list, edge_embeddings, temporal_adj_list, obj_vis_feat, batch_vec,
    toa, file_name, tta, w_tta) in enumerate(test_dataloader):
        # print("file_name in order: ", file_name)
        # print(file_name[0])
        file_names_list.append(file_name[0])
        X = X.reshape(-1, X.shape[2])
        img_feat = img_feat.reshape(-1, img_feat.shape[2])
        edge_index = edge_index.reshape(-1, edge_index.shape[2])
        edge_embeddings = edge_embeddings.view(-1, edge_embeddings.shape[-1])
        video_adj_list = video_adj_list.reshape(-1, video_adj_list.shape[2])
        temporal_adj_list = temporal_adj_list.reshape(-1, temporal_adj_list.shape[2])
        y = y_true.reshape(-1)

        obj_vis_feat = obj_vis_feat.reshape(-1, obj_vis_feat.shape[-1]).to(device)
        feat_sim = pairwise_cosine_similarity(obj_vis_feat + 1e-7, obj_vis_feat + 1e-7)
        temporal_edge_w = feat_sim[temporal_adj_list[0, :], temporal_adj_list[1, :]]
        batch_vec = batch_vec.view(-1).long()

        X, edge_index, y, img_feat, video_adj_list = X.to(device), edge_index.to(device), y.to(device), img_feat.to(
            device), video_adj_list.to(device)
        temporal_adj_list, temporal_edge_w, edge_embeddings, batch_vec = temporal_adj_list.to(
            device), temporal_edge_w.to(device), edge_embeddings.to(device), batch_vec.to(device)
        all_toa += [toa.item()]

        with torch.no_grad():
            logits, probs = model(X, edge_index, img_feat, video_adj_list, edge_embeddings, temporal_adj_list,
                                  temporal_edge_w, batch_vec)

        if opt.tta:
            # probs is the (T,) predicted time-to-accident in seconds
            all_tta_pred.append(probs.cpu().numpy())
            all_tta_true.append(tta.reshape(-1).numpy())
            score = tta_to_score(probs)                 # accident score, higher = sooner
            probs_pos = score
            pred_labels = (score > 0.5).long()          # alarm when predicted TTA < H/2
        else:
            probs_pos = probs[:, 1]
            pred_labels = probs.argmax(1)

        total_correct += (pred_labels == y).cpu().numpy().sum()
        total += y.shape[0]

        if batch_i == 0:
            all_probs_vid2 = probs_pos.cpu().unsqueeze(0)
            all_pred = pred_labels.cpu()
            all_y = y.cpu()  # .unsqueeze(0)
            all_y_vid = torch.max(y).unsqueeze(0).cpu()  # y.cpu() #.unsqueeze(0)
        else:
            all_probs_vid2 = torch.cat((all_probs_vid2, probs_pos.cpu().unsqueeze(0)))
            all_pred = torch.cat((all_pred, pred_labels.cpu()))
            all_y = torch.cat((all_y, y.cpu()))
            all_y_vid = torch.cat((all_y_vid, torch.max(y).unsqueeze(0).cpu()))

        # Empty cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Print the avergae precision
    avg_prec, curr_ttc, _ = evaluation(all_probs_vid2.numpy(), all_y_vid.numpy(), all_toa, opt.fps)
    avg_prec = 100 * avg_prec

    # Print the confusion matrix
    cf = confusion_matrix(all_y.numpy(), all_pred.numpy())
    print(cf)

    # class-wise accuracy
    class_recall = cf.diagonal() / cf.sum(axis=1)
    print(np.round(class_recall, 3))

    # Convert your lists/tensors to NumPy arrays
    file_names_array = np.array(file_names_list)       # shape: (num_videos,)
    probs_array = all_probs_vid2.numpy()               # shape: (num_videos, 1) or (num_videos,)

    extra_arrays = {}
    if opt.tta:
        tta_pred, tta_true = np.stack(all_tta_pred), np.stack(all_tta_true)
        reg = tta_regression_metrics(tta_pred, tta_true, all_y_vid.numpy())
        print("TTA regression: " + " | ".join(f"{k} {v:.3f}" for k, v in reg.items()))
        extra_arrays = dict(tta_pred=tta_pred, tta_true=tta_true, labels=all_y_vid.numpy())


    if bool(opt.test_only):
        # Save as a compressed npz file
        print("probs_and_filenames.npz is saveed..")
        np.savez_compressed(f"probs_and_filenames_{epoch}.npz",
                            file_names=file_names_array,
                            probs=probs_array, **extra_arrays)

        exit(0)

    if best_val:
        os.makedirs(opt.ckpt_dir, exist_ok=True)
        torch.save(model.state_dict(), f"{opt.ckpt_dir}/best_val.pth")
        np.savez_compressed("best_val_predictions.npz", epoch=epoch,
                            file_names=file_names_array, probs=probs_array, **extra_arrays)
        print(f"Saved the best validation model (epoch {epoch}) - {opt.ckpt_dir}/best_val.pth")

    # # Saving checkpoint
    if avg_prec > best_ap:
        best_ap = avg_prec
        best_ap_mtta = curr_ttc
        os.makedirs(opt.ckpt_dir, exist_ok=True)
        torch.save(model.state_dict(), f"{opt.ckpt_dir}/{model.__class__.__name__}_{epoch}.pth")
        print(f"Saved the model checkpoint - {opt.ckpt_dir}/{model.__class__.__name__}_{epoch}.pth")

        # Save as a compressed npz file
        print("probs_and_filenames.npz is saveed..")
        np.savez_compressed(f"probs_and_filenames_{epoch}.npz",
                            file_names=file_names_array,
                            probs=probs_array, **extra_arrays)

    print("Best Frame avg precision: %.2f%%" % (best_ap))
    print("Best Frame avg precision's mTTA: %.2f" % (best_ap_mtta))


    # Saving checkpoint
    # if avg_prec > best_ap:
    #     best_ap = avg_prec
    # print("Best Frame avg precision: %.2f%%" % (best_ap))
  
    # os.makedirs("model_checkpoints/dota", exist_ok=True)
    # torch.save(model.state_dict(), f"model_checkpoints/dota/{model.__class__.__name__}_{epoch}.pth")
    # print(f"Saved the model checkpoint - model_checkpoints/dota/{model.__class__.__name__}_{epoch}.pth")

    model.train()
    print("")


def main():
    global best_val_mae
    # Per-frame TTA targets/weights come from the manifest; without --tta 1 they stay zeros.
    tta_kwargs = {}
    if opt.tta:
        tta_kwargs = dict(manifest_path=opt.manifest_path, horizon=opt.horizon, fps=float(opt.fps),
                          censor=bool(opt.censor), weight_mode=opt.weight_mode, w_max=opt.w_max)

    # Optional: training clips cut from strips, and held-out validation videos
    strip_kwargs, val_lines = {}, []
    if opt.strip_info:
        with open(os.path.join(opt.split_path, "train_split.txt")) as f:
            lines = [l for l in f.read().splitlines() if l]
        train_lines, val_lines = split_train_val(
            lines, lambda l: "neg" not in os.path.basename(l), opt.val_frac, opt.split_seed)
        strip_kwargs = dict(strip_info=opt.strip_info, end_offset=opt.train_end_offset,
                            crash_end_prob=opt.crash_end_prob, clip_list=train_lines)

    # Define training set
    train_dataset = Dataset(
        img_dataset_path=opt.img_dataset_path,
        dataset_path=opt.dataset_path,
        split_path=opt.split_path,
        #		frame_batch_size=opt.batch_size,
        ref_interval=opt.ref_interval,
        objmap_file=opt.obj_mapping_file,
        training=True,
        **tta_kwargs,
        **strip_kwargs,
    )
    train_dataloader = DataLoader(train_dataset, batch_size=opt.video_batch_size, shuffle=True, num_workers=8)

    val_dataloader = None
    if val_lines:
        # validation clips end 0.5 / 1.0 / 1.5 s before the crash, like the test clips
        val_dataset = Dataset(
            img_dataset_path=opt.img_dataset_path,
            dataset_path=opt.dataset_path,
            split_path=opt.split_path,
            ref_interval=opt.ref_interval,
            objmap_file=opt.obj_mapping_file,
            training=True,
            **tta_kwargs,
            **dict(strip_kwargs, clip_list=val_lines, end_offset="testlike", offset_seed=opt.split_seed),
        )
        val_dataloader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=8)
        print(f"training clips: {len(train_dataset)} | validation clips: {len(val_dataset)}")

    # Define test set
    test_dataset = Dataset(
        img_dataset_path=opt.img_dataset_path,
        dataset_path=opt.dataset_path,
        split_path=opt.split_path,
        #		frame_batch_size=opt.batch_size,
        ref_interval=opt.ref_interval,
        objmap_file=opt.obj_mapping_file,
        training=False,
        **tta_kwargs,
    )
    test_dataloader = DataLoader(test_dataset, batch_size=opt.test_video_batch_size, shuffle=False, num_workers=8)

    # Define network
    if opt.tta:
        model = Img_Trans_Multi_Graph_Net_TTA(input_dim=opt.input_dim, embedding_dim=opt.embedding_dim,
                                              img_feat_dim=opt.img_feat_dim,
                                              causal_mask=bool(opt.causal_mask)).to(device)
    else:
        model = Img_Trans_Multi_Graph_Net(input_dim=opt.input_dim, embedding_dim=opt.embedding_dim,
                                          img_feat_dim=opt.img_feat_dim, num_classes=opt.num_classes).to(device)
    print(model)

    model.train()

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {total_params}")

    # Add weights from checkpoint model if specified
    if opt.checkpoint_model:
        model.load_state_dict(torch.load(opt.checkpoint_model))

    if bool(opt.test_only):
        test_model(0, model, test_dataloader)

    learning_rate = 1e-4
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    scheduler = MultiStepLR(optimizer, milestones=[25], gamma=0.5)

    # Training process
    ttc = 0
    for epoch in range(opt.num_epochs):

        start = time.time()
        epoch_metrics = {"c1_loss": []}

        print(f"--- Epoch {epoch} ---")

        loss, all_toa = 0, []

        for batch_i, (
        X, edge_index, y_true, img_feat, video_adj_list, edge_embeddings, temporal_adj_list, obj_vis_feat, batch_vec,
        toa, file_name, tta, w_tta) in enumerate(train_dataloader):

            # Processing the inputs from the dataloader
            X = X.reshape(-1, X.shape[2])
            img_feat = img_feat.reshape(-1, img_feat.shape[2])
            edge_index = edge_index.reshape(-1, edge_index.shape[2])
            edge_embeddings = edge_embeddings.view(-1, edge_embeddings.shape[-1])
            video_adj_list = video_adj_list.reshape(-1, video_adj_list.shape[2])
            temporal_adj_list = temporal_adj_list.reshape(-1, temporal_adj_list.shape[2])
            y = y_true.reshape(-1)
            toa = toa.item()

            # pairwise cosine similarity between the objects
            obj_vis_feat = obj_vis_feat.reshape(-1, obj_vis_feat.shape[-1]).to(device)
            feat_sim = pairwise_cosine_similarity(obj_vis_feat + 1e-7, obj_vis_feat + 1e-7)
            temporal_edge_w = feat_sim[temporal_adj_list[0, :], temporal_adj_list[1, :]]
            batch_vec = batch_vec.view(-1).long()

            X, edge_index, y, img_feat, video_adj_list = X.to(device), edge_index.to(device), y.to(device), img_feat.to(
                device), video_adj_list.to(device)
            temporal_adj_list, temporal_edge_w, edge_embeddings, batch_vec = temporal_adj_list.to(
                device), temporal_edge_w.to(device), edge_embeddings.to(device), batch_vec.to(device)

            # Get predictions from the model
            logits, probs = model(X, edge_index, img_feat, video_adj_list, edge_embeddings, temporal_adj_list,
                                  temporal_edge_w, batch_vec)

            # Exclude the actual accident frames from the training
            if opt.tta:
                # weighted Huber on per-frame time-to-accident (seconds); w_tta up-weights frames near impact
                t_true, w = tta.reshape(-1).to(device), w_tta.reshape(-1).to(device)
                huber = F.huber_loss(logits, t_true, reduction="none", delta=opt.huber_delta)
                c_loss1 = (huber * w).sum() / w.sum().clamp(min=1e-6)
            else:
                c_loss1 = cls_criterion(logits[:toa], y[:toa])

            ## Exp Loss
            # print("logits[:toa].size(): ", logits[:toa].size())
            # print("y[:toa]: ", y[:toa])
            # print("~y[:toa]: ", 1-y[:toa])
            # c_loss1 = 0
            # for t in range(logits[:toa].size(1)):
            #     c_loss1 += exp_loss(logits[:toa], y[:toa], t, toa, device, opt.fps)     ## Exp Loss
          
            loss = loss + c_loss1

            if (batch_i + 1) % 3 == 0:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                loss = 0

            probs_pos = tta_to_score(probs.detach()) if opt.tta else probs[:, 1].detach()

            # Keep track of epoch metrics
            epoch_metrics["c1_loss"].append(c_loss1.item())

            if batch_i == 0:
                print("Shape of The img_feat: ", img_feat.shape)
                all_probs_vid2 = probs_pos.cpu().unsqueeze(0)
                all_y_vid = torch.max(y).unsqueeze(0).cpu()  # y.cpu() #.unsqueeze(0)
            else:
                all_probs_vid2 = torch.cat((all_probs_vid2, probs_pos.cpu().unsqueeze(0)))
                all_y_vid = torch.cat((all_y_vid, torch.max(y).unsqueeze(0).cpu()))
            all_toa += [toa]

            if batch_i % 100 == 0:
                print("[Epoch %d/%d] [Batch %d/%d] [CE Loss: %f (%f)] [LR : %.6f]"
                      % (
                          epoch,
                          opt.num_epochs,
                          batch_i,
                          len(train_dataloader),
                          c_loss1.item(),
                          np.mean(epoch_metrics["c1_loss"]),
                          optimizer.param_groups[0]['lr'],
                      ))

            # Empty cache
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        end = time.time()
        print(f"Time: {end - start}")

        # Print the avergae precision
        _, ttc, _ = evaluation(all_probs_vid2.numpy(), all_y_vid.numpy(), all_toa, opt.fps)

        # Choosing the best epoch on the validation videos
        is_best_val = False
        if val_dataloader is not None:
            val_mae = validate(model, val_dataloader)
            is_best_val = val_mae < best_val_mae
            best_val_mae = min(best_val_mae, val_mae)

        # Testing the model
        test_model(epoch, model, test_dataloader, best_val=is_best_val)

        scheduler.step()


if __name__ == "__main__":
    main()

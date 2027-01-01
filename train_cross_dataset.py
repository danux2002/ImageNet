"""
Cross-dataset validation between DoTA and DADA: train on all the videos of one dataset and
test on all the videos of the other one.

    python train_cross_dataset.py --train_on dota --test_on dada
    python train_cross_dataset.py --train_on dada --test_on dota

Expected layout of each dataset (same as cross_validate_dota.py / cross_validate_dada.py):

    <root>/obj_feat/*.npz                     (negative videos have "neg" in the file name)
    <root>/i3d_feat/{positive,negative}/*.npy
    <root>/frames_stats/{positive,negative}/*.npy
    <root>/toas/*.txt                         (positive videos only)
    <root>/obj_idx_to_labels.json
    <split_path>/split.txt

Test a saved model without training:

    python train_cross_dataset.py --train_on dota --test_on dada --test_only 1 \
        --checkpoint_model model_checkpoints/cross_dota_to_dada/last.pth
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.optim.lr_scheduler import MultiStepLR
from torch.utils.data import DataLoader
from torchmetrics.functional import pairwise_cosine_similarity

from dataset_dota import CrossValDataset
from eval_utils import evaluation
from models import Img_Trans_Multi_Graph_Net

DATASETS = ["dota", "dada"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cls_criterion = nn.CrossEntropyLoss().to(device)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_on", type=str, required=True, choices=DATASETS, help="Dataset to train on")
    parser.add_argument("--test_on", type=str, required=True, choices=DATASETS, help="Dataset to test on")
    parser.add_argument("--dota_root", type=str, default="data/dota", help="Path to the DoTA features")
    parser.add_argument("--dada_root", type=str, default="data/dada", help="Path to the DADA features")
    parser.add_argument("--dota_split_path", type=str, default="splits_dota/", help="Folder with DoTA's split.txt")
    parser.add_argument("--dada_split_path", type=str, default="splits_dada/", help="Folder with DADA's split.txt")
    parser.add_argument("--dota_img_dataset_path", type=str, default="", help="Default: <dota_root>/i3d_feat")
    parser.add_argument("--dada_img_dataset_path", type=str, default="", help="Default: <dada_root>/i3d_feat")
    parser.add_argument("--dota_toas_path", type=str, default="", help="Default: <dota_root>/toas")
    parser.add_argument("--dada_toas_path", type=str, default="", help="Default: <dada_root>/toas")
    parser.add_argument("--dota_fps", type=float, default=10, help="DoTA video fps")
    parser.add_argument("--dada_fps", type=float, default=10, help="DADA video fps")
    parser.add_argument("--n_frames", type=int, default=50, help="Number of frames in a video")
    parser.add_argument("--num_epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--input_dim", type=int, default=4096, help="input dimension")
    parser.add_argument("--img_feat_dim", type=int, default=4096, help="input i3d feature dimension")
    parser.add_argument("--embedding_dim", type=int, default=256, help="embedding size of the difference")
    parser.add_argument("--num_classes", type=int, default=2, help="number of classes")
    parser.add_argument("--ref_interval", type=int, default=20, help="Interval size for reference frames")
    parser.add_argument("--num_workers", type=int, default=8, help="Number of dataloader workers")
    parser.add_argument("--checkpoint_model", type=str, default="", help="Optional path to checkpoint model")
    parser.add_argument("--test_only", type=int, default=0, help="Only test the checkpoint model 0(False)/1(True)")
    parser.add_argument("--output_dir", type=str, default="",
                        help="Default: model_checkpoints/cross_<train_on>_to_<test_on>")
    opt = parser.parse_args()

    if opt.train_on == opt.test_on:
        parser.error("--train_on and --test_on must be different datasets")
    if opt.test_only and not opt.checkpoint_model:
        parser.error("--test_only 1 needs --checkpoint_model")
    if not opt.test_only and opt.num_epochs < 1:
        parser.error("--num_epochs must be at least 1")
    if not opt.output_dir:
        opt.output_dir = f"model_checkpoints/cross_{opt.train_on}_to_{opt.test_on}"
    return opt


def video_name(path):
    return path.split("/")[-1][:-4]


def is_negative(path):
    """ Same rule as CrossValDataset: negative videos have "neg" in the file name """
    return "neg" in path.split("/")[-1]


def mapping_file(opt, name):
    return os.path.join(getattr(opt, f"{name}_root"), "obj_idx_to_labels.json")


def build_dataset(opt, name, training):
    """ Load all the videos of a dataset, and check the paths, the labels and the TOAs """
    root = getattr(opt, f"{name}_root").rstrip("/\\")
    split_path = getattr(opt, f"{name}_split_path")
    img_path = getattr(opt, f"{name}_img_dataset_path") or f"{root}/i3d_feat"
    toas_path = getattr(opt, f"{name}_toas_path") or f"{root}/toas"

    required = [f"{root}/obj_feat", f"{root}/frames_stats", img_path, toas_path]
    required += [mapping_file(opt, name), os.path.join(split_path, "split.txt")]
    missing = [p for p in required if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{name}: missing {missing}. Check the --{name}_* paths.")

    dataset = CrossValDataset(
        dataset_path=f"{root}/obj_feat",
        img_dataset_path=img_path,
        toas_files_path=toas_path,
        split_path=split_path,
        ref_interval=opt.ref_interval,
        objmap_file=mapping_file(opt, name),
        training=training,
        ego_dist=0,
        n_frames=opt.n_frames,
    )
    # CrossValDataset splits the paths on "/", os.path.join uses "\" on Windows
    dataset.feature_paths = [p.replace("\\", "/") for p in dataset.feature_paths if p.endswith(".npz")]

    positives = [p for p in dataset.feature_paths if not is_negative(p)]
    n_neg = len(dataset.feature_paths) - len(positives)
    print(f"{name}: {len(dataset)} videos ({len(positives)} positive, {n_neg} negative)")
    if not positives or not n_neg:
        raise ValueError(f"{name}: both positive and negative videos are needed")

    # TOA < 1 leaves no frame before the accident, which makes the loss NaN
    bad = [video_name(p) for p in positives if dataset.get_toa_all(video_name(p)) < 1]
    if bad:
        raise ValueError(f"{name}: {len(bad)} positive videos have TOA < 1, for example {bad[:5]}")
    return dataset


def forward_video(model, batch):
    """ Run the model on one video
    Returns: logits (T, num_classes), probs (T, num_classes), y (T,), toa (int)
    """
    (X, edge_index, y_true, img_feat, video_adj_list, edge_embeddings, temporal_adj_list, obj_vis_feat, batch_vec,
     toa) = batch

    X = X.reshape(-1, X.shape[2]).to(device)
    img_feat = img_feat.reshape(-1, img_feat.shape[2]).to(device)
    edge_index = edge_index.reshape(-1, edge_index.shape[2]).to(device)
    edge_embeddings = edge_embeddings.view(-1, edge_embeddings.shape[-1]).to(device)
    video_adj_list = video_adj_list.reshape(-1, video_adj_list.shape[2]).to(device)
    temporal_adj_list = temporal_adj_list.reshape(-1, temporal_adj_list.shape[2]).to(device)
    batch_vec = batch_vec.view(-1).long().to(device)
    y = y_true.reshape(-1).to(device)

    # pairwise cosine similarity between the objects
    obj_vis_feat = obj_vis_feat.reshape(-1, obj_vis_feat.shape[-1]).to(device)
    feat_sim = pairwise_cosine_similarity(obj_vis_feat + 1e-7, obj_vis_feat + 1e-7)
    temporal_edge_w = feat_sim[temporal_adj_list[0, :], temporal_adj_list[1, :]]

    logits, probs = model(X, edge_index, img_feat, video_adj_list, edge_embeddings, temporal_adj_list,
                          temporal_edge_w, batch_vec)
    return logits, probs, y, toa.item()


def test_model(model, dataloader, fps):
    """ Evaluate the model on the target dataset
    Returns: dictionary of metrics, dictionary of arrays with the predictions of each video
    """
    model.eval()
    all_probs, all_pred, all_y, all_y_vid, all_toa = [], [], [], [], []

    with torch.no_grad():
        for batch in dataloader:
            _, probs, y, toa = forward_video(model, batch)
            all_probs.append(probs[:, 1].cpu().numpy())
            all_pred.append(probs.argmax(1).cpu().numpy())
            all_y.append(y.cpu().numpy())
            all_y_vid.append(y.max().item())
            all_toa.append(toa)
    model.train()

    all_probs, all_y_vid = np.stack(all_probs), np.array(all_y_vid)
    all_pred, all_y = np.concatenate(all_pred), np.concatenate(all_y)

    ap, mtta, tta_r80 = evaluation(all_probs, all_y_vid, all_toa, fps)

    # Frame-level confusion matrix and class-wise accuracy
    cf = confusion_matrix(all_y, all_pred, labels=[0, 1])
    class_recall = cf.diagonal() / cf.sum(axis=1)
    accuracy = cf.diagonal().sum() / cf.sum()
    print(cf)
    print("Class-wise recall (negative, positive):", np.round(class_recall, 3))
    print("Frame accuracy: %.2f%%" % (100 * accuracy))

    metrics = {
        "AP": 100 * float(ap),
        "mTTA": float(mtta),
        "TTA_R80": float(tta_r80),
        "recall_negative": float(class_recall[0]),
        "recall_positive": float(class_recall[1]),
        "frame_accuracy": 100 * float(accuracy),
        "TN": int(cf[0, 0]), "FP": int(cf[0, 1]), "FN": int(cf[1, 0]), "TP": int(cf[1, 1]),
    }
    predictions = {
        "file_names": np.array([video_name(p) for p in dataloader.dataset.feature_paths]),
        "probs": all_probs,
        "labels": all_y_vid,
        "toas": np.array(all_toa),
    }
    return metrics, predictions


def train_one_epoch(model, dataloader, optimizer, epoch, opt):
    """ Same training procedure as train_dota.py
    Returns: dictionary with the loss, AP and mTTA on the training dataset
    """
    model.train()
    loss, losses = 0, []
    all_probs, all_y_vid, all_toa = [], [], []

    for batch_i, batch in enumerate(dataloader):
        logits, probs, y, toa = forward_video(model, batch)

        # Exclude the actual accident frames from the training
        c_loss = cls_criterion(logits[:toa], y[:toa])
        loss = loss + c_loss

        if (batch_i + 1) % 3 == 0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            loss = 0

        losses.append(c_loss.item())
        all_probs.append(probs[:, 1].detach().cpu().numpy())
        all_y_vid.append(y.max().item())
        all_toa.append(toa)

        if batch_i % 100 == 0:
            print("[Epoch %d/%d] [Batch %d/%d] [CE Loss: %f (%f)] [LR : %.6f]"
                  % (epoch, opt.num_epochs, batch_i, len(dataloader), c_loss.item(), np.mean(losses),
                     optimizer.param_groups[0]["lr"]))

    print(f"Training results ({opt.train_on}):")
    ap, mtta, _ = evaluation(np.stack(all_probs), np.array(all_y_vid), all_toa, getattr(opt, f"{opt.train_on}_fps"))
    return {"train_loss": float(np.mean(losses)), "train_AP": 100 * float(ap), "train_mTTA": float(mtta)}


def print_summary(title, m):
    print(f"{title}: AP = {m['AP']:.2f}%, mTTA = {m['mTTA']:.2f}s, TTA@R80 = {m['TTA_R80']:.2f}s, "
          f"recall (neg, pos) = ({m['recall_negative']:.3f}, {m['recall_positive']:.3f}), "
          f"frame accuracy = {m['frame_accuracy']:.2f}%")


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def main():
    opt = parse_args()
    print(opt)
    torch.manual_seed(0)

    direction = f"{opt.train_on} -> {opt.test_on}"
    test_fps = getattr(opt, f"{opt.test_on}_fps")

    test_dataset = build_dataset(opt, opt.test_on, training=False)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=opt.num_workers)

    model = Img_Trans_Multi_Graph_Net(input_dim=opt.input_dim, embedding_dim=opt.embedding_dim,
                                      img_feat_dim=opt.img_feat_dim, num_classes=opt.num_classes).to(device)
    print(model)
    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

    if opt.checkpoint_model:
        model.load_state_dict(torch.load(opt.checkpoint_model, map_location=device))

    os.makedirs(opt.output_dir, exist_ok=True)

    if opt.test_only:
        metrics, predictions = test_model(model, test_dataloader, test_fps)
        np.savez_compressed(f"{opt.output_dir}/probs_test_only.npz", **predictions)
        save_json(f"{opt.output_dir}/summary_test_only.json",
                  {"train_on": opt.train_on, "test_on": opt.test_on, "checkpoint": opt.checkpoint_model, **metrics})
        print_summary(f"\n{direction}", metrics)
        return

    train_dataset = build_dataset(opt, opt.train_on, training=True)
    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True, num_workers=opt.num_workers)

    # The class indexes must mean the same objects in both datasets
    if train_dataset.idx_to_classes_obj != test_dataset.idx_to_classes_obj:
        print("WARNING: obj_idx_to_labels.json is different in the two datasets")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-4)
    scheduler = MultiStepLR(optimizer, milestones=[25], gamma=0.5)

    best = None
    for epoch in range(opt.num_epochs):
        print(f"\n--- Epoch {epoch} ({direction}) ---")
        start = time.time()
        train_metrics = train_one_epoch(model, train_dataloader, optimizer, epoch, opt)
        print(f"Time: {time.time() - start}")

        print(f"\nTest results ({opt.test_on}):")
        test_metrics, predictions = test_model(model, test_dataloader, test_fps)
        last = {"epoch": epoch, **train_metrics, **test_metrics}

        with open(f"{opt.output_dir}/metrics.csv", "w" if epoch == 0 else "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(last))
            if epoch == 0:
                writer.writeheader()
            writer.writerow(last)

        # Saving checkpoints
        torch.save(model.state_dict(), f"{opt.output_dir}/last.pth")
        np.savez_compressed(f"{opt.output_dir}/probs_last.npz", **predictions)
        if best is None or last["AP"] > best["AP"]:
            best = last
            torch.save(model.state_dict(), f"{opt.output_dir}/best.pth")
            np.savez_compressed(f"{opt.output_dir}/probs_best.npz", **predictions)
            print(f"Saved the model checkpoint - {opt.output_dir}/best.pth")

        save_json(f"{opt.output_dir}/summary.json",
                  {"train_on": opt.train_on, "test_on": opt.test_on, "best_epoch": best, "last_epoch": last})
        print("Best AP so far: %.2f%% (epoch %d, mTTA %.2fs)" % (best["AP"], best["epoch"], best["mTTA"]))

        scheduler.step()

    print(f"\n===== Cross-dataset results: {direction} =====")
    # The best epoch is chosen with the AP on the test dataset (as in train_dota.py), so it is optimistic
    print_summary(f"Best epoch ({best['epoch']}, selected on the test dataset)", best)
    print_summary(f"Last epoch ({last['epoch']}, no selection)", last)
    print(f"Results saved in {opt.output_dir}")


if __name__ == "__main__":
    main()

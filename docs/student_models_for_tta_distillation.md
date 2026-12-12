# Student Models for TTA Knowledge Distillation

This note explains where to obtain MobileViTv3 and MoViNet, how their pretrained
weights are loaded, and how they could be used as students with VideoMAEv2 as
the teacher.

## Model sources and loading

### VideoMAEv2 teacher

- Official implementation: [OpenGVLab/VideoMAEv2](https://github.com/OpenGVLab/VideoMAEv2)
- Hugging Face model: [OpenGVLab/VideoMAEv2-Base](https://huggingface.co/OpenGVLab/VideoMAEv2-Base)

The Hugging Face model can be loaded with Transformers and `trust_remote_code=True`,
as in the Nexar feature-extraction code. Use the exact repository name
`OpenGVLab/VideoMAEv2-Base`. A comment saying "Giant" while loading this ID is
incorrect: the ID loads the Base model.

The pretrained Base model is a video feature extractor; it does not already
predict accident risk or time-to-accident (TTA). To act as a task teacher, it
must first be fine-tuned for the accident/TTA task or paired with a trained
task-specific prediction head.

### MobileViTv3 student

- Official code: [micronDLA/MobileViTv3](https://github.com/micronDLA/MobileViTv3)
- Official checkpoints: [MobileViTv3 v1.0.0 release](https://github.com/micronDLA/MobileViTv3/releases/tag/v1.0.0)

The official repository is archived. Its release provides PyTorch checkpoint
files, including `checkpoint_ema_best.pt` files. Use the repository's
CV-Nets-based model code and checkpoint-loading procedure to construct the
selected variant and load its weights.

There is no official Hugging Face model ID in this repository to pass to
`AutoModel.from_pretrained()`. A GitHub URL is useful for obtaining the
implementation; the release checkpoint is loaded into that implementation.
The released weights are for image tasks, so an accident/TTA head and temporal
processing still need to be trained.

### MoViNet student

- Official code and instructions:
  [TensorFlow Models MoViNet project](https://github.com/tensorflow/models/tree/master/official/projects/movinet)
- Official model collection:
  [MoViNet on TensorFlow Hub](https://tfhub.dev/google/collections/movinet)
- Suggested small streaming checkpoint:
  [MoViNet-A0-Stream checkpoint](https://storage.googleapis.com/tf_model_garden/vision/movinet/movinet_a0_stream.tar.gz)
- TensorFlow Hub model identifier:
  [`https://tfhub.dev/tensorflow/movinet/a0/stream/kinetics-600/classification/3`](https://tfhub.dev/tensorflow/movinet/a0/stream/kinetics-600/classification/3)

MoViNet's official implementation and checkpoints use TensorFlow, not the
PyTorch `AutoModel.from_pretrained()` interface. Follow the project instructions
to load the TensorFlow Hub model or construct the network and restore its
checkpoint. The pretrained checkpoint is for Kinetics action classification;
replace or adapt its task head and fine-tune it for accident/TTA predictions.

## What "compatible for distillation" means

These model families are not compatible for direct weight transfer: their
layers, parameter shapes, and internal feature representations differ.
Knowledge distillation does not require matching architectures, however. A
student can learn to match the teacher's task outputs for the same video and
aligned frames. Matching internal features is optional and generally requires
pooling and/or a learned projection to reconcile different shapes.

For TTA distillation, train a task-specific VideoMAEv2 teacher first. Then train
the student on the same clips and frame sampling, using the true TTA targets
and a teacher-matching loss. For example, the student can minimize a supervised
TTA regression loss plus a weighted regression loss between its per-frame TTA
predictions and the teacher's predictions. The teacher's pretrained
feature-extraction output alone is not a TTA target.

## Fit with the existing Nexar code

The current TTA path consumes pre-extracted feature tensors rather than raw
RGB video ([`dataset_nexar.py`](../dataset_nexar.py),
[`transnet_model.py`](../models/transnet_model.py)). Therefore, neither student
can be dropped in as a replacement without changing the input and model
pipeline.

Two reasonable routes are:

1. **Keep the existing feature-based model:** run a task-trained VideoMAEv2
   teacher over raw clips, save per-frame teacher TTA predictions aligned to
   the existing feature sequences, and train the current model with supervised
   TTA labels plus teacher predictions.
2. **Train a raw-video student:** add a raw-video data path and a task-specific
   head. MoViNet-A0-Stream is the more direct choice for a compact, causal
   video model. Its TensorFlow implementation will need to be integrated with
   the project's PyTorch training pipeline or trained in a separate
   TensorFlow workflow. MobileViTv3 is an image model; it needs an added
   temporal module to model video.

For either route, teacher outputs and labels must refer to the same frames.
Check the accident-frame/TTA labels before using them as ground truth, and
evaluate on held-out videos with verified event times. For online use, also
verify that changing future frames cannot change earlier predictions.

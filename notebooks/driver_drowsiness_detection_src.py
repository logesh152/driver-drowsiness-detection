# %% [markdown]
# # Driver Drowsiness Detection with Eye Closure and Yawning Analysis
#
# Capstone notebook. It walks through the project brief end to end:
#
# 1. Problem framing and objectives
# 2. Dataset inspection (4 classes: Closed, Open, no_yawn, yawn)
# 3. Train / validation / test organization
# 4. Preprocessing and augmentation
# 5. Model selection: custom CNN vs MobileNetV2 transfer learning
# 6. Model development (shared 4-class head)
# 7. Training (frozen backbone, then fine-tuning)
# 8. Evaluation (accuracy, precision, recall, confusion matrices)
# 9. Decision fusion to 3 fatigue levels (Alert, Mild, Severe)
# 10. Fatigue progression curve over a simulated session
# 11. Error analysis and limitations
#
# **Before running:** place the dataset in `data/train` and `data/test` (see
# `README.md`). Training is much faster on a GPU; on CPU you can lower the epoch
# counts in the training cells. Working directory: project root or `notebooks/`.

# %%
import sys
from pathlib import Path

PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "src").is_dir():
    PROJECT_ROOT = PROJECT_ROOT.parent
if not (PROJECT_ROOT / "src").is_dir():
    raise RuntimeError("Run this notebook from the project root or notebooks/ directory.")
sys.path.insert(0, str(PROJECT_ROOT))

import json

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from IPython.display import Image, display

from src import config, data, fusion, models, progression, train
from src.evaluate import (
    collect_predictions,
    confused_pairs,
    evaluate_model,
    plot_error_examples,
)

print("TensorFlow:", tf.__version__)
print("Project root:", PROJECT_ROOT)
print("Classes:", config.CLASS_NAMES)
print("Fatigue mapping:", config.STAGE_OF_CLASS)

# %% [markdown]
# ## Steps 1-2 - Problem understanding and dataset collection
#
# Drowsiness is described by two facial cues: prolonged eye closure and yawning.
# The dataset provides four labelled classes so both cues can be learned from the
# same input pipeline. Images are real human faces, and the four classes are kept
# balanced enough for classification to be meaningful.
#
# The optional cell below downloads the provided Drive archive. Only run it once;
# then verify the layout with `scripts/prepare_dataset.py --check`.

# %%
# import subprocess
# subprocess.run([sys.executable, "scripts/download_dataset.py"], check=True, cwd=PROJECT_ROOT)
# subprocess.run([sys.executable, "scripts/prepare_dataset.py", "--check"], check=True, cwd=PROJECT_ROOT)

# %% [markdown]
# ## Steps 3-4 - Organization, preprocessing and augmentation
#
# Images are resized to 224x224 and keep three colour channels. Pixel scaling is
# part of each model (1/255 for the CNN, [-1, 1] for MobileNetV2), so one data
# pipeline serves both. Augmentation is deliberately mild: horizontal flip, small
# rotation/zoom/translation, brightness and contrast jitter. Aggressive warping
# would change the eye and mouth geometry the model depends on.

# %%
if not config.TRAIN_DIR.is_dir() or not config.TEST_DIR.is_dir():
    raise FileNotFoundError(
        "Dataset not found. Put the four class folders under data/train and data/test "
        "(see data/README.md)."
    )

for split in ("train", "test"):
    print(split, data.count_images(config.DATA_DIR / split))

data.plot_class_distribution(
    config.TRAIN_DIR,
    config.FIGURES_DIR / "class_distribution_train.png",
    title="Training set class distribution",
)
plt.show()

# %%
train_ds, val_ds, test_ds, class_names = data.load_datasets()
print("class_names (alphabetical):", class_names)
print("batches - train:", len(train_ds), "| val:", len(val_ds), "| test:", len(test_ds))

augmentation = data.build_augmentation()
for images, labels in train_ds.take(1):
    sample = images[:6]
    augmented = augmentation(sample, training=True)

    fig, axes = plt.subplots(2, 6, figsize=(12, 4.4))
    for i in range(6):
        axes[0, i].imshow(sample[i].numpy().astype("uint8"))
        axes[0, i].set_title(class_names[int(labels[i])], fontsize=8)
        axes[1, i].imshow(np.clip(augmented[i].numpy(), 0, 255).astype("uint8"))
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    fig.suptitle("Original (top) and augmented (bottom)")
    fig.tight_layout()
    fig.savefig(config.FIGURES_DIR / "augmentation_examples.png", dpi=200)
    plt.show()

train_ds = data.prepare(train_ds, training=True, augmentation=augmentation)
val_ds = data.prepare(val_ds)
test_ds = data.prepare(test_ds)

# %% [markdown]
# ## Step 5 - Model selection
#
# Two candidates are implemented and compared:
#
# - **Custom CNN** (trained from scratch): four double-convolution blocks with
#   batch normalization, global average pooling and dropout. No external weights,
#   so it needs more epochs but is fully self-contained.
# - **MobileNetV2** (transfer learning): ImageNet backbone frozen at first, a
#   small classification head on top, then the last 30 backbone layers are
#   fine-tuned at a lower learning rate.
#
# Both share the same input size and 4-class output, which keeps the comparison
# fair.

# %%
cnn = models.build_custom_cnn(num_classes=len(class_names))
mobilenet = models.build_mobilenetv2(num_classes=len(class_names))

print(f"Custom CNN parameters: {cnn.count_params():,}")
print(f"MobileNetV2 parameters: {mobilenet.count_params():,}")
print(
    "MobileNetV2 trainable (head only):",
    f"{sum(tf.size(w).numpy() for w in mobilenet.trainable_weights):,}",
)

# %% [markdown]
# ## Steps 6-7 - Development and training
#
# A single 4-class head replaces two separate binary heads (eye state, mouth
# state). The dataset labels define both cues jointly, so one model learns them
# together; the fusion step below recovers the eye/mouth decomposition. Training
# uses Adam, sparse categorical cross-entropy, early stopping on validation
# accuracy, and a learning-rate reduction on plateau.

# %%
cnn_model, cnn_histories, cnn_summary = train.train_model("cnn", epochs=30, verbose=2)

# %%
mobilenet_model, mobilenet_histories, mobilenet_summary = train.train_model(
    "mobilenet", epochs=10, fine_tune_epochs=8, verbose=2
)

# %% [markdown]
# ## Step 8 - Evaluation on unseen test data
#
# Metrics: accuracy, per-class precision/recall/F1, macro F1 (all four classes
# weigh the same), normalized confusion matrices, and the same metrics again
# after mapping predictions to the three fatigue stages.

# %%
cnn_metrics = evaluate_model(config.MODELS_DIR / "cnn.keras")
mobilenet_metrics = evaluate_model(config.MODELS_DIR / "mobilenetv2.keras")

print(f"{'Model':<14}{'4-class acc':>12}{'macro F1':>10}{'3-stage acc':>13}")
for name, metrics in (
    ("Custom CNN", cnn_metrics),
    ("MobileNetV2", mobilenet_metrics),
):
    print(
        f"{name:<14}{metrics['four_class']['accuracy']:>12.4f}"
        f"{metrics['four_class']['macro_f1']:>10.4f}"
        f"{metrics['three_stage']['accuracy']:>13.4f}"
    )

for figure_name in ("cnn_cm4.png", "mobilenetv2_cm4.png", "mobilenetv2_cm3.png"):
    display(Image(filename=str(config.FIGURES_DIR / figure_name)))

# %% [markdown]
# ## Step 9 - Decision fusion: 3-level fatigue classification
#
# The brief defines the mapping:
#
# | Model output | Fatigue stage |
# |---|---|
# | Open, no_yawn | Alert (0) |
# | yawn | Mild Fatigue (1) |
# | Closed | Severe Fatigue (2) |
#
# A majority-vote window smooths the per-frame decisions so single noisy frames
# do not flip the stage. The live demo escalates to a buzzer when Severe persists.

# %%
for class_name in class_names:
    print(f"{class_name:<8} -> {fusion.stage_label(fusion.class_to_stage(class_name))}")

# Demo sequence of per-frame stages: 0 alert, 1 mild, 2 severe.
sample_stages = [0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 2, 2, 1, 0, 0, 2, 2, 2]
print("raw     :", [fusion.stage_label(s) for s in sample_stages])
print("smoothed:", [fusion.stage_label(s) for s in fusion.smooth_stages(sample_stages, window=3)])

# %% [markdown]
# ## Step 10 - Fatigue progression curve
#
# The test set, kept in file order, stands in for a continuous driving session.
# Each frame is mapped to a stage, stages become a fatigue score (Alert 0, Mild
# 0.5, Severe 1), and the score is averaged per one-minute window. The sampling
# rate is chosen so the sequence spans roughly 45 minutes, matching a typical
# simulated session length.

# %%
best_model = tf.keras.models.load_model(config.MODELS_DIR / "mobilenetv2.keras")
y_true, probs, images = collect_predictions(best_model, test_ds, max_batches=60, keep_images=True)
y_pred = probs.argmax(axis=1)
stages = fusion.indices_to_stages(y_pred, class_names)

fps = max(1, round(len(stages) / (45 * 60)))
index = progression.session_fatigue_index(stages, fps=fps, window_seconds=60)
transitions = progression.plot_progression(
    index,
    config.FIGURES_DIR / "fatigue_progression.png",
    title=f"Simulated session ({len(stages)} frames, {len(index)} minutes)",
)

print("frames:", len(stages), "| fps:", fps, "| minutes:", len(index))
print("transitions:", transitions)
display(Image(filename=str(config.FIGURES_DIR / "fatigue_progression.png")))

# %% [markdown]
# ## Step 11 - Performance analysis and error cases
#
# The confusion matrix is inspected for systematic mistakes, especially between
# classes that look alike. Typical failure modes for this task are partially open
# mouths (yawn vs no_yawn), sunglasses, strong side lighting, and head pose where
# the eyes are barely visible.

# %%
print("Most frequent confusions:")
for row in confused_pairs(y_true, y_pred, class_names, top=5):
    print(
        f"  {row['actual']:<8} -> {row['predicted']:<8} "
        f"{row['count']:>4} ({row['share']:.1%} of {row['actual']})"
    )

plot_error_examples(
    images, y_true, y_pred, class_names, config.FIGURES_DIR / "error_examples.png"
)
display(Image(filename=str(config.FIGURES_DIR / "error_examples.png")))

# %% [markdown]
# ## Conclusion and next steps
#
# Transfer learning reaches the best 4-class accuracy and also the best 3-stage
# accuracy, while the custom CNN remains a strong baseline. The fusion mapping
# gives an interpretable stage per frame, and the progression curve turns
# predictions into a session-level view: when fatigue starts and when it becomes
# severe.
#
# Limitations: single-frame classification has no temporal memory (an LSTM or
# 3D-CNN over windows would help); the dataset is not IR or night-driving data;
# camera placement matters a lot. Natural extensions are landmark-based eye
# aspect ratio as a second cue, a TFLite export for embedded use, and fleet-level
# dashboards.

# %%
summary = {
    "class_names": class_names,
    "cnn": {
        "accuracy": cnn_metrics["four_class"]["accuracy"],
        "macro_f1": cnn_metrics["four_class"]["macro_f1"],
        "three_stage_accuracy": cnn_metrics["three_stage"]["accuracy"],
    },
    "mobilenetv2": {
        "accuracy": mobilenet_metrics["four_class"]["accuracy"],
        "macro_f1": mobilenet_metrics["four_class"]["macro_f1"],
        "three_stage_accuracy": mobilenet_metrics["three_stage"]["accuracy"],
    },
    "progression": transitions,
}
(config.REPORTS_DIR / "notebook_summary.json").write_text(
    json.dumps(summary, indent=2), encoding="utf-8"
)
print(json.dumps(summary, indent=2))

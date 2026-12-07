"""Build notebooks/driver_drowsiness_detection_colab.ipynb.

The Colab notebook is self-contained: it installs what it needs, downloads the
dataset from the Drive link in the brief, and runs the full pipeline without
importing the src/ package.
"""

import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "notebooks" / "driver_drowsiness_detection_colab.ipynb"

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(
    """
# Driver Drowsiness Detection - Google Colab Notebook

Capstone project: **Driver Drowsiness Detection using Eye Closure and Yawning Analysis with Deep Learning**

This notebook runs the whole pipeline end to end without any local setup:

1. Environment check (TensorFlow, GPU)
2. Dataset download from the brief's Drive link and train/test organisation
3. Preprocessing and augmentation
4. Custom CNN and MobileNetV2 transfer learning
5. Training, evaluation, 4-class and 3-stage confusion matrices
6. Decision fusion (Alert / Mild Fatigue / Severe Fatigue)
7. Fatigue progression curve and error analysis

**How to run**

1. `Runtime > Change runtime type > T4 GPU`
2. `Runtime > Run all`

Runtime is roughly 20-30 minutes on a T4. Outputs are written to
`/content/drowsiness/{models,reports,figures}`.

If the Drive archive has an unexpected layout, upload it manually to
`/content/drowsiness/raw` and re-run the dataset cell.
"""
)

md(
    """
## Step 1 - Environment

The runtime already ships TensorFlow; only `gdown` and `seaborn` are added.
"""
)

code(
    r"""
import json
import shutil
import subprocess
import sys
import tarfile
import zipfile
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

IN_COLAB = "google.colab" in sys.modules
print("Colab:", IN_COLAB)

subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "gdown", "seaborn"],
    check=False,
)

import seaborn as sns

print("TensorFlow:", tf.__version__)
gpus = tf.config.list_physical_devices("GPU")
print("GPU:", gpus if gpus else "none - switch the runtime to T4 GPU")

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
CLASSES = ["Closed", "Open", "no_yawn", "yawn"]
STAGES = ["Alert", "Mild Fatigue", "Severe Fatigue"]
STAGE_OF_CLASS = {"open": 0, "no_yawn": 0, "yawn": 1, "closed": 2}
STAGE_LOOKUP = np.array([STAGE_OF_CLASS[name.lower()] for name in CLASSES])
"""
)

md(
    """
## Step 2 - Dataset acquisition and organisation

The archive from the brief is downloaded with `gdown`, extracted, and copied into
`data/train` and `data/test`.

Two layouts are handled:

- the archive already contains `train/` and `test/` folders with the four classes;
- the archive contains a single folder with the four class folders, which is then
  split 85/15 into train and test (the validation subset is taken from train later).

Class names must stay `Closed`, `Open`, `no_yawn`, `yawn`.
"""
)

code(
    r"""
DRIVE_FILE_ID = "1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__"
PROJECT = Path("/content/drowsiness")
DATA = PROJECT / "data"
RAW = PROJECT / "raw"
MODELS = PROJECT / "models"
REPORTS = PROJECT / "reports"
FIGURES = REPORTS / "figures"
for folder in (DATA, RAW, MODELS, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def count_images(directory):
    return sum(1 for p in Path(directory).rglob("*") if p.suffix.lower() in IMAGE_EXT)


def has_classes(directory):
    return all((Path(directory) / name).is_dir() for name in CLASSES)


if not (has_classes(DATA / "train") and has_classes(DATA / "test")):
    archive = PROJECT / "dataset.zip"
    if not archive.exists():
        import gdown
        gdown.download(id=DRIVE_FILE_ID, output=str(archive), fuzzy=True, quiet=False)

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(RAW)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf_archive:
            tf_archive.extractall(RAW)
    else:
        raise RuntimeError(
            "The downloaded file is not a zip/tar archive. Upload the dataset and extract "
            "it into " + str(RAW)
        )

    pairs = [
        d for d in [RAW, *RAW.rglob("*")]
        if d.is_dir() and has_classes(d / "train") and has_classes(d / "test")
    ]
    if pairs:
        source = pairs[0]
        print("Using the provided train/test split:", source)
        for split in ("train", "test"):
            for class_name in CLASSES:
                files = sorted(
                    p for p in (source / split / class_name).rglob("*")
                    if p.suffix.lower() in IMAGE_EXT
                )
                out_dir = DATA / split / class_name
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                for index, file_path in enumerate(files):
                    shutil.copy2(file_path, out_dir / f"{index:06d}_{file_path.name}")
    else:
        roots = [d for d in [RAW, *RAW.rglob("*")] if d.is_dir() and has_classes(d)]
        if not roots:
            raise RuntimeError("Four class folders were not found under " + str(RAW))
        source = max(roots, key=count_images)
        print("Single folder found, splitting 85/15:", source)
        rng = np.random.default_rng(SEED)
        for class_name in CLASSES:
            files = sorted(
                p for p in (source / class_name).rglob("*")
                if p.suffix.lower() in IMAGE_EXT
            )
            if not files:
                raise RuntimeError("No images found for class " + class_name)
            rng.shuffle(files)
            n_test = max(1, int(round(0.15 * len(files))))
            for split, chunk in (("test", files[:n_test]), ("train", files[n_test:])):
                out_dir = DATA / split / class_name
                out_dir.mkdir(parents=True, exist_ok=True)
                for index, file_path in enumerate(chunk):
                    shutil.copy2(file_path, out_dir / f"{index:06d}_{file_path.name}")

counts = {
    split: {name: count_images(DATA / split / name) for name in CLASSES}
    for split in ("train", "test")
}
for split, row in counts.items():
    print(split, row, "| total:", sum(row.values()))
"""
)

code(
    r"""
x = np.arange(len(CLASSES))
width = 0.36

train_values = [counts["train"][name] for name in CLASSES]
test_values = [counts["test"][name] for name in CLASSES]

fig, ax = plt.subplots(figsize=(8, 3.6))
bars_train = ax.bar(x - width / 2, train_values, width, label="train", color="#3d6b8e")
bars_test = ax.bar(x + width / 2, test_values, width, label="test", color="#d2691e")
ax.bar_label(bars_train, padding=2, fontsize=8)
ax.bar_label(bars_test, padding=2, fontsize=8)
ax.set_xticks(x, CLASSES)
ax.set_ylabel("Images")
ax.set_title("Class distribution")
ax.legend()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(FIGURES / "colab_class_distribution.png", dpi=200)
plt.show()
"""
)

md(
    """
## Step 3 - Preprocessing and augmentation (Step 4 of the brief)

Images are loaded at 224x224 with the aspect ratio preserved. Pixel scaling lives
inside each model (1/255 for the CNN, [-1, 1] for MobileNetV2), so a single pipeline
feeds both. Augmentation is mild on purpose: horizontal flip, small rotation, zoom,
translation, brightness and contrast.
"""
)

code(
    r"""
AUTOTUNE = tf.data.AUTOTUNE


def build_augmentation():
    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.03),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomTranslation(0.05, 0.05),
            tf.keras.layers.RandomBrightness(0.10, value_range=(0.0, 255.0)),
            tf.keras.layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )


def prepare(ds, training=False, augmentation=None):
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)
    if training and augmentation is not None:
        ds = ds.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=AUTOTUNE,
        )
    return ds.prefetch(AUTOTUNE)


train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "train",
    validation_split=0.15,
    subset="training",
    seed=SEED,
    label_mode="int",
    class_names=CLASSES,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    crop_to_aspect_ratio=True,
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "train",
    validation_split=0.15,
    subset="validation",
    seed=SEED,
    label_mode="int",
    class_names=CLASSES,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    crop_to_aspect_ratio=True,
)
test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA / "test",
    shuffle=False,
    label_mode="int",
    class_names=CLASSES,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    crop_to_aspect_ratio=True,
)

print("Classes:", train_ds.class_names)
print("Train batches:", tf.data.experimental.cardinality(train_ds).numpy())
print("Validation batches:", tf.data.experimental.cardinality(val_ds).numpy())
print("Test batches:", tf.data.experimental.cardinality(test_ds).numpy())

augmentation = build_augmentation()
train_ready = prepare(train_ds, training=True, augmentation=augmentation)
val_ready = prepare(val_ds)
test_ready = prepare(test_ds)

for images, _ in train_ds.take(1):
    augmented = augmentation(tf.cast(images, tf.float32), training=True).numpy()

fig, axes = plt.subplots(2, 4, figsize=(11, 5.4))
for index, ax in enumerate(axes.ravel()):
    ax.imshow(np.clip(augmented[index], 0, 255).astype("uint8"))
    ax.axis("off")
fig.suptitle("Augmented training samples")
fig.tight_layout()
fig.savefig(FIGURES / "colab_augmentation.png", dpi=200)
plt.show()
"""
)

md(
    """
## Step 4 - Models (Steps 5 and 6 of the brief)

**Custom CNN:** four double-convolution blocks (32/64/128/256 filters) with batch
normalisation, global average pooling, dropout and a 128-unit dense layer.

**MobileNetV2:** ImageNet backbone frozen, global pooling, a 256-unit dense head,
and optional fine-tuning of the last 30 backbone layers (batch norm stays frozen).
"""
)

code(
    r"""
def compile_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_custom_cnn(num_classes=4, input_shape=(*IMG_SIZE, 3)):
    inputs = tf.keras.layers.Input(shape=input_shape, name="image")
    x = tf.keras.layers.Rescaling(1.0 / 255.0, name="normalize")(inputs)
    for filters in (32, 64, 128, 256):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.4)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="custom_cnn")


def build_mobilenetv2(num_classes=4, input_shape=(*IMG_SIZE, 3)):
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        name="mobilenetv2_backbone",
    )
    base.trainable = False
    inputs = tf.keras.layers.Input(shape=input_shape, name="image")
    x = tf.keras.layers.Rescaling(scale=2.0, offset=-1.0, name="to_imagenet_range")(inputs)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    x = tf.keras.layers.Dense(256, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    return tf.keras.Model(inputs, outputs, name="mobilenetv2_drowsiness")


def unfreeze_top(model, num_layers=30):
    base = model.get_layer("mobilenetv2_backbone")
    base.trainable = True
    for layer in base.layers[:-num_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    return model


def callbacks_for(name):
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            MODELS / f"{name}.keras", monitor="val_accuracy", save_best_only=True
        ),
    ]


def plot_history(histories, name):
    merged = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    for history in histories:
        for key in merged:
            merged[key].extend(history.history.get(key, []))
    epochs = range(1, len(merged["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, merged["accuracy"], label="train", color="#3d6b8e")
    axes[0].plot(epochs, merged["val_accuracy"], label="validation", color="#d2691e")
    axes[0].set_title("Accuracy")
    axes[1].plot(epochs, merged["loss"], label="train", color="#3d6b8e")
    axes[1].plot(epochs, merged["val_loss"], label="validation", color="#d2691e")
    axes[1].set_title("Loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()
    if len(histories) > 1:
        start = len(histories[0].history["accuracy"]) + 1
        for ax in axes:
            ax.axvline(start - 0.5, color="#888888", linestyle=":", linewidth=1)
    fig.tight_layout()
    fig.savefig(FIGURES / f"colab_{name}_curves.png", dpi=200)
    plt.show()


cnn_preview = build_custom_cnn(len(CLASSES))
mobile_preview = build_mobilenetv2(len(CLASSES))
print("Custom CNN parameters:", f"{cnn_preview.count_params():,}")
print("MobileNetV2 parameters:", f"{mobile_preview.count_params():,}")
del cnn_preview, mobile_preview
"""
)

md(
    """
## Step 5 - Train the custom CNN (Step 7)

30 epochs at most, with early stopping on validation accuracy. Expect a few minutes
on a T4. On CPU, lower `epochs` to 5-10 for a smoke test.
"""
)

code(
    r"""
tf.keras.utils.set_random_seed(SEED)

cnn = compile_model(build_custom_cnn(len(CLASSES)), learning_rate=1e-3)
cnn_history = cnn.fit(
    train_ready,
    validation_data=val_ready,
    epochs=30,
    callbacks=callbacks_for("cnn"),
    verbose=2,
)
cnn.save(MODELS / "cnn.keras")
plot_history([cnn_history], "custom_cnn")

cnn_test_loss, cnn_test_acc = cnn.evaluate(test_ready, verbose=0)
print(f"Custom CNN test accuracy: {cnn_test_acc:.4f}")
"""
)

md(
    """
## Step 6 - Train MobileNetV2 (Step 7)

Phase 1 trains the head with the ImageNet backbone frozen (10 epochs). Phase 2
unfreezes the last 30 layers at a ten-times smaller learning rate (8 epochs).
"""
)

code(
    r"""
tf.keras.utils.set_random_seed(SEED)

mobile = compile_model(build_mobilenetv2(len(CLASSES)), learning_rate=1e-3)
head_history = mobile.fit(
    train_ready,
    validation_data=val_ready,
    epochs=10,
    callbacks=callbacks_for("mobilenetv2"),
    verbose=2,
)

unfreeze_top(mobile, num_layers=30)
compile_model(mobile, learning_rate=1e-4)
fine_history = mobile.fit(
    train_ready,
    validation_data=val_ready,
    epochs=8,
    callbacks=callbacks_for("mobilenetv2"),
    verbose=2,
)

mobile.save(MODELS / "mobilenetv2.keras")
plot_history([head_history, fine_history], "mobilenetv2")

mobile_test_loss, mobile_test_acc = mobile.evaluate(test_ready, verbose=0)
print(f"MobileNetV2 test accuracy: {mobile_test_acc:.4f}")
"""
)

md(
    """
## Step 7 - Evaluation on unseen test data (Step 8)

Accuracy, per-class precision/recall/F1, macro F1, and normalised confusion matrices
for the four classes and for the three fatigue stages.
"""
)

code(
    r"""
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def collect_predictions(model, ds, keep_images=False):
    y_true, probabilities, images = [], [], []
    for batch_images, batch_labels in ds:
        probabilities.append(model.predict(batch_images, verbose=0))
        y_true.extend(batch_labels.numpy().tolist())
        if keep_images:
            images.append(batch_images.numpy().astype("uint8"))
    stacked = np.concatenate(images) if keep_images and images else None
    return np.asarray(y_true), np.concatenate(probabilities), stacked


def summarize(y_true, y_pred, labels):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(labels)), average=None, zero_division=0
    )
    result = {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(np.mean(f1)),
        "per_class": [
            {
                "class": labels[i],
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i in range(len(labels))
        ],
    }
    print(f"  accuracy {result['accuracy']:.4f} | macro F1 {result['macro_f1']:.4f}")
    for row in result["per_class"]:
        print(
            f"    {row['class']:<12} P={row['precision']:.3f} "
            f"R={row['recall']:.3f} F1={row['f1']:.3f} n={row['support']}"
        )
    return result


def plot_confusion(y_true, y_pred, labels, title, filename):
    matrix = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    with np.errstate(invalid="ignore", divide="ignore"):
        matrix = matrix / matrix.sum(axis=1, keepdims=True)
    matrix = np.nan_to_num(matrix)

    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        cbar=False,
        ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(FIGURES / filename, dpi=200)
    plt.show()


def to_stages(indices):
    return STAGE_LOOKUP[np.asarray(indices, dtype=np.int64)]


results = {}
predictions = {}
for model, name in ((cnn, "cnn"), (mobile, "mobilenetv2")):
    y_true, probabilities, _ = collect_predictions(model, test_ready)
    y_pred = probabilities.argmax(axis=1)
    predictions[name] = (y_true, y_pred, probabilities)

    print(f"\n{name} - 4 classes")
    four = summarize(y_true, y_pred, CLASSES)
    print(f"{name} - 3 fatigue stages")
    three = summarize(to_stages(y_true), to_stages(y_pred), STAGES)
    results[name] = {"four_class": four, "three_stage": three}

    plot_confusion(y_true, y_pred, CLASSES, f"{name} - 4-class confusion matrix", f"colab_{name}_cm4.png")
    plot_confusion(
        to_stages(y_true), to_stages(y_pred), STAGES,
        f"{name} - 3-stage confusion matrix", f"colab_{name}_cm3.png",
    )

(REPORTS / "colab_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
"""
)

md(
    """
## Step 8 - Decision fusion (Step 9)

The mapping is fixed by the brief: `Open` and `no_yawn` -> Alert, `yawn` -> Mild,
`Closed` -> Severe. A majority vote over a 5-frame window removes single-frame
flicker; in the live demo three consecutive Severe frames raise the alarm.
"""
)

code(
    r"""
def smooth_stages(stages, window=5):
    stages = list(int(s) for s in stages)
    smoothed, history = [], []
    for stage in stages:
        history.append(stage)
        history = history[-window:]
        smoothed.append(max(set(history), key=history.count))
    return np.asarray(smoothed, dtype=np.int64)


print("Class -> stage mapping:")
for name in CLASSES:
    print(f"  {name:<8} -> {STAGES[STAGE_OF_CLASS[name.lower()]]}")

demo = np.array([0, 0, 0, 2, 0, 0, 1, 1, 1, 2, 2, 2, 2, 0, 2])
print("raw stages:     ", demo)
print("smoothed stages:", smooth_stages(demo, window=5))
"""
)

md(
    """
## Step 9 - Fatigue progression curve (Step 10)

The test images are treated as a continuous session in file order. Per-frame stages
become a fatigue score (Alert 0, Mild 0.5, Severe 1), averaged over one-minute
windows. The first window above 0.3 marks Alert -> Mild, above 0.6 marks
Mild -> Severe.
"""
)

code(
    r"""
SESSION_MINUTES = 45
y_true_m, y_pred_m, _ = predictions["mobilenetv2"]
frame_stages = smooth_stages(to_stages(y_pred_m), window=5)

fps = len(frame_stages) / (SESSION_MINUTES * 60)
window = max(1, int(round(fps * 60)))
scores = np.where(frame_stages == 0, 0.0, np.where(frame_stages == 1, 0.5, 1.0))
index = np.array(
    [scores[i:i + window].mean() for i in range(0, len(scores) - window + 1, window)]
)
minutes = np.arange(1, len(index) + 1)


def first_cross(values, threshold):
    for position, value in enumerate(values):
        if value >= threshold:
            return position + 1
    return None


mild_minute = first_cross(index, 0.3)
severe_minute = first_cross(index, 0.6)
print("Windows:", len(index), "| frames per window:", window)
print("Alert -> Mild at minute:", mild_minute)
print("Mild -> Severe at minute:", severe_minute)

fig, ax = plt.subplots(figsize=(9, 4.2))
ax.axhspan(0, 0.3, color="#e8f5e9")
ax.axhspan(0.3, 0.6, color="#fff8e1")
ax.axhspan(0.6, 1.0, color="#ffebee")
ax.plot(minutes, index, color="#1f4e79", linewidth=2, marker="o", markersize=3)
if mild_minute:
    ax.axvline(mild_minute, color="#ef6c00", linestyle="--", linewidth=1)
    ax.annotate(f"Alert -> Mild (min {mild_minute})", xy=(mild_minute, index[mild_minute - 1]),
                xytext=(6, 12), textcoords="offset points", fontsize=8, color="#ef6c00")
if severe_minute:
    ax.axvline(severe_minute, color="#c62828", linestyle="--", linewidth=1)
    ax.annotate(f"Mild -> Severe (min {severe_minute})", xy=(severe_minute, index[severe_minute - 1]),
                xytext=(6, 12), textcoords="offset points", fontsize=8, color="#c62828")
ax.set_xlabel("Time (minutes)")
ax.set_ylabel("Fatigue index")
ax.set_ylim(0, 1)
ax.set_xlim(1, max(2, len(index)))
ax.set_title("Simulated 45-minute driving session")
ax.grid(alpha=0.2)
fig.tight_layout()
fig.savefig(FIGURES / "colab_fatigue_progression.png", dpi=200)
plt.show()
"""
)

md(
    """
## Step 10 - Error analysis (Step 11)

Most frequent confused pairs and a gallery of misclassified test images for the
better model.
"""
)

code(
    r"""
y_true_best, y_pred_best, probabilities_best = predictions["mobilenetv2"]
wrong = np.flatnonzero(y_true_best != y_pred_best)
pairs = Counter(
    (CLASSES[actual], CLASSES[predicted])
    for actual, predicted in zip(y_true_best[wrong], y_pred_best[wrong])
)
print("Misclassified:", len(wrong), "of", len(y_true_best))
for (actual, predicted), total in pairs.most_common(6):
    print(f"  {actual:<8} -> {predicted:<8} {total}")

y_true_img, _, images_test = collect_predictions(mobile, test_ready, keep_images=True)
wrong_img = np.flatnonzero(y_true_img != y_pred_best)

if wrong_img.size:
    chosen = wrong_img[:8]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5.6))
    for ax, position in zip(axes.ravel(), chosen):
        ax.imshow(images_test[position])
        ax.set_title(
            f"true: {CLASSES[y_true_img[position]]}\npred: {CLASSES[y_pred_best[position]]}",
            fontsize=8,
        )
        ax.axis("off")
    for ax in axes.ravel()[len(chosen):]:
        ax.axis("off")
    fig.suptitle("Misclassified test images (MobileNetV2)")
    fig.tight_layout()
    fig.savefig(FIGURES / "colab_error_examples.png", dpi=200)
    plt.show()
else:
    print("No misclassified images to show.")
"""
)

md(
    """
## Step 11 - Summary

The cell below writes a compact summary and zips the figures and metrics so they can
be downloaded from the Colab file browser (`/content/drowsiness/colab_outputs.zip`).
Trained models stay in `/content/drowsiness/models`.
"""
)

code(
    r"""
summary = {
    "cnn": {
        "parameters": int(cnn.count_params()),
        "test_accuracy": float(cnn_test_acc),
        "four_class": results["cnn"]["four_class"],
        "three_stage": results["cnn"]["three_stage"],
    },
    "mobilenetv2": {
        "parameters": int(mobile.count_params()),
        "test_accuracy": float(mobile_test_acc),
        "four_class": results["mobilenetv2"]["four_class"],
        "three_stage": results["mobilenetv2"]["three_stage"],
    },
    "progression": {"mild_minute": mild_minute, "severe_minute": severe_minute},
}
(REPORTS / "colab_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))

zip_path = PROJECT / "colab_outputs.zip"
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as bundle:
    for path in list(FIGURES.glob("*.png")) + list(REPORTS.glob("*.json")):
        bundle.write(path, path.relative_to(PROJECT))

print("\nSummary JSON:", REPORTS / "colab_summary.json")
print("Download bundle:", zip_path, f"({zip_path.stat().st_size // 1024} KB)")
print("Models:", [p.name for p in MODELS.glob("*.keras")])
"""
)

md(
    """
## Notes

- The numbers printed here are the real results of this run. Training is seeded
  (seed 42), but exact values can vary slightly between Colab sessions and GPUs.
- To regenerate the written report with these numbers, copy
  `reports/colab_metrics.json` into the local project's `reports/` folder and update
  the figures in `docs/build_report.py`, or simply paste the tables into Section 7 of
  the DOCX.
- Next steps: eye/mouth landmark features (EAR/MAR) as a second cue, a temporal
  model for blink dynamics, night-time/IR data, and TensorFlow Lite export for an
  embedded device.
"""
)


def build():
    notebook = nbformat.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python"}
    notebook.metadata["colab"] = {"provenance": []}
    notebook.metadata["accelerator"] = "GPU"

    for kind, text in CELLS:
        if kind == "markdown":
            notebook.cells.append(nbformat.v4.new_markdown_cell(text))
        else:
            compile(text, "<cell>", "exec")
            notebook.cells.append(nbformat.v4.new_code_cell(text))

    nbformat.validate(notebook)
    TARGET.write_text(nbformat.writes(notebook), encoding="utf-8")
    print(f"Wrote {TARGET} ({len(notebook.cells)} cells)")


if __name__ == "__main__":
    build()

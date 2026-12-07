"""Dataset loading, augmentation and class-distribution helpers."""

from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers

from src import config

AUTOTUNE = tf.data.AUTOTUNE
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_split(directory, shuffle):
    return tf.keras.utils.image_dataset_from_directory(
        directory,
        labels="inferred",
        label_mode="int",
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        shuffle=shuffle,
        seed=config.SEED if shuffle else None,
        crop_to_aspect_ratio=True,
    )


def load_datasets(validation_split=config.VALIDATION_SPLIT):
    """Return (train, val, test, class_names).

    A dedicated data/val folder is used when present; otherwise a stratified
    validation split is taken from data/train.
    """
    if config.VAL_DIR.is_dir():
        train_ds = _load_split(config.TRAIN_DIR, shuffle=True)
        val_ds = _load_split(config.VAL_DIR, shuffle=False)
    else:
        train_ds = tf.keras.utils.image_dataset_from_directory(
            config.TRAIN_DIR,
            validation_split=validation_split,
            subset="training",
            seed=config.SEED,
            label_mode="int",
            image_size=config.IMG_SIZE,
            batch_size=config.BATCH_SIZE,
            crop_to_aspect_ratio=True,
        )
        val_ds = tf.keras.utils.image_dataset_from_directory(
            config.TRAIN_DIR,
            validation_split=validation_split,
            subset="validation",
            seed=config.SEED,
            label_mode="int",
            image_size=config.IMG_SIZE,
            batch_size=config.BATCH_SIZE,
            crop_to_aspect_ratio=True,
        )

    test_ds = _load_split(config.TEST_DIR, shuffle=False)
    return train_ds, val_ds, test_ds, list(train_ds.class_names)


def build_augmentation():
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.03),
            layers.RandomZoom(0.10),
            layers.RandomTranslation(0.05, 0.05),
            layers.RandomBrightness(0.10, value_range=(0.0, 255.0)),
            layers.RandomContrast(0.10),
        ],
        name="augmentation",
    )


def prepare(ds, training=False, augmentation=None):
    """Cast to float32, optionally augment, and prefetch.

    Pixel scaling is done inside the models, so the same pipeline feeds both.
    """
    ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE)
    if training and augmentation is not None:
        ds = ds.map(
            lambda x, y: (augmentation(x, training=True), y),
            num_parallel_calls=AUTOTUNE,
        )
    return ds.prefetch(AUTOTUNE)


def dataset_size(ds):
    return int(sum(batch.shape[0] for batch, _ in ds))


def count_images(directory):
    directory = Path(directory)
    counts = {}
    for class_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
        counts[class_dir.name] = sum(
            1 for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS
        )
    return counts


def plot_class_distribution(directory, output_path=None, title="Class distribution"):
    counts = count_images(directory)
    if not counts:
        raise FileNotFoundError(f"No class folders with images found in {directory}")

    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(list(counts), list(counts.values()), color="#3d6b8e", width=0.6)
    ax.bar_label(bars, padding=3, fontsize=9)
    ax.set_ylabel("Images")
    ax.set_title(title)
    ax.set_ylim(0, max(counts.values()) * 1.15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=200)
    return fig, counts

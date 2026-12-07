"""Model definitions: custom CNN and MobileNetV2 transfer learning."""

import tensorflow as tf
from tensorflow.keras import layers

from src import config


def compile_model(model, learning_rate=1e-3):
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_custom_cnn(
    num_classes=len(config.CLASS_NAMES),
    input_shape=(*config.IMG_SIZE, 3),
):
    inputs = layers.Input(shape=input_shape, name="image")
    x = layers.Rescaling(1.0 / 255.0, name="normalize")(inputs)

    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D()(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return tf.keras.Model(inputs, outputs, name="custom_cnn")


def build_mobilenetv2(
    num_classes=len(config.CLASS_NAMES),
    input_shape=(*config.IMG_SIZE, 3),
):
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        name="mobilenetv2_backbone",
    )
    base.trainable = False

    inputs = layers.Input(shape=input_shape, name="image")
    x = layers.Rescaling(scale=2.0, offset=-1.0, name="to_imagenet_range")(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return tf.keras.Model(inputs, outputs, name="mobilenetv2_drowsiness")


def unfreeze_top(model, num_layers=30):
    """Unfreeze the last `num_layers` backbone layers, keeping BatchNorm frozen."""
    base = model.get_layer("mobilenetv2_backbone")
    base.trainable = True
    for layer in base.layers[:-num_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
    return model

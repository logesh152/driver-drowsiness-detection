"""Train the custom CNN or MobileNetV2 and save models, metrics and curves."""

import argparse
import json
import time

import matplotlib.pyplot as plt
import tensorflow as tf

from src import config, data, models


def _callbacks(model_name):
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1
        ),
        tf.keras.callbacks.ModelCheckpoint(
            config.MODELS_DIR / f"{model_name}.keras",
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
    ]


def _plot_history(histories, model_name, output_path):
    merged = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    for history in histories:
        for key in merged:
            merged[key].extend(history.history.get(key, []))
    epochs = range(1, len(merged["accuracy"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, merged["accuracy"], label="train", color="#3d6b8e")
    axes[0].plot(epochs, merged["val_accuracy"], label="validation", color="#d2691e")
    axes[0].set_title(f"{model_name} - accuracy")
    axes[1].plot(epochs, merged["loss"], label="train", color="#3d6b8e")
    axes[1].plot(epochs, merged["val_loss"], label="validation", color="#d2691e")
    axes[1].set_title(f"{model_name} - loss")

    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.25)
        ax.legend()

    if len(histories) > 1:
        start = len(histories[0].history["accuracy"]) + 1
        for ax in axes:
            ax.axvline(start - 0.5, color="#888888", linestyle=":", linewidth=1)
            ax.text(start, ax.get_ylim()[1] * 0.92, " fine-tuning", fontsize=8, color="#555555")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def train_model(kind="cnn", epochs=None, fine_tune_epochs=0, learning_rate=1e-3, verbose=2):
    """Train and return (model, histories, summary)."""
    tf.keras.utils.set_random_seed(config.SEED)

    train_ds, val_ds, test_ds, class_names = data.load_datasets()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    augmentation = data.build_augmentation()
    train_ds = data.prepare(train_ds, training=True, augmentation=augmentation)
    val_ds = data.prepare(val_ds)
    test_ds = data.prepare(test_ds)

    histories = []
    started = time.perf_counter()

    if kind == "cnn":
        name = "cnn"
        epochs = epochs or 30
        model = models.build_custom_cnn(num_classes=len(class_names))
        models.compile_model(model, learning_rate)
        histories.append(
            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                callbacks=_callbacks(name),
                verbose=verbose,
            )
        )
    elif kind == "mobilenet":
        name = "mobilenetv2"
        epochs = epochs or 10
        model = models.build_mobilenetv2(num_classes=len(class_names))
        models.compile_model(model, learning_rate)
        histories.append(
            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=epochs,
                callbacks=_callbacks(name),
                verbose=verbose,
            )
        )
        if fine_tune_epochs > 0:
            models.unfreeze_top(model, num_layers=30)
            models.compile_model(model, learning_rate / 10)
            histories.append(
                model.fit(
                    train_ds,
                    validation_data=val_ds,
                    epochs=fine_tune_epochs,
                    callbacks=_callbacks(name),
                    verbose=verbose,
                )
            )
    else:
        raise ValueError("kind must be 'cnn' or 'mobilenet'")

    elapsed = time.perf_counter() - started
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)

    model.save(config.MODELS_DIR / f"{name}.keras")
    (config.MODELS_DIR / f"{name}_classes.json").write_text(
        json.dumps({"class_names": class_names}, indent=2), encoding="utf-8"
    )
    _plot_history(histories, name, config.FIGURES_DIR / f"{name}_curves.png")

    history_payload = {
        "model": name,
        "class_names": class_names,
        "epochs": [dict(h.history) for h in histories],
        "elapsed_seconds": round(elapsed, 1),
        "test_accuracy": float(test_accuracy),
    }
    (config.REPORTS_DIR / f"{name}_history.json").write_text(
        json.dumps(history_payload, indent=2, default=float), encoding="utf-8"
    )

    summary = {
        "model": name,
        "parameters": int(model.count_params()),
        "epochs_ran": sum(len(h.history["accuracy"]) for h in histories),
        "training_seconds": round(elapsed, 1),
        "test_accuracy": float(test_accuracy),
        "model_path": str(config.MODELS_DIR / f"{name}.keras"),
    }
    print(json.dumps(summary, indent=2))
    return model, histories, summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "mobilenet"], default="cnn")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fine-tune-epochs", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def main():
    args = parse_args()
    train_model(
        kind=args.model,
        epochs=args.epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        learning_rate=args.learning_rate,
        verbose=2,
    )


if __name__ == "__main__":
    main()

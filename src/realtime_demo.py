"""Webcam prototype: frame classification + fusion + temporal smoothing."""

import argparse
import json
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src import config, fusion

try:
    import winsound
except ImportError:  # non-Windows
    winsound = None

SEVERE_STAGE = config.STAGE_OF_CLASS["closed"]


def load_class_names(model_path):
    meta = Path(model_path).with_name(Path(model_path).stem + "_classes.json")
    if meta.exists():
        return json.loads(meta.read_text(encoding="utf-8"))["class_names"]
    return config.CLASS_NAMES


def _bgr(hex_color):
    value = hex_color.lstrip("#")
    r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=config.MODELS_DIR / "mobilenetv2.keras")
    parser.add_argument("--source", default="0", help="Camera index or video path")
    parser.add_argument("--every", type=int, default=5, help="Classify every N frames")
    parser.add_argument("--window", type=int, default=5, help="Smoothing window in predictions")
    return parser.parse_args()


def main():
    args = parse_args()
    model = tf.keras.models.load_model(args.model)
    class_names = load_class_names(args.model)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    source = int(args.source) if str(args.source).isdigit() else args.source
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video source {args.source!r}")

    stage_window = deque(maxlen=max(1, args.window))
    frame_index = 0
    last_stage = 0
    last_probs = None
    cooldown = 0

    while True:
        ok, frame = capture.read()
        if not ok:
            break

        if frame_index % args.every == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(120, 120))
            if len(faces):
                x, y, w, h = max(faces, key=lambda rect: rect[2] * rect[3])
                crop = frame[y : y + h, x : x + w]
            else:
                crop = frame

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, config.IMG_SIZE)
            last_probs = model.predict(
                np.expand_dims(rgb.astype("float32"), axis=0), verbose=0
            )[0]
            last_stage = fusion.class_to_stage(class_names[int(last_probs.argmax())])
            stage_window.append(last_stage)

        smoothed = (
            max(set(stage_window), key=stage_window.count) if stage_window else last_stage
        )
        color = _bgr(config.STAGE_COLORS[smoothed])

        cv2.rectangle(frame, (10, 10), (400, 118), (0, 0, 0), -1)
        cv2.putText(
            frame,
            f"Stage: {config.STAGES[smoothed]}",
            (20, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
        )
        if last_probs is not None:
            top = int(last_probs.argmax())
            cv2.putText(
                frame,
                f"{class_names[top]}: {last_probs[top]:.2f}",
                (20, 84),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

        if smoothed == SEVERE_STAGE:
            cv2.putText(
                frame,
                "DROWSINESS ALERT",
                (20, 112),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
            if cooldown <= 0 and winsound is not None:
                winsound.Beep(2500, 350)
                cooldown = 30
        cooldown = max(0, cooldown - 1)

        cv2.imshow("Driver drowsiness demo", frame)
        frame_index += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

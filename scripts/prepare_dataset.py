"""Check the dataset layout, or split a raw four-class folder into train/val/test."""

import argparse
import random
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = PROJECT_ROOT / "data"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASSES = ["Closed", "Open", "no_yawn", "yawn"]


def list_images(folder):
    if not folder.is_dir():
        return []
    return [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTENSIONS]


def check(data_dir):
    ok = True
    for split in ("train", "val", "test"):
        split_dir = data_dir / split
        if not split_dir.is_dir():
            if split != "val":
                print(f"[missing] {split_dir}")
                ok = False
            continue
        for cls in CLASSES:
            count = len(list_images(split_dir / cls))
            flag = "" if count else "  <-- no images"
            print(f"{split}/{cls}: {count}{flag}")
            ok = ok and count > 0

    if ok:
        print("\nLayout looks good. Without data/val, 15% of train is used for validation.")
    else:
        print("\nExpected data/train and data/test, each with: " + ", ".join(CLASSES))
    return ok


def split_raw(raw_dir, data_dir, val_ratio=0.15, test_ratio=0.15, seed=42):
    rng = random.Random(seed)
    for split in ("train", "val", "test"):
        (data_dir / split).mkdir(parents=True, exist_ok=True)

    for cls in CLASSES:
        class_dir = raw_dir / cls
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        images = list_images(class_dir)
        if not images:
            raise FileNotFoundError(f"No images in {class_dir}")
        rng.shuffle(images)

        n_test = int(len(images) * test_ratio)
        n_val = int(len(images) * val_ratio)
        parts = {
            "test": images[:n_test],
            "val": images[n_test : n_test + n_val],
            "train": images[n_test + n_val :],
        }

        for split, files in parts.items():
            target = data_dir / split / cls
            target.mkdir(parents=True, exist_ok=True)
            for source in files:
                shutil.copy2(source, target / source.name)

        print(
            f"{cls:<8} train={len(parts['train'])} "
            f"val={len(parts['val'])} test={len(parts['test'])}"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--check", action="store_true", help="Verify the current layout")
    parser.add_argument("--split-raw", type=Path, metavar="DIR", help="Split a folder of four classes")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.split_raw:
        split_raw(args.split_raw, args.data, args.val_ratio, args.test_ratio, args.seed)
        print("\nDone. Verify with: python scripts/prepare_dataset.py --check")
    else:
        check(args.data)


if __name__ == "__main__":
    main()

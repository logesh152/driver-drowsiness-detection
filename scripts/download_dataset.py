-"""Download the project dataset from Google Drive into data/."""

import argparse
import zipfile
from pathlib import Path

import gdown

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URL = (
    "https://drive.google.com/file/d/1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__/view?usp=sharing"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "data" / "_download.zip")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        gdown.download(args.url, str(args.output), quiet=False, fuzzy=True)
    except TypeError:
        gdown.download(args.url, str(args.output), quiet=False)

    if zipfile.is_zipfile(args.output):
        with zipfile.ZipFile(args.output) as archive:
            archive.extractall(args.output.parent)
        print(f"Extracted into {args.output.parent}")
        print("If the archive contains one extra folder, move it to data/ so that")
        print("data/train and data/test sit directly under data/.")
    else:
        print(f"Downloaded file is not a zip archive: {args.output}")

    print("\nNext: python scripts/prepare_dataset.py --check")


if __name__ == "__main__":
    main()

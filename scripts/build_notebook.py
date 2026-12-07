"""Build notebooks/driver_drowsiness_detection.ipynb from the # %% source file."""

from pathlib import Path

import nbformat

NOTEBOOKS_DIR = Path(__file__).resolve().parents[1] / "notebooks"
SOURCE = NOTEBOOKS_DIR / "driver_drowsiness_detection_src.py"
TARGET = NOTEBOOKS_DIR / "driver_drowsiness_detection.ipynb"


def split_cells(text):
    cells = []
    kind = "code"
    buffer = []

    def flush():
        block = "\n".join(buffer).strip("\n")
        if not block.strip():
            return
        if kind == "markdown":
            block = "\n".join(
                line[2:] if line.startswith("# ") else "" if line.strip() == "#" else line
                for line in block.splitlines()
            ).strip("\n")
        cells.append((kind, block))

    for line in text.splitlines():
        stripped = line.strip()
        if stripped == "# %% [markdown]":
            flush()
            kind = "markdown"
            buffer = []
        elif stripped == "# %%" or stripped.startswith("# %% "):
            flush()
            kind = "code"
            buffer = []
        else:
            buffer.append(line)
    flush()
    return cells


def build():
    cells = split_cells(SOURCE.read_text(encoding="utf-8"))

    notebook = nbformat.v4.new_notebook()
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python"}

    for kind, source in cells:
        if kind == "markdown":
            notebook.cells.append(nbformat.v4.new_markdown_cell(source))
        else:
            notebook.cells.append(nbformat.v4.new_code_cell(source))

    nbformat.validate(notebook)
    TARGET.write_text(nbformat.writes(notebook), encoding="utf-8")
    print(f"Wrote {TARGET} ({len(notebook.cells)} cells)")


if __name__ == "__main__":
    build()

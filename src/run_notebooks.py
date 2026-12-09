"""
run_notebooks.py — execute the five notebooks in order, in place.

Notebooks are the *analysis record*: each one loads the processed parquet,
computes its numbers and writes the tables/figures the README and app use.
Running them in order guarantees the README numbers are reproducible.

Run:  python src/run_notebooks.py
"""
from __future__ import annotations

import pathlib
import sys
import time

import nbformat
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))

TIMEOUT = 900  # seconds per notebook cell


def main() -> None:
    if not NOTEBOOKS:
        sys.exit("no notebooks found")
    for path in NOTEBOOKS:
        print(f"executing {path.name} ...", flush=True)
        t0 = time.time()
        nb = nbformat.read(path, as_version=4)
        nbformat.validate(nb)
        client = NotebookClient(
            nb,
            timeout=TIMEOUT,
            kernel_name="python3",
            resources={"metadata": {"path": str(path.parent)}},
        )
        client.execute()
        # Write back with outputs so the notebook is readable on GitHub.
        for i, cell in enumerate(nb.cells):
            cell.setdefault("id", f"cell-{i}")
        nbformat.write(nb, path)
        print(f"  done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""Convert the cell-marked pipeline script into a Kaggle notebook (.ipynb)."""
import json
import os

ROOT = "/Users/owen/Desktop/NameThatLLM"
SRC = os.path.join(ROOT, "scripts", "kaggle_pipeline.py")
DST = os.environ.get("NB_OUT", os.path.join(ROOT, "notebooks", "name_that_llm.ipynb"))
COMMENTS_ONLY = os.environ.get("COMMENTS_ONLY", "0") == "1"

os.makedirs(os.path.dirname(DST), exist_ok=True)


def parse(path):
    cells = []
    cur_type, cur = "code", []
    with open(path) as f:
        for line in f.read().splitlines():
            if line.startswith("# %%"):
                if cur:
                    cells.append((cur_type, cur))
                cur_type = "markdown" if "[markdown]" in line else "code"
                cur = []
            else:
                cur.append(line)
    if cur:
        cells.append((cur_type, cur))
    return cells


def to_markdown(lines):
    out = []
    for line in lines:
        if line.startswith("# "):
            out.append(line[2:])
        elif line == "#":
            out.append("")
        else:
            out.append(line)
    while out and not out[0].strip():
        out.pop(0)
    while out and not out[-1].strip():
        out.pop()
    return out


def to_source(lines):
    while lines and not lines[0].strip():
        lines = lines[1:]
    while lines and not lines[-1].strip():
        lines = lines[:-1]
    return [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines else [])


cells = parse(SRC)
nb_cells = []
for ctype, lines in cells:
    if ctype == "markdown":
        md = to_markdown(lines)
        if not md:
            continue
        if COMMENTS_ONLY:
            src = [("# " + l) if l.strip() else "#" for l in md]
            nb_cells.append({"cell_type": "code", "execution_count": None,
                             "metadata": {}, "outputs": [],
                             "source": [l + "\n" for l in src[:-1]] + [src[-1]]})
        else:
            nb_cells.append({"cell_type": "markdown", "metadata": {},
                             "source": [l + "\n" for l in md[:-1]] + [md[-1]]})
    else:
        src = to_source(lines)
        if not src:
            continue
        nb_cells.append({"cell_type": "code", "execution_count": None, "metadata": {},
                         "outputs": [], "source": src})

nb = {
    "cells": nb_cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open(DST, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", DST, "cells:", len(nb_cells))

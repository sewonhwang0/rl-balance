"""Merge results from earlier Kaggle versions / other notebooks into ./results.

Attach the earlier notebook outputs with  Add Input -> Your Work -> <notebook> (Output),
then run   python restore_results.py
Every finished run directory (containing model.pt) and every cached analysis
file found under /kaggle/input is copied into ./results (existing files kept).
"""
import glob
import os
import shutil
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "/kaggle/input"
DST = "results"
os.makedirs(os.path.join(DST, "analysis"), exist_ok=True)

# Notebooks that keep only results.zip in their output (Stage 7 onwards): unpack those first
import tempfile, zipfile
ROOTS = [ROOT]
for z in sorted(glob.glob(os.path.join(ROOT, "**", "*.zip"), recursive=True)):
    try:
        with zipfile.ZipFile(z) as zf:
            if any("/results/" in n and n.endswith("model.pt") for n in zf.namelist()):
                tmp = tempfile.mkdtemp(prefix="restore_zip_")
                zf.extractall(tmp)
                ROOTS.append(tmp)
                print("unpacked", z)
    except zipfile.BadZipFile:
        pass


def _glob(*parts):
    return [f for r in ROOTS for f in glob.glob(os.path.join(r, *parts), recursive=True)]


n_runs = n_ana = 0
for model in _glob("**", "results", "*", "model.pt"):
    run = os.path.dirname(model)
    dst = os.path.join(DST, os.path.basename(run))
    if not os.path.exists(os.path.join(dst, "model.pt")):
        shutil.copytree(run, dst, dirs_exist_ok=True)
        n_runs += 1
for f in _glob("**", "results", "analysis", "*"):
    dst = os.path.join(DST, "analysis", os.path.basename(f))
    if os.path.isfile(f) and not os.path.exists(dst) and not f.endswith("summary.csv"):
        shutil.copy2(f, dst)
        n_ana += 1
# earlier versions without per-run analysis cache: rebuild it from summary.csv
import pandas as pd, json, math
for f in _glob("**", "results", "analysis", "summary.csv"):
    for row in pd.read_csv(f).to_dict("records"):
        dst = os.path.join(DST, "analysis", f"row_{row['run']}.json")
        if not os.path.exists(dst):
            row = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in row.items()}
            json.dump(row, open(dst, "w"))
            n_ana += 1
total = len(glob.glob(os.path.join(DST, "*", "model.pt")))
print(f"restored {n_runs} runs and {n_ana} analysis files -> {DST}/  (now {total} runs in total)")

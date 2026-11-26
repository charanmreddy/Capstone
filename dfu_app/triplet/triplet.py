"""Builds test_triplets/case_XX_<truth>/ folders (rgb + thermal + plantar) from the pseudo-pairing CSV.
Usage:  python triplet.py "<folder that contains RGB_C, Thermal_C, Plantar_C>" [cases_per_class=10]
The 3 CSVs (paired_holdout.csv, thermal_features.csv, plantar_features.csv) are read from this script's folder.
Only HOLDOUT pairs are used (images the models were not trained on)."""
import os, re, shutil, sys
import pandas as pd

here = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
nums = [a for a in args if a.isdigit()]
paths = [a for a in args if not a.isdigit()]
N = int(nums[0]) if nums else 10
IMG_ROOT = paths[0] if paths else input("Folder that contains RGB_C, Thermal_C and Plantar_C: ").strip().strip('"')
OUT = os.path.join(os.getcwd(), "test_triplets")


def csv(name):
    for d in (here, os.getcwd()):
        p = os.path.join(d, name)
        if os.path.exists(p):
            return pd.read_csv(p)
    sys.exit(f"Missing {name}. Put it next to triplet.py")


def find_dir(name):
    for r, ds, _ in os.walk(IMG_ROOT):
        if name in ds:
            return os.path.join(r, name)
    sys.exit(f"Could not find a folder named {name} inside {IMG_ROOT}")


def index(root):
    d = {}
    for r, _, fs in os.walk(root):
        for f in fs:
            d.setdefault(f, os.path.join(r, f))
    return d


paired = csv("paired_holdout.csv")
th = csv("thermal_features.csv")
pl = csv("plantar_features.csv")
th = th[th["split"] == "val"].reset_index(drop=True)      # same indexing as the pairing / fusion notebooks
pl = pl[pl["split"] == "test"].reset_index(drop=True)

RGB_C, TH_C, PL_C = find_dir("RGB_C"), find_dir("Thermal_C"), find_dir("Plantar_C")
rgb_idx, th_idx, pl_idx = index(RGB_C), index(TH_C), index(PL_C)


def find_rgb(p):
    rel = re.split(r"RGB_P[\\/]", p.replace("\\", "/"), maxsplit=1)[-1]
    c = os.path.join(RGB_C, *rel.split("/"))
    return c if os.path.exists(c) else rgb_idx.get(os.path.basename(p))


def find_other(base, sub, idx, fname):
    c = os.path.join(base, *sub, fname)
    return c if os.path.exists(c) else idx.get(fname)


def pick(df):
    return df.sample(min(N, len(df)), random_state=42)


sel = pd.concat([pick(paired[paired.fused_label == 1]), pick(paired[paired.fused_label == 0])])
shutil.rmtree(OUT, ignore_errors=True)
rows, missing = [], 0
for i, (_, r) in enumerate(sel.iterrows(), 1):
    t, p = th.loc[r.thermal_row_idx], pl.loc[r.plantar_row_idx]
    src = {"rgb": find_rgb(r.rgb_path),
           "thermal": find_other(TH_C, ["val", "DM Group" if t["label"] == "DM" else "Control Group"], th_idx, t["filename"]),
           "plantar": find_other(PL_C, ["test", str(p["label"])], pl_idx, p["filename"])}
    if not all(s and os.path.exists(s) for s in src.values()):
        missing += 1
        print("skip (file not found):", [k for k, v in src.items() if not (v and os.path.exists(v))], r.rgb_path)
        continue
    truth = "DFU" if r.fused_label == 1 else "NoDFU"
    d = os.path.join(OUT, f"case_{i:02d}_{truth}")
    os.makedirs(d)
    for k, s in src.items():
        shutil.copy(s, os.path.join(d, k + os.path.splitext(s)[1]))
    rows.append({"case": os.path.basename(d), "truth_(RGB_label)": truth, "thermal_group": t["label"], "plantar_type": p["label"]})
pd.DataFrame(rows).to_csv(os.path.join(OUT, "manifest.csv"), index=False)
print(f"Done: {len(rows)} cases in {OUT} ({missing} skipped)")
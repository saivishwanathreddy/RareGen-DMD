"""
04_freeze_protocol.py -- create the FROZEN train/val/test splits and the freeze manifest.

Splits depend ONLY on: the cleaned dataset file, the protocol YAML (seeds, stratification, fold counts).
They never look at any model output. Re-running must reproduce byte-identical split files (checked by 05_verify_freeze.py).

Role codes in splits/<D>_splits.csv:  T = train (generator fit), V = validation (early stopping only), E = test (evaluation only)
"""
import hashlib, json, os, sys, platform, datetime, warnings
import numpy as np
import pandas as pd
import yaml
import sklearn
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, StratifiedShuffleSplit

warnings.filterwarnings("ignore", message="The least populated class in y has only")  # expected: D3 has one row with blank mutation_class
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTO = os.path.join(ROOT, "protocol", "frozen_protocol.yaml")
SPLITS = os.path.join(ROOT, "splits")
MANIFEST = os.path.join(ROOT, "protocol", "FREEZE_MANIFEST.json")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def strata_for(name, df):
    if name == "D1":
        band = pd.cut(df["age_years"], [-1, 10, 15, 200], labels=["le10", "11_15", "ge16"]).astype(str)
        return (df["mutation_type"].astype(str) + "|" + band).values
    if name == "D2":
        tg = df["mutation_type"].where(df["mutation_type"].isin(["deletion", "nonsense"]), "other")
        return (df["event"].astype(int).astype(str) + "|" + tg).values
    if name == "D3":
        return df["mutation_class"].fillna("missing").astype(str).values
    raise KeyError(name)


def val_strata(name, df):
    if name == "D1":
        return df["mutation_type"].astype(str).values
    if name == "D2":
        return df["event"].astype(int).astype(str).values
    return df["mutation_class"].fillna("missing").astype(str).values


def build(name, spec, seeds):
    df = pd.read_csv(os.path.join(ROOT, spec["file"]))
    assert len(df) == spec["n_rows"], (name, len(df), spec["n_rows"])
    ids = df[spec["id_column"]].astype(str).values
    assert len(set(ids)) == len(ids)
    gcol = spec.get("group_column")
    groups = df[gcol].values if gcol else np.arange(len(df))
    f = spec["folds"]; y = strata_for(name, df); yv = val_strata(name, df)
    out = pd.DataFrame({"row_id": ids, "group": groups})
    for r in range(f["n_repeats"]):
        rs = seeds[r]
        if gcol:
            outer = StratifiedGroupKFold(n_splits=f["n_splits"], shuffle=True, random_state=rs).split(np.zeros(len(df)), y, groups)
        else:
            outer = StratifiedKFold(n_splits=f["n_splits"], shuffle=True, random_state=rs).split(np.zeros(len(df)), y)
        for k, (tr, te) in enumerate(outer):
            role = np.array(["T"] * len(df), dtype=object)
            role[te] = "E"
            vseed = rs + 1000 + k
            if gcol:   # group-aware validation carve-out from the training rows
                k_val = round(1 / f["val_fraction"])
                sub = StratifiedGroupKFold(n_splits=k_val, shuffle=True, random_state=vseed)
                _, va_rel = next(sub.split(np.zeros(len(tr)), yv[tr], groups[tr]))
            else:
                sss = StratifiedShuffleSplit(n_splits=1, test_size=f["val_fraction"], random_state=vseed)
                _, va_rel = next(sss.split(np.zeros(len(tr)), yv[tr]))
            role[tr[va_rel]] = "V"
            out[f"r{r}_f{k}"] = role
    return out


def main():
    proto = yaml.safe_load(open(PROTO))
    seeds = proto["seeds"]["fold_repeat_seeds"]
    os.makedirs(SPLITS, exist_ok=True)
    man = {"protocol_version": proto["protocol_version"], "frozen_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "protocol_sha256": sha256(PROTO), "freeze_script_sha256": sha256(os.path.abspath(__file__)),
           "packages": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                        "scikit_learn": sklearn.__version__, "pyyaml": yaml.__version__},
           "seeds": proto["seeds"], "datasets": {}}
    for name, spec in proto["datasets"].items():
        sp = build(name, spec, seeds)
        p = os.path.join(SPLITS, f"{name}_splits.csv")
        sp.to_csv(p, index=False)
        man["datasets"][name] = {"role": spec["role"], "data_file": spec["file"], "data_sha256": sha256(os.path.join(ROOT, spec["file"])),
                                 "n_rows": spec["n_rows"], "splits_file": f"splits/{name}_splits.csv", "splits_sha256": sha256(p),
                                 "n_splits_total": sp.shape[1] - 2, "folds": spec["folds"]}
        print(name, sp.shape, "->", p)
    json.dump(man, open(MANIFEST, "w"), indent=2)
    print("manifest:", MANIFEST)


if __name__ == "__main__":
    main()

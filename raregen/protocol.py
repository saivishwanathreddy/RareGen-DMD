"""protocol.py -- read-only access to the FROZEN protocol, datasets and splits."""
import hashlib, json, os
import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTO_PATH = os.path.join(ROOT, "protocol", "frozen_protocol.yaml")
MANIFEST_PATH = os.path.join(ROOT, "protocol", "FREEZE_MANIFEST.json")


def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def load_protocol(verify=True):
    proto = yaml.safe_load(open(PROTO_PATH))
    if verify:
        man = json.load(open(MANIFEST_PATH))
        if _sha(PROTO_PATH) != man["protocol_sha256"]:
            raise RuntimeError("frozen_protocol.yaml does not match FREEZE_MANIFEST.json -- the protocol was modified after the freeze")
    return proto


def load_dataset(name, proto=None, verify=True):
    proto = proto or load_protocol(verify)
    spec = proto["datasets"][name]
    path = os.path.join(ROOT, spec["file"])
    if verify:
        man = json.load(open(MANIFEST_PATH))
        if _sha(path) != man["datasets"][name]["data_sha256"]:
            raise RuntimeError(f"{name}: data file changed after the freeze")
    return pd.read_csv(path), spec


def load_splits(name):
    return pd.read_csv(os.path.join(ROOT, "splits", f"{name}_splits.csv"))


def split_columns(splits):
    return [c for c in splits.columns if c.startswith("r") and "_f" in c and c != "row_id"]


def roles(df, splits, col, id_col):
    """-> dict of DataFrames {'train','val','test'} for one frozen split; asserts row alignment and disjointness."""
    assert list(df[id_col].astype(str)) == list(splits["row_id"].astype(str)), "splits/data row mismatch"
    r = splits[col].values
    out = {k: df[r == c].reset_index(drop=True) for k, c in (("train", "T"), ("val", "V"), ("test", "E"))}
    ids = {k: set(v[id_col].astype(str)) for k, v in out.items()}
    assert not (ids["train"] & ids["test"]) and not (ids["train"] & ids["val"]) and not (ids["val"] & ids["test"]), "role overlap"
    return out


def seeds(proto=None):
    return (proto or load_protocol())["seeds"]

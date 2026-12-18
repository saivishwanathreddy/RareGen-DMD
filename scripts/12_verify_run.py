"""
12_verify_run.py -- verify that every run marked 'ok' really produced its artefacts. Use before claiming anything is trained.

  python scripts/12_verify_run.py [--suffix _smoke]

For each 'ok' row of evaluation<suffix>/run_status.csv it checks: checkpoint exists and loads (neural stages) / synthetic CSV exists
with the frozen number of rows / metric rows exist in results_long.csv. Exit code 1 if anything is inconsistent.
"""
import argparse, os, sys
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from raregen.protocol import load_protocol, load_dataset, load_splits, roles

ap = argparse.ArgumentParser(); ap.add_argument("--suffix", default=""); ap.add_argument("--root", default=ROOT); a = ap.parse_args()
ev = os.path.join(a.root, "evaluation" + a.suffix)
sp_, rp_ = os.path.join(ev, "run_status.csv"), os.path.join(ev, "results_long.csv")
if not os.path.exists(sp_):
    print("no run_status.csv -> nothing has been run; NOTHING may be reported as trained or verified"); sys.exit(1)
st = pd.read_csv(sp_, keep_default_na=False); R = pd.read_csv(rp_, keep_default_na=False) if os.path.exists(rp_) else pd.DataFrame()
proto = load_protocol(); cache, problems, ok_n = {}, [], 0
try:
    import torch
except Exception:
    torch = None
print(st.status.value_counts().to_dict())
for _, r in st[st.status == "ok"].iterrows():
    tag = f"{r.dataset}/{r.split}/{r.model}/s{r.gen_seed}"
    if r.dataset not in cache: cache[r.dataset] = (load_dataset(r.dataset, proto), load_splits(r.dataset))
    (df, spec), sp = cache[r.dataset]; n_train = len(roles(df, sp, r.split, spec["id_column"])["train"])
    syn = os.path.join(a.root, r.synthetic_csv)
    if not os.path.exists(syn): problems.append(f"{tag}: synthetic CSV missing"); continue
    if len(pd.read_csv(syn)) != n_train: problems.append(f"{tag}: synthetic rows != n_train ({n_train})"); continue
    if r.checkpoint and not r.checkpoint.startswith("("):
        ck = os.path.join(a.root, r.checkpoint)
        if not os.path.exists(ck): problems.append(f"{tag}: checkpoint missing"); continue
        if torch is not None:
            try: torch.load(ck, map_location="cpu")
            except Exception as e: problems.append(f"{tag}: checkpoint unreadable ({e})"); continue
    if len(R) == 0 or len(R[(R.dataset == r.dataset) & (R.split == r.split) & (R.model == r.model) & (R.gen_seed.astype(str) == str(r.gen_seed))]) == 0:
        problems.append(f"{tag}: no metric rows"); continue
    ok_n += 1
print(f"verified complete runs: {ok_n} of {int((st.status == 'ok').sum())} marked ok")
for p in problems: print("PROBLEM:", p)
nr = st[st.status != "ok"]
for _, r in nr.iterrows(): print(f"{r.status.upper()}: {r.dataset}/{r.split}/{r.model}/s{r.gen_seed}: {str(r.error)[:150]}")
sys.exit(1 if problems else 0)

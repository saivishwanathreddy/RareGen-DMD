"""
10_run_experiment.py -- run generators on the FROZEN splits and evaluate them.

  python scripts/10_run_experiment.py --dry-run                       # list what would run, no torch needed
  python scripts/10_run_experiment.py --smoke                          # 1 split, tiny budget, separate output folders (do this first)
  python scripts/10_run_experiment.py --datasets D1 --models S1_autoencoder S2_vae
  python scripts/10_run_experiment.py --datasets D1 D2 D3               # everything (long)

Nothing is reported as trained/verified unless the run finished: a run is 'ok' only if the checkpoint (or synthetic CSV for the
library baselines), the synthetic table and its metrics were written. Failures are logged in evaluation/run_status.csv and never
replaced by stand-ins. Runs already 'ok' are skipped, so the script can be stopped and resumed.
"""
import argparse, datetime, hashlib, json, os, platform, sys, time, traceback, warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from raregen.protocol import load_protocol, load_dataset, load_splits, split_columns, roles
from raregen.preprocessing import TabularPreprocessor
from raregen.evaluation.metrics import evaluate

STAGES = ["S1_autoencoder", "S2_vae", "S3_clinical_genetic_fusion", "S4_latent_diffusion", "S5_fusion_latent_diffusion"]
BASE = ["GaussianCopula", "CTGAN", "TVAE", "TabDDPM"]
CLINVAR = os.path.join(ROOT, "data", "reference", "clinvar_variant_reference.csv")


def code_hash():
    h = hashlib.sha256()
    for d in ("raregen", "scripts"):
        for dp, _, fs in sorted(os.walk(os.path.join(ROOT, d))):
            for f in sorted(fs):
                if f.endswith(".py"):
                    h.update(open(os.path.join(dp, f), "rb").read())
    return h.hexdigest()


def env_info():
    info = {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__}
    for m in ("torch", "sklearn", "scipy", "sdv", "synthcity"):
        try: info[m] = __import__(m).__version__
        except Exception: info[m] = None
    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        info["cuda_available"] = None
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["D1"])
    ap.add_argument("--models", nargs="+", default=STAGES + BASE)
    ap.add_argument("--repeats", nargs="+", type=int, default=None)
    ap.add_argument("--folds", nargs="+", type=int, default=None)
    ap.add_argument("--gen-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    proto = load_protocol()                       # raises if the frozen protocol/data were modified
    seeds = a.gen_seeds or proto["seeds"]["generator_seeds"]
    tag = "_smoke" if a.smoke else ""
    OUT = {k: os.path.join(ROOT, k + tag) for k in ("models", "outputs", "evaluation")}
    for v in OUT.values(): os.makedirs(v, exist_ok=True)
    for sub in ("synthetic", "histories"): os.makedirs(os.path.join(OUT["outputs"], sub), exist_ok=True)
    status_p, results_p = os.path.join(OUT["evaluation"], "run_status.csv"), os.path.join(OUT["evaluation"], "results_long.csv")
    done = set()
    if os.path.exists(status_p):
        st = pd.read_csv(status_p); done = set(map(tuple, st[st.status == "ok"][["dataset", "split", "model", "gen_seed"]].astype(str).values))

    plan = []
    for ds in a.datasets:
        sp = load_splits(ds); cols = split_columns(sp)
        if a.smoke: cols, seeds_ds, ds_models = cols[:1], seeds[:1], a.models
        else: seeds_ds, ds_models = seeds, a.models
        for c in cols:
            r, f = map(int, c[1:].split("_f"))
            if a.repeats is not None and r not in a.repeats: continue
            if a.folds is not None and f not in a.folds: continue
            for m in ds_models:
                for s in seeds_ds:
                    plan.append((ds, c, m, s))
    todo = [p for p in plan if tuple(map(str, p)) not in done]
    print(f"planned {len(plan)} runs, {len(plan) - len(todo)} already ok, {len(todo)} to do; output suffix '{tag}'")
    if a.dry_run:
        return
    import torch
    from raregen.generators import NeuralGenerator, budget_from_protocol
    from raregen.baselines import LibraryBaseline, BaselineUnavailable
    device = ("cuda" if torch.cuda.is_available() else "cpu") if a.device == "auto" else a.device
    bud = budget_from_protocol(proto)
    base_epochs = proto["models"]["lightweight_budget_rtx3050"]["max_epochs"]
    if a.smoke:
        bud = dict(bud, max_epochs=3, patience=3); base_epochs = 2
    man = {"utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "protocol_version": proto["protocol_version"],
           "protocol_sha256": json.load(open(os.path.join(ROOT, "protocol", "FREEZE_MANIFEST.json")))["protocol_sha256"],
           "code_sha256": code_hash(), "device": device, "budget": bud, "baseline_epochs": base_epochs, "smoke": a.smoke, "env": env_info(), "args": vars(a)}
    json.dump(man, open(os.path.join(OUT["evaluation"], f"run_manifest_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"), "w"), indent=2)

    cache = {}
    for n, (ds, col, model, seed) in enumerate(todo, 1):
        t0 = time.time(); rec = dict(dataset=ds, split=col, model=model, gen_seed=seed, status="failed", error="", fit_seconds=np.nan, n_params=np.nan,
                                     best_epoch=np.nan, checkpoint="", synthetic_csv="", timestamp=datetime.datetime.now().isoformat(timespec="seconds"))
        try:
            if ds not in cache: cache[ds] = (*load_dataset(ds, proto), load_splits(ds))
            df, spec, sp = cache[ds]
            r = roles(df, sp, col, spec["id_column"]); idc = spec["id_column"]
            pre = TabularPreprocessor(spec).fit(r["train"], r["train"][idc])
            pre.assert_no_overlap(r["val"][idc], r["test"][idc])                       # leakage guard on every run
            n_syn = len(r["train"])
            tag_id = f"{ds}/{col}/{model}_s{seed}"
            syn_csv = os.path.join(OUT["outputs"], "synthetic", f"{ds}_{col}_{model}_s{seed}.csv")
            if model in STAGES:
                g = NeuralGenerator(model, pre, bud, device)
                info = g.fit(pre.transform(r["train"]), pre.transform(r["val"]), seed)
                X = g.sample(n_syn, seed)
                synth, clip = pre.inverse_transform(X)
                ck_dir = os.path.join(OUT["models"], ds, col); os.makedirs(ck_dir, exist_ok=True)
                ck = os.path.join(ck_dir, f"{model}_s{seed}.pt"); g.save(ck)
                hist = pd.DataFrame(info["ae_history"], columns=["epoch", "train_loss", "val_loss"]).assign(part="autoencoder")
                if "diff_history" in info:
                    hist = pd.concat([hist, pd.DataFrame(info["diff_history"], columns=["epoch", "train_loss", "val_loss"]).assign(part="diffusion")])
                hist.to_csv(os.path.join(OUT["outputs"], "histories", f"{ds}_{col}_{model}_s{seed}.csv"), index=False)
                rec.update(n_params=info["n_params"], best_epoch=info.get("diff_best_epoch", info["ae_best_epoch"]), checkpoint=os.path.relpath(ck, ROOT))
            else:
                b = LibraryBaseline(model, pre, epochs=base_epochs, device=device)
                info = b.fit(pre.to_common(r["train"]), pre.to_common(r["val"]), seed)
                synth, clip = pre.decode_common(b.sample(n_syn, seed))
                rec.update(checkpoint="(library baseline: synthetic CSV is the artefact)")
            rec["fit_seconds"] = round(time.time() - t0, 1)
            synth.to_csv(syn_csv, index=False); rec["synthetic_csv"] = os.path.relpath(syn_csv, ROOT)
            evs = evaluate(ds, pre, r["train"], r["test"], synth, clip, proto["seeds"]["evaluator_seed"], CLINVAR)
            meta = dict(dataset=ds, split=col, repeat=int(col[1:].split("_f")[0]), fold=int(col.split("_f")[1]), model=model, gen_seed=seed)
            out = pd.DataFrame([{**meta, **{k: x.get(k, "") for k in ("family", "name", "target", "predictor", "scheme")}, "value": x["value"]} for x in evs])
            out.to_csv(results_p, mode="a", header=not os.path.exists(results_p), index=False)
            rec["status"] = "ok"
        except Exception as e:
            kind = "not_run" if e.__class__.__name__ == "BaselineUnavailable" else "failed"
            rec.update(status=kind, error=f"{e.__class__.__name__}: {e}", fit_seconds=round(time.time() - t0, 1))
            if kind == "failed": rec["error"] += " | " + traceback.format_exc(limit=3).replace("\n", " / ")[:600]
        pd.DataFrame([rec]).to_csv(status_p, mode="a", header=not os.path.exists(status_p), index=False)
        print(f"[{n}/{len(todo)}] {ds} {col} {model} s{seed}: {rec['status']} ({rec['fit_seconds']}s) {rec['error'][:120]}")


if __name__ == "__main__":
    main()

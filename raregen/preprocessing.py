"""
preprocessing.py -- implements protocol.preprocessing (frozen).

Representations
  raw frame      : original units, NaN = missing                       (real data, decoded synthetic data)
  common frame   : log1p + train-median imputation (UNscaled numeric), 0/1 missing indicators `ind__<col>`, categorical strings
                   -> what the library baselines (Gaussian copula / CTGAN / TVAE / TabDDPM) receive
  array          : scaled numeric | indicators | one-hot blocks        -> what the neural stages S1..S5 receive

Every parameter that is learned (medians, scaler, levels, min/max) comes from `fit(train_df)` ONLY.
`fitted_ids` records exactly which rows were used so a runner can assert it is disjoint from validation/test rows.
"""
import numpy as np
import pandas as pd

MISSING = "__missing__"


class TabularPreprocessor:
    def __init__(self, spec):
        g, c, o = spec["genetic_columns"], spec["clinical_columns"], spec.get("outcome_columns", {})
        self.num_g, self.cat_g = list(g.get("numeric", [])), list(g.get("categorical", []))
        self.num_c = list(c.get("numeric", []))
        self.cat_c = list(c.get("categorical", [])) + list(o.get("categorical", []))
        self.num, self.cat = self.num_g + self.num_c, self.cat_g + self.cat_c
        self.ind_cols = list(spec["missing_indicator_columns"])
        self.log_cols, self.int_cols = set(spec.get("log1p_columns", [])), set(spec.get("integer_columns", []))
        self.exon_bounds = (1, 79)
        self.fitted = False
        self.fitted_ids = frozenset()

    # ------------------------------------------------------------------ fit
    def fit(self, train_df, row_ids):
        d = train_df
        self.median_t, self.mu, self.sd, self.lo, self.hi = {}, {}, {}, {}, {}
        for c in self.num:
            x = pd.to_numeric(d[c], errors="coerce").astype(float)
            xt = np.log1p(x) if c in self.log_cols else x
            med = float(np.nanmedian(xt))
            imp = xt.fillna(med)
            self.median_t[c], self.mu[c] = med, float(imp.mean())
            s = float(imp.std(ddof=0)); self.sd[c] = s if s > 0 else 1.0
            self.lo[c], self.hi[c] = float(np.nanmin(x)), float(np.nanmax(x))
        self.levels, self.cat_numeric = {}, {}
        for c in self.cat:
            v = self._cat_str(d[c])
            lv = sorted(set(v))
            self.levels[c] = lv
            self.cat_numeric[c] = all(l == MISSING or _is_num(l) for l in lv) and any(_is_num(l) for l in lv)
        self.fitted, self.fitted_ids = True, frozenset(map(str, row_ids))
        self._layout()
        return self

    @staticmethod
    def _cat_str(s):
        out = []
        for x in s.tolist():
            if x is None or (isinstance(x, float) and np.isnan(x)):
                out.append(MISSING)
            elif isinstance(x, float) and x.is_integer():
                out.append(str(int(x)))
            else:
                out.append(str(x))
        return out

    def _layout(self):
        self.ind_names = [f"ind__{c}" for c in self.ind_cols]
        pos, n = {}, 0
        for c in self.num: pos[("num", c)] = [n]; n += 1
        for c in self.ind_cols: pos[("ind", c)] = [n]; n += 1
        for c in self.cat:
            k = len(self.levels[c]); pos[("cat", c)] = list(range(n, n + k)); n += k
        self.pos, self.dim = pos, n
        gcols = set(self.num_g) | set(self.cat_g)
        self.modality_idx = {"genetic": [], "clinical": []}
        for (kind, c), idx in pos.items():
            self.modality_idx["genetic" if c in gcols else "clinical"] += idx
        for k in self.modality_idx: self.modality_idx[k] = sorted(self.modality_idx[k])

    def assert_no_overlap(self, *other_id_sets):
        """Leakage guard: rows used to fit any learned parameter must not be validation/test rows."""
        for ids in other_id_sets:
            bad = self.fitted_ids & frozenset(map(str, ids))
            if bad:
                raise RuntimeError(f"LEAKAGE: preprocessing was fit on {len(bad)} row(s) that belong to validation/test")

    # ------------------------------------------------------------------ raw -> common -> array
    def to_common(self, df):
        assert self.fitted
        out = pd.DataFrame(index=range(len(df)))
        for c in self.num:
            x = pd.to_numeric(df[c], errors="coerce").astype(float).reset_index(drop=True)
            xt = np.log1p(x) if c in self.log_cols else x
            out[c] = xt.fillna(self.median_t[c]).values
        for c in self.ind_cols:
            out[f"ind__{c}"] = pd.to_numeric(df[c], errors="coerce").isna().astype(int).values
        for c in self.cat:
            out[c] = self._cat_str(df[c].reset_index(drop=True))
        return out

    def common_to_array(self, frame):
        X = np.zeros((len(frame), self.dim), dtype=np.float32)
        for c in self.num:
            X[:, self.pos[("num", c)][0]] = (frame[c].values - self.mu[c]) / self.sd[c]
        for c in self.ind_cols:
            X[:, self.pos[("ind", c)][0]] = frame[f"ind__{c}"].values
        for c in self.cat:
            for j, lv in zip(self.pos[("cat", c)], self.levels[c]):
                X[:, j] = (frame[c].values == lv).astype(np.float32)   # unseen level -> all zeros
        return X

    def transform(self, df):
        return self.common_to_array(self.to_common(df))

    def array_to_common(self, X):
        X = np.asarray(X, dtype=float)
        out = pd.DataFrame(index=range(len(X)))
        for c in self.num:
            out[c] = X[:, self.pos[("num", c)][0]] * self.sd[c] + self.mu[c]
        for c in self.ind_cols:
            out[f"ind__{c}"] = (X[:, self.pos[("ind", c)][0]] > 0.5).astype(int)
        for c in self.cat:
            idx = self.pos[("cat", c)]
            out[c] = np.array(self.levels[c], dtype=object)[np.argmax(X[:, idx], axis=1)]
        return out

    # ------------------------------------------------------------------ common -> raw (frozen decoding rules)
    def decode_common(self, frame):
        """inverse log1p -> clip to train range (exon also [1,79]) -> round integer columns -> NaN where indicator == 1."""
        out, clipped = pd.DataFrame(index=range(len(frame))), {}
        for c in self.num:
            t = frame[c].astype(float).values
            x = np.expm1(t) if c in self.log_cols else t.copy()
            lo, hi = self.lo[c], self.hi[c]
            if c == "exon": lo, hi = max(lo, self.exon_bounds[0]), min(hi, self.exon_bounds[1])
            clipped[c] = float(np.mean((x < lo) | (x > hi)))
            x = np.clip(x, lo, hi)
            if c in self.int_cols: x = np.round(x)
            if c in self.ind_cols:
                x = np.where(frame[f"ind__{c}"].values == 1, np.nan, x)
            out[c] = x
        for c in self.cat:
            v = frame[c].astype(object).values
            if self.cat_numeric[c] and all(_is_int_str(l) for l in self.levels[c] if l != MISSING):
                out[c] = pd.array([pd.NA if s_ == MISSING else int(float(s_)) for s_ in v], dtype="Int64")
            elif self.cat_numeric[c]:
                out[c] = [np.nan if s_ == MISSING else float(s_) for s_ in v]
            else:
                out[c] = [np.nan if s_ == MISSING else s_ for s_ in v]
        return out, {"clipped_fraction": clipped, "clipped_fraction_mean": float(np.mean(list(clipped.values())))}

    def inverse_transform(self, X):
        return self.decode_common(self.array_to_common(X))

    # ------------------------------------------------------------------ derived columns (recomputed on BOTH real and synthetic for evaluation)
    @staticmethod
    def add_derived(df, dataset):
        df = df.copy()
        if dataset == "D1":
            df["fs"] = (df["lvdd"] - df["lvds"]) / df["lvdd"] * 100
            df["e_a_ratio"] = df["peak_e"] / df["peak_a"]
        return df


def _is_num(s):
    try:
        float(s); return True
    except Exception:
        return False


def _is_int_str(s):
    try:
        return float(s).is_integer()
    except Exception:
        return False

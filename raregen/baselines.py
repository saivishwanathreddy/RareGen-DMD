"""
baselines.py -- Gaussian Copula, CTGAN, TVAE (SDV) and TabDDPM (synthcity) on the frozen COMMON frame.

They receive: log1p-transformed, train-median-imputed, UNscaled numeric columns + 0/1 missing-indicator columns + categorical strings.
Their own internal transformers (e.g. CTGAN mode-specific normalisation) are fit on the training fold only, inside .fit().
If a dependency is missing or a version-specific argument fails, `BaselineUnavailable` is raised and the runner records NOT RUN.
Nothing here substitutes a home-made stand-in.

UNVERIFIED in the authoring sandbox (no network, no torch/SDV/synthcity). Constructor argument names follow the public APIs of
SDV 1.x and synthcity 0.2.x; `scripts/10_run_experiment.py --smoke` checks them on your machine and records the installed versions.
"""
import numpy as np
import pandas as pd


class BaselineUnavailable(RuntimeError):
    pass


BASELINES = ["GaussianCopula", "CTGAN", "TVAE", "TabDDPM"]


def _seed(seed):
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except Exception:
        pass


class LibraryBaseline:
    def __init__(self, name, pre, epochs=300, device="cuda"):
        assert name in BASELINES
        self.name, self.pre, self.epochs, self.device = name, pre, epochs, device
        self.num = list(pre.num); self.ind = [f"ind__{c}" for c in pre.ind_cols]; self.cat = list(pre.cat)
        self.info = {}

    def _to_lib(self, frame):
        f = frame[self.num + self.ind + self.cat].copy()
        for c in self.ind: f[c] = f[c].astype(int).astype(str)
        return f

    def _from_lib(self, f):
        out = f[self.num + self.ind + self.cat].copy()
        for c in self.ind: out[c] = out[c].astype(float).round().astype(int)
        for c in self.num: out[c] = out[c].astype(float)
        for c in self.cat: out[c] = out[c].astype(str)
        return out

    def fit(self, train_frame, val_frame, seed):
        _seed(seed); f = self._to_lib(train_frame)
        if self.name in ("GaussianCopula", "CTGAN", "TVAE"):
            try:
                import sdv
                from sdv.metadata import SingleTableMetadata
                from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer
            except Exception as e:
                raise BaselineUnavailable(f"sdv not importable: {e}")
            md = SingleTableMetadata(); md.detect_from_dataframe(f)
            for c in self.num: md.update_column(column_name=c, sdtype="numerical")
            for c in self.ind + self.cat: md.update_column(column_name=c, sdtype="categorical")
            cuda = self.device == "cuda"
            try:
                if self.name == "GaussianCopula":
                    self.model = GaussianCopulaSynthesizer(md)
                elif self.name == "CTGAN":
                    self.model = CTGANSynthesizer(md, epochs=self.epochs, batch_size=100, embedding_dim=64, generator_dim=(128, 128),
                                                  discriminator_dim=(128, 128), cuda=cuda, verbose=False)
                else:
                    self.model = TVAESynthesizer(md, epochs=self.epochs, batch_size=100, embedding_dim=64, compress_dims=(128, 128),
                                                 decompress_dims=(128, 128), cuda=cuda)
                self.model.fit(f)
            except TypeError as e:
                raise BaselineUnavailable(f"SDV {sdv.__version__}: constructor argument mismatch: {e}")
            self.info = {"library": f"sdv {sdv.__version__}", "epochs": self.epochs if self.name != "GaussianCopula" else None}
        else:
            try:
                import synthcity
                from synthcity.plugins import Plugins
                from synthcity.plugins.core.dataloader import GenericDataLoader
            except Exception as e:
                raise BaselineUnavailable(f"synthcity not importable: {e}")
            try:
                self.model = Plugins().get("ddpm", n_iter=1000, batch_size=128, num_timesteps=200, device="cuda" if self.device == "cuda" else "cpu")
                self.model.fit(GenericDataLoader(f))
            except Exception as e:
                raise BaselineUnavailable(f"synthcity {getattr(synthcity, '__version__', '?')} ddpm failed: {e}")
            self.info = {"library": f"synthcity {getattr(synthcity, '__version__', '?')} (ddpm plugin = TabDDPM)", "n_iter": 1000, "num_timesteps": 200}
        return self.info

    def sample(self, n, seed):
        _seed(seed + 10_000)
        s = self.model.sample(num_rows=n) if self.name != "TabDDPM" else self.model.generate(count=n).dataframe()
        return self._from_lib(s)

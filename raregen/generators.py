"""
generators.py -- the five-stage RareGen-DMD ablation on the frozen preprocessed ARRAY representation.

  S1_autoencoder                 Autoencoder (legacy module, unchanged); sampled from N(0, I) latent exactly as designed in v1
  S2_vae                         VAE (legacy module, unchanged)
  S3_clinical_genetic_fusion     clinical encoder + genetic encoder -> fusion -> shared latent (image branch removed)
  S4_latent_diffusion            S2 VAE, then DDPM (legacy LatentDiffusion, unchanged) on its (standardised) latent means
  S5_fusion_latent_diffusion     S3 model, then the same DDPM on its (standardised) fused latent

Budget = protocol.models.lightweight_budget_rtx3050. Validation rows are used for early stopping only.
NOTE (unverified in the authoring sandbox, which has no torch): run `scripts/10_run_experiment.py --smoke` first.
"""
import copy, time
import numpy as np
import torch
import torch.nn as nn

from raregen.models.autoencoder import Autoencoder
from raregen.models.vae import VAE, vae_loss_function
from raregen.models.diffusion import LatentDiffusion
from raregen.models.cg_autoencoder import ClinicalGeneticAutoencoder

STAGES = ["S1_autoencoder", "S2_vae", "S3_clinical_genetic_fusion", "S4_latent_diffusion", "S5_fusion_latent_diffusion"]


def set_seed(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def n_params(*mods):
    return int(sum(p.numel() for m in mods for p in m.parameters()))


def budget_from_protocol(proto):
    b = proto["models"]["lightweight_budget_rtx3050"]
    return dict(hidden=b["hidden_dim_max"], latent=b["latent_dim"], batch=b["batch_size"], max_epochs=b["max_epochs"],
                patience=b["early_stopping_patience"], lr=1e-3, weight_decay=1e-5,
                timesteps=b["diffusion"]["timesteps"], denoiser_hidden=b["hidden_dim_max"], max_params=b["max_parameters"], embedding=16, fusion_hidden=64)


def _train(mod, step_loss, val_loss, n_train, bud, device, seed):
    """AdamW + early stopping on validation loss; returns best state dict, history, best epoch."""
    opt = torch.optim.AdamW(mod.parameters(), lr=bud["lr"], weight_decay=bud["weight_decay"])
    gen = torch.Generator(device="cpu"); gen.manual_seed(seed)
    best, best_state, best_ep, bad, hist = float("inf"), None, 0, 0, []
    for ep in range(bud["max_epochs"]):
        mod.train()
        perm = torch.randperm(n_train, generator=gen)
        tr = 0.0
        for i in range(0, n_train, bud["batch"]):
            idx = perm[i:i + bud["batch"]].to(device)
            if len(idx) < 2:      # skip a trailing singleton batch
                continue
            loss = step_loss(idx)
            opt.zero_grad(); loss.backward(); opt.step()
            tr += float(loss) * len(idx)
        mod.eval()
        with torch.no_grad():
            v = float(val_loss())
        hist.append((ep, tr / n_train, v))
        if v < best - 1e-6:
            best, best_state, best_ep, bad = v, copy.deepcopy(mod.state_dict()), ep, 0
        else:
            bad += 1
            if bad >= bud["patience"]:
                break
    mod.load_state_dict(best_state)
    return hist, best_ep, best


class NeuralGenerator:
    def __init__(self, stage, pre, budget, device="cpu", latent_sampling="standard_normal"):
        assert stage in STAGES
        self.stage, self.pre, self.bud, self.device = stage, pre, budget, device
        self.latent_sampling = latent_sampling          # 'standard_normal' = as designed (frozen); 'gaussian_fit' needs a protocol amendment
        self.modules, self.info = {}, {}

    # ------------------------------------------------------------------ fit
    def fit(self, X_train, X_val, seed):
        t0 = time.time(); set_seed(seed); dev, b, pre = self.device, self.bud, self.pre
        Xt = torch.tensor(np.asarray(X_train), dtype=torch.float32, device=dev)
        Xv = torch.tensor(np.asarray(X_val), dtype=torch.float32, device=dev)
        d = Xt.shape[1]; mse = nn.functional.mse_loss
        self.ic = torch.tensor(pre.modality_idx["clinical"], dtype=torch.long, device=dev)
        self.ig = torch.tensor(pre.modality_idx["genetic"], dtype=torch.long, device=dev)
        self.dim = d
        st = self.stage
        if st == "S1_autoencoder":
            m = Autoencoder(d, b["hidden"], b["latent"]).to(dev)
            hist, ep, _ = _train(m, lambda i: mse(m(Xt[i]), Xt[i]), lambda: mse(m(Xv), Xv), len(Xt), b, dev, seed)
            self.modules = {"model": m}
        elif st in ("S2_vae", "S4_latent_diffusion"):
            m = VAE(d, b["hidden"], b["latent"]).to(dev)
            def vstep(i):
                r, mu, lv = m(Xt[i]); return vae_loss_function(r, Xt[i], mu, lv)[0]
            def vval():
                mu, lv = m.encode(Xv); return vae_loss_function(m.decode(mu), Xv, mu, lv)[0]      # deterministic (z = mu)
            hist, ep, _ = _train(m, vstep, vval, len(Xt), b, dev, seed)
            self.modules = {"model": m}
        else:  # S3 / S5
            m = ClinicalGeneticAutoencoder(len(self.ic), len(self.ig), b["hidden"], b["embedding"], b["fusion_hidden"], b["latent"]).to(dev)
            def cgloss(X):
                c, g, _ = m(X[:, self.ic], X[:, self.ig]); return mse(c, X[:, self.ic]) + mse(g, X[:, self.ig])
            hist, ep, _ = _train(m, lambda i: cgloss(Xt[i]), lambda: cgloss(Xv), len(Xt), b, dev, seed)
            self.modules = {"model": m}
        self.info.update(stage=st, ae_best_epoch=ep, ae_epochs_run=len(hist), ae_history=hist)
        if st in ("S4_latent_diffusion", "S5_fusion_latent_diffusion"):
            with torch.no_grad():
                z = self.modules["model"].encode(Xt)[0] if st == "S4_latent_diffusion" else self.modules["model"].encode(Xt[:, self.ic], Xt[:, self.ig])
                zv = self.modules["model"].encode(Xv)[0] if st == "S4_latent_diffusion" else self.modules["model"].encode(Xv[:, self.ic], Xv[:, self.ig])
            self.zm, self.zs = z.mean(0), z.std(0).clamp_min(1e-6)           # latent standardisation: train latents only
            zt, zvv = (z - self.zm) / self.zs, (zv - self.zm) / self.zs
            diff = LatentDiffusion(b["latent"], timesteps=b["timesteps"], hidden_dim=b["denoiser_hidden"]).to(dev)
            g = torch.Generator(device="cpu"); g.manual_seed(seed + 555)
            tv = torch.randint(0, b["timesteps"], (len(zvv), 5), generator=g).to(dev)
            nv = torch.randn(len(zvv), 5, b["latent"], generator=g).to(dev)
            def dval():   # fixed timesteps and noise -> low-variance validation loss
                tot = 0.0
                for k in range(5):
                    xt, n_ = diff.q_sample(zvv, tv[:, k], nv[:, k])
                    tot += nn.functional.mse_loss(diff.noise_predictor(xt, tv[:, k]), n_)
                return tot / 5
            hist2, ep2, _ = _train(diff, lambda i: diff.training_loss(zt[i]), dval, len(zt), b, dev, seed + 1)
            self.modules["diffusion"] = diff
            self.info.update(diff_best_epoch=ep2, diff_epochs_run=len(hist2), diff_history=hist2)
        if self.latent_sampling == "gaussian_fit" and st in ("S1_autoencoder", "S3_clinical_genetic_fusion"):
            with torch.no_grad():
                z = self.modules["model"].encoder(Xt) if st == "S1_autoencoder" else self.modules["model"].encode(Xt[:, self.ic], Xt[:, self.ig])
            self.z_mean, self.z_cov = z.mean(0), torch.cov(z.T) + 1e-4 * torch.eye(z.shape[1], device=dev)
        pc = n_params(*self.modules.values())
        assert pc <= b["max_params"], f"{st}: {pc} parameters exceeds the frozen budget {b['max_params']}"
        self.info.update(n_params=pc, fit_seconds=round(time.time() - t0, 2), seed=seed)
        return self.info

    # ------------------------------------------------------------------ sample -> array space
    @torch.no_grad()
    def sample(self, n, seed):
        set_seed(seed + 10_000); dev, st, m = self.device, self.stage, self.modules["model"]
        for mod in self.modules.values(): mod.eval()
        L = self.bud["latent"]
        def prior(k):
            if self.latent_sampling == "gaussian_fit" and hasattr(self, "z_mean"):
                return torch.distributions.MultivariateNormal(self.z_mean, self.z_cov).sample((k,))
            return torch.randn(k, L, device=dev)
        def assemble(c, g):
            X = torch.zeros(len(c), self.dim, device=dev); X[:, self.ic] = c; X[:, self.ig] = g; return X
        if st == "S1_autoencoder":
            X = m.decoder(prior(n))
        elif st == "S2_vae":
            X = m.decode(torch.randn(n, L, device=dev))
        elif st == "S3_clinical_genetic_fusion":
            c, g = m.decode(prior(n)); X = assemble(c, g)
        else:
            z = self.modules["diffusion"].sample(n, device=dev) * self.zs + self.zm
            if st == "S4_latent_diffusion":
                X = m.decode(z)
            else:
                c, g = m.decode(z); X = assemble(c, g)
        return X.cpu().numpy()

    def save(self, path):
        torch.save({"stage": self.stage, "budget": self.bud, "info": {k: v for k, v in self.info.items() if not k.endswith("history")},
                    "state": {k: v.state_dict() for k, v in self.modules.items()},
                    "latent_stats": {k: getattr(self, k).cpu() for k in ("zm", "zs") if hasattr(self, k)}}, path)

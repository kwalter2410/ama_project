"""RQ4 diagnostics: (1) how the initialisation of W_t affects signal and gradient;
(2) why add and avg are mathematically equivalent but still give different scores on Arrhythmia;
(3) how merge Hadamard loses signal as the number of branches n grows.

    python -m src.eval.init_diagnostics [init] [addavg] [hadamard]
"""
import sys

import numpy as np
import pandas as pd
import torch

from src.data.loaders import ROOT, load_dataset
from src.data.preprocess import make_preprocessor
from src.models.ama import AMA

RES = ROOT / "results"
STEPS = 300


def data(name, dtype):
    ds = load_dataset(name)
    X = make_preprocessor(ds).fit_transform(ds.X)
    return torch.tensor(np.asarray(X), dtype=dtype), torch.tensor(ds.y), ds.n_classes


def train(name, seed=0, dtype=torch.float32, probe=True, **kw):
    """Train for STEPS steps with the paper's configuration, recording the quantities at every step."""
    X, y, K = data(name, dtype)
    torch.manual_seed(seed)
    net = AMA(X.shape[1], K, **kw).to(dtype)
    opt = torch.optim.Adam(net.parameters(), lr=0.01)
    gen, rows = torch.Generator().manual_seed(seed), []
    for s in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = 0.01 * 0.9 ** (s / 50)
        i = torch.randint(0, len(X), (128,), generator=gen)
        loss = torch.nn.functional.cross_entropy(net(X[i]), y[i])
        opt.zero_grad()
        loss.backward()
        row = {"step": s, "loss": loss.item()}
        if probe:
            with torch.no_grad():
                a = net.attention(X[i])
                row["signal_ratio"] = (a["tra"].norm() / a["z"].norm()).item()
                row["grad_excitation"] = torch.sqrt(sum(p.grad.pow(2).sum() for p in net.branches.parameters())).item()
        rows.append(row)
        opt.step()
    with torch.no_grad():
        return pd.DataFrame(rows), (net(X), net.attention(X))


def init_study():
    out = []
    for name in ["breast_cancer", "arrhythmia"]:
        for label, kw in {"W0 = 0.1·I": {}, "W0 = 0": {"tra_init": "zeros"}, "no TrA": {"use_tra": False}}.items():
            for seed in range(5):
                out.append(train(name, seed, **kw)[0].assign(dataset=name, variant=label, seed=seed))
    d = pd.concat(out)
    d.to_csv(RES / "rq4_init_diagnostics.csv", index=False)
    print(d[d.step.isin([0, 1, 5, 20, 100, 299])].groupby(["dataset", "variant", "step"])[
        ["loss", "signal_ratio", "grad_excitation"]].median().round(5).to_string())


def add_vs_avg():
    rows = []  # add vs avg: separate the effect of LayerNorm's eps from float32 rounding
    for name in ["breast_cancer", "arrhythmia"]:
        for dt in [torch.float32, torch.float64]:
            for eps in [1e-5, 0.0]:
                (a, (fa, _)), (b, (fb, _)) = (train(name, 0, dt, probe=False, merge=m, ln_eps=eps) for m in ["add", "avg"])
                rows.append({"dataset": name, "dtype": str(dt)[6:], "ln_eps": eps,
                             "loss_gap_step0": abs(a.loss[0] - b.loss[0]), "max_loss_gap": (a.loss - b.loss).abs().max(),
                             "max_logit_gap_final": (fa - fb).abs().max().item(),
                             "pred_disagree_pct": 100 * (fa.argmax(1) != fb.argmax(1)).double().mean().item()})
    r = pd.DataFrame(rows)
    r.to_csv(RES / "rq4_add_vs_avg.csv", index=False)
    print(r.to_string())


def hadamard_study():
    """After training: magnitude of W_l and how concentrated it is over the features.
    eff_features = (Σw)²/Σw²: "effective" number of features sharing the weight (at most f).
    std_after_ln: standard deviation after LayerNorm (before gamma); near 0 means eps dominates, near 1 is normal."""
    rows = []
    for name in ["heart_disease", "diabetic_retinopathy", "breast_cancer", "arrhythmia"]:
        for merge in ["add", "hadamard"]:
            for seed in range(5):
                _, (_, a) = train(name, seed, probe=False, merge=merge)
                w = a["Wl"].double()
                v = w.var(1, unbiased=False)
                rows.append(dict(dataset=name, merge=merge, seed=seed, n_branches=a["S"].shape[1],
                                 median_Wl=w.abs().median().item(), pct_zero=100 * (w == 0).double().mean().item(),
                                 n_features=w.shape[1], eff_features=(w.sum(1) ** 2 / w.pow(2).sum(1)).median().item(),
                                 std_after_ln=(v / (v + 1e-5)).sqrt().median().item()))
    r = pd.DataFrame(rows)
    r.to_csv(RES / "rq4_hadamard.csv", index=False)
    print(r.groupby(["dataset", "merge"], sort=False)[["n_branches", "n_features", "median_Wl", "pct_zero", "eff_features", "std_after_ln"]].median().to_string())


if __name__ == "__main__":
    torch.set_num_threads(2)
    for part in sys.argv[1:] or ["init", "addavg", "hadamard"]:
        {"init": init_study, "addavg": add_vs_avg, "hadamard": hadamard_study}[part]()

"""The source side of the number game's parity checks: auto-psych's PyMC seeds, run read-only.

Run it with the auto-psych checkout's own environment (it needs PyMC and imports the checkout's
``src`` package), from the harness root, after a harness run on the real data has written its
``split.json``:

    PYTHONDONTWRITEBYTECODE=1 ~/Documents/auto-psych/.venv/bin/python \\
        examples/number_game/parity/source_reference.py --source-repo ~/Documents/auto-psych

On macOS with Apple clang 21, PyTensor passes the linker a ``-ld64`` flag that clang no longer
accepts; point ``PYTENSOR_FLAGS=cxx=<wrapper>`` at a ``clang++`` wrapper that drops it.

It writes into ``examples/number_game/data/parity/`` (git-ignored: derived from participant data):

- ``layer1_<seed>.npz``: ``q_names``, ``q`` (k parameter vectors on the port's prior-quantile
  scale), ``loglik`` (the PyMC model's pointwise log-likelihood of every trial, in file order, at
  each vector) and ``data_sha256``;
- ``layer2_<seed>.json``: the seed fitted by auto-psych's ``fit_model`` (PyMC NUTS) on the visible
  split's trials, scored by the log posterior predictive of each hidden trial (as auto-psych's
  ``FittedModel.heldout_lpd``), summed, over all its draws (``heldout_lpd``) and over
  ``predictive_draws`` of them thinned as the harness's ``numpyro_nuts`` thins (``heldout_lpd_thinned``);
  their Monte Carlo SEs; the hidden groups; the fit's settings and convergence problems. The
  test compares the harness with the all-draw score and reports the thinned one, which shows the
  Monte Carlo spread of a 200-draw score.

PyMC fits are cached in ``data/parity/fit_cache/``, so a rerun does not refit.

The quantile-to-parameter maps below restate the ports' (Beta(2, 2) inverse CDF, LogNormal upper
tail, Gamma inverse CDFs normalised); ``tests/test_number_game_parity.py`` checks that both sides
agree.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
import math
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from pyprojroot import here
from scipy.special import gammaincinv, logsumexp, ndtri

SEEDS = ("bigelow_piantadosi_independent", "bigelow_piantadosi_mixture", "tenenbaum_rules_similarity")
PORTS = here("examples/number_game/seeds/predictive")


@dataclass
class Args:
    source_repo: Path = Path.home() / "Documents" / "auto-psych"
    data: Path = here("examples/number_game/data/numbergame_data.csv")
    split: Path = here("examples/number_game/runs/number_game/split.json")
    """The harness run's split (group -> visible | hidden | lockbox)."""
    out: Path = here("examples/number_game/data/parity")
    layers: tuple[int, ...] = (1, 2)
    seeds: tuple[str, ...] = SEEDS
    predictive_draws: int = 200
    """The harness's numpyro_nuts predictive draws (``DEFAULT_PREDICTIVE_DRAWS``)."""
    n_random_params: int = 2
    """Layer 1 checks the all-0.5 vector and this many uniform draws in (0.02, 0.98), ..."""
    extreme_quantiles: tuple[float, ...] = (1e-6, 1e-4, 1 - 1e-4)
    """... a vector at each of these, and ``n_random_params`` vectors whose entries are each one of
    them at random: the posteriors sit at extreme quantiles (q_sigma near 4e-5, weights near 0)."""
    fit: dict = field(default_factory=lambda: {"method": "warm_start_nuts", "tune": 1000, "draws": 1000,
                                               "chains": 4, "cores": 4, "target_accept": 0.9,
                                               "random_seed": 20261210})


def rows_of(data: Path) -> list[dict[str, str]]:
    """The raw file as auto-psych's responses rows, in file order."""
    raw = pd.read_csv(data, usecols=["set", "id", "rating", "target", "trial"])
    number_set = raw["set"].map(lambda s: ",".join(str(int(x)) for x in str(s).split("_")))
    return [{"number_set": s, "target": str(t), "participant_id": str(i), "trial_index": str(k), "rating": str(r)}
            for s, t, i, k, r in zip(number_set, raw["target"], raw["id"], raw["trial"], raw["rating"])]


def port_param_names(seed: str) -> list[str]:
    tree = ast.parse((PORTS / f"{seed}.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "PARAMS" for t in node.targets):
            return [k.value for k in node.value.keys]
    raise ValueError(f"{seed}: no PARAMS")


def beta22(q):
    return 0.5 + np.sin(np.arcsin(2 * q - 1) / 3)


def constrained(seed: str, q: dict[str, float]) -> dict[str, np.ndarray]:
    """The PyMC model's free variables at the port's quantiles ``q``."""
    if seed == "bigelow_piantadosi_mixture":
        return {"lambda_0": beta22(q["q_lambda_0"])}
    if seed == "tenenbaum_rules_similarity":
        return {"lambda_rules": beta22(q["q_lambda"]), "sigma": 10 * np.exp(-0.75 * ndtri(q["q_sigma"]))}
    # The port's concepts after q_lambda_0 are the source's set_weights, in order ("tens" is the
    # set {10, ..., 100} that "ends in 0" and "contains digit 0" share). zero_split moves no
    # prediction.
    names = [k for k in q if k != "q_lambda_0"]
    g = np.array([gammaincinv(4.0 if k == "q_tens" else 2.0, q[k]) for k in names])
    return {"lambda_0": beta22(q["q_lambda_0"]), "set_weights": g / g.sum(), "zero_split": np.float64(0.5)}


def load_source_model(seeds_dir: Path, seed: str):
    spec = importlib.util.spec_from_file_location(f"source_{seed}", seeds_dir / f"{seed}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pointwise_loglik(module, rows, values: dict[str, np.ndarray]) -> np.ndarray:
    import pymc as pm
    import pytensor.tensor as pt

    model = module.model
    with model:
        pm.set_data(module.prepare_observed(rows))
    fn = model.compile_fn(model.logp(vars=model.observed_RVs, sum=False)[0], inputs=model.value_vars,
                          on_unused_input="ignore")
    point = {}
    for rv in model.free_RVs:
        value_var, transform = model.rvs_to_values[rv], model.rvs_to_transforms.get(rv)
        value = np.asarray(values[rv.name], dtype="float64")
        point[value_var.name] = transform.forward(pt.as_tensor(value), *rv.owner.inputs).eval() if transform else value
    return np.asarray(fn(point), dtype="float64")


def layer1(args: Args, seeds_dir: Path, rows, sha: str) -> None:
    rng = np.random.default_rng(0)
    for seed in args.seeds:
        names = port_param_names(seed)
        extremes = np.array(args.extreme_quantiles)
        qs = np.vstack([np.full(len(names), 0.5), rng.uniform(0.02, 0.98, (args.n_random_params, len(names))),
                        np.repeat(extremes[:, None], len(names), axis=1),
                        rng.choice(extremes, (args.n_random_params, len(names)))])
        module = load_source_model(seeds_dir, seed)
        loglik = np.stack([pointwise_loglik(module, rows, constrained(seed, dict(zip(names, q)))) for q in qs])
        np.savez(args.out / f"layer1_{seed}.npz", q_names=np.array(names), q=qs, loglik=loglik, data_sha256=sha)
        print(f"layer 1 {seed}: {len(qs)} parameter vectors x {loglik.shape[1]} trials", flush=True)


def thinned(loglik: np.ndarray, s: int) -> np.ndarray:
    """``s`` of the (chains, draws, trials) draws, evenly spaced over the chain-major flattening,
    as the harness's ``numpyro_nuts`` keeps them; returned as (chains, s / chains, trials)."""
    flat = loglik.reshape(-1, loglik.shape[-1])
    keep = np.linspace(0, len(flat) - 1, s).astype(int)
    return flat[keep].reshape(loglik.shape[0], -1, loglik.shape[-1])


def lpd_sum(loglik: np.ndarray) -> float:
    flat = loglik.reshape(-1, loglik.shape[-1])
    return float(np.sum(logsumexp(flat, axis=0) - math.log(len(flat))))


def mcse_of_lpd(loglik: np.ndarray) -> float:
    """``loglik`` is (chains, draws, trials); the delta-method SE of the summed lpd (see the test)."""
    import arviz as az

    flat = loglik.reshape(-1, loglik.shape[-1])
    lpd = logsumexp(flat, axis=0) - math.log(len(flat))
    z = np.exp(loglik - lpd).sum(axis=-1)  # (chains, draws)
    ess = float(az.ess(z[None] if z.ndim == 1 else z))
    return float(np.std(z, ddof=1) / math.sqrt(min(ess, z.size)))


def layer2(args: Args, seeds_dir: Path, rows, sha: str) -> None:
    import pymc as pm
    from src.models.data_binding import make_stim_data
    from src.models.pymc_inference import convergence_problems_of, fit_model

    groups = json.loads(args.split.read_text())["groups"]
    visible = [r for r in rows if groups[r["number_set"]] == "visible"]
    hidden = [r for r in rows if groups[r["number_set"]] == "hidden"]
    with tempfile.TemporaryDirectory(prefix="ng_parity_") as tmp:
        responses = Path(tmp) / "visible.csv"
        with responses.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(visible[0]))
            writer.writeheader()
            writer.writerows(visible)
        for seed in args.seeds:
            fitted = fit_model(seed, seeds_dir, responses, cache_dir=args.out / "fit_cache", **args.fit)
            observed = fitted.model.observed_RVs[0].name
            stim = make_stim_data(fitted.model, hidden)
            with fitted.model:
                pm.set_data(stim)
                ll = pm.compute_log_likelihood(fitted.idata, var_names=[observed], extend_inferencedata=False,
                                               progressbar=False)
            loglik = np.asarray(ll[observed].values, dtype="float64")  # (chains, draws, trials)
            lpd = float(np.sum(fitted.heldout_lpd(stim)))  # auto-psych's own score
            assert math.isclose(lpd, lpd_sum(loglik), abs_tol=1e-6)
            few = thinned(loglik, args.predictive_draws)
            record = {"seed": seed, "data_sha256": sha, "heldout_lpd": lpd, "mcse": mcse_of_lpd(loglik),
                      "predictive_draws": args.predictive_draws, "heldout_lpd_thinned": lpd_sum(few),
                      "mcse_thinned": mcse_of_lpd(few),
                      "n_visible_trials": len(visible), "n_hidden_trials": len(hidden),
                      "hidden_groups": sorted(g for g, s in groups.items() if s == "hidden"),
                      "fit_settings": args.fit, "convergence_problems": convergence_problems_of(fitted)}
            (args.out / f"layer2_{seed}.json").write_text(json.dumps(record, indent=1))
            print(f"layer 2 {seed}: held-out lpd {lpd:.3f} (MCSE {record['mcse']:.3f}); "
                  f"from {args.predictive_draws} draws {record['heldout_lpd_thinned']:.3f} "
                  f"(MCSE {record['mcse_thinned']:.3f}); "
                  f"problems: {record['convergence_problems']}", flush=True)


def main(args: Args) -> None:
    sys.path.insert(0, str(args.source_repo))
    seeds_dir = args.source_repo / "src" / "pipelines" / "outer_loop" / "projects" / "number_game" / "seed_models"
    args.out.mkdir(parents=True, exist_ok=True)
    sha = hashlib.sha256(args.data.read_bytes()).hexdigest()
    rows = rows_of(args.data)
    if 1 in args.layers:
        layer1(args, seeds_dir, rows, sha)
    if 2 in args.layers:
        layer2(args, seeds_dir, rows, sha)


if __name__ == "__main__":
    main(tyro.cli(Args))

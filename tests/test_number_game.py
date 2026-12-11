"""The number game example (``examples/number_game``): its task, seeds and synthetic fixture.

The real data (Bigelow & Piantadosi 2016) are not in the repository; these tests use the
synthetic fixture, pointed at with ``NUMBER_GAME_DATA``. Parity with auto-psych's PyMC seeds on
the real data is in ``test_number_game_parity.py``.
"""

import importlib.util
import sys
from dataclasses import replace

import numpy as np
import pytest
from pyprojroot import here
from scipy import stats

from auto_psych_harness.config import load_config
from auto_psych_harness.contracts import get_contract
from auto_psych_harness.contracts.predictive import load_module
from auto_psych_harness.families import get_family
from auto_psych_harness.ledger import Ledger
from auto_psych_harness.loop import run
from auto_psych_harness.records import read_json
from auto_psych_harness.task import load_task, model_data

EXAMPLE = here("examples/number_game")
SYNTHETIC = EXAMPLE / "synthetic" / "numbergame_data.csv"
SEEDS = ("bigelow_piantadosi_independent", "bigelow_piantadosi_mixture", "tenenbaum_rules_similarity")


@pytest.fixture
def synthetic(monkeypatch):
    monkeypatch.setenv("NUMBER_GAME_DATA", str(SYNTHETIC))


def task():
    return load_task(EXAMPLE / "task.py")


def test_the_task_reads_the_raw_dataset_format_grouped_by_example_set(synthetic):
    t = task()
    df = t.load_data()
    assert (t.group_column, t.response_column, t.family, t.order_column) == ("number_set", "rating", "bernoulli", None)
    assert list(df.columns) == ["number_set", "target", "participant_id", "trial_index", "rating"]
    # "16_ 8" in the raw file is "16,8" here, in the order shown.
    assert all(all(x.isdigit() for x in s.split(",")) for s in df["number_set"])
    assert df["target"].between(1, 100).all() and set(df["rating"].unique()) <= {0, 1}
    assert t.description().strip() and len(t.lenses) == 11


def test_missing_data_names_the_variable_that_points_at_it(monkeypatch, tmp_path):
    monkeypatch.setenv("NUMBER_GAME_DATA", str(tmp_path / "absent.csv"))
    with pytest.raises(FileNotFoundError, match="NUMBER_GAME_DATA"):
        task().load_data()


def test_without_the_variable_the_data_is_read_from_the_ignored_data_dir(monkeypatch):
    monkeypatch.delenv("NUMBER_GAME_DATA", raising=False)
    assert task().data_path() == EXAMPLE / "data" / "numbergame_data.csv"


def test_the_context_holds_the_set_and_target_and_not_the_response(synthetic):
    t = task()
    df = t.load_data()
    ctx = t.context(df.drop(columns="rating"), df)
    assert set(ctx) == {"number_set", "target"}
    assert list(ctx["number_set"]) == list(df["number_set"]) and ctx["target"].dtype.kind == "i"


def test_the_three_literature_seeds_pass_the_predictive_contract(synthetic):
    t = task()
    data = model_data(t, t.load_data())
    seeds = t.seed_models("predictive")
    assert sorted(seeds) == list(SEEDS)
    for path in seeds.values():
        get_contract("predictive").validate(path, data, get_family("bernoulli"))
    assert t.seed_models("pymc_full") == {}


def _seed(name):
    return load_module(EXAMPLE / "seeds" / "predictive" / f"{name}.py")[0]


def test_seed_parameters_are_prior_quantiles_of_the_pymc_priors():
    """The harness's uniform prior on each quantile gives exactly the source's priors (in
    float64, as the JAX fitters predict)."""
    import jax

    q = np.linspace(0.005, 0.995, 41)
    with jax.enable_x64():
        for name in SEEDS:
            np.testing.assert_allclose(np.asarray(_seed(name).beta22_quantile(q)), stats.beta(2, 2).ppf(q),
                                       atol=1e-9)
        tenenbaum = _seed("tenenbaum_rules_similarity")
        # sigma ~ LogNormal(log 10, 0.75); q_sigma is its upper-tail quantile, so large sigma has small q.
        np.testing.assert_allclose(np.asarray(tenenbaum.sigma_quantile(q)),
                                   stats.lognorm(s=0.75, scale=10).isf(q), rtol=1e-12)
    independent = _seed("bigelow_piantadosi_independent")
    assert len(independent.NAMES) == 44 and len(set(independent.NAMES)) == 44
    assert list(independent.PARAMS) == ["q_lambda_0"] + [f"q_{n}" for n in independent.NAMES]
    shapes = dict(zip(independent.NAMES, independent.WEIGHT_SHAPE))
    assert shapes.pop("tens") == 4.0 and set(shapes.values()) == {2.0}


def test_the_synthetic_fixture_is_reproduced_by_its_generator(tmp_path):
    spec = importlib.util.spec_from_file_location("ng_generate", EXAMPLE / "data_gen" / "generate_synthetic.py")
    generator = importlib.util.module_from_spec(spec)
    sys.modules["ng_generate"] = generator
    spec.loader.exec_module(generator)
    out = tmp_path / "synthetic.csv"
    generator.main(generator.Args(out=out))
    assert out.read_bytes() == SYNTHETIC.read_bytes()


@pytest.mark.slow  # runs git
def test_the_data_location_is_ignored_by_git():
    import subprocess

    ignored = subprocess.run(["git", "check-ignore", "-q", str(EXAMPLE / "data" / "numbergame_data.csv")],
                             cwd=here(), check=False)
    assert ignored.returncode == 0


@pytest.mark.slow
def test_the_example_runs_end_to_end_with_stub_agents(synthetic, tmp_path):
    cfg = replace(load_config(EXAMPLE / "config.yaml"), run_dir=tmp_path / "run")
    assert cfg.fitter.name == "numpyro_nuts"
    summary = run(cfg)
    seeds = {f"seed__{name}" for name in SEEDS}
    ranked = {row["entry_id"] for row in summary["ranking"]}
    assert seeds <= ranked and "round_001__slot_0" in ranked
    ledger = {e["call_id"]: e for e in Ledger(cfg.run_dir / "ledger.jsonl").entries()}
    assert ledger["round_001/slot_0"]["outcome"] == "admitted"
    assert ledger["round_001/slot_1"]["outcome"] == "rejected"
    lockbox = read_json(cfg.run_dir / "final" / "lockbox.json")
    assert all(np.isfinite(v["score"]) for v in lockbox["scores"].values())

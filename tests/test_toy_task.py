import numpy as np
from pyprojroot import here

from auto_psych_harness.contracts import get_contract
from auto_psych_harness.data import ModelData
from auto_psych_harness.families import get_family
from auto_psych_harness.task import load_task

TOY = here("examples/toy_binary")


def toy():
    return load_task(TOY / "task.py")


def test_the_toy_task_loads_a_table_grouped_by_stimulus():
    task = toy()
    df = task.load_data()
    assert task.group_column == "stimulus" and task.response_column == "choice"
    assert task.family == "bernoulli"
    assert df["stimulus"].nunique() == 40 and len(df) == 1000
    assert set(df["choice"].unique()) <= {0, 1}
    assert task.description().strip()
    assert len(task.lenses) >= 1


def test_the_context_holds_features_and_not_the_response():
    task = toy()
    ctx = task.context(task.load_data(), task.load_data())
    assert set(ctx) == {"x", "z"}
    assert all(len(v) == 1000 for v in ctx.values())


def test_seed_models_pass_the_predictive_contract():
    task = toy()
    df = task.load_data()
    data = ModelData(task.context(df, df), df["choice"].to_numpy(), df["stimulus"].astype(str).to_numpy())
    seeds = task.seed_models("predictive")
    assert set(seeds) == {"bias", "logistic_x"}
    for path in seeds.values():
        get_contract("predictive").validate(path, data, get_family("bernoulli"))
    assert task.seed_models("pymc_full") == {}


def test_simulate_keeps_the_design_and_redraws_responses():
    task = toy()
    df = task.load_data()
    data = ModelData(task.context(df, df), df["choice"].to_numpy(), df["stimulus"].astype(str).to_numpy())
    model = get_contract("predictive").validate(task.seed_models("predictive")["logistic_x"], data,
                                                get_family("bernoulli"))
    sim = task.simulate(model, {"beta": 1.0}, np.random.default_rng(0))
    assert sim.drop(columns="choice").equals(df.drop(columns="choice"))
    assert not sim["choice"].equals(df["choice"])

"""The ``sequential_step`` contract, exercised on the Game-of-24 synthetic fixture."""

import ast
import textwrap

import numpy as np
import pytest
from pyprojroot import here

from auto_psych_harness.config import load_config
from auto_psych_harness.contracts import CONTRACTS, get_contract
from auto_psych_harness.contracts.sequential_step import SequentialStepContract, canonicalize_params
from auto_psych_harness.errors import ContractViolation
from auto_psych_harness.families import get_family
from auto_psych_harness.fitting import get_fitter
from auto_psych_harness.task import load_task, model_data, reveal_steps

pytest.importorskip("jax")

EXAMPLE = here("examples/game_of_24")
SEEDS = EXAMPLE / "seeds" / "sequential_step"


@pytest.fixture(scope="module")
def synthetic():
    """The synthetic task's rows, split by problem: the visible ``ModelData`` and held-out rows."""
    task = load_task(EXAMPLE / "task_synthetic.py")
    df = task.load_data()
    problems = sorted(df["problem"].unique())
    held = df["problem"].isin(problems[::4])
    return task, model_data(task, df[~held].reset_index(drop=True)), df[held].reset_index(drop=True)


def family():
    return get_family("sequential_step")


def test_registered_with_the_screened_fitter_only():
    contract = get_contract("sequential_step")
    assert CONTRACTS["sequential_step"] is SequentialStepContract
    assert contract.fitters == ("jax_mle_screened",)
    assert contract.model_filename == "model.py"
    assert "0.01" in contract.prompt_fragment(family())


def test_the_synthetic_config_loads_and_refuses_another_fitter(tmp_path):
    cfg = load_config(EXAMPLE / "config_synthetic.yaml")
    assert cfg.contract == "sequential_step" and cfg.fitter.name == "jax_mle_screened"
    text = (EXAMPLE / "config_synthetic.yaml").read_text().replace(
        "fitter: {name: jax_mle_screened, starts_per_dim: 2, max_starts: 4, polished: 1}", "fitter: {name: jax_mle}"
    ).replace("task: task_synthetic.py", f"task: {EXAMPLE / 'task_synthetic.py'}").replace(
        "proposals/", f"{EXAMPLE / 'proposals'}/")
    bad = tmp_path / "config.yaml"
    bad.write_text(text)
    with pytest.raises(ValueError, match="cannot fit"):
        load_config(bad)


def test_declared_params_come_from_the_param_names_literal():
    contract = get_contract("sequential_step")
    tree = ast.parse('PARAM_NAMES = ["a", "b"]\nPARAM_NAMES = ["beta"]\n')
    assert contract.declared_params(tree, "model.py") == ("beta",)
    for source in ("X = 1\n", "PARAM_NAMES = list('ab')\n", "PARAM_NAMES = [1]\n"):
        with pytest.raises(ContractViolation, match="PARAM_NAMES"):
            contract.declared_params(ast.parse(source), "model.py")


def test_canonical_parameters_are_clipped_and_ints_rounded():
    assert canonicalize_params([5.0, 2.6, -1.0], [(0, 4), (1, 4), (0.5, 2.0)], ["float", "int", "float"]) \
        == [4.0, 3.0, 0.5]


GOOD = '''
"""Uniform."""
import jax.numpy as jnp
PARAM_NAMES = ["a"]
PARAM_BOUNDS = [(0.0, 1.0)]
PARAM_TYPES = ["float"]
INITIAL_PARAMS = [0.5]


def step_prob(step, values, params, tables):
    return jnp.zeros(())
'''


@pytest.mark.parametrize("change, message", [
    (("def step_prob", "def other"), "step_prob"),
    (('INITIAL_PARAMS = [0.5]', 'INITIAL_PARAMS = []'), "equal lengths"),
    (('INITIAL_PARAMS = [0.5]', 'INITIAL_PARAMS = [3.0]'), "within"),
    (('PARAM_TYPES = ["float"]', 'PARAM_TYPES = ["int"]\nPARAM_BOUNDS = [(0.0, 1.5)]'), "integers"),
    (('PARAM_TYPES = ["float"]', 'PARAM_TYPES = ["float"]\ndef carry_init(params, n):\n    return 0'), "both"),
    (('PARAM_TYPES = ["float"]', 'PARAM_TYPES = ["float"]\nSEARCH_SPACING = {"a": "log"}'), "positive"),
    (('"""Uniform."""', ''), "docstring"),
])
def test_load_enforces_think_alouds_module_rules(write_model, change, message):
    path = write_model(GOOD.replace(*change))
    with pytest.raises(ContractViolation, match=message):
        get_contract("sequential_step").load(path, family())


def test_load_needs_the_sequential_step_family(write_model):
    with pytest.raises(ValueError, match="sequential_step family"):
        get_contract("sequential_step").load(write_model(GOOD), get_family("sequential_action"))


def test_validate_rejects_a_model_whose_probabilities_do_not_sum_to_one(write_model, synthetic):
    _, visible, _ = synthetic
    path = write_model(GOOD.replace("jnp.zeros(())", "jnp.ones(())"))
    with pytest.raises(ContractViolation, match="sum to 1 or to 0"):
        get_contract("sequential_step").validate(path, visible, family())


def test_validate_rejects_a_model_that_indexes_out_of_range(write_model, synthetic):
    _, visible, _ = synthetic
    source = GOOD.replace("jnp.zeros(())", '0.0 * tables["n_numbers"][step["position"] + 100000]')
    with pytest.raises(ContractViolation, match="failed a check"):
        get_contract("sequential_step").validate(write_model(source), visible, family())


def _visible_and_objective(name, synthetic):
    _, visible, _ = synthetic
    model = get_contract("sequential_step").validate(SEEDS / f"{name}.py", visible, family())
    params = dict(zip(model.param_names, model.canonicalize(model.module.INITIAL_PARAMS)))
    return model, visible, params


@pytest.mark.slow
@pytest.mark.parametrize("name", ["best_first", "value_tree_search", "capacity_limited", "bfs"])
def test_predicted_distributions_score_the_steps_as_the_fitting_objective_does(name, synthetic):
    """Plain, latent, carried-state and integer seeds: the candidate distributions the harness
    scores give every visible step the probability the observed-step objective gives it."""
    model, visible, params = _visible_and_objective(name, synthetic)
    fam = family()
    sizes = fam.prediction_sizes(visible.context, len(visible))
    prediction = fam.check_prediction(model.predict(params, visible.context, len(visible)), sizes)
    pointwise = fam.log_prob(visible.y, prediction, sizes, {})
    per_trace = model.objective(visible).per_trace(list(params.values()))
    np.testing.assert_allclose(pointwise.sum(), per_trace.sum(), rtol=0, atol=1e-9)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["best_first", "value_tree_search", "capacity_limited"])
def test_held_out_steps_get_the_prediction_the_whole_trace_gives(name, synthetic):
    """A held-out step, revealed after its trace's earlier steps only, gets the distribution it
    gets when the context knows the whole trace (the filter state before the step)."""
    task, _, held = synthetic
    model, _, params = _visible_and_objective(name, synthetic)
    whole = model_data(task, held)
    expected = model.predict(params, whole.context, len(whole))
    sizes = np.asarray(whole.context["n_options"])
    starts = np.concatenate([[0], np.cumsum(sizes)])
    for step in reveal_steps(task, held):
        got = model.predict(params, step.context, step.n)
        want = np.concatenate([expected[starts[i]:starts[i + 1]] for i in step.index])
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-12)


def test_check_model_fits_a_few_groups_and_reports(synthetic, write_model):
    _, visible, _ = synthetic
    path = write_model((EXAMPLE / "proposals" / "uniform.py").read_text())
    report = get_contract("sequential_step").check_model(path, visible, family(), get_fitter("jax_mle_screened"))
    assert report.startswith("check-model passed: model.py")
    assert "of the visible groups" in report


def test_a_broken_model_fails_with_its_own_error(synthetic, write_model):
    _, visible, _ = synthetic
    path = write_model(textwrap.dedent((EXAMPLE / "proposals" / "broken.py").read_text()))
    with pytest.raises(KeyError, match="largest_number"):
        get_contract("sequential_step").validate(path, visible, family())


def test_load_rejects_an_integer_grid_over_the_fitters_cap(write_model):
    from auto_psych_harness.fitting import MAX_INT_COMBINATIONS

    source = GOOD.replace('PARAM_NAMES = ["a"]', 'PARAM_NAMES = ["a", "b"]').replace(
        'PARAM_BOUNDS = [(0.0, 1.0)]', f'PARAM_BOUNDS = [(0, {MAX_INT_COMBINATIONS}), (0, 1)]').replace(
        'PARAM_TYPES = ["float"]', 'PARAM_TYPES = ["int", "int"]').replace(
        'INITIAL_PARAMS = [0.5]', 'INITIAL_PARAMS = [0, 0]')
    with pytest.raises(ContractViolation, match="integer"):
        get_contract("sequential_step").load(write_model(source), family())


@pytest.mark.slow
def test_a_seed_fits_identically_twice_with_the_same_seed(synthetic):
    _, visible, _ = synthetic
    model = get_contract("sequential_step").validate(SEEDS / "dfs.py", visible, family())
    fitter = get_fitter("jax_mle_screened", starts_per_dim=2, max_starts=4)
    assert fitter.fit(model, visible, seed=3) == fitter.fit(model, visible, seed=3)

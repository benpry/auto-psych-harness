import json

import pytest
import yaml
from pyprojroot import here

from auto_psych_harness.config import load_config
from auto_psych_harness.contracts import CONTRACTS, get_contract

BASE = {
    "schema_version": 1,
    "label": "exploratory",
    "run_dir": "runs/r",
    "task": "task.py",
    "contract": "predictive",
    "fitter": {"name": "mle", "n_starts": 3},
    "agent": {"backend": "stub", "options": {"proposals": {"round_001/slot_0": "proposals/a.py"}}},
    "rounds": 2,
    "slots": 3,
}


def write(tmp_path, **changes):
    raw = {**BASE, **changes}
    raw = {k: v for k, v in raw.items() if v is not None}
    path = tmp_path / "cfg" / "config.yaml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(raw))
    return path


def test_paths_resolve_against_the_config_directory(tmp_path):
    cfg = load_config(write(tmp_path))
    root = (tmp_path / "cfg").resolve()
    assert cfg.run_dir == root / "runs/r"
    assert cfg.task == root / "task.py"
    assert cfg.agent.options["proposals"]["round_001/slot_0"] == root / "proposals/a.py"


def test_defaults_and_options(tmp_path):
    cfg = load_config(write(tmp_path))
    assert cfg.fitter.name == "mle" and cfg.fitter.options == {"n_starts": 3}
    assert (cfg.split.visible, cfg.split.hidden, cfg.split.lockbox) == (0.6, 0.2, 0.2)
    assert cfg.split.lockbox_seed == 0
    assert cfg.duplicate_tolerance == 1e-3
    assert cfg.agent.timeout_s > 0


def test_the_hash_ignores_where_the_config_lives(tmp_path):
    (tmp_path / "x").mkdir()
    (tmp_path / "y").mkdir()
    a = load_config(write(tmp_path / "x"))
    b = load_config(write(tmp_path / "y"))
    assert a.config_hash == b.config_hash
    c = load_config(write(tmp_path, rounds=3))
    assert c.config_hash != a.config_hash


def test_the_hash_ignores_comments_and_formatting(tmp_path):
    path = write(tmp_path)
    plain = load_config(path).config_hash
    path.write_text("# a comment\n" + path.read_text())
    assert load_config(path).config_hash == plain


def test_the_resolved_config_serializes_to_plain_json(tmp_path):
    record = load_config(write(tmp_path)).to_record()
    assert record["run_dir"] == str((tmp_path / "cfg/runs/r").resolve())
    assert record["agent"]["options"]["proposals"]["round_001/slot_0"].endswith("proposals/a.py")
    assert "config_hash" not in record


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"label": "maybe"}, "label"),
        ({"fitter": {"name": "nuts"}}, "fitter"),
        ({"contract": "pymc_full"}, "contract"),
        ({"schema_version": 2}, "schema_version"),
        ({"surprise": 1}, "surprise"),
        ({"slots": 0}, "slots"),
        ({"rounds": True}, "rounds"),
        ({"slots": True}, "slots"),
        ({"sandbox": "yes"}, "sandbox"),
        ({"budget_usd": True}, "budget_usd"),
        ({"budget_usd": 0}, "budget_usd"),
        ({"budget_usd": -5.0}, "budget_usd"),
        ({"budget_usd": float("inf")}, "budget_usd"),
        ({"allow_agent_network_on_macos": "yes"}, "allow_agent_network_on_macos"),
        ({"max_call_usd": 0}, "max_call_usd"),
        ({"max_call_usd": True}, "max_call_usd"),
        ({"max_call_usd": float("nan")}, "max_call_usd"),
        ({"prices": ["m"]}, "prices"),
        ({"prices": {"m": {"input_per_m": 1.0}}}, "output_per_m"),
        ({"prices": {"m": {"input_per_m": 1.0, "output_per_m": 2.0, "surprise": 1}}}, "surprise"),
        ({"prices": {"m": {"input_per_m": -1.0, "output_per_m": 2.0}}}, "input_per_m"),
        ({"prices": {"m": {"input_per_m": True, "output_per_m": 2.0}}}, "input_per_m"),
    ],
)
def test_invalid_configs_are_refused(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, **changes))


@pytest.mark.parametrize("content", ["", "- a\n- b\n", "just a string\n"])
def test_non_dict_yaml_raises_value_error(tmp_path, content):
    path = tmp_path / "bad.yaml"
    path.write_text(content)
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


@pytest.mark.parametrize("missing", ["run_dir", "task", "contract", "agent", "rounds", "slots"])
def test_missing_required_keys_raise_value_error(tmp_path, missing):
    raw = {k: v for k, v in BASE.items() if k != missing}
    path = tmp_path / "missing.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=missing):
        load_config(path)


def test_missing_agent_backend_raises_value_error(tmp_path):
    path = write(tmp_path, agent={"model": "x"})
    with pytest.raises(ValueError, match="backend"):
        load_config(path)


def test_budget_usd_and_sandbox_defaults_and_overrides(tmp_path):
    default_cfg = load_config(write(tmp_path))
    assert default_cfg.budget_usd is None
    assert default_cfg.sandbox is True
    custom_cfg = load_config(write(tmp_path, budget_usd=12.5, sandbox=False))
    assert custom_cfg.budget_usd == 12.5
    assert custom_cfg.sandbox is False


def test_malformed_yaml_raises_value_error(tmp_path):
    path = tmp_path / "broken.yaml"
    path.write_text("schema_version: 1\nagent: [unclosed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML"):
        load_config(path)


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"contract": ["predictive"]}, "contract"),
        ({"label": ["exploratory"]}, "label"),
        ({"fitter": {"name": ["mle"]}}, "fitter"),
        ({"agent": {"backend": ["stub"]}}, "backend"),
    ],
)
def test_unhashable_fields_raise_value_error(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, **changes))


def test_agent_network_opt_in_and_prices_defaults_and_overrides(tmp_path):
    default_cfg = load_config(write(tmp_path))
    assert default_cfg.allow_agent_network_on_macos is False
    assert default_cfg.prices == {}
    price = {"input_per_m": 2, "output_per_m": 12.0, "cache_read_per_m": 0.5}
    cfg = load_config(write(tmp_path, allow_agent_network_on_macos=True, prices={"gemini-4-neon": price}))
    assert cfg.allow_agent_network_on_macos is True
    assert cfg.prices == {"gemini-4-neon": {"input_per_m": 2.0, "output_per_m": 12.0, "cache_read_per_m": 0.5}}
    assert cfg.to_record()["prices"] == cfg.prices


def test_api_billing_is_off_unless_the_agent_opts_in(tmp_path):
    assert load_config(write(tmp_path)).agent.allow_api_billing is False
    agent = {"backend": "codex", "model": "gpt-5", "allow_api_billing": True}
    assert load_config(write(tmp_path, agent=agent)).agent.allow_api_billing is True
    with pytest.raises(ValueError, match="allow_api_billing"):
        load_config(write(tmp_path, agent={**agent, "allow_api_billing": "yes"}))


def test_max_call_usd_default_and_override(tmp_path):
    assert load_config(write(tmp_path)).max_call_usd is None
    assert load_config(write(tmp_path, max_call_usd=2)).max_call_usd == 2.0


def test_existing_toy_config_preserves_config_hash_and_hash_split_defaults():
    cfg = load_config(here("examples/toy_binary/config.yaml"))
    assert cfg.config_hash == "7f99d770e48d492b5b120292bb05c84975cc9cdaa556a31905fc76203209eeaf"
    assert cfg.split.strategy == "hash"
    assert cfg.split.stratify_by is None
    assert (cfg.split.visible, cfg.split.hidden, cfg.split.lockbox) == (0.6, 0.2, 0.2)


def test_split_strategies_parse_and_serialize(tmp_path):
    hash_cfg = load_config(write(tmp_path, split={"strategy": "hash", "stratify_by": "cond", "seed": 7}))
    assert hash_cfg.split.strategy == "hash"
    assert hash_cfg.split.stratify_by == "cond"
    assert hash_cfg.split.seed == 7

    col_cfg = load_config(write(tmp_path, split={"strategy": "column", "column": "my_split"}))
    assert col_cfg.split.strategy == "column"
    assert col_cfg.split.column == "my_split"

    val_cfg = load_config(
        write(
            tmp_path,
            split={
                "strategy": "values",
                "by": "exp",
                "hidden_values": [2, "2b"],
                "lockbox_values": [3],
            },
        )
    )
    assert val_cfg.split.strategy == "values"
    assert val_cfg.split.by == "exp"
    assert val_cfg.split.hidden_values == ("2", "2b")
    assert val_cfg.split.lockbox_values == ("3",)
    assert val_cfg.split.visible_values is None

    val_explicit = load_config(
        write(
            tmp_path,
            split={
                "strategy": "values",
                "by": "exp",
                "visible_values": [1],
                "hidden_values": [2],
                "lockbox_values": [3],
            },
        )
    )
    assert val_explicit.split.visible_values == ("1",)
    record = val_explicit.to_record()
    assert record["split"]["visible_values"] == ["1"]
    assert json.loads(json.dumps(record)) == record


@pytest.mark.parametrize(
    "split_cfg, match",
    [
        ([], "split"),
        ("hash", "split"),
        (False, "split"),
        (123, "split"),
        ({"surprise": 1}, "surprise"),
        ({"strategy": "random"}, "strategy"),
        ({"strategy": ["hash"]}, "strategy"),
        ({"strategy": True}, "strategy"),
        ({"visible": True}, "visible"),
        ({"hidden": False}, "hidden"),
        ({"lockbox": True}, "lockbox"),
        ({"seed": True}, "seed"),
        ({"lockbox_seed": False}, "lockbox_seed"),
        ({"seed": 1.5}, "seed"),
        ({"visible": 0.0, "hidden": 0.5, "lockbox": 0.5}, "visible"),
        ({"visible": -0.1, "hidden": 0.6, "lockbox": 0.5}, "visible"),
        ({"visible": float("nan"), "hidden": 0.2, "lockbox": 0.2}, "visible"),
        ({"visible": float("inf"), "hidden": 0.2, "lockbox": 0.2}, "visible"),
        ({"visible": 0.5, "hidden": 0.2, "lockbox": 0.2}, "sum to 1"),
        ({"stratify_by": ""}, "stratify_by"),
        ({"stratify_by": 123}, "stratify_by"),
        ({"strategy": "hash", "column": "s"}, "column"),
        ({"strategy": "hash", "by": "exp"}, "by"),
        ({"strategy": "column"}, "column"),
        ({"strategy": "column", "column": ""}, "column"),
        ({"strategy": "column", "column": 1}, "column"),
        ({"strategy": "column", "column": "s", "visible": 0.6}, "visible"),
        ({"strategy": "column", "column": "s", "seed": 2}, "seed"),
        ({"strategy": "column", "column": "s", "by": "exp"}, "by"),
        ({"strategy": "values", "hidden_values": ["a"], "lockbox_values": ["b"]}, "by"),
        ({"strategy": "values", "by": "", "hidden_values": ["a"], "lockbox_values": ["b"]}, "by"),
        ({"strategy": "values", "by": "exp", "lockbox_values": ["b"]}, "hidden_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": ["a"]}, "lockbox_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": [], "lockbox_values": ["b"]}, "hidden_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": ["a"], "lockbox_values": []}, "lockbox_values"),
        ({"strategy": "values", "by": "exp", "visible_values": [], "hidden_values": ["a"], "lockbox_values": ["b"]}, "visible_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": "a", "lockbox_values": ["b"]}, "hidden_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": [True], "lockbox_values": ["b"]}, "hidden_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": [None], "lockbox_values": ["b"]}, "hidden_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": [{"a": 1}], "lockbox_values": ["b"]}, "hidden_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": [["a"]], "lockbox_values": ["b"]}, "hidden_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": [float("nan")], "lockbox_values": ["b"]}, "hidden_values"),
        ({"strategy": "values", "by": "exp", "hidden_values": [1], "lockbox_values": ["1"]}, "overlap"),
        ({"strategy": "values", "by": "exp", "visible_values": ["a"], "hidden_values": ["a"], "lockbox_values": ["b"]}, "overlap"),
        ({"strategy": "values", "by": "exp", "visible_values": ["b"], "hidden_values": ["a"], "lockbox_values": ["b"]}, "overlap"),
        ({"strategy": "values", "by": "exp", "hidden_values": ["a"], "lockbox_values": ["b"], "column": "s"}, "column"),
        ({"strategy": "values", "by": "exp", "hidden_values": ["a"], "lockbox_values": ["b"], "visible": 0.6}, "visible"),
    ],
)
def test_invalid_split_configs_are_refused(tmp_path, split_cfg, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, split=split_cfg))


class _ParameterizedContract:
    name = "parameterized"
    model_filename = "model.py"
    fitters = ("mle",)

    def __init__(self, prior_scale: float = 1.0) -> None:
        if isinstance(prior_scale, bool) or not isinstance(prior_scale, (int, float)) or prior_scale <= 0:
            raise ValueError("prior_scale must be a positive number")
        self.prior_scale = float(prior_scale)


def test_get_contract_accepts_options_and_rejects_unknown_options(monkeypatch):
    assert get_contract("predictive").name == "predictive"
    with pytest.raises(TypeError):
        get_contract("predictive", surprise=1)

    monkeypatch.setitem(CONTRACTS, "parameterized", _ParameterizedContract)
    c = get_contract("parameterized", prior_scale=2.5)
    assert c.prior_scale == 2.5
    with pytest.raises(TypeError):
        get_contract("parameterized", unknown=1)
    with pytest.raises(ValueError, match="prior_scale"):
        get_contract("parameterized", prior_scale=-1)


def test_contract_string_and_mapping_with_options(tmp_path, monkeypatch):
    plain = load_config(write(tmp_path))
    assert plain.contract == "predictive"
    assert plain.contract_options == {}

    mapped = load_config(write(tmp_path, contract={"name": "predictive"}))
    assert mapped.contract == "predictive"
    assert mapped.contract_options == {}

    monkeypatch.setitem(CONTRACTS, "parameterized", _ParameterizedContract)
    with_opts = load_config(write(tmp_path, contract={"name": "parameterized", "prior_scale": 2.5}))
    assert with_opts.contract == "parameterized"
    assert with_opts.contract_options == {"prior_scale": 2.5}
    assert with_opts.to_record()["contract_options"] == {"prior_scale": 2.5}


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"contract": {}}, "contract"),
        ({"contract": {"name": ""}}, "contract"),
        ({"contract": {"name": 123}}, "contract"),
        ({"contract": {"name": "unknown"}}, "contract"),
        ({"contract": {"name": "predictive", "surprise": 1}}, "contract"),
        ({"fitter": {"name": "mle", "n_start": 4}}, "fitter"),
        ({"fitter": {"name": "mle", "n_starts": 0}}, "n_starts"),
        ({"fitter": {"name": "mle", "n_starts": True}}, "n_starts"),
        ({"fitter": {"name": "mle", "maxiter": 0}}, "maxiter"),
        ({"fitter": {"name": "mle", "maxiter": False}}, "maxiter"),
        ({"fitter": {"name": "jax_mle", "bogus": 1}}, "fitter"),
        ({"fitter": {"name": "jax_mle", "n_starts": -1}}, "n_starts"),
        ({"fitter": {"name": "jax_mle", "maxiter": True}}, "maxiter"),
        ({"fitter": {"name": "numpyro_nuts", "bogus": 1}}, "fitter"),
        ({"fitter": {"name": "numpyro_nuts", "num_warmup": 0}}, "num_warmup"),
        ({"fitter": {"name": "numpyro_nuts", "num_warmup": True}}, "num_warmup"),
        ({"fitter": {"name": "numpyro_nuts", "num_samples": 0}}, "num_samples"),
        ({"fitter": {"name": "numpyro_nuts", "num_samples": -2, "num_chains": -2}}, "num_samples"),
        ({"fitter": {"name": "numpyro_nuts", "num_chains": 0}}, "num_chains"),
        ({"fitter": {"name": "numpyro_nuts", "num_chains": True}}, "num_chains"),
        ({"fitter": {"name": "numpyro_nuts", "target_accept_prob": 0.0}}, "target_accept_prob"),
        ({"fitter": {"name": "numpyro_nuts", "target_accept_prob": 1.0}}, "target_accept_prob"),
        ({"fitter": {"name": "numpyro_nuts", "target_accept_prob": float("nan")}}, "target_accept_prob"),
        ({"fitter": {"name": "numpyro_nuts", "target_accept_prob": True}}, "target_accept_prob"),
        ({"fitter": {"name": "numpyro_nuts", "predictive_draws": True}}, "predictive_draws"),
        ({"fitter": {"name": "numpyro_nuts", "num_samples": 10, "num_chains": 2, "predictive_draws": 100}}, "fitter"),
        ({"duplicate_tolerance": -0.01}, "duplicate_tolerance"),
        ({"duplicate_tolerance": True}, "duplicate_tolerance"),
        ({"duplicate_tolerance": False}, "duplicate_tolerance"),
        ({"duplicate_tolerance": float("nan")}, "duplicate_tolerance"),
        ({"duplicate_tolerance": float("inf")}, "duplicate_tolerance"),
        ({"duplicate_tolerance": "0.001"}, "duplicate_tolerance"),
        ({"model_timeout_s": 0}, "model_timeout_s"),
        ({"model_timeout_s": -1}, "model_timeout_s"),
        ({"model_timeout_s": True}, "model_timeout_s"),
        ({"model_timeout_s": float("nan")}, "model_timeout_s"),
        ({"model_timeout_s": float("inf")}, "model_timeout_s"),
        ({"model_timeout_s": "60"}, "model_timeout_s"),
        ({"agent": {"backend": "stub", "timeout_s": 0}}, "timeout_s"),
        ({"agent": {"backend": "stub", "timeout_s": -5}}, "timeout_s"),
        ({"agent": {"backend": "stub", "timeout_s": True}}, "timeout_s"),
        ({"agent": {"backend": "stub", "timeout_s": float("nan")}}, "timeout_s"),
        ({"agent": {"backend": "stub", "timeout_s": float("inf")}}, "timeout_s"),
        ({"agent": {"backend": "stub", "timeout_s": "60"}}, "timeout_s"),
        ({"agent": {"backend": "stub", "timeout_s": None}}, "timeout_s"),
        ({"agent": {"backend": "stub", "surprise": 1}}, "surprise"),
    ],
)
def test_eager_fitter_contract_and_scalar_validation(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, **changes))


def test_contract_option_value_error_raised_eagerly(tmp_path, monkeypatch):
    monkeypatch.setitem(CONTRACTS, "parameterized", _ParameterizedContract)
    with pytest.raises(ValueError, match="prior_scale"):
        load_config(write(tmp_path, contract={"name": "parameterized", "prior_scale": -1}))
    with pytest.raises(ValueError, match="contract"):
        load_config(write(tmp_path, contract={"name": "parameterized", "unknown": 1}))


def test_valid_fitter_options_and_zero_duplicate_tolerance(tmp_path):
    cfg = load_config(
        write(
            tmp_path,
            fitter={"name": "numpyro_nuts", "num_samples": 10, "num_chains": 2, "predictive_draws": 10},
            duplicate_tolerance=0,
            model_timeout_s=30.5,
            agent={"backend": "stub", "timeout_s": 45},
        )
    )
    assert cfg.fitter.name == "numpyro_nuts"
    assert cfg.duplicate_tolerance == 0.0
    assert cfg.model_timeout_s == 30.5
    assert cfg.agent.timeout_s == 45.0


@pytest.mark.parametrize("key", ["duplicate_tolerance", "model_timeout_s", "parsimony_k"])
def test_null_scalar_fields_are_refused(tmp_path, key):
    raw = {**BASE, key: None}
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=key):
        load_config(path)


def test_step4b_config_defaults_and_overrides(tmp_path):
    default_cfg = load_config(write(tmp_path))
    assert default_cfg.selection_rule == "best"
    assert default_cfg.parsimony_k == 1.0
    assert default_cfg.no_hand_set_numbers is False
    assert default_cfg.fit_cache is True
    assert default_cfg.parallel_slots is True

    custom_cfg = load_config(
        write(
            tmp_path,
            selection_rule="one_se",
            parsimony_k=1.5,
            no_hand_set_numbers=True,
            fit_cache=False,
            parallel_slots=False,
        )
    )
    assert custom_cfg.selection_rule == "one_se"
    assert custom_cfg.parsimony_k == 1.5
    assert custom_cfg.no_hand_set_numbers is True
    assert custom_cfg.fit_cache is False
    assert custom_cfg.parallel_slots is False
    rec = custom_cfg.to_record()
    assert rec["selection_rule"] == "one_se"
    assert rec["parsimony_k"] == 1.5
    assert rec["no_hand_set_numbers"] is True
    assert rec["fit_cache"] is False
    assert rec["parallel_slots"] is False


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"selection_rule": "aic"}, "selection_rule"),
        ({"selection_rule": 123}, "selection_rule"),
        ({"selection_rule": True}, "selection_rule"),
        ({"parsimony_k": 0}, "parsimony_k"),
        ({"parsimony_k": -1.5}, "parsimony_k"),
        ({"parsimony_k": True}, "parsimony_k"),
        ({"parsimony_k": False}, "parsimony_k"),
        ({"parsimony_k": float("nan")}, "parsimony_k"),
        ({"parsimony_k": float("inf")}, "parsimony_k"),
        ({"parsimony_k": "1.0"}, "parsimony_k"),
        ({"no_hand_set_numbers": "yes"}, "no_hand_set_numbers"),
        ({"fit_cache": 1}, "fit_cache"),
        ({"parallel_slots": "true"}, "parallel_slots"),
    ],
)
def test_step4b_invalid_config_fields_are_refused(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, **changes))


def test_the_critic_is_off_by_default_and_an_existing_config_keeps_its_hash():
    cfg = load_config(here("examples/toy_binary/config.yaml"))
    assert cfg.critic.enabled is False
    assert cfg.config_hash == "7f99d770e48d492b5b120292bb05c84975cc9cdaa556a31905fc76203209eeaf"


def test_critic_config_defaults_and_overrides(tmp_path):
    default = load_config(write(tmp_path)).critic
    assert (default.enabled, default.n_replicates, default.n_bootstrap, default.top_misfits,
            default.per_stat_timeout_s) == (False, 200, 200, 5, 2.0)
    cfg = load_config(write(tmp_path, critic={"enabled": True, "n_replicates": 60, "n_bootstrap": 30,
                                              "top_misfits": 2, "per_stat_timeout_s": 90}))
    assert (cfg.critic.enabled, cfg.critic.n_replicates, cfg.critic.n_bootstrap, cfg.critic.top_misfits,
            cfg.critic.per_stat_timeout_s) == (True, 60, 30, 2, 90.0)
    assert cfg.to_record()["critic"] == {"enabled": True, "n_replicates": 60, "n_bootstrap": 30, "top_misfits": 2,
                                         "per_stat_timeout_s": 90.0}
    assert cfg.config_hash != load_config(write(tmp_path)).config_hash


@pytest.mark.parametrize(
    "critic, match",
    [
        ("on", "critic must be a mapping"),
        ({"enabled": "yes"}, "critic.enabled"),
        ({"enabled": 1}, "critic.enabled"),
        ({"n_replicates": 39}, "n_replicates"),   # 2 / 40 = 0.05: no p-value can reach alpha
        ({"n_replicates": 100.0}, "n_replicates"),
        ({"n_replicates": True}, "n_replicates"),
        ({"n_bootstrap": 1}, "n_bootstrap"),
        ({"n_bootstrap": "200"}, "n_bootstrap"),
        ({"top_misfits": 0}, "top_misfits"),
        ({"top_misfits": True}, "top_misfits"),
        ({"top_misfits": 2.5}, "top_misfits"),
        ({"per_stat_timeout_s": 0}, "critic.per_stat_timeout_s must be a positive finite number"),
        ({"per_stat_timeout_s": -1.0}, "critic.per_stat_timeout_s must be a positive finite number"),
        ({"per_stat_timeout_s": float("inf")}, "critic.per_stat_timeout_s must be a positive finite number"),
        ({"per_stat_timeout_s": "60"}, "critic.per_stat_timeout_s must be a positive finite number"),
        ({"per_stat_timeout_s": True}, "critic.per_stat_timeout_s must be a positive finite number"),
        ({"alpha": 0.1}, "unknown critic keys"),
    ],
)
def test_invalid_critic_configs_are_refused(tmp_path, critic, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, critic=critic))


def test_the_critic_needs_the_predictive_or_torch_distribution_contract(tmp_path):
    raw = {"critic": {"enabled": True}, "contract": "sequential_step",
           "fitter": {"name": "jax_mle_screened"}}
    with pytest.raises(ValueError, match="critic.*predictive.*torch_distribution"):
        load_config(write(tmp_path, **raw))


@pytest.mark.parametrize("value", [0, -5, True, 2.5, "big"])
def test_a_bad_max_dist_elements_is_refused_when_the_config_loads(tmp_path, value):
    contract = {"name": "torch_distribution", "is_discrete": True, "max_dist_elements": value}
    with pytest.raises(ValueError, match="invalid options for contract.*max_dist_elements must be a positive integer"):
        load_config(write(tmp_path, contract=contract, fitter={"name": "torch_mle"}))


def test_a_refbank_embeddings_config_preserves_its_config_hash(tmp_path):
    """Pinned before max_dist_elements existed: a config that leaves the
    option at its default keeps its hash."""
    raw = {
        "schema_version": 1, "label": "exploratory", "run_dir": "run_refbank_emb", "task": "task.py",
        "contract": {"name": "torch_distribution", "is_discrete": False, "min_scale": 0.05},
        "fitter": {"name": "torch_mle", "n_starts": 2},
        "agent": {"backend": "stub", "options": {"proposals": {"round_001/slot_0": "proposals/mixture_history.py"}}},
        "rounds": 1, "slots": 3,
        "split": {"strategy": "hash", "stratify_by": "corpus", "visible": 0.6, "hidden": 0.2, "lockbox": 0.2,
                  "seed": 1, "lockbox_seed": 0},
        "sandbox": True,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw))
    assert load_config(path).config_hash == "7bfffdcc84d36b21e490232d72b539d1e8002a6e91cea6d295243ec62934d498"


def test_complexity_penalty_config_defaults_and_overrides(tmp_path):
    default_cfg = load_config(write(tmp_path))
    assert (
        default_cfg.complexity_penalty.halstead_weight,
        default_cfg.complexity_penalty.line_weight,
        default_cfg.complexity_penalty.ast_weight,
        default_cfg.complexity_penalty.param_weight,
    ) == (0.0, 0.0, 0.0, 0.0)

    custom = load_config(
        write(
            tmp_path,
            selection_rule="penalized",
            complexity_penalty={"halstead_weight": 0.01, "line_weight": 0.1, "ast_weight": 0.02, "param_weight": 1},
        )
    )
    assert custom.selection_rule == "penalized"
    assert custom.complexity_penalty.halstead_weight == 0.01
    assert custom.complexity_penalty.line_weight == 0.1
    assert custom.complexity_penalty.ast_weight == 0.02
    assert custom.complexity_penalty.param_weight == 1.0
    assert custom.to_record()["complexity_penalty"] == {
        "halstead_weight": 0.01,
        "line_weight": 0.1,
        "ast_weight": 0.02,
        "param_weight": 1.0,
    }


@pytest.mark.parametrize(
    "cp_cfg, match",
    [
        ("bad", "complexity_penalty"),
        ([], "complexity_penalty"),
        ({"unknown_weight": 1.0}, "complexity_penalty"),
        ({"ast_weight": -0.1}, "ast_weight"),
        ({"line_weight": float("nan")}, "line_weight"),
        ({"halstead_weight": float("inf")}, "halstead_weight"),
        ({"param_weight": True}, "param_weight"),
        ({"param_weight": "1.0"}, "param_weight"),
    ],
)
def test_invalid_complexity_penalty_configs_are_refused(tmp_path, cp_cfg, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, complexity_penalty=cp_cfg))


def test_roles_config_omits_slots_or_matches_slots_and_preserves_hash(tmp_path):
    base_cfg = load_config(write(tmp_path))
    assert base_cfg.roles is None

    # Omitting slots when roles is provided defaults slots = len(roles) without mutating raw before hashing.
    raw = {k: v for k, v in BASE.items() if k != "slots"}
    raw["roles"] = ["explore", "simplify"]
    p = tmp_path / "roles_only.yaml"
    p.write_text(yaml.safe_dump(raw))
    cfg = load_config(p)
    assert cfg.slots == 2
    assert [r.name for r in cfg.roles] == ["explore", "simplify"]
    # Explicit matching slots differs in raw YAML, so hashes differ (raw was not mutated to add slots).
    raw_with_slots = {**raw, "slots": 2}
    p2 = tmp_path / "roles_and_slots.yaml"
    p2.write_text(yaml.safe_dump(raw_with_slots))
    cfg2 = load_config(p2)
    assert cfg2.slots == 2
    assert cfg.config_hash != cfg2.config_hash

    custom_cfg = load_config(
        write(
            tmp_path,
            slots=2,
            roles=[
                "explore",
                {"name": "alt", "prompt": "Improve $target.", "target": "other"},
            ],
        )
    )
    assert custom_cfg.roles[1].target_policy == "other"
    assert custom_cfg.to_record()["roles"][1]["prompt_template"] == "Improve $target."


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"roles": []}, "roles"),
        ({"roles": "explore"}, "roles"),
        ({"roles": ["unknown"]}, "unknown"),
        ({"roles": ["explore", "simplify"], "slots": 3}, "slots"),
        ({"roles": [{"name": "x"}]}, "prompt"),
        ({"roles": [{"name": "x", "prompt": "p", "target": "bogus"}]}, "target"),
    ],
)
def test_invalid_roles_configs_are_refused(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, **changes))


def test_acceptance_config_defaults_and_overrides(tmp_path):
    default_cfg = load_config(write(tmp_path))
    assert default_cfg.acceptance.policy == "all_valid"
    assert default_cfg.acceptance.max_gap_se == 2.0
    assert default_cfg.acceptance.min_improvement_se == 1.0

    custom = load_config(
        write(
            tmp_path,
            acceptance={"policy": "beats_incumbent_or_simpler", "max_gap_se": 1.5, "min_improvement_se": 0.5},
        )
    )
    assert custom.acceptance.policy == "beats_incumbent_or_simpler"
    assert custom.acceptance.max_gap_se == 1.5
    assert custom.acceptance.min_improvement_se == 0.5
    assert custom.to_record()["acceptance"] == {
        "policy": "beats_incumbent_or_simpler",
        "max_gap_se": 1.5,
        "min_improvement_se": 0.5,
    }
    assert custom.config_hash != default_cfg.config_hash


@pytest.mark.parametrize(
    "acc_cfg, match",
    [
        ("all_valid", "acceptance"),
        ([], "acceptance"),
        ({"policy": "aic"}, "policy"),
        ({"policy": 123}, "policy"),
        ({"unknown": 1}, "unknown"),
        ({"max_gap_se": -0.1}, "max_gap_se"),
        ({"max_gap_se": float("nan")}, "max_gap_se"),
        ({"max_gap_se": True}, "max_gap_se"),
        ({"min_improvement_se": -1.0}, "min_improvement_se"),
        ({"min_improvement_se": float("inf")}, "min_improvement_se"),
        ({"min_improvement_se": False}, "min_improvement_se"),
    ],
)
def test_invalid_acceptance_configs_are_refused(tmp_path, acc_cfg, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, acceptance=acc_cfg))


def test_all_example_configs_preserve_raw_config_hash():
    import hashlib
    import json

    configs = sorted(here("examples").rglob("config*.yaml"))
    assert configs
    for path in configs:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        expected = hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()
        cfg = load_config(path)
        assert cfg.config_hash == expected, path
        assert "config_source_path" not in cfg.to_record()

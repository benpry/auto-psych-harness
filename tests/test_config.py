import pytest
import yaml

from auto_psych_harness.config import load_config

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


def test_max_call_usd_default_and_override(tmp_path):
    assert load_config(write(tmp_path)).max_call_usd is None
    assert load_config(write(tmp_path, max_call_usd=2)).max_call_usd == 2.0

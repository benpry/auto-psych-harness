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


@pytest.mark.parametrize(
    "changes, match",
    [
        ({"label": "maybe"}, "label"),
        ({"fitter": {"name": "nuts"}}, "fitter"),
        ({"contract": "pymc_full"}, "contract"),
        ({"schema_version": 2}, "schema_version"),
        ({"surprise": 1}, "surprise"),
        ({"slots": 0}, "slots"),
    ],
)
def test_invalid_configs_are_refused(tmp_path, changes, match):
    with pytest.raises(ValueError, match=match):
        load_config(write(tmp_path, **changes))

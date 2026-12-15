"""Tests for BaseTask, TabularTask, and task options in config.yaml."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from auto_psych_harness import BaseTask, TabularTask
from auto_psych_harness.config import load_config
from auto_psych_harness.task import load_task, model_data


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_base_task_reads_description_and_lenses_lazily_and_scans_seeds(tmp_path):
    desc_path = _write_text(tmp_path / "description.md", "Initial description.\n")
    lenses_file = _write_text(
        tmp_path / "lenses.md",
        "# Lenses\n\n- First lens\n  with continuation.\n- Second lens.\n",
    )
    seed_a = _write_text(tmp_path / "seeds" / "predictive" / "alpha.py", "# alpha\n")
    seed_b = _write_text(tmp_path / "seeds" / "predictive" / "beta.py", "# beta\n")
    _write_text(tmp_path / "seeds" / "torch_distribution" / "other.py", "# other\n")

    class DemoTask(BaseTask):
        name = "demo"
        group_column = "subject_id"
        response_column = "response"
        family = "bernoulli"
        description_path = desc_path
        seeds_dir = tmp_path / "seeds"
        lenses_path = lenses_file

        def load_data(self) -> pd.DataFrame:
            return pd.DataFrame({"subject_id": ["s1"], "response": [1], "x": [0.5]})

        def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict[str, np.ndarray]:
            return {"x": rows["x"].to_numpy(float)}

    task = DemoTask()
    # Modifying description and lenses after instantiation proves lazy reads.
    desc_path.write_text("Updated description.\n", encoding="utf-8")
    lenses_file.write_text("- Updated lens.\n", encoding="utf-8")

    assert task.description() == "Updated description.\n"
    assert task.lenses == ("Updated lens.",)
    assert task.seed_models("predictive") == {"alpha": seed_a, "beta": seed_b}
    assert task.seed_models("sequential_step") == {}
    assert task.response_derived_columns == ()
    assert task.order_column is None

    with pytest.raises(NotImplementedError):
        task.simulate(None, {}, np.random.default_rng(0))


def test_base_task_defaults_when_optional_paths_unset():
    class MinimalTask(BaseTask):
        name = "minimal"
        group_column = "subject_id"
        response_column = "response"
        family = "bernoulli"

        def load_data(self) -> pd.DataFrame:
            return pd.DataFrame()

        def context(self, rows: pd.DataFrame, history: pd.DataFrame) -> dict:
            return {}

    task = MinimalTask()
    assert task.lenses == ()
    assert task.seed_models("predictive") == {}
    with pytest.raises(ValueError, match="description_path"):
        task.description()


@pytest.mark.parametrize("ext", ["csv", "parquet", "jsonl", "ndjson"])
def test_tabular_task_loads_formats_lazily_and_builds_context(tmp_path, ext):
    df = pd.DataFrame({
        "subject_id": ["s1", "s1", "s2", "s2"],
        "trial": [0, 1, 0, 1],
        "x": [0.1, 0.2, -0.3, 0.4],
        "cond": ["a", "b", "a", "b"],
        "response": [1, 0, 0, 1],
        "correct": [True, False, True, False],
    })
    data_file = tmp_path / f"data.{ext}"
    if ext == "csv":
        df.to_csv(data_file, index=False)
    elif ext == "parquet":
        df.to_parquet(data_file, index=False)
    else:
        df.to_json(data_file, orient="records", lines=True)

    desc_path = _write_text(tmp_path / "description.md", "Tabular task.\n")

    class MyTabular(TabularTask):
        name = f"tab_{ext}"
        group_column = "subject_id"
        response_column = "response"
        response_derived_columns = ("correct",)
        order_column = "trial"
        family = "bernoulli"
        data_path = data_file
        description_path = desc_path

    task = MyTabular()
    loaded = task.load_data()
    assert len(loaded) == 4

    md = model_data(task, loaded)
    assert set(md.context) == {"x", "cond"}
    assert isinstance(md.context["x"], np.ndarray)
    assert np.allclose(md.context["x"], [0.1, 0.2, -0.3, 0.4])
    assert md.context["cond"] == ["a", "b", "a", "b"]


def test_tabular_task_drop_na_filter_fn_and_feature_columns(tmp_path):
    data_file = tmp_path / "data.csv"
    pd.DataFrame({
        "subject_id": ["s1", "s2", "s3", "s4"],
        "x": [1.0, np.nan, 3.0, 4.0],
        "extra": [10, 20, 30, 40],
        "keep": [True, True, False, True],
        "response": [1, 0, 1, 0],
    }).to_csv(data_file, index=False)

    task = TabularTask(
        name="filtered",
        group_column="subject_id",
        response_column="response",
        family="bernoulli",
        data_path=data_file,
        feature_columns=("x",),
        drop_na=True,
        filter_fn=lambda df: df[df["keep"]],
    )
    loaded = task.load_data()
    assert list(loaded["subject_id"]) == ["s1", "s4"]
    ctx = task.context(loaded, loaded)
    assert list(ctx.keys()) == ["x"]
    assert np.allclose(ctx["x"], [1.0, 4.0])


def test_tabular_task_does_not_read_data_on_import(tmp_path):
    missing_data = tmp_path / "missing.csv"
    task_file = _write_text(
        tmp_path / "task_lazy.py",
        f"""
from pathlib import Path
from auto_psych_harness import TabularTask

class LazyTask(TabularTask):
    name = "lazy"
    group_column = "subject_id"
    response_column = "response"
    family = "bernoulli"
    data_path = Path({str(missing_data)!r})

TASK = LazyTask()
""",
    )
    task = load_task(task_file)
    assert task.name == "lazy"
    with pytest.raises(FileNotFoundError):
        task.load_data()


def test_config_task_mapping_and_make_task_options(tmp_path):
    task_file = _write_text(
        tmp_path / "task_opts.py",
        """
from pathlib import Path
import pandas as pd
from auto_psych_harness import BaseTask

class OptTask(BaseTask):
    group_column = "subject_id"
    response_column = "response"
    family = "bernoulli"

    def __init__(self, scale: float = 1.0, subset: str = "all") -> None:
        self.name = f"opt_{subset}"
        self.scale = scale
        self.subset = subset

    def load_data(self) -> pd.DataFrame:
        return pd.DataFrame({"subject_id": ["s1"], "response": [1], "x": [self.scale]})

    def context(self, rows, history):
        return {"x": rows["x"].to_numpy(float)}

TASK = OptTask()

def make_task(scale: float = 1.0, subset: str = "all"):
    return OptTask(scale=scale, subset=subset)
""",
    )
    cfg_path = tmp_path / "config.yaml"
    raw = {
        "schema_version": 1,
        "label": "exploratory",
        "run_dir": "runs/r",
        "task": {"path": "task_opts.py", "scale": 2.5, "subset": "train"},
        "contract": "predictive",
        "fitter": {"name": "mle", "n_starts": 2},
        "agent": {"backend": "stub"},
        "rounds": 1,
        "slots": 1,
    }
    cfg_path.write_text(yaml.safe_dump(raw), encoding="utf-8")

    cfg = load_config(cfg_path)
    assert cfg.task == task_file.resolve()
    assert cfg.task_options == {"scale": 2.5, "subset": "train"}
    assert cfg.config_source_path == cfg_path.resolve()
    rec = cfg.to_record()
    assert rec["task_options"] == {"scale": 2.5, "subset": "train"}
    assert "config_source_path" not in rec

    task = load_task(cfg.task, options=cfg.task_options)
    assert task.name == "opt_train"
    assert task.scale == 2.5

    # Changing an option changes config_hash.
    raw2 = {**raw, "task": {"path": "task_opts.py", "scale": 3.0, "subset": "train"}}
    cfg_path2 = tmp_path / "config2.yaml"
    cfg_path2.write_text(yaml.safe_dump(raw2), encoding="utf-8")
    assert load_config(cfg_path2).config_hash != cfg.config_hash


def test_load_task_with_options_requires_make_task(tmp_path):
    task_file = _write_text(
        tmp_path / "no_factory.py",
        """
class Dummy:
    name = "dummy"
TASK = Dummy()
""",
    )
    with pytest.raises(ValueError, match="make_task"):
        load_task(task_file, options={"alpha": 1})


def test_load_task_with_invalid_options_raises_value_error(tmp_path):
    task_file = _write_text(
        tmp_path / "strict_factory.py",
        """
def make_task(scale: float = 1.0):
    return {"scale": scale}
""",
    )
    with pytest.raises(ValueError, match="invalid task options"):
        load_task(task_file, options={"unknown": 1})


def test_config_invalid_task_field_refused(tmp_path):
    base = {
        "schema_version": 1,
        "label": "exploratory",
        "run_dir": "runs/r",
        "contract": "predictive",
        "agent": {"backend": "stub"},
        "rounds": 1,
        "slots": 1,
    }
    for bad_task in (123, "", {}, {"path": ""}, {"path": 42}):
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.safe_dump({**base, "task": bad_task}), encoding="utf-8")
        with pytest.raises(ValueError, match="task"):
            load_config(p)


@pytest.mark.slow
def test_run_records_task_options_in_run_json(tmp_path):
    from auto_psych_harness.agents import StubAgentBackend
    from auto_psych_harness.loop import Run
    from auto_psych_harness.records import read_json

    data_file = tmp_path / "data.csv"
    rows = [
        {"subject_id": f"s{i}", "x": float(i - 5), "response": int(i % 2)}
        for i in range(12)
    ]
    pd.DataFrame(rows).to_csv(data_file, index=False)
    _write_text(tmp_path / "description.md", "Demo.\n")
    _write_text(
        tmp_path / "seeds" / "predictive" / "baseline.py",
        '"""Const."""\nimport numpy as np\nPARAMS = {"rate": (0.01, 0.99)}\ndef predict(p, c):\n    return np.full(len(c["x"]), p["rate"])\n',
    )
    _write_text(
        tmp_path / "task.py",
        f"""
from pathlib import Path
from auto_psych_harness import TabularTask

HERE = Path(__file__).resolve().parent

class OptTabular(TabularTask):
    group_column = "subject_id"
    response_column = "response"
    family = "bernoulli"
    data_path = HERE / "data.csv"
    description_path = HERE / "description.md"
    seeds_dir = HERE / "seeds"

    def __init__(self, tag: str = "default") -> None:
        self.name = f"demo_{{tag}}"

TASK = OptTabular()

def make_task(tag: str = "default") -> OptTabular:
    return OptTabular(tag=tag)
""",
    )
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump({
            "schema_version": 1,
            "label": "exploratory",
            "run_dir": "runs/r",
            "task": {"path": "task.py", "tag": "v2"},
            "contract": "predictive",
            "fitter": {"name": "mle", "n_starts": 2},
            "agent": {"backend": "stub"},
            "rounds": 1,
            "slots": 1,
            "sandbox": False,
        }),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    Run(cfg, StubAgentBackend())
    manifest = read_json(cfg.run_dir / "run.json")
    assert manifest["task"] == "demo_v2"
    assert manifest["task_options"] == {"tag": "v2"}
    assert manifest["config"]["task_options"] == {"tag": "v2"}

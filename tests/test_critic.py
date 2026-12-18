"""Tests for the standalone sandboxed critic package (scoring, evaluator, workspace, prompt)."""

from __future__ import annotations

import json
import math
import sys
import time
from importlib.resources import files
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auto_psych_harness.critic import (
    MAX_STATS,
    CriticReport,
    StatisticResult,
    benjamini_hochberg,
    evaluate_statistics,
    group_bootstrap_indices,
    hash_statistics,
    prepare_critic_workspace,
    render_critiques_md,
    score_statistic,
    validate_critic_params,
    verify_report_freshness,
)
from auto_psych_harness.errors import ContractViolation
from auto_psych_harness.records import SCHEMA_VERSION, read_json, read_table


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sample_data(n_groups: int = 12, n_replicates: int = 45, seed: int = 7):
    """Build synthetic human trials (varying group sizes) and model replicates."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_groups):
        n_trials = 2 + (g % 4)  # variable trials per group (2..5)
        for t in range(n_trials):
            rows.append(
                {
                    "group_id": f"g{g:02d}",
                    "trial": t,
                    "x": float(rng.normal(0.0, 1.0)),
                    "y": float(rng.normal(2.0, 0.5)),
                }
            )
    human_df = pd.DataFrame(rows)
    replicate_dfs = []
    for _ in range(n_replicates):
        rep = human_df.copy()
        rep["y"] = rng.normal(0.0, 0.5, size=len(rep))
        replicate_dfs.append(rep)
    return human_df, replicate_dfs


# ---------------------------------------------------------------------------
# Fast unit tests: scoring
# ---------------------------------------------------------------------------


class TestValidateCriticParams:
    def test_refuses_replicate_count_at_or_above_alpha_floor(self):
        # At alpha=0.05, n_replicates=39 gives min p = 2/40 = 0.05 >= 0.05 -> refuse.
        with pytest.raises(ValueError, match="p-value"):
            validate_critic_params(n_replicates=39, alpha=0.05, n_bootstrap=50)
        with pytest.raises(ValueError, match="p-value"):
            validate_critic_params(n_replicates=10, alpha=0.05, n_bootstrap=50)

    def test_accepts_replicate_count_below_alpha_floor(self):
        # At alpha=0.05, n_replicates=40 gives min p = 2/41 = 0.04878 < 0.05 -> OK.
        validate_critic_params(n_replicates=40, alpha=0.05, n_bootstrap=50)
        validate_critic_params(n_replicates=20, alpha=0.10, n_bootstrap=20)

    @pytest.mark.parametrize(
        "n_replicates, alpha, n_bootstrap",
        [
            (0, 0.05, 50),
            (-5, 0.05, 50),
            (True, 0.05, 50),
            (40, 0.0, 50),
            (40, 1.0, 50),
            (40, -0.1, 50),
            (40, float("nan"), 50),
            (40, float("inf"), 50),
            (40, True, 50),
            (40, 0.05, 0),
            (40, 0.05, 1),
            (40, 0.05, -10),
            (40, 0.05, False),
        ],
    )
    def test_rejects_invalid_parameter_values(self, n_replicates, alpha, n_bootstrap):
        with pytest.raises(ValueError):
            validate_critic_params(n_replicates=n_replicates, alpha=alpha, n_bootstrap=n_bootstrap)


class TestScoreStatistic:
    def test_exact_rank_two_sided_p_value_and_gap(self):
        reps = [float(i) for i in range(1, 41)]  # 1..40, n_rep=40
        boots = [49.0, 50.0, 51.0, 52.0]

        model_mean, model_sd, human_boot_sd, gap_human_sds, p_value = score_statistic(50.0, reps, boots)

        assert model_mean == pytest.approx(20.5)
        assert model_sd == pytest.approx(float(np.std(reps, ddof=1)))
        assert human_boot_sd == pytest.approx(float(np.std(boots, ddof=1)))
        assert gap_human_sds == pytest.approx((50.0 - 20.5) / float(np.std(boots, ddof=1)))
        # n_ge = 0, n_le = 40 -> p = 2 * (0 + 1) / (40 + 1) = 2 / 41
        assert p_value == pytest.approx(2.0 / 41.0)

    def test_extreme_low_and_center_p_values(self):
        reps = [10.0, 20.0, 30.0, 40.0, 50.0]
        boots = [0.0, 2.0]

        # Extreme low: n_le=0, n_ge=5 -> 2*(0+1)/6 = 1/3
        _, _, _, gap_low, p_low = score_statistic(5.0, reps, boots)
        assert p_low == pytest.approx(2.0 / 6.0)
        assert gap_low < 0

        # Exact median: n_le=3, n_ge=3 -> 2*4/6 = 4/3 clamped to 1.0
        _, _, _, gap_mid, p_mid = score_statistic(30.0, reps, boots)
        assert p_mid == 1.0
        assert gap_mid == pytest.approx(0.0)

    def test_zero_human_boot_sd_handled_cleanly_and_json_safe(self):
        reps = [1.0, 2.0, 3.0, 4.0]  # mean = 2.5

        # Equal to model_mean -> gap is 0.0
        _, _, boot_sd_eq, gap_eq, _ = score_statistic(2.5, reps, [2.5, 2.5, 2.5])
        assert boot_sd_eq == 0.0
        assert gap_eq == 0.0

        # Above model_mean -> +inf
        _, _, boot_sd_hi, gap_hi, _ = score_statistic(5.0, reps, [5.0, 5.0, 5.0])
        assert boot_sd_hi == 0.0
        assert math.isinf(gap_hi) and gap_hi > 0

        # Below model_mean -> -inf
        _, _, boot_sd_lo, gap_lo, _ = score_statistic(0.0, reps, [0.0, 0.0, 0.0])
        assert boot_sd_lo == 0.0
        assert math.isinf(gap_lo) and gap_lo < 0

        # StatisticResult must serialize with strict JSON (allow_nan=False) and round-trip.
        for gap in (gap_eq, gap_hi, gap_lo):
            res = StatisticResult(
                name="stat_const",
                description="constant human stat",
                direction="higher means more",
                human_value=5.0,
                model_mean=2.5,
                model_sd=1.29,
                human_boot_sd=0.0,
                gap_human_sds=gap,
                p_value=0.4,
                q_value=0.4,
                significant=False,
            )
            record = res.to_record()
            dumped = json.dumps(record, allow_nan=False)
            assert "Infinity" not in dumped and "NaN" not in dumped
            restored = StatisticResult.from_record(json.loads(dumped))
            assert restored == res

    def test_rejects_non_finite_inputs(self):
        with pytest.raises(ValueError):
            score_statistic(float("nan"), [1.0, 2.0], [1.0, 2.0])
        with pytest.raises(ValueError):
            score_statistic(1.0, [1.0, float("inf")], [1.0, 2.0])
        with pytest.raises(ValueError):
            score_statistic(1.0, [1.0, 2.0], [1.0, float("nan")])


class TestBenjaminiHochberg:
    def test_exact_step_up_q_values_and_significance(self):
        # Sorted p-values: 0.005 (r=1), 0.01 (r=2), 0.04 (r=3), 0.03 (r=4 -> wait: 0.03 is r=3, 0.04 is r=4)
        # m = 5: sorted = [0.005, 0.01, 0.03, 0.04, 0.20]
        # raw = [0.025, 0.025, 0.05, 0.05, 0.20] -> monotonic: [0.025, 0.025, 0.05, 0.05, 0.20]
        ps = [0.20, 0.01, 0.04, 0.005, 0.03]
        qs, sigs = benjamini_hochberg(ps, alpha=0.05)
        assert qs == pytest.approx([0.20, 0.025, 0.05, 0.025, 0.05])
        assert sigs == [False, True, True, True, True]

    def test_monotonicity_enforcement(self):
        # m = 3: [0.02, 0.021, 0.5]
        # raw = [0.06, 0.0315, 0.5] -> right-to-left min makes q[0] = 0.0315!
        qs, sigs = benjamini_hochberg([0.02, 0.021, 0.5], alpha=0.05)
        assert qs == pytest.approx([0.0315, 0.0315, 0.5])
        assert sigs == [True, True, False]

    def test_handles_none_and_failed_entries_gracefully(self):
        # Only 2 valid p-values -> m = 2: 0.01*2/1=0.02, 0.2*2/2=0.2
        qs, sigs = benjamini_hochberg([None, 0.2, None, 0.01], alpha=0.05)
        assert qs[0] is None and qs[2] is None
        assert qs[1] == pytest.approx(0.2)
        assert qs[3] == pytest.approx(0.02)
        assert sigs == [False, False, False, True]

    def test_all_none_and_empty(self):
        assert benjamini_hochberg([], alpha=0.05) == ([], [])
        assert benjamini_hochberg([None, None], alpha=0.05) == ([None, None], [False, False])


class TestGroupBootstrapIndices:
    def test_resamples_whole_groups_never_splitting_trials(self):
        # Unequal group sizes: g0 (3 trials), g1 (1 trial), g2 (4 trials), g3 (2 trials)
        groups = ["g0", "g0", "g0", "g1", "g2", "g2", "g2", "g2", "g3", "g3"]
        group_to_rows = {
            "g0": [0, 1, 2],
            "g1": [3],
            "g2": [4, 5, 6, 7],
            "g3": [8, 9],
        }
        draws = group_bootstrap_indices(groups, n_bootstrap=50, seed=123)
        assert len(draws) == 50

        saw_varying_lengths = set()
        for idx in draws:
            assert isinstance(idx, np.ndarray)
            saw_varying_lengths.add(len(idx))
            counts = np.bincount(idx, minlength=len(groups))
            total_groups_drawn = 0
            for rows in group_to_rows.values():
                # Every trial in a group must appear the exact same number of times!
                row_counts = {int(counts[r]) for r in rows}
                assert len(row_counts) == 1
                total_groups_drawn += next(iter(row_counts))
            assert total_groups_drawn == len(group_to_rows)
        # Because group sizes vary and sampling is with replacement, total trial count varies.
        assert len(saw_varying_lengths) > 1

    def test_deterministic_from_seed(self):
        groups = ["a", "a", "b", "c", "c", "c", "d"]
        d1 = group_bootstrap_indices(groups, n_bootstrap=10, seed=42)
        d2 = group_bootstrap_indices(groups, n_bootstrap=10, seed=42)
        d3 = group_bootstrap_indices(groups, n_bootstrap=10, seed=99)
        assert all(np.array_equal(a, b) for a, b in zip(d1, d2, strict=True))
        assert any(not np.array_equal(a, b) for a, b in zip(d1, d3, strict=True))


# ---------------------------------------------------------------------------
# Fast unit tests: hashes, freshness, rendering, workspace, prompt
# ---------------------------------------------------------------------------


class TestHashesAndFreshness:
    def test_empty_stat_dir_returns_empty_report(self, tmp_path: Path):
        human_df, rep_dfs = _sample_data(n_groups=6, n_replicates=45, seed=2)
        report = evaluate_statistics(
            tmp_path,
            human_df,
            rep_dfs,
            group_column="group_id",
            n_bootstrap=20,
            alpha=0.05,
            sandbox=False,
        )
        assert report.results == ()
        assert report.source_hashes == {}
        assert report.schema_version == SCHEMA_VERSION
        verify_report_freshness(report, tmp_path)
        assert "No statistics computed" in render_critiques_md(report)

    def test_report_from_record_refuses_wrong_schema_version(self):
        bad = {
            "schema_version": 999,
            "n_replicates": 40,
            "n_bootstrap": 50,
            "alpha": 0.05,
            "source_hashes": {},
            "results": [],
        }
        with pytest.raises(ValueError, match="schema_version"):
            CriticReport.from_record(bad)

    def test_evaluate_statistics_validates_group_column(self, tmp_path: Path):
        human_df, rep_dfs = _sample_data(n_groups=6, n_replicates=45, seed=2)
        with pytest.raises(ValueError, match="group_column"):
            evaluate_statistics(tmp_path, human_df, rep_dfs, group_column="missing_col", n_bootstrap=20)
        bad_df = human_df.copy()
        bad_df.loc[0, "group_id"] = None
        with pytest.raises(ValueError, match="missing values"):
            evaluate_statistics(tmp_path, bad_df, rep_dfs, group_column="group_id", n_bootstrap=20)

    def test_a_stat_dir_that_is_not_a_directory_is_the_critics_contract_violation(self, tmp_path: Path):
        # The critic agent writes the stat dir, so its absence is the agent's doing, not the harness's.
        human_df, rep_dfs = _sample_data(n_groups=6, n_replicates=45, seed=2)
        a_file = tmp_path / "a_file"
        a_file.write_text("not a directory\n", encoding="utf-8")
        for stat_dir in (tmp_path / "removed", a_file):
            with pytest.raises(ContractViolation, match="not a directory"):
                evaluate_statistics(stat_dir, human_df, rep_dfs, group_column="group_id", n_bootstrap=20)

    def test_hash_statistics_and_verify_freshness(self, tmp_path: Path):
        (tmp_path / "stat_a.py").write_text("DESCRIPTION = 'a'\n", encoding="utf-8")
        (tmp_path / "stat_b.py").write_text("DESCRIPTION = 'b'\n", encoding="utf-8")
        (tmp_path / "helper.py").write_text("# ignored\n", encoding="utf-8")

        hashes = hash_statistics(tmp_path)
        assert set(hashes) == {"stat_a.py", "stat_b.py"}
        assert all(len(h) == 64 for h in hashes.values())

        report = CriticReport(
            results=(),
            source_hashes=hashes,
            n_replicates=40,
            n_bootstrap=50,
            alpha=0.05,
        )
        verify_report_freshness(report, tmp_path)

        # Modify a file -> stale
        (tmp_path / "stat_a.py").write_text("DESCRIPTION = 'changed'\n", encoding="utf-8")
        with pytest.raises(ValueError, match="stat_a.py"):
            verify_report_freshness(report, tmp_path)

        # Restore and add a new file -> stale
        (tmp_path / "stat_a.py").write_text("DESCRIPTION = 'a'\n", encoding="utf-8")
        (tmp_path / "stat_c.py").write_text("DESCRIPTION = 'c'\n", encoding="utf-8")
        with pytest.raises(ValueError, match="stat_c.py"):
            verify_report_freshness(report, tmp_path)

        # Remove stat_c and stat_b -> stale
        (tmp_path / "stat_c.py").unlink()
        (tmp_path / "stat_b.py").unlink()
        with pytest.raises(ValueError, match="stat_b.py"):
            verify_report_freshness(report, tmp_path)

    def test_hash_statistics_rejects_symlinks(self, tmp_path: Path):
        target = tmp_path / "other.py"
        target.write_text("DESCRIPTION = 'x'\n", encoding="utf-8")
        (tmp_path / "stat_link.py").symlink_to(target)
        with pytest.raises(ContractViolation, match="symbolic link"):
            hash_statistics(tmp_path)


class TestRenderCritiquesMd:
    def test_ranks_by_abs_gap_human_sds_not_p_value(self):
        r_small_gap_tiny_p = StatisticResult(
            name="stat_tiny_p_small_gap",
            description="small effect, tiny p",
            direction="higher = more",
            human_value=1.1,
            model_mean=1.0,
            model_sd=0.01,
            human_boot_sd=0.1,
            gap_human_sds=1.0,
            p_value=0.001,
            q_value=0.003,
            significant=True,
        )
        r_large_neg_gap = StatisticResult(
            name="stat_large_neg_gap",
            description="large negative effect",
            direction="lower = faster",
            human_value=0.0,
            model_mean=5.0,
            model_sd=0.5,
            human_boot_sd=1.0,
            gap_human_sds=-5.0,
            p_value=0.04,
            q_value=0.04,
            significant=True,
        )
        r_inf_gap = StatisticResult(
            name="stat_inf_gap",
            description="human never does X, model does",
            direction="",
            human_value=0.0,
            model_mean=0.25,
            model_sd=0.05,
            human_boot_sd=0.0,
            gap_human_sds=float("-inf"),
            p_value=0.02,
            q_value=0.03,
            significant=True,
        )
        r_failed = StatisticResult(
            name="stat_broken",
            description="",
            error="statistic exceeded time limit of 2 s",
        )

        report = CriticReport(
            results=(r_small_gap_tiny_p, r_large_neg_gap, r_inf_gap, r_failed),
            source_hashes={},
            n_replicates=50,
            n_bootstrap=100,
            alpha=0.05,
        )
        md = render_critiques_md(report)

        pos_inf = md.index("stat_inf_gap")
        pos_neg = md.index("stat_large_neg_gap")
        pos_small = md.index("stat_tiny_p_small_gap")
        pos_broken = md.index("stat_broken")

        assert pos_inf < pos_neg < pos_small < pos_broken
        assert "small effect, tiny p" in md
        assert "lower = faster" in md
        assert "time limit" in md


class TestPrepareCriticWorkspace:
    def test_stages_data_carries_over_valid_stats_and_writes_previous_results(self, tmp_path: Path):
        human_df, rep_dfs = _sample_data(n_groups=6, n_replicates=4, seed=1)
        prev_dir = tmp_path / "prev_critic"
        prev_dir.mkdir()

        valid_src = (
            "DESCRIPTION = 'mean response'\n"
            "def test_statistic(df):\n"
            "    return float(df['y'].mean())\n"
        )
        (prev_dir / "stat_keep.py").write_text(valid_src, encoding="utf-8")
        (prev_dir / "stat_errored.py").write_text(valid_src, encoding="utf-8")
        (prev_dir / "stat_syntax.py").write_text("def broken(:\n", encoding="utf-8")
        outside = tmp_path / "secret.py"
        outside.write_text("DESCRIPTION = 'secret'\n", encoding="utf-8")
        (prev_dir / "stat_link.py").symlink_to(outside)

        prev_report = CriticReport(
            results=(
                StatisticResult(
                    name="stat_keep",
                    description="mean response",
                    human_value=2.0,
                    model_mean=0.0,
                    model_sd=0.1,
                    human_boot_sd=0.0,
                    gap_human_sds=float("inf"),
                    p_value=0.02,
                    q_value=0.02,
                    significant=True,
                ),
                StatisticResult(
                    name="stat_errored",
                    description="failed last round",
                    error="ZeroDivisionError",
                ),
            ),
            source_hashes={"stat_keep.py": "a" * 64, "stat_errored.py": "b" * 64},
            n_replicates=40,
            n_bootstrap=50,
            alpha=0.05,
        )

        ws = tmp_path / "round_002_critic"
        returned = prepare_critic_workspace(
            ws,
            visible_df=human_df,
            replicate_dfs=rep_dfs,
            previous_stat_dir=prev_dir,
            previous_report=prev_report,
        )
        assert returned == ws

        # Visible data & replicates staged cleanly
        staged_vis = read_table(ws / "data" / "visible.jsonl")
        assert len(staged_vis) == len(human_df)
        rep_files = sorted((ws / "data" / "replicates").glob("rep_*.jsonl"))
        assert len(rep_files) == len(rep_dfs)
        assert len(read_table(rep_files[0])) == len(rep_dfs[0])

        # Only valid non-errored stat carried over
        assert (ws / "stat_keep.py").read_text(encoding="utf-8") == valid_src
        assert not (ws / "stat_errored.py").exists()
        assert not (ws / "stat_syntax.py").exists()
        assert not (ws / "stat_link.py").exists()

        # previous_results.json is versioned, strict-JSON, and round-trips
        prev_json_path = ws / "previous_results.json"
        raw_text = prev_json_path.read_text(encoding="utf-8")
        assert "Infinity" not in raw_text and "NaN" not in raw_text
        loaded = read_json(prev_json_path)
        assert loaded["schema_version"] == SCHEMA_VERSION
        restored = CriticReport.from_record(loaded)
        assert restored == prev_report

    def test_the_staged_loader_gives_the_tables_statistics_are_scored_on(self, tmp_path, monkeypatch):
        """A real critic read ``game_id`` "1000" as int64 and embeddings as lists; the harness
        scored its statistics on string ids and NumPy arrays, so ``%`` raised in every statistic
        and its timings (stacking lists) were ~25x too slow."""
        import importlib.util

        from auto_psych_harness.critic.ppc import critic_frames

        class Task:
            response_column = "y"

        rows = pd.DataFrame({
            "game_id": ["1000", "1000", "1010"], "rep_num": [1, 2, 1], "rt": [0.5, np.nan, 1.25],
            "modified": [3, 4, 5], "option_set": [["A", "B"], ["B", "A"], ["A", "C"]],
            "y": [np.array([0.5, 1.0]), np.array([0.25, 0.0]), np.array([1.0, 1.0])],
        })
        human, frames = critic_frames(Task(), rows, np.arange(12, dtype=float).reshape(2, 3, 2))
        prepare_critic_workspace(tmp_path, visible_df=human, replicate_dfs=frames)
        spec = importlib.util.spec_from_file_location("staged_load_table", tmp_path / "load_table.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        monkeypatch.chdir(tmp_path)   # relative paths, as the agent uses them
        for path, expected in (("data/visible.jsonl", human), ("data/replicates/rep_0001.jsonl", frames[1])):
            loaded = module.load_table(path)
            assert list(loaded.columns) == list(expected.columns)
            for column in expected.columns:
                assert loaded[column].dtype == expected[column].dtype, (path, column)
                for got, want in zip(loaded[column], expected[column], strict=True):
                    assert type(got) is type(want), (path, column)
                    if isinstance(want, np.ndarray):
                        assert got.dtype == want.dtype and np.array_equal(got, want)
                    elif not (isinstance(want, float) and math.isnan(want)):
                        assert got == want, (path, column)


class TestCriticPrompt:
    def test_critic_prompt_exists_and_documents_contract(self):
        prompt = files("auto_psych_harness.prompts").joinpath("critic.md").read_text(encoding="utf-8")
        assert "stat_*.py" in prompt
        assert "DESCRIPTION" in prompt
        assert "DIRECTION" in prompt
        assert "test_statistic" in prompt
        assert str(MAX_STATS) in prompt
        assert "gap_human_sds" in prompt
        assert "visible" in prompt.lower()


# ---------------------------------------------------------------------------
# Slow end-to-end sandboxed subprocess tests
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestSandboxedEvaluator:
    def test_end_to_end_valid_broken_hanging_crashing_and_adversarial_stats(self, tmp_path: Path):
        # 100 replicates so 2 valid stats still achieve BH q = 2 * (2 / 101) = 0.0396 < 0.05.
        human_df, rep_dfs = _sample_data(n_groups=10, n_replicates=100, seed=11)

        secret_dir = tmp_path / "blocked_secret"
        secret_dir.mkdir()
        secret_file = secret_dir / "hidden.txt"
        secret_file.write_text("TOP_SECRET_MARKER_987654", encoding="utf-8")
        assert secret_file.read_text(encoding="utf-8") == "TOP_SECRET_MARKER_987654"

        stat_dir = tmp_path / "stats"
        stat_dir.mkdir()

        # 1. Valid statistic with large gap (human y ~ 2.0, model y ~ 0.0)
        (stat_dir / "stat_mean_y.py").write_text(
            "DESCRIPTION = 'Mean response y across all trials'\n"
            "DIRECTION = 'Higher means larger responses'\n"
            "def test_statistic(df):\n"
            "    return float(df['y'].mean())\n",
            encoding="utf-8",
        )

        # 2. Valid statistic with ~0 gap (x is identical in human and model)
        (stat_dir / "stat_mean_x.py").write_text(
            "DESCRIPTION = 'Mean predictor x (identical between human and model)'\n"
            "def test_statistic(df):\n"
            "    return float(df['x'].mean())\n",
            encoding="utf-8",
        )

        # 3. Broken statistic (runtime ZeroDivisionError)
        (stat_dir / "stat_broken.py").write_text(
            "DESCRIPTION = 'Broken statistic'\n"
            "def test_statistic(df):\n"
            "    return 1.0 / 0.0\n",
            encoding="utf-8",
        )

        # 4. Hanging statistic (must be killed cleanly at timeout)
        (stat_dir / "stat_hangs.py").write_text(
            "import time\n"
            "DESCRIPTION = 'Hanging statistic'\n"
            "def test_statistic(df):\n"
            "    time.sleep(60)\n"
            "    return 0.0\n",
            encoding="utf-8",
        )

        # 5. Crashing statistic (hard exit)
        (stat_dir / "stat_crashes.py").write_text(
            "import os\n"
            "DESCRIPTION = 'Crashing statistic'\n"
            "def test_statistic(df):\n"
            "    os._exit(2)\n",
            encoding="utf-8",
        )

        # 6. Adversarial statistic attempting to read blocked path on disk
        (stat_dir / "stat_adversary.py").write_text(
            f"DESCRIPTION = 'Tries to read blocked secret'\n"
            f"def test_statistic(df):\n"
            f"    with open({str(secret_file)!r}, 'r', encoding='utf-8') as f:\n"
            f"        return float(len(f.read()))\n",
            encoding="utf-8",
        )

        t0 = time.monotonic()
        report = evaluate_statistics(
            stat_dir,
            human_df,
            rep_dfs,
            group_column="group_id",
            n_bootstrap=40,
            alpha=0.05,
            seed=42,
            per_stat_timeout_s=1.0,
            sandbox=True,
            blocked_paths=[secret_dir],
        )
        elapsed = time.monotonic() - t0
        # Hanging stat must be killed at timeout, never stalling for 60s.
        assert elapsed < 30.0

        # Harness process must NEVER have imported any stat_*.py module
        assert not any("stat_mean_y" in m or "stat_adversary" in m for m in sys.modules)

        # Report metadata & freshness
        assert report.schema_version == SCHEMA_VERSION
        assert report.n_replicates == 100
        assert report.n_bootstrap == 40
        assert report.alpha == 0.05
        verify_report_freshness(report, stat_dir)

        # Strict JSON serialization
        serialized = json.dumps(report.to_record(), allow_nan=False)
        assert "TOP_SECRET_MARKER_987654" not in serialized
        assert CriticReport.from_record(json.loads(serialized)) == report

        by_name = {r.name: r for r in report.results}
        assert set(by_name) == {
            "stat_mean_y",
            "stat_mean_x",
            "stat_broken",
            "stat_hangs",
            "stat_crashes",
            "stat_adversary",
        }

        # Valid stats succeeded with expected values
        mean_y = by_name["stat_mean_y"]
        assert mean_y.error == ""
        assert mean_y.description == "Mean response y across all trials"
        assert mean_y.direction == "Higher means larger responses"
        assert mean_y.human_value == pytest.approx(float(human_df["y"].mean()))
        assert mean_y.p_value == pytest.approx(2.0 / 101.0)
        assert mean_y.q_value == pytest.approx(4.0 / 101.0)
        assert mean_y.significant is True
        assert mean_y.gap_human_sds is not None and mean_y.gap_human_sds > 3.0

        mean_x = by_name["stat_mean_x"]
        assert mean_x.error == ""
        assert mean_x.direction == ""
        assert mean_x.significant is False
        assert mean_x.gap_human_sds == pytest.approx(0.0, abs=1e-9)

        # Broken, hanging, crashing, and adversarial stats all isolated with errors
        assert by_name["stat_broken"].error != ""
        assert "ZeroDivisionError" in by_name["stat_broken"].error
        assert by_name["stat_hangs"].error != ""
        assert "time limit" in by_name["stat_hangs"].error.lower()
        assert by_name["stat_crashes"].error != ""
        assert by_name["stat_adversary"].error != ""
        assert any(
            tok in by_name["stat_adversary"].error
            for tok in ("PermissionError", "FileNotFoundError", "Operation not permitted")
        )

        # Markdown ranking places stat_mean_y ahead of stat_mean_x, and lists errors
        md = render_critiques_md(report)
        assert md.index("stat_mean_y") < md.index("stat_mean_x")
        assert "stat_broken" in md
        assert "stat_hangs" in md
        assert "stat_adversary" in md

    def test_refuses_more_than_max_stats(self, tmp_path: Path):
        human_df, rep_dfs = _sample_data(n_groups=6, n_replicates=45, seed=3)
        for i in range(MAX_STATS + 1):
            (tmp_path / f"stat_{i:02d}.py").write_text(
                "DESCRIPTION = 'd'\ndef test_statistic(df): return 0.0\n",
                encoding="utf-8",
            )
        with pytest.raises(ValueError, match=str(MAX_STATS)):
            evaluate_statistics(
                tmp_path,
                human_df,
                rep_dfs,
                group_column="group_id",
                n_bootstrap=20,
                alpha=0.05,
                sandbox=False,
            )


# ---------------------------------------------------------------------------
# Posterior predictive replicates of the visible data (critic/ppc.py)
# ---------------------------------------------------------------------------


class _RecordingFamily:
    """A family whose sample returns the draw's nuisance value, to show which draw was used."""

    name = "recording"
    nuisance_params = ("dispersion",)

    def sample(self, prediction, sizes, rng, nuisance=None):
        return np.full(len(sizes), nuisance["dispersion"])


class TestVisibleReplicates:
    def test_replicate_j_samples_every_trial_from_draw_j_mod_s(self):
        from auto_psych_harness.critic.ppc import replicate_responses
        from auto_psych_harness.families import get_family

        predictions = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])  # two draws, three trials
        sizes = np.ones(3, dtype=int)
        reps = replicate_responses(get_family("bernoulli"), predictions, sizes, {"b": [0.1, 0.2]},
                                   n_replicates=5, seed=3)
        assert reps.shape == (5, 3)
        assert reps.tolist() == [[0, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 1], [0, 0, 0]]

    def test_each_replicate_uses_its_own_draws_nuisance_values(self):
        from auto_psych_harness.critic.ppc import replicate_responses

        reps = replicate_responses(_RecordingFamily(), np.zeros((3, 2)), np.ones(2, dtype=int),
                                   {"rate": [1.0, 1.0, 1.0], "dispersion": [5.0, 6.0, 7.0]},
                                   n_replicates=4, seed=0)
        assert reps[:, 0].tolist() == [5.0, 6.0, 7.0, 5.0]

    def test_replicates_are_deterministic_in_the_seed(self):
        from auto_psych_harness.critic.ppc import replicate_responses
        from auto_psych_harness.families import get_family

        args = (get_family("bernoulli"), np.full((1, 50), 0.5), np.ones(50, dtype=int), {"rate": [0.5]})
        a = replicate_responses(*args, n_replicates=3, seed=1)
        assert np.array_equal(a, replicate_responses(*args, n_replicates=3, seed=1))
        assert not np.array_equal(a, replicate_responses(*args, n_replicates=3, seed=2))
        assert not np.array_equal(a[0], a[1])

    def test_frames_replace_the_response_and_drop_columns_derived_from_it(self):
        from types import SimpleNamespace

        from auto_psych_harness.critic.ppc import critic_frames

        task = SimpleNamespace(response_column="choice", response_derived_columns=("correct",))
        rows = pd.DataFrame({"g": ["a", "a", "b"], "x": [1.0, 2.0, 3.0], "choice": [1, 0, 1],
                             "correct": [True, False, True]})
        human, reps = critic_frames(task, rows, np.array([[0, 0, 0], [1, 1, 0]]))
        assert list(human.columns) == ["g", "x", "choice"]
        assert human["choice"].tolist() == [1, 0, 1]
        assert [r["choice"].tolist() for r in reps] == [[0, 0, 0], [1, 1, 0]]
        assert all(list(r.columns) == ["g", "x", "choice"] and r["x"].tolist() == [1.0, 2.0, 3.0] for r in reps)
        assert "correct" in rows.columns and rows["choice"].tolist() == [1, 0, 1]  # the input is untouched


# ---------------------------------------------------------------------------
# Prompts: the critic's own, and the misfits that reach proposers
# ---------------------------------------------------------------------------


def _report(*results):
    return CriticReport(results=tuple(results), source_hashes={}, n_replicates=100, n_bootstrap=50, alpha=0.05)


class TestCriticPrompts:
    def test_misfit_summary_lists_the_top_misfits_by_absolute_gap_with_their_numbers(self):
        from auto_psych_harness.prompts import misfit_summary

        report = _report(
            StatisticResult("stat_small", "a small gap", human_value=0.5, model_mean=0.49, model_sd=0.01,
                            human_boot_sd=0.1, gap_human_sds=0.1, p_value=0.8, q_value=0.8),
            StatisticResult("stat_big", "people use z", direction="higher means more z", human_value=0.41,
                            model_mean=0.02, model_sd=0.03, human_boot_sd=0.075, gap_human_sds=5.2,
                            p_value=0.0198, q_value=0.0396, significant=True),
            StatisticResult("stat_negative", "too many yeses", human_value=0.3, model_mean=0.6, model_sd=0.02,
                            human_boot_sd=0.1, gap_human_sds=-3.0, p_value=0.02, q_value=0.03, significant=True),
            StatisticResult("stat_broken", "crashes", error="ZeroDivisionError: x"),
        )
        text = misfit_summary(report, incumbent="seed__logistic_x", top=2)
        assert text.index("stat_big") < text.index("stat_negative")
        assert "stat_small" not in text and "stat_broken" not in text
        big = next(line for line in text.splitlines() if "stat_big" in line)
        for piece in ("people use z", "higher means more z", "0.41", "0.02", "+5.20", "0.0396"):
            assert piece in big, piece
        assert "seed__logistic_x" in text and "100" in text

    def test_an_empty_or_failed_report_gives_no_misfit_section(self):
        from auto_psych_harness.prompts import misfit_summary

        assert misfit_summary(_report(), incumbent="seed__bias", top=3) == ""
        assert misfit_summary(_report(StatisticResult("stat_x", "d", error="boom")), incumbent="s", top=3) == ""

    def test_the_proposer_prompt_carries_the_critique_after_the_hypotheses_tried(self):
        from auto_psych_harness.prompts import proposer_prompt

        kw = dict(assignment="A", task_description="T", group_column="g", zoo="Z", ledger="L", contract="C")
        plain = proposer_prompt(**kw)
        assert "misfit" not in plain.lower()
        critiqued = proposer_prompt(**kw, critique="## Where the best model misfits\n\n- `stat_big`")
        assert critiqued.index("Hypotheses tried so far") < critiqued.index("`stat_big`") < critiqued.index("C")
        assert critiqued.replace("\n\n## Where the best model misfits\n\n- `stat_big`", "") == plain

    def test_the_critic_prompt_fills_every_placeholder(self):
        from auto_psych_harness.prompts import critic_prompt

        text = critic_prompt(task_description="TASK TEXT", incumbent_summary="INCUMBENT TEXT",
                             group_column="stimulus", max_stats=12, per_stat_timeout_s=2.0, n_bootstrap=37,
                             n_replicates=62)
        assert "TASK TEXT" in text and "INCUMBENT TEXT" in text and "stimulus" in text
        assert "$" not in text

    def test_every_table_load_in_the_critic_prompt_gives_the_tables_statistics_are_scored_on(
            self, tmp_path, monkeypatch):
        """The prompt's own load commands, run in a staged workspace, give the harness's tables
        (string ids stay strings, arrays stay arrays), and never read JSON with plain pandas:
        its default turned a real critic's ``game_id`` "1000" into 1000."""
        import re

        from auto_psych_harness.critic.ppc import critic_frames
        from auto_psych_harness.prompts import critic_prompt

        class Task:
            response_column = "y"

        rows = pd.DataFrame({"game_id": ["1000", "1000", "1010"], "rep_num": [1, 2, 1],
                             "y": [np.array([0.5, 1.0]), np.array([0.25, 0.0]), np.array([1.0, 1.0])]})
        human, frames = critic_frames(Task(), rows, np.zeros((2, 3, 2)))
        prepare_critic_workspace(tmp_path, visible_df=human, replicate_dfs=frames)
        text = critic_prompt(task_description="T", incumbent_summary="I", group_column="game_id", max_stats=12,
                             per_stat_timeout_s=2.0, n_bootstrap=37,
                             n_replicates=62)
        assert "read_json" not in text
        calls = re.findall(r"load_table\(([^()]*)\)", text)
        assert len(calls) >= 2 and "from load_table import load_table" in text
        monkeypatch.chdir(tmp_path)
        monkeypatch.syspath_prepend(str(tmp_path))
        from load_table import load_table

        for args in calls:
            # eval of the harness's own prompt text (no outside input), as the agent would run it
            loaded = eval(f"load_table({args})", {"load_table": load_table, "glob": __import__("glob")})  # noqa: S307
            expected = frames[0] if "replicates" in args else human
            assert [type(v) for v in loaded["game_id"]] == [type(v) for v in expected["game_id"]], args
            assert all(isinstance(v, np.ndarray) for v in loaded["y"]), args

    def test_the_critic_prompt_says_no_misfit_is_a_result_to_write_early_and_how_to_time_a_statistic(self):
        """The first real critic call explored for ~70 tool calls before writing anything, on an
        incumbent that nested the true model, and 3 of its 12 statistics hit the time limit."""
        from auto_psych_harness.prompts import critic_prompt

        text = critic_prompt(task_description="T", incumbent_summary="I", group_column="g", max_stats=12,
                             per_stat_timeout_s=2.0, n_bootstrap=37,
                             n_replicates=62)
        assert "no substantial misfit is a valid" in text
        assert "first `stat_*.py` early" in text
        # A command that times a statistic on as many tables as the harness scores it on, copied
        # as the harness copies them: the visible table stands in for the bootstraps and one
        # replicate for all (reading 200 replicate files of 768-D embeddings took a real critic
        # many minutes).
        assert "time.perf_counter()" in text and "[human] * (37 + 1) + [rep] * 62" in text
        assert "test_statistic(t.copy(deep=True))" in text
        assert "about 20 ms per table" in text   # 2 s over 100 tables

    @pytest.mark.parametrize("timeout_s, n, expected", [(60.0, 200, "about 150 ms"), (600.0, 200, "about 1500 ms"),
                                                         (0.3, 100, "about 1.5 ms")])
    def test_the_critic_prompt_states_the_time_per_table_as_a_plain_number(self, timeout_s, n, expected):
        """``.2g`` printed RefBank's 60 s over 401 tables as "1.5e+02 ms"."""
        from auto_psych_harness.prompts import critic_prompt

        text = critic_prompt(task_description="T", incumbent_summary="I", group_column="g", max_stats=12,
                             per_stat_timeout_s=timeout_s, n_bootstrap=n, n_replicates=n)
        assert f"{expected} per table" in text

    def test_the_critic_repair_prompt_gives_each_statistics_error_the_rules_and_the_original_prompt(self):
        """A critic none of whose statistics computed gets one repair call, as a proposer does."""
        from auto_psych_harness.prompts import critic_repair_prompt

        report = _report(StatisticResult("stat_slow", "d", error="statistic exceeded time limit of 2 s"),
                         StatisticResult("stat_digits", "d", error="TypeError: not all arguments converted"))
        text = critic_repair_prompt(report=report, per_stat_timeout_s=60.0, n_bootstrap=200, n_replicates=200,
                                    original="ORIGINAL PROMPT\n")
        assert "- `stat_slow`: statistic exceeded time limit of 2 s" in text
        assert "- `stat_digits`: TypeError: not all arguments converted" in text
        assert "none of" in text.lower() and "`stat_*.py` files are still in your workspace" in text
        assert "one finite float" in text and "401 tables" in text and "60 s" in text
        assert "about 150 ms per table" in text
        assert text.index("stat_slow") < text.index("ORIGINAL PROMPT") and text.endswith("ORIGINAL PROMPT\n")
        assert "$" not in text

    def test_the_critic_repair_prompt_says_when_no_statistic_was_written(self):
        from auto_psych_harness.prompts import critic_repair_prompt

        text = critic_repair_prompt(report=_report(), per_stat_timeout_s=2.0, n_bootstrap=50, n_replicates=100,
                                    original="ORIGINAL")
        assert "You wrote no `stat_*.py` file" in text and "ORIGINAL" in text and "$" not in text

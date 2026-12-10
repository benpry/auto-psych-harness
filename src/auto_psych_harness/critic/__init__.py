"""Standalone sandboxed posterior-predictive critic package."""

from auto_psych_harness.critic.evaluator import (
    DEFAULT_PER_STAT_TIMEOUT_S,
    MAX_STATS,
    CriticReport,
    evaluate_statistics,
    hash_statistics,
    prepare_critic_workspace,
    render_critiques_md,
    verify_report_freshness,
)
from auto_psych_harness.critic.scoring import (
    StatisticResult,
    benjamini_hochberg,
    group_bootstrap_indices,
    score_statistic,
    validate_critic_params,
)

__all__ = [
    "CriticReport",
    "DEFAULT_PER_STAT_TIMEOUT_S",
    "MAX_STATS",
    "StatisticResult",
    "benjamini_hochberg",
    "evaluate_statistics",
    "group_bootstrap_indices",
    "hash_statistics",
    "prepare_critic_workspace",
    "render_critiques_md",
    "score_statistic",
    "validate_critic_params",
    "verify_report_freshness",
]

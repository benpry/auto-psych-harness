# Repair: none of your statistics could be computed

The harness scored your statistics, and none of them could be computed, so this round has no
critique yet. This is your one chance to fix that.
Your `stat_*.py` files are still in your workspace: fix or replace them, time each one with the
command in the original instructions below, and finish. A statistic that still fails is left out
of the critique.

What went wrong:

$errors

Every statistic must return one finite float for each of the $n_tables tables it is scored on
(the visible table, $n_replicates replicates and $n_bootstrap bootstrap resamples of whole groups,
in which a group can repeat or be missing), all within $per_stat_timeout_s s,
about $ms_per_table ms per table. An exception or a slower statistic is scored as an error.

Your original instructions follow.

---

$original

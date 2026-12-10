"""A stub critic's statistic: how often people say yes."""

DESCRIPTION = "the proportion of yes (1) choices across all trials"
DIRECTION = "higher means more yeses"


def test_statistic(df):
    return float(df["choice"].mean())

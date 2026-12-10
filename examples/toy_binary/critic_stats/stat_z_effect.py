"""A stub critic's statistic: whether choices depend on the stimulus feature z."""

DESCRIPTION = "the yes rate for stimuli with z > 0 minus the yes rate for stimuli with z <= 0"
DIRECTION = "higher means people say yes more often when z is large"


def test_statistic(df):
    high, low = df[df["z"] > 0]["choice"], df[df["z"] <= 0]["choice"]
    if len(high) == 0 or len(low) == 0:
        return 0.0
    return float(high.mean() - low.mean())

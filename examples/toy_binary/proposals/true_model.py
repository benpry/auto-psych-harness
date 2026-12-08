"""People weigh both features: yes is a logistic function of a weighted sum of x and z."""

import numpy as np

PARAMS = {"beta": (-10.0, 10.0), "gamma": (-10.0, 10.0)}


def predict(params, context):
    return 1.0 / (1.0 + np.exp(-(params["beta"] * context["x"] + params["gamma"] * context["z"])))

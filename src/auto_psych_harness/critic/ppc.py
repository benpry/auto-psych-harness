"""Posterior predictive replicates of the visible data, for the critic.

The harness never runs model code: a model worker predicts the visible trials
at the incumbent's stored draws (its fit to the visible data), and this module
turns those predictions (or reconstructed ``torch.distributions.Distribution``
objects for ``torch_distribution``) into simulated datasets. Nothing here reads
held-out data.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from auto_psych_harness.errors import ContractViolation
from auto_psych_harness.families import nuisance


def replicate_responses(family: Any, predictions: np.ndarray, sizes: np.ndarray,
                        draws: Mapping[str, Sequence[float]], *, n_replicates: int, seed: int) -> np.ndarray:
    """``n_replicates`` simulated response vectors, one row each. Replicate j
    samples every trial from draw ``j mod S``'s prediction (``predictions`` has
    one row per draw), with that draw's nuisance values, from one generator
    seeded by ``seed``. Each trial is sampled at its observed context, so for a
    task whose contexts hold earlier responses the replicates condition on the
    human history rather than simulating it."""
    rng = np.random.default_rng(seed)
    n_draws = len(predictions)
    rows = []
    for j in range(n_replicates):
        s = j % n_draws
        params = {name: float(values[s]) for name, values in draws.items()}
        rows.append(family.sample(predictions[s], sizes, rng, nuisance(family, params)))
    return np.stack(rows)


def replicate_responses_torch(
    step_dists: Sequence[tuple[np.ndarray, Sequence[Any]]],
    n_trials: int,
    *,
    n_replicates: int,
    seed: int,
) -> np.ndarray:
    """``n_replicates`` simulated ``float64`` responses sampled from reconstructed
    ``torch.distributions.Distribution`` objects across reveal steps.

    Replicate ``j`` selects draw ``s = j % S``, samples ``dist.sample()`` from
    each step's ``dists[s]`` under an isolated CPU RNG seeded by ``seed``, and
    assigns into ``out[j, step_index]``, preserving ``event_shape``
    (``(n_replicates, n_trials)`` for scalar responses,
    ``(n_replicates, n_trials, *event_shape)`` for vector/tensor responses).
    Imports ``torch`` lazily so core harness imports remain Torch-free."""
    from auto_psych_harness.contracts.torch_distribution import _require_torch

    torch = _require_torch("replicate_responses_torch")
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, int) or n_replicates < 1:
        raise ValueError(f"n_replicates must be a positive integer; got {n_replicates!r}")
    if isinstance(n_trials, bool) or not isinstance(n_trials, int) or n_trials < 0:
        raise ValueError(f"n_trials must be a non-negative integer; got {n_trials!r}")
    if not step_dists:
        raise ContractViolation("expected at least one step distribution")

    parsed_steps: list[tuple[np.ndarray, list[Any]]] = []
    counts = np.zeros(n_trials, dtype=int)
    n_draws: int | None = None
    event_shape: tuple[int, ...] | None = None

    for step_index, dists in step_dists:
        idx_raw = np.asarray(step_index)
        if idx_raw.ndim != 1 or idx_raw.dtype == bool or not np.issubdtype(idx_raw.dtype, np.integer):
            raise ContractViolation("step_index must be a 1-D integer array")
        idx = idx_raw.astype(int, copy=False)
        if len(idx) > 0 and (int(idx.min()) < 0 or int(idx.max()) >= n_trials):
            raise ContractViolation(f"step_index contains out-of-range trial indices for n_trials={n_trials}")
        np.add.at(counts, idx, 1)

        dist_list = list(dists)
        if not dist_list:
            raise ContractViolation("expected at least one distribution draw per step")
        if n_draws is None:
            n_draws = len(dist_list)
        elif len(dist_list) != n_draws:
            raise ContractViolation(f"inconsistent draw count across steps: {len(dist_list)} != {n_draws}")

        for dist in dist_list:
            if tuple(dist.batch_shape) != (len(idx),):
                raise ContractViolation(
                    f"expected distribution batch_shape ({len(idx)},); got {tuple(dist.batch_shape)}"
                )
            dist_event = tuple(dist.event_shape)
            if event_shape is None:
                event_shape = dist_event
            elif dist_event != event_shape:
                raise ContractViolation(
                    f"expected distribution event_shape {event_shape}; got {dist_event}"
                )
        parsed_steps.append((idx, dist_list))

    if not bool(np.all(counts == 1)):
        raise ContractViolation("step distributions must cover every trial index 0..n_trials-1 exactly once")

    assert n_draws is not None and event_shape is not None
    out = np.empty((n_replicates, n_trials, *event_shape), dtype=np.float64)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(int(seed))
        for j in range(n_replicates):
            s = j % n_draws
            for idx, dist_list in parsed_steps:
                dist = dist_list[s]
                try:
                    sample = dist.sample()
                except (ValueError, RuntimeError, TypeError, OverflowError, NotImplementedError) as exc:
                    raise ContractViolation(f"distribution sampling failed: {exc}") from None
                if not isinstance(sample, torch.Tensor):
                    raise ContractViolation(
                        f"expected distribution sample to be a torch.Tensor; got {type(sample).__name__}"
                    )
                arr = np.asarray(sample.detach().cpu().numpy(), dtype=np.float64)
                expected_shape = (len(idx), *event_shape)
                if arr.shape != expected_shape:
                    raise ContractViolation(f"expected sample shape {expected_shape}; got {arr.shape}")
                if not bool(np.all(np.isfinite(arr))):
                    raise ContractViolation("distribution sample contains non-finite values")
                out[j, idx] = arr
    return out


def critic_frames(task: Any, visible_rows: pd.DataFrame,
                  replicates: np.ndarray) -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """The human table and one table per replicate, as statistics read them:
    the visible rows without the task's ``response_derived_columns`` (a
    replicate could not keep them consistent), and in each replicate the
    simulated responses in the response column."""
    derived = [c for c in getattr(task, "response_derived_columns", ()) if c in visible_rows.columns]
    human = visible_rows.drop(columns=derived).reset_index(drop=True)
    frames = []
    for y in replicates:
        frame = human.copy()
        frame[task.response_column] = list(y) if y.ndim >= 2 else y
        frames.append(frame)
    return human, frames

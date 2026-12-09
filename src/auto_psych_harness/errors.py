"""The two kinds of failure the harness tells apart.

A ``ModelFailure`` is the candidate's own: it is rejected with the reason,
and the reason goes to its repair agent. An ``InfrastructureError`` is the
harness's or the environment's (an account limit, a crashed CLI, a bug in
harness code): it is raised, and the round is not recorded, so it reruns on
resume. Rejecting a candidate for an infrastructure fault would corrupt the
search, so anything not shown to be the model's fault is infrastructure.
"""


class ModelFailure(Exception):
    """A candidate model's own failure; ``str(exc)`` is the rejection reason."""


class ContractViolation(ModelFailure):
    """A model file that does not meet its contract."""


class InfrastructureError(RuntimeError):
    """A failure that is not the model's: the round stops and is not recorded."""


class TaskError(ValueError):
    """A task whose data the harness cannot use (a response its family cannot
    score, say); raised when a run opens, before any agent runs."""

"""Agent backends: run one agent call and report how it ended.

The engine saves the full prompt to disk, then calls ``backend.run(call)``.
The backend works in ``call.workspace`` and returns an ``AgentOutcome``:

- ``completed`` or ``timeout``: the engine gates whatever the agent wrote (a
  missing model file is the candidate's failure);
- ``limit`` (an account or usage limit) or ``error`` (the CLI itself failed):
  an infrastructure failure, which stops the round without recording it.

The CLI backends (Claude Code, Codex, Antigravity ``agy``, OpenCode; step 2)
will build an argv, run it, and parse limits and token usage from the CLI's
structured output fields, never from message text. Step 1 has only
``StubAgentBackend``.
"""

from __future__ import annotations

import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol

Status = Literal["completed", "timeout", "limit", "error"]


@dataclass(frozen=True)
class AgentCall:
    call_id: str          # "round_002/slot_1" or "round_002/slot_1/repair"
    prompt: str
    workspace: Path
    model_filename: str
    model: str | None     # the LLM the backend should use
    timeout_s: float


@dataclass(frozen=True)
class AccountLimit:
    waitable: bool            # a wait until ``resets_at`` would cure it
    resets_at: str | None     # ISO 8601, as the CLI reported it


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost_usd: float | None = None
    usage_missing: bool = False


@dataclass(frozen=True)
class AgentOutcome:
    status: Status
    limit: AccountLimit | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    detail: str = ""

    def to_record(self) -> dict:
        return asdict(self)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> "AgentOutcome":
        limit = record.get("limit")
        return cls(
            status=record["status"],
            limit=AccountLimit(**limit) if limit else None,
            usage=TokenUsage(**record.get("usage", {})),
            detail=record.get("detail", ""),
        )


class AgentBackend(Protocol):
    name: str

    def run(self, call: AgentCall) -> AgentOutcome: ...


class StubAgentBackend:
    """"Proposes" by copying a predetermined model file into the workspace.

    ``proposals`` maps a call id to a file; a call with no entry writes
    nothing, like an agent that gave up. For tests and the toy example.
    """

    name = "stub"

    def __init__(self, proposals: Mapping[str, Path | str] | None = None) -> None:
        self.proposals = {k: Path(v) for k, v in (proposals or {}).items()}

    def run(self, call: AgentCall) -> AgentOutcome:
        source = self.proposals.get(call.call_id)
        if source is not None:
            shutil.copyfile(source, call.workspace / call.model_filename)
        return AgentOutcome(status="completed")


BACKENDS = {"stub": StubAgentBackend}


def get_backend(name: str, **options: Any) -> AgentBackend:
    if name not in BACKENDS:
        raise KeyError(f"no agent backend named {name!r}; known: {sorted(BACKENDS)}")
    return BACKENDS[name](**options)

"""Configurable proposer slot roles and target-selection policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

TARGET_POLICIES = ("none", "best", "other", "lens")


@dataclass(frozen=True)
class Role:
    """One proposer slot's role: its name, target policy, and optional prompt template."""

    name: str
    target_policy: str = "none"
    prompt_template: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"role name must be a non-empty string; got {self.name!r}")
        if not isinstance(self.target_policy, str) or self.target_policy not in TARGET_POLICIES:
            raise ValueError(
                f"role {self.name!r}: target_policy must be one of {TARGET_POLICIES}; got {self.target_policy!r}"
            )
        if self.prompt_template is not None and (
            not isinstance(self.prompt_template, str) or not self.prompt_template.strip()
        ):
            raise ValueError(f"role {self.name!r}: prompt_template must be a non-empty string")


BUILTIN_ROLES: dict[str, Role] = {
    "explore": Role(name="explore", target_policy="lens"),
    "refine_best": Role(name="refine_best", target_policy="best"),
    "refine_other": Role(name="refine_other", target_policy="other"),
    "simplify": Role(name="simplify", target_policy="best"),
}


def default_roles(n_slots: int) -> list[Role]:
    """Legacy slot role assignment: ``explore`` for all but the last two, then ``refine_best`` and ``refine_other``."""
    if n_slots < 3:
        names = ["explore", "refine_best"][:n_slots]
    else:
        names = ["explore"] * (n_slots - 2) + ["refine_best", "refine_other"]
    return [BUILTIN_ROLES[name] for name in names]


def parse_roles(raw: Any) -> tuple[Role, ...]:
    """Validate and parse the optional ``roles`` YAML list into a tuple of :class:`Role`."""
    if not isinstance(raw, list) or not raw:
        raise ValueError("roles must be a non-empty list of role names or mappings")
    parsed: list[Role] = []
    allowed_keys = {"name", "prompt", "target"}
    for idx, item in enumerate(raw):
        if isinstance(item, str):
            if item not in BUILTIN_ROLES:
                raise ValueError(
                    f"roles[{idx}]: unknown role {item!r}; built-in roles: {sorted(BUILTIN_ROLES)}"
                )
            parsed.append(BUILTIN_ROLES[item])
        elif isinstance(item, dict):
            unknown = sorted(set(item) - allowed_keys)
            if unknown:
                raise ValueError(f"roles[{idx}]: unknown keys {unknown}; known: {sorted(allowed_keys)}")
            name = item.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError(f"roles[{idx}]: role name must be a non-empty string")
            prompt = item.get("prompt")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"roles[{idx}] ({name!r}): prompt must be a non-empty string")
            target = item.get("target", "none")
            if not isinstance(target, str) or target not in TARGET_POLICIES:
                raise ValueError(
                    f"roles[{idx}] ({name!r}): target must be one of {TARGET_POLICIES}; got {target!r}"
                )
            parsed.append(Role(name=name, target_policy=target, prompt_template=prompt))
        else:
            raise ValueError(f"roles[{idx}]: role entry must be a string or mapping; got {type(item).__name__}")
    return tuple(parsed)

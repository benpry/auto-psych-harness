"""Tests for configurable Role objects, built-in roles, and role prompts."""

from __future__ import annotations

import pytest

from auto_psych_harness.prompts import role_brief
from auto_psych_harness.roles import BUILTIN_ROLES, TARGET_POLICIES, Role, default_roles, parse_roles


def test_builtin_roles_and_target_policies():
    assert set(TARGET_POLICIES) == {"none", "best", "other", "lens"}
    assert BUILTIN_ROLES["explore"] == Role(name="explore", target_policy="lens")
    assert BUILTIN_ROLES["refine_best"] == Role(name="refine_best", target_policy="best")
    assert BUILTIN_ROLES["refine_other"] == Role(name="refine_other", target_policy="other")
    assert BUILTIN_ROLES["simplify"] == Role(name="simplify", target_policy="best")


def test_role_validation():
    with pytest.raises(ValueError, match="name"):
        Role(name="")
    with pytest.raises(ValueError, match="target_policy"):
        Role(name="bad", target_policy="random")
    with pytest.raises(ValueError, match="prompt_template"):
        Role(name="bad", target_policy="none", prompt_template="   ")


def test_default_roles_match_legacy_slot_roles():
    assert [r.name for r in default_roles(1)] == ["explore"]
    assert [r.name for r in default_roles(2)] == ["explore", "refine_best"]
    assert [r.name for r in default_roles(3)] == ["explore", "refine_best", "refine_other"]
    assert [r.name for r in default_roles(5)] == ["explore", "explore", "explore", "refine_best", "refine_other"]


def test_parse_roles_accepts_names_and_custom_dicts():
    roles = parse_roles(
        [
            "explore",
            "simplify",
            {"name": "mechanistic", "prompt": "Test a process model improving $target.", "target": "best"},
            {"name": "freeform", "prompt": "Propose anything."},
        ]
    )
    assert roles == (
        BUILTIN_ROLES["explore"],
        BUILTIN_ROLES["simplify"],
        Role(name="mechanistic", target_policy="best", prompt_template="Test a process model improving $target."),
        Role(name="freeform", target_policy="none", prompt_template="Propose anything."),
    )


@pytest.mark.parametrize(
    "raw, match",
    [
        ([], "non-empty"),
        ("explore", "list"),
        (["unknown_role"], "unknown_role"),
        (["repair"], "repair"),
        ([123], "role"),
        ([{}], "name"),
        ([{"name": "", "prompt": "hi"}], "name"),
        ([{"name": "x"}], "prompt"),
        ([{"name": "x", "prompt": ""}], "prompt"),
        ([{"name": "x", "prompt": "hi", "target": "bad"}], "target"),
        ([{"name": "x", "prompt": "hi", "extra": 1}], "unknown"),
    ],
)
def test_parse_roles_rejects_invalid_specs(raw, match):
    with pytest.raises(ValueError, match=match):
        parse_roles(raw)


def test_role_brief_renders_simplify_and_custom_roles():
    simplify_text = role_brief("simplify", target="round_001__slot_0")
    assert "round_001__slot_0" in simplify_text
    assert "simplify" in simplify_text.lower()

    custom = Role(name="custom", target_policy="best", prompt_template="Simplify $target without $100 bugs.")
    rendered = role_brief(custom, target="seed__bias", lens="")
    assert rendered == "Simplify seed__bias without $100 bugs."

    builtin = BUILTIN_ROLES["simplify"]
    assert role_brief(builtin, target="seed__bias", lens="") == role_brief("simplify", target="seed__bias")

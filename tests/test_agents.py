import subprocess
import sys

import pytest

from auto_psych_harness.agents import AccountLimit, AgentCall, AgentOutcome, TokenUsage, get_backend


def call(tmp_path, call_id):
    ws = tmp_path / "ws"
    ws.mkdir(exist_ok=True)
    return AgentCall(call_id=call_id, prompt="p", workspace=ws, model_filename="model.py", model=None, timeout_s=10)


def test_stub_copies_the_proposal_for_the_call(tmp_path):
    proposal = tmp_path / "better.py"
    proposal.write_text('"""better"""\n')
    backend = get_backend("stub", proposals={"round_001/slot_0": proposal})
    outcome = backend.run(call(tmp_path, "round_001/slot_0"))
    assert outcome.status == "completed"
    assert (tmp_path / "ws" / "model.py").read_text() == '"""better"""\n'


def test_stub_writes_nothing_for_a_call_without_a_proposal(tmp_path):
    backend = get_backend("stub", proposals={})
    outcome = backend.run(call(tmp_path, "round_001/slot_1/repair"))
    assert outcome.status == "completed"
    assert not (tmp_path / "ws" / "model.py").exists()


def test_a_stub_critic_copies_every_file_of_a_proposal_directory(tmp_path):
    stats = tmp_path / "stats"
    stats.mkdir()
    (stats / "stat_a.py").write_text("A = 1\n")
    (stats / "stat_b.py").write_text("B = 2\n")
    backend = get_backend("stub", proposals={"round_001/critic": stats})
    outcome = backend.run(call(tmp_path, "round_001/critic"))
    assert outcome.status == "completed"
    ws = tmp_path / "ws"
    assert sorted(p.name for p in ws.iterdir()) == ["stat_a.py", "stat_b.py"]
    assert (ws / "stat_b.py").read_text() == "B = 2\n"


def test_outcomes_serialize_their_limit_and_usage():
    outcome = AgentOutcome(status="limit", limit=AccountLimit(waitable=True, resets_at="2026-12-08T14:00:00Z"),
                           usage=TokenUsage(input_tokens=10, output_tokens=5))
    record = outcome.to_record()
    assert record["limit"] == {"waitable": True, "resets_at": "2026-12-08T14:00:00Z"}
    assert record["usage"]["input_tokens"] == 10
    assert AgentOutcome.from_record(record) == outcome


def test_unknown_backend():
    with pytest.raises(KeyError, match="no agent backend"):
        get_backend("no_such_backend")


@pytest.mark.parametrize("name", ["stub", "claude_code", "codex", "agy", "opencode"])
def test_all_step2_backends_are_registered(name):
    backend = get_backend(name)
    assert backend.name == name


@pytest.mark.slow
def test_cli_agents_imports_first_in_a_fresh_interpreter():
    """Importing the CLI backends before ``agents`` must not hit an import cycle."""
    res = subprocess.run([sys.executable, "-c", "import auto_psych_harness.runtime.cli_agents"],
                         capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stderr[-1000:]

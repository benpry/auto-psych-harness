import pandas as pd
import pytest

from auto_psych_harness.records import (
    SCHEMA_VERSION,
    append_jsonl,
    read_json,
    read_jsonl,
    read_table,
    write_json,
    write_jsonl,
    write_table,
)


def test_json_records_carry_and_check_the_schema_version(tmp_path):
    path = tmp_path / "a" / "rec.json"
    write_json(path, {"x": 1})
    assert read_json(path) == {"schema_version": SCHEMA_VERSION, "x": 1}
    write_json(path, {"x": 1, "schema_version": 99})
    with pytest.raises(ValueError, match="schema_version"):
        read_json(path)


def test_atomic_write_leaves_no_partial_files(tmp_path):
    write_json(tmp_path / "rec.json", {"x": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["rec.json"]


def test_jsonl_append_and_rewrite(tmp_path):
    path = tmp_path / "ledger.jsonl"
    append_jsonl(path, {"a": 1})
    append_jsonl(path, {"a": 2})
    assert [r["a"] for r in read_jsonl(path)] == [1, 2]
    write_jsonl(path, [{"a": 3}])
    assert read_jsonl(path) == [{"schema_version": SCHEMA_VERSION, "a": 3}]


def test_tables_round_trip_with_list_and_text_columns(tmp_path):
    df = pd.DataFrame({
        "game_id": ["g1", "g1"],
        "option_set": [["a", "b"], ["a", "b", "c"]],
        "message": ["the blue one", "2024-01-01"],
        "x": [0.5, -1.25],
        "y": [1, 0],
    })
    write_table(tmp_path / "t.jsonl", df)
    back = read_table(tmp_path / "t.jsonl")
    assert back["option_set"].tolist() == df["option_set"].tolist()
    assert back["message"].tolist() == df["message"].tolist()
    assert back["x"].tolist() == df["x"].tolist()
    assert back["y"].tolist() == [1, 0]


def test_a_torn_final_jsonl_line_is_dropped_with_a_warning(tmp_path, caplog):
    path = tmp_path / "ledger.jsonl"
    append_jsonl(path, {"i": 1})
    append_jsonl(path, {"i": 2})
    with path.open("a") as f:
        f.write('{"schema_version": 1, "i": ')  # the run was killed mid-append
    with caplog.at_level("WARNING"):
        assert [r["i"] for r in read_jsonl(path)] == [1, 2]
    assert "torn" in caplog.text
    append_jsonl(path, {"i": 3})  # appending after a torn line does not corrupt the file
    assert [r["i"] for r in read_jsonl(path)] == [1, 2, 3]


def test_a_corrupt_jsonl_line_before_the_last_raises(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"schema_version": 1, "i": 1}\n{"schema_version": 1, "i": \n{"schema_version": 1, "i": 3}\n')
    with pytest.raises(ValueError, match="line 2"):
        read_jsonl(path)

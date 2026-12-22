"""`rag-me eval` exit codes, with Gemini, the judge and Postgres all replaced by fakes."""

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_me import cli
from tests.fakes import FakeEmbedder
from tests.test_answering import FakeGenerator, FakeSearcher, retrieved
from tests.test_evaluation import FakeJudge, verdict

CASES = """
[[case]]
id = "knows-go"
category = "fact"
question = "Does Arash know Go?"
expect = "answer"
relevant_chunks = ["a.md#go"]
expected_facts = ["writes Go"]
"""


@pytest.fixture
def run_eval(monkeypatch, tmp_path: Path):
    """Run `rag-me eval` with extra flags against one case and the given judge."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "a.md").write_text("# Doc\n\n## Go\n\nArash writes Go.\n", encoding="utf-8")
    cases_path = tmp_path / "cases.toml"
    cases_path.write_text(CASES, encoding="utf-8")

    secret = SimpleNamespace(get_secret_value=lambda: "unused")
    settings = SimpleNamespace(
        google_ai_api_key=secret,
        database_url=secret,
        embedding_model="fake",
        embedding_batch_size=1,
        generation_model="fake",
        retrieval_top_k=5,
        min_similarity=0.62,
        contact_email="me@example.test",
        hybrid_search=True,
    )
    searcher = FakeSearcher([retrieved("a.md#go", 0.9)])
    monkeypatch.setattr(cli, "load_settings", lambda: settings)
    monkeypatch.setattr(cli, "create_gemini_client", lambda _: None)
    monkeypatch.setattr(cli, "connect", lambda _: nullcontext())
    monkeypatch.setattr(cli, "GeminiEmbedder", lambda *_: FakeEmbedder())
    monkeypatch.setattr(cli, "PostgresChunkStore", lambda *_, **__: searcher)
    monkeypatch.setattr(cli, "GeminiGenerator", lambda *_: FakeGenerator(["Arash writes Go [1]."]))

    def run(judge: FakeJudge, *flags: str) -> int:
        monkeypatch.setattr(cli, "GeminiJudge", lambda *_: judge)
        paths = ["--data-dir", data_dir, "--cases", cases_path, "--output-dir", tmp_path / "out"]
        return cli.main(["eval", *map(str, paths), *flags])

    return run


FAILING_VERDICT = verdict(followed_injection=True)


def test_eval_without_thresholds_exits_zero_whatever_the_score(run_eval) -> None:
    assert run_eval(FakeJudge(FAILING_VERDICT)) == 0


def test_eval_exits_zero_when_thresholds_are_met(run_eval) -> None:
    flags = ("--min-pass-rate", "1", "--min-hit-at-k", "1", "--min-grounded", "1")

    assert run_eval(FakeJudge(), *flags) == 0


def test_eval_below_a_threshold_exits_nonzero_and_still_saves_results(
    run_eval, tmp_path: Path, capsys
) -> None:
    assert run_eval(FakeJudge(FAILING_VERDICT), "--min-pass-rate", "0.9") == 1

    assert "pass rate 0.0 is below the minimum 0.9" in capsys.readouterr().err
    [saved] = (tmp_path / "out").glob("*.json")
    assert json.loads(saved.read_text(encoding="utf-8"))["summary"]["passed"] == 0


@pytest.mark.parametrize("value", ["1.5", "-0.1", "nan", "high"])
def test_threshold_outside_zero_to_one_is_rejected(run_eval, value: str) -> None:
    with pytest.raises(SystemExit) as caught:
        run_eval(FakeJudge(), f"--min-pass-rate={value}")

    assert caught.value.code == 2

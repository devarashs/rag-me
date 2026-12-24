import contextlib
import json
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from types import SimpleNamespace

import anyio
import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from starlette.requests import ClientDisconnect

from rag_me.answering import MAX_QUESTION_LENGTH, AnswerStream, no_answer_message
from rag_me.api import (
    MAX_RAW_QUESTION_LENGTH,
    AnsweringOptions,
    ApiDependencies,
    create_app,
    create_production_app,
    stream_answer_events,
)
from rag_me.generation import GeminiGenerator
from rag_me.rate_limit import ALLOWED, RateLimitDecision
from tests.fakes import FakeEmbedder
from tests.test_answering import FakeGenerator, FakeSearcher, retrieved
from tests.test_generation import FakeModels

CONTACT_EMAIL = "me@example.test"
NOW = datetime(2026, 10, 7, 12, 0, tzinfo=UTC)


class FakeRateLimiter:
    def __init__(self, decision: RateLimitDecision = ALLOWED) -> None:
        self.decision = decision
        self.calls: list[tuple[str, datetime]] = []

    def check_and_count(self, client_ip: str, now: datetime) -> RateLimitDecision:
        self.calls.append((client_ip, now))
        return self.decision


class FailingGenerator(FakeGenerator):
    def stream(self, system_instruction: str, prompt: str) -> Iterator[str]:
        yield "Partial "
        raise genai_errors.ServerError(503, {"error": {"message": "overloaded"}})


class FailingEmbedder(FakeEmbedder):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self._error = error

    def embed_query(self, question: str) -> list[float]:
        raise self._error


def make_client(
    *,
    searcher=None,
    generator=None,
    embedder=None,
    rate_limiter=None,
    client_ip_header=None,
) -> TestClient:
    dependencies = ApiDependencies(
        embedder=embedder or FakeEmbedder(),
        generator=generator or FakeGenerator(),
        searcher=searcher or FakeSearcher([retrieved("a.md#go", 0.9), retrieved("b.md#ts", 0.8)]),
        rate_limiter=rate_limiter or FakeRateLimiter(),
        answering=AnsweringOptions(top_k=5, min_similarity=0.62, contact_email=CONTACT_EMAIL),
        client_ip_header=client_ip_header,
        clock=lambda: NOW,
    )
    return TestClient(create_app(dependencies), client=("10.0.0.1", 50000))


def parse_sse(body: str) -> list[tuple[str, dict]]:
    events = []
    for block in body.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def ask(client: TestClient, question: str = "Does Arash know Go?", **kwargs):
    return client.post("/api/ask", json={"question": question}, **kwargs)


def assert_problem(response, status: int, title: str) -> dict:
    assert response.status_code == status
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["status"] == status
    assert body["title"] == title
    assert body["type"] == "about:blank"
    return body


# --- happy path -------------------------------------------------------------------


def test_ask_streams_sources_then_deltas_then_done() -> None:
    response = ask(make_client(generator=FakeGenerator(["Arash ", "knows Go [1]."])))

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    assert parse_sse(response.text) == [
        (
            "sources",
            {
                "sources": [
                    {
                        "number": 1,
                        "chunk_id": "a.md#go",
                        "title": "Doc - go",
                        "document_title": "Doc",
                        "section_heading": "go",
                        "similarity": 0.9,
                    },
                    {
                        "number": 2,
                        "chunk_id": "b.md#ts",
                        "title": "Doc - ts",
                        "document_title": "Doc",
                        "section_heading": "ts",
                        "similarity": 0.8,
                    },
                ]
            },
        ),
        ("delta", {"text": "Arash "}),
        ("delta", {"text": "knows Go [1]."}),
        (
            "done",
            {"grounded": True, "cited": [1], "passages": [{"number": 1, "text": "Body."}]},
        ),
    ]


def test_only_cited_section_bodies_are_sent_and_only_at_the_end() -> None:
    sources = [
        retrieved("a.md#x", 0.9, "FIRST BODY"),
        retrieved("b.md#y", 0.8, "UNCITED BODY"),
        retrieved("c.md#z", 0.7, "THIRD BODY"),
    ]
    generator = FakeGenerator(["Go [3], TypeScript [1, 3]. Not a source [9]."])

    response = ask(make_client(searcher=FakeSearcher(sources), generator=generator))

    *earlier_events, (name, done) = parse_sse(response.text)
    assert name == "done"
    assert done["passages"] == [
        {"number": 3, "text": "THIRD BODY"},
        {"number": 1, "text": "FIRST BODY"},
    ]
    assert "BODY" not in json.dumps(earlier_events)
    assert "UNCITED BODY" not in response.text


def test_failed_answer_sends_no_section_bodies() -> None:
    searcher = FakeSearcher([retrieved("a.md#x", 0.9, "FIRST BODY")])

    response = ask(make_client(searcher=searcher, generator=FailingGenerator()))

    assert "FIRST BODY" not in response.text


def test_off_topic_question_streams_the_fixed_refusal() -> None:
    generator = FakeGenerator()

    response = ask(
        make_client(searcher=FakeSearcher([retrieved("a.md#x", 0.3)]), generator=generator)
    )

    assert parse_sse(response.text) == [
        ("sources", {"sources": []}),
        ("delta", {"text": no_answer_message(CONTACT_EMAIL)}),
        ("done", {"grounded": False, "cited": [], "passages": []}),
    ]
    assert generator.calls == []


UNICODE_TEXT = "2023 – 2025 ✓"  # noqa: RUF001 - en dash on purpose, as in data/


def test_unicode_in_answers_is_sent_unescaped() -> None:
    response = ask(make_client(generator=FakeGenerator([f"{UNICODE_TEXT} [1]"])))

    assert UNICODE_TEXT in response.text


# --- validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": 42},
        {"question": "ok", "extra": "field"},
        {"question": "x" * (MAX_RAW_QUESTION_LENGTH + 1)},
    ],
)
def test_malformed_body_is_a_422_problem(body) -> None:
    rate_limiter = FakeRateLimiter()

    response = make_client(rate_limiter=rate_limiter).post("/api/ask", json=body)

    assert_problem(response, 422, "Invalid request")
    assert rate_limiter.calls == []


def test_non_json_body_is_a_422_problem() -> None:
    response = make_client().post(
        "/api/ask", content=b"not json", headers={"content-type": "application/json"}
    )

    assert_problem(response, 422, "Invalid request")


@pytest.mark.parametrize("question", ["   \n\t ", "x" * (MAX_QUESTION_LENGTH + 1), "Go\x00?"])
def test_unusable_question_is_rejected_before_rate_limiting(question: str) -> None:
    rate_limiter = FakeRateLimiter()

    response = ask(make_client(rate_limiter=rate_limiter), question)

    assert_problem(response, 422, "Invalid question")
    assert rate_limiter.calls == []


def test_get_is_not_allowed_on_ask() -> None:
    assert make_client().get("/api/ask").status_code == 405


# --- rate limiting ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("scope", "detail_fragment"),
    [
        ("visitor", "wait a few minutes"),
        ("visitor_day", "You have reached today's question limit"),
        ("global", "daily question limit"),
    ],
)
def test_rate_limited_request_is_a_429_with_retry_after(scope: str, detail_fragment: str) -> None:
    generator = FakeGenerator()
    limiter = FakeRateLimiter(RateLimitDecision(False, scope, 170))  # type: ignore[arg-type]

    response = ask(make_client(rate_limiter=limiter, generator=generator))

    body = assert_problem(response, 429, "Too many requests")
    assert detail_fragment in body["detail"]
    assert response.headers["retry-after"] == "170"
    assert generator.calls == []


def test_rate_limiter_receives_socket_ip_and_clock_by_default() -> None:
    limiter = FakeRateLimiter()

    ask(make_client(rate_limiter=limiter), headers={"x-vercel-forwarded-for": "203.0.113.7"})

    # Header ignored: it is only trusted when configured.
    assert limiter.calls == [("10.0.0.1", NOW)]


@pytest.mark.parametrize(
    ("header_value", "expected_ip"),
    [
        ("203.0.113.7", "203.0.113.7"),
        ("203.0.113.7, 10.1.1.1", "203.0.113.7"),
        ("  203.0.113.7  ", "203.0.113.7"),
        ("", "10.0.0.1"),
    ],
)
def test_configured_proxy_header_supplies_the_client_ip(
    header_value: str, expected_ip: str
) -> None:
    limiter = FakeRateLimiter()
    client = make_client(rate_limiter=limiter, client_ip_header="x-vercel-forwarded-for")

    ask(client, headers={"x-vercel-forwarded-for": header_value})

    assert limiter.calls[0][0] == expected_ip


def test_missing_proxy_header_is_logged_without_the_address(caplog) -> None:
    client = make_client(client_ip_header="x-vercel-forwarded-for")

    ask(client)

    [warning] = [r.message for r in caplog.records if r.levelno == logging.WARNING]
    assert "x-vercel-forwarded-for" in warning
    assert "10.0.0.1" not in warning


@pytest.mark.parametrize(("header", "warns"), [(None, True), ("x-vercel-forwarded-for", False)])
def test_startup_warns_when_visitors_may_share_one_limit(
    header: str | None, warns: bool, monkeypatch, tmp_path, caplog
) -> None:
    monkeypatch.chdir(tmp_path)  # no .env here
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("CLIENT_IP_HEADER", raising=False)
    monkeypatch.setenv("GOOGLE_AI_API_KEY", "fake-key")
    monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db.example.test/rag")
    monkeypatch.setenv("RATE_LIMIT_HASH_KEY", "x" * 32)
    if header:
        monkeypatch.setenv("CLIENT_IP_HEADER", header)

    create_production_app()  # opens no connection until its lifespan starts

    assert any("CLIENT_IP_HEADER is not set" in r.message for r in caplog.records) is warns


# --- dependency failures ----------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        genai_errors.ServerError(503, {"error": {"message": "overloaded"}}),
        httpx.ReadTimeout("overloaded"),
        httpx.ConnectError("overloaded"),
        httpx.RemoteProtocolError("overloaded"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_embedding_failure_before_streaming_is_a_503_problem(error: Exception) -> None:
    response = ask(make_client(embedder=FailingEmbedder(error)))

    body = assert_problem(response, 503, "Temporarily unavailable")
    assert "overloaded" not in body["detail"]


def test_database_failure_in_rate_limiter_is_a_503_problem() -> None:
    class BrokenLimiter(FakeRateLimiter):
        def check_and_count(self, client_ip, now):
            raise psycopg.OperationalError("connection refused to secret-host")

    response = ask(make_client(rate_limiter=BrokenLimiter()))

    body = assert_problem(response, 503, "Temporarily unavailable")
    assert "secret-host" not in body["detail"]


def test_generation_failure_mid_stream_ends_with_an_error_event() -> None:
    response = ask(make_client(generator=FailingGenerator()))

    events = parse_sse(response.text)
    assert response.status_code == 200
    assert [name for name, _ in events] == ["sources", "delta", "error"]
    assert events[-1][1] == {"detail": "The answer could not be completed. Please try again."}


def test_empty_model_answer_ends_with_an_error_event_not_done() -> None:
    generator = GeminiGenerator(SimpleNamespace(models=FakeModels([])), "gemini-test")

    events = parse_sse(ask(make_client(generator=generator)).text)

    assert [name for name, _ in events] == ["sources", "error"]


# --- request log ------------------------------------------------------------------


def logged_answer(caplog, **client_options) -> dict:
    with caplog.at_level(logging.INFO, logger="rag_me.api"):
        ask(make_client(**client_options))
    [record] = [r for r in caplog.records if r.levelno == logging.INFO]
    return json.loads(record.message)


def test_log_records_the_best_similarity_not_the_first_result(caplog) -> None:
    searcher = FakeSearcher([retrieved("a.md#x", 0.7), retrieved("b.md#y", 0.9)])

    record = logged_answer(caplog, searcher=searcher)

    assert record["top_similarity"] == 0.9
    assert record["outcome"] == "completed"


def test_log_records_the_similarity_the_gate_refused(caplog) -> None:
    record = logged_answer(caplog, searcher=FakeSearcher([retrieved("a.md#x", 0.3)]))

    assert record["grounded"] is False
    assert record["top_similarity"] == 0.3


def test_log_tells_a_failed_stream_from_a_completed_one(caplog) -> None:
    assert logged_answer(caplog, generator=FailingGenerator())["outcome"] == "failed"


def test_abandoned_stream_is_logged_as_such() -> None:
    answer = AnswerStream(
        [], (text for text in ["one", "two"]), is_grounded=True, top_similarity=0.9
    )
    outcomes: list[str] = []
    events = stream_answer_events(answer, on_finish=outcomes.append)
    next(events)  # sources
    next(events)  # first delta

    events.close()  # what the server does when the visitor disconnects

    assert outcomes == ["abandoned"]


class EndlessGenerator(FakeGenerator):
    """Streams until closed, and records that it was."""

    def __init__(self) -> None:
        super().__init__()
        self.closed = False

    def stream(self, system_instruction: str, prompt: str) -> Iterator[str]:
        try:
            while True:
                yield "more "
        finally:
            self.closed = True


@pytest.mark.parametrize("asgi_spec_version", ["2.3", "2.4"])
def test_disconnect_closes_the_answer_before_the_request_ends(
    asgi_spec_version: str, caplog
) -> None:
    """Drives the app over raw ASGI, because TestClient cannot disconnect.

    Servers report a disconnect through `receive` up to version 2.3 of the ASGI
    spec, and by raising from `send` from 2.4.
    """
    generator = EndlessGenerator()
    app = make_client(generator=generator).app
    body = json.dumps({"question": "Does Arash know Go?"}).encode()
    closed_at_the_end: list[bool] = []

    async def request_then_disconnect() -> None:
        disconnected = anyio.Event()
        request_sent = False

        async def receive() -> dict:
            nonlocal request_sent
            if not request_sent:
                request_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnected.wait()
            return {"type": "http.disconnect"}

        async def send(message: dict) -> None:
            if b"event: delta" in message.get("body", b""):
                disconnected.set()
                if asgi_spec_version == "2.4":
                    raise OSError("client disconnected")
                await anyio.sleep_forever()

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": asgi_spec_version},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/ask",
            "raw_path": b"/api/ask",
            "query_string": b"",
            "root_path": "",
            "headers": [(b"content-type", b"application/json")],
            "client": ("10.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        with contextlib.suppress(ClientDisconnect):
            await app(scope, receive, send)
        closed_at_the_end.append(generator.closed)

    with caplog.at_level(logging.INFO, logger="rag_me.api"):
        anyio.run(request_then_disconnect)

    assert closed_at_the_end == [True]
    outcomes = [json.loads(r.message)["outcome"] for r in caplog.records if r.name == "rag_me.api"]
    assert outcomes == ["abandoned"]


# --- health -----------------------------------------------------------------------


def test_health_answers_without_touching_any_dependency() -> None:
    limiter = FakeRateLimiter()

    response = make_client(rate_limiter=limiter).get("/api/health")

    assert limiter.calls == []

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

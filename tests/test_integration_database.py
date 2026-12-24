import psycopg
import pytest

from tests.integration_database import (
    UnsafeTestDatabaseError,
    assert_not_application_database,
    select_test_database_url,
)

APP_URL = "postgresql://app:app-secret@ep-app-pooler.example.test/neondb?sslmode=require"
TEST_URL = "postgresql://test:test-secret@localhost:5432/rag_me_test"


def test_uses_the_test_url() -> None:
    assert select_test_database_url(TEST_URL, [APP_URL]) == TEST_URL


@pytest.mark.parametrize("test_url", [None, "", "  "])
def test_never_falls_back_to_the_application_url(test_url: str | None) -> None:
    assert select_test_database_url(test_url, [APP_URL]) is None


@pytest.mark.parametrize(
    ("app_url", "test_url"),
    [
        (APP_URL, APP_URL),
        # Same database through Neon's direct host, other credentials and options.
        (APP_URL, "postgres://other:pw@EP-APP.example.test:5432/neondb"),
        (TEST_URL, "postgresql://127.0.0.1/rag_me_test"),
        (APP_URL, "postgresql://app:pw@ep-app.example.test:05432/neondb"),
    ],
)
def test_refuses_the_application_database(app_url: str, test_url: str) -> None:
    with pytest.raises(UnsafeTestDatabaseError, match="same database"):
        select_test_database_url(test_url, [None, app_url])


@pytest.mark.parametrize(
    "test_url",
    [
        "postgresql://app:pw@ep-other.example.test/neondb",
        "postgresql://app:pw@ep-app.example.test/rag_me_test",
        "postgresql://app:pw@ep-app.example.test:6000/neondb",
    ],
)
def test_allows_a_different_host_port_or_database(test_url: str) -> None:
    assert select_test_database_url(test_url, [APP_URL]) == test_url


@pytest.mark.parametrize(
    ("app_url", "test_url"),
    [
        (APP_URL, "not a url with app-secret"),
        (APP_URL, "postgresql://test:test-secret@/rag_me_test"),
        (APP_URL, "postgresql://test:test-secret@localhost"),
        ("app-secret but malformed", TEST_URL),
        # libpq tries each host in turn, so one of them could be the app's.
        (APP_URL, "postgresql://u:test-secret@localhost,ep-app.example.test/neondb"),
        (APP_URL, "postgresql://u:test-secret@localhost:5432,ep-app.example.test:5432/neondb"),
        # hostaddr is where libpq connects, whatever the host says.
        (APP_URL, "postgresql://u:test-secret@localhost/neondb?hostaddr=203.0.113.7"),
        ("postgresql://u:app-secret@a.example.test,b.example.test/neondb", TEST_URL),
        (APP_URL, "postgresql://u:test-secret@localhost/neondb?port=5432,5433"),
    ],
)
def test_refuses_when_the_databases_cannot_be_compared(app_url: str, test_url: str) -> None:
    with pytest.raises(UnsafeTestDatabaseError, match="names one host, one port") as caught:
        select_test_database_url(test_url, [None, app_url])

    assert "secret" not in str(caught.value)


def test_test_url_connects_to_the_direct_neon_host() -> None:
    url = select_test_database_url("postgresql://u:p@ep-test-pooler.example.test/neondb", [])

    assert url == "postgresql://u:p@ep-test.example.test/neondb"


@pytest.mark.integration
def test_refuses_a_database_holding_the_application_tables(integration_database_url: str) -> None:
    # Rolled back, so the table never exists outside this transaction.
    with psycopg.connect(integration_database_url) as connection:
        assert_not_application_database(connection)
        connection.execute("CREATE TABLE public.knowledge_chunks (chunk_id text)")
        with pytest.raises(UnsafeTestDatabaseError, match=r"public\.knowledge_chunks"):
            assert_not_application_database(connection)
        connection.rollback()

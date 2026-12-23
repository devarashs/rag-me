"""Choose the database for integration tests, and refuse the application's own.

Integration tests create schemas and delete rows, and a test once deleted real
data through the app's `DATABASE_URL` (2026-10-07). So they only ever use
`TEST_DATABASE_URL`, and two independent checks must pass before anything is
written:

1. The URL must not name the same database as `DATABASE_URL`.
2. That database must not hold the app's `public` tables. This catches the app's
   URL pasted into `TEST_DATABASE_URL` where `DATABASE_URL` itself is not set.

No message includes a URL, because it contains the database password.
"""

from collections.abc import Iterable

import psycopg
from psycopg.conninfo import conninfo_to_dict

TEST_DATABASE_VARIABLE = "TEST_DATABASE_URL"
APP_DATABASE_VARIABLE = "DATABASE_URL"
# Every table the migrations create.
APP_TABLES = ("knowledge_chunks", "rate_limit_counters")

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


class UnsafeTestDatabaseError(Exception):
    """Raised when the configured test database is, or may be, the application's."""


def select_test_database_url(
    test_url: str | None, application_urls: Iterable[str | None]
) -> str | None:
    """Return the URL integration tests may use, or None if none is configured.

    Args:
        test_url: The value of `TEST_DATABASE_URL`.
        application_urls: Every known value of `DATABASE_URL` (the environment
            and `.env` may differ). Only compared against, never returned.

    Raises:
        UnsafeTestDatabaseError: If `TEST_DATABASE_URL` names the application's
            database, or either URL cannot be parsed well enough to tell.
    """
    test_url = (test_url or "").strip()
    if not test_url:
        return None
    test_identity = _database_identity(test_url, TEST_DATABASE_VARIABLE)

    for application_url in application_urls:
        if not application_url or not application_url.strip():
            continue
        if test_identity == _database_identity(application_url.strip(), APP_DATABASE_VARIABLE):
            raise UnsafeTestDatabaseError(
                f"Refusing to run: {TEST_DATABASE_VARIABLE} and {APP_DATABASE_VARIABLE} name "
                "the same database. Integration tests need a separate one."
            )
    # Tests set a per-session search_path, which Neon's `-pooler` host (PgBouncer
    # in transaction mode) does not keep, so connect to the direct host instead.
    return test_url.replace("-pooler.", ".", 1)


def assert_not_application_database(connection: psycopg.Connection) -> None:
    """Stop before any write if the app's tables exist in the `public` schema.

    Tests migrate only throwaway schemas, so a test database never has them.

    Raises:
        UnsafeTestDatabaseError: If any application table is found.
    """
    for table_name in APP_TABLES:
        row = connection.execute("SELECT to_regclass(%s)", [f"public.{table_name}"]).fetchone()
        if row is None or row[0] is not None:
            raise UnsafeTestDatabaseError(
                f"Refusing to run: the {TEST_DATABASE_VARIABLE} database has a "
                f"public.{table_name} table, so it looks like the application's database. "
                "Use an empty database."
            )


def _database_identity(database_url: str, variable_name: str) -> tuple[str, int, str]:
    """(host, port, database name), ignoring credentials, options and Neon's pooler suffix."""
    try:
        parameters = conninfo_to_dict(database_url)
    except psycopg.ProgrammingError:
        # Not re-raised: the parser's own message can echo parts of the URL.
        parameters = {}
    host = str(parameters.get("host") or "").lower().rstrip(".")
    port = str(parameters.get("port") or "5432")
    database_name = str(parameters.get("dbname") or "")
    # Several hosts, or a `hostaddr` overriding the host, would connect somewhere
    # this comparison does not see.
    is_ambiguous = "," in host or "hostaddr" in parameters or not port.isdecimal()
    if not host or not database_name or is_ambiguous:
        raise UnsafeTestDatabaseError(
            f"Refusing to run: {variable_name} must be a Postgres URL that names one host, one "
            "port and a database, without hostaddr, so the test and application databases can "
            "be told apart."
        )
    if host in _LOCAL_HOSTS:
        host = "localhost"
    return host.replace("-pooler.", ".", 1), int(port), database_name

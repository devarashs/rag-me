"""Shared fixtures. Integration tests run against TEST_DATABASE_URL, never the app's
DATABASE_URL, each inside a throwaway schema that is dropped afterwards."""

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from dotenv import dotenv_values
from pgvector.psycopg import register_vector
from sqlalchemy import create_engine, pool, text

from rag_me.database import sqlalchemy_url
from tests.integration_database import (
    APP_DATABASE_VARIABLE,
    APP_TABLES,
    TEST_DATABASE_VARIABLE,
    UnsafeTestDatabaseError,
    assert_not_application_database,
    select_test_database_url,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def integration_database_url() -> str:
    """The checked test database URL; see tests/integration_database.py.

    Skips when none is configured, except in CI, where a skipped suite would
    look like a passing one.
    """
    dotenv_variables = dotenv_values(PROJECT_ROOT / ".env")
    try:
        database_url = select_test_database_url(
            os.environ.get(TEST_DATABASE_VARIABLE) or dotenv_variables.get(TEST_DATABASE_VARIABLE),
            [os.environ.get(APP_DATABASE_VARIABLE), dotenv_variables.get(APP_DATABASE_VARIABLE)],
        )
        if database_url is None:
            message = f"integration test needs {TEST_DATABASE_VARIABLE} (environment or .env)"
            if os.environ.get("CI"):
                pytest.fail(message)
            pytest.skip(message)
        with psycopg.connect(database_url, autocommit=True) as connection:
            assert_not_application_database(connection)
    except UnsafeTestDatabaseError as error:
        pytest.fail(str(error), pytrace=False)
    return database_url


@pytest.fixture
def migrated_schema_connection(integration_database_url: str) -> Iterator[psycopg.Connection]:
    """An autocommit connection whose search_path is a fresh, fully migrated schema."""
    database_url = integration_database_url
    schema = f"test_{uuid.uuid4().hex[:12]}"

    engine = create_engine(sqlalchemy_url(database_url), poolclass=pool.NullPool)
    with engine.begin() as setup_connection:
        # Installed in `public` before the migrations run: on an empty database
        # they would otherwise install it in the throwaway schema, and dropping
        # that schema would drop the extension. `public` stays on the path so
        # the `vector` type resolves.
        setup_connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector SCHEMA public"))
        setup_connection.execute(text(f'CREATE SCHEMA "{schema}"'))
        setup_connection.execute(text(f'SET search_path TO "{schema}", public'))
        alembic_config = Config(str(PROJECT_ROOT / "alembic.ini"))
        alembic_config.attributes["connection"] = setup_connection
        alembic_config.attributes["version_table_schema"] = schema
        command.upgrade(alembic_config, "head")

    connection = psycopg.connect(database_url, autocommit=True)
    try:
        connection.execute(f'SET search_path TO "{schema}", public')
        for table_name in APP_TABLES:
            assert_table_resolves_to_schema(connection, table_name, schema)
        register_vector(connection)
        yield connection
    finally:
        connection.execute(f'DROP SCHEMA "{schema}" CASCADE')
        connection.close()
        engine.dispose()


def assert_table_resolves_to_schema(
    connection: psycopg.Connection, table_name: str, schema: str
) -> None:
    """Stop the test unless the unqualified table name resolves into `schema`.

    Tests delete rows. If the throwaway schema lacked the table, the name would
    fall through the search_path to `public` and the test would delete real data,
    which is exactly what happened once (2026-10-07) before the version-table fix.
    """
    row = connection.execute(
        """
        SELECT n.nspname
        FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.oid = to_regclass(%s)
        """,
        [table_name],
    ).fetchone()
    resolved_schema = row[0] if row else None
    if resolved_schema != schema:
        pytest.fail(
            f"Refusing to run: {table_name} resolves to schema {resolved_schema!r}, "
            f"not the throwaway schema {schema!r}"
        )

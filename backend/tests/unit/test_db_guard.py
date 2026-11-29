"""The test-database guard (tests/db_guard.py): pure function tests over fake URLs. Nothing here connects anywhere."""

from __future__ import annotations

import pytest

from tests import db_guard
from tests.db_guard import UnsafeTestDatabase, assert_safe_to_drop, assert_server_is_not_live, resolve_test_target

OK_TEST = "postgresql+psycopg://u:SECRETPW@lmf-testpg:5432/lmf_quant_test1"
OK_APP = "postgresql+psycopg://u:SECRETPW@lmf-testpg:5432/lmf_quant_test1"
LIVE_APP = "postgresql+psycopg://lmf:app_pw_example@localhost:5433/lmf_quant"      # a live-looking application URL


def env(test: str | None = OK_TEST, **extra: str) -> dict[str, str]:
    e = dict(extra)
    if test is not None:
        e["LMF_TEST_DATABASE_URL"] = test
    return e


def refused(test: str | None, app: str = OK_APP, match: str = "", **extra: str) -> None:
    with pytest.raises(UnsafeTestDatabase, match=match) as ei:
        resolve_test_target(env(test, **extra), app)
    assert "SECRETPW" not in str(ei.value) and "app_pw_example" not in str(ei.value)   # never a credential in the message


def test_accepts_the_isolated_target():
    assert resolve_test_target(env(), OK_APP) == OK_TEST
    for name in ("lmf_quant_test", "lmf_quant_test2", "lmf_quant_test17", "scratch_test"):
        url = f"postgresql+psycopg://u:p@lmf-testpg:5432/{name}"
        assert resolve_test_target(env(url), url) == url


def test_missing_or_blank_env_is_refused_no_derivation_from_the_app_url():
    refused(None, match="not set")
    refused("", match="not set")
    refused("   ", match="not set")


@pytest.mark.parametrize("host", ["db", "DB", "db.", "lmf-quant-db-1", "lmf-quant-db-2", "lmf-quant_db_1", "lmf-quant-anything"])
def test_live_hosts_are_refused_even_when_allow_listed(host):
    url = f"postgresql+psycopg://u:p@{host}:5432/lmf_quant_test1"
    refused(url, app=url, match="live-looking|not in LMF_TEST_DB_ALLOWED_HOSTS")
    refused(url, app=url, LMF_TEST_DB_ALLOWED_HOSTS=f"{host},lmf-testpg", match="live-looking")      # deny beats allow


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "::1"])
def test_live_port_5433_is_refused_on_any_host(host):
    h = f"[{host}]" if ":" in host else host
    url = f"postgresql+psycopg://u:p@{h}:5433/lmf_quant_test1"
    refused(url, match="live-looking", LMF_TEST_DB_ALLOWED_HOSTS=host)
    other = "postgresql+psycopg://u:p@lmf-testpg:5433/lmf_quant_test1"
    refused(other, match="live-looking")                                  # 5433 is the live mapping whatever the host


def test_loopback_on_the_default_port_is_still_not_allow_listed():
    refused("postgresql+psycopg://u:p@localhost:5432/lmf_quant_test1", match="not in LMF_TEST_DB_ALLOWED_HOSTS")
    refused("postgresql+psycopg://u:p@10.0.0.9:5432/lmf_quant_test1", match="not in LMF_TEST_DB_ALLOWED_HOSTS")


def test_the_allow_list_is_explicit_and_configurable():
    url = "postgresql+psycopg://u:p@my-test-server:5432/lmf_quant_test1"
    refused(url, app=url, match="not in LMF_TEST_DB_ALLOWED_HOSTS")
    assert resolve_test_target(env(url, LMF_TEST_DB_ALLOWED_HOSTS="my-test-server"), url) == url
    assert resolve_test_target(env(url, LMF_TEST_DB_ALLOWED_HOSTS=" Other , My-Test-Server "), url) == url
    refused(OK_TEST, LMF_TEST_DB_ALLOWED_HOSTS="my-test-server", match="not in LMF_TEST_DB_ALLOWED_HOSTS")


@pytest.mark.parametrize("name", ["lmf_quant", "postgres", "lmf_quant_testx", "lmf_quant_prod", "lmf_quant_test_migr", "test", "mydb"])
def test_database_names_that_are_not_test_names_are_refused(name):
    refused(f"postgresql+psycopg://u:p@lmf-testpg:5432/{name}", match="live database|lmf_quant_test<N>")


def test_live_name_on_an_allowed_host_is_refused():
    refused("postgresql+psycopg://u:p@lmf-testpg:5432/lmf_quant", match="is the live database")


def test_missing_database_or_garbage_urls():
    refused("postgresql+psycopg://u:p@lmf-testpg:5432", match="no database name")
    refused("postgresql+psycopg://u:p@lmf-testpg:5432/", match="no database name")
    refused("not a url", match="not a parseable")
    refused("sqlite:///lmf_quant_test.db", match="PostgreSQL")
    refused("postgresql+psycopg:///lmf_quant_test1", match="no explicit host")


@pytest.mark.parametrize("query", ["host=db", "hostaddr=10.0.0.5", "port=5433", "dbname=lmf_quant", "service=live", "HOST=db"])
def test_libpq_overrides_in_the_query_string_are_refused(query):
    refused(f"postgresql+psycopg://u:p@lmf-testpg:5432/lmf_quant_test1?{query}", match="overrides")


@pytest.mark.parametrize("var", ["PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE"])
def test_libpq_environment_redirects_are_refused(var):
    refused(OK_TEST, match=var, **{var: "x"})


def test_multi_host_urls_are_refused():
    refused("postgresql+psycopg://u:p@lmf-testpg,db:5432/lmf_quant_test1", match="several hosts")


def test_application_url_must_also_be_isolated():
    """get_engine() inside the tests uses settings.database_url: pointing it at live defeats the test URL guard."""
    refused(OK_TEST, app=LIVE_APP, match=r"application URL")
    refused(OK_TEST, app="postgresql+psycopg://u:p@db:5432/lmf_quant", match=r"application URL")
    refused(OK_TEST, app="postgresql+psycopg://u:p@lmf-testpg:5432/lmf_quant", match="names the live database")
    refused(OK_TEST, app="garbage", match="not a parseable")
    # the host rule applies to the app URL on its own, whatever its database name (a test-looking name on live is still live)
    refused(OK_TEST, app="postgresql+psycopg://u:p@db:5432/lmf_quant_test3", match=r"application URL.*live-looking")
    refused(OK_TEST, app="postgresql+psycopg://u:p@localhost:5433/lmf_quant_test3", match=r"application URL.*live-looking")
    refused(OK_TEST, app="postgresql+psycopg://u:p@some-other-host:5432/lmf_quant_test3", match=r"application URL.*not in")
    # a different test database on the allowed host is fine (the app database may differ from the test one)
    assert resolve_test_target(env(), "postgresql+psycopg://u:p@lmf-testpg:5432/lmf_quant_test3") == OK_TEST


def test_test_url_equal_to_the_live_app_url_is_refused():
    refused(LIVE_APP, app=LIVE_APP, match="live-looking")
    refused("postgresql+psycopg://lmf:app_pw_example@db:5432/lmf_quant", app=LIVE_APP, match="live-looking")


def test_a_server_that_holds_the_live_database_is_refused():
    assert_server_is_not_live(["postgres", "lmf_quant_test1", "template1"])
    with pytest.raises(UnsafeTestDatabase, match="live server"):
        assert_server_is_not_live(["postgres", "lmf_quant", "lmf_quant_test1"])


def test_drop_target_is_revalidated():
    assert_safe_to_drop(OK_TEST, {})
    for bad in ("postgresql+psycopg://u:p@db:5432/lmf_quant_test1",
                "postgresql+psycopg://u:p@lmf-testpg:5432/lmf_quant",
                "postgresql+psycopg://u:p@lmf-testpg:5432/postgres",
                "postgresql+psycopg://u:p@localhost:5433/lmf_quant_test1"):
        with pytest.raises(UnsafeTestDatabase):
            assert_safe_to_drop(bad, {})


def test_conftest_uses_the_guard_and_drop_all_is_behind_it():
    """Structural pin: drop_all must stay after both guard calls and _test_url must not fall back to a derived URL."""
    from pathlib import Path

    src = (Path(__file__).resolve().parents[1] / "conftest.py").read_text(encoding="utf-8")
    assert "resolve_test_target" in src and "assert_safe_to_drop" in src and "assert_server_is_not_live" in src
    assert src.index("assert_safe_to_drop(url") < src.index("drop_all(engine)")
    assert src.index("assert_server_is_not_live") < src.index("CREATE DATABASE")
    assert '_test"' not in src.split("def _test_url")[1].split("def pytest_collection_finish")[0]
    assert db_guard.LIVE_DB_NAMES == {"lmf_quant"}


# --- B4.1.0c: the per-test committed-state cleanup (tests/db_state.py) is behind the same guard ----------------------

@pytest.mark.parametrize("url", [
    "postgresql+psycopg://u:p@db:5432/lmf_quant_test1",            # the live compose host
    "postgresql+psycopg://u:p@lmf-quant-db-1:5432/lmf_quant_test1",
    "postgresql+psycopg://u:p@localhost:5433/lmf_quant_test1",     # the live published port
    "postgresql+psycopg://u:p@lmf-testpg:5432/lmf_quant",          # the live database name on an allowed host
    "postgresql+psycopg://u:p@lmf-testpg:5432/postgres",
    "postgresql+psycopg://u:p@elsewhere:5432/lmf_quant_test1",     # not allow-listed
])
def test_the_truncate_of_the_state_cleanup_refuses_a_live_target_before_connecting(url, monkeypatch):
    """``db_state.truncate_all`` / ``check_and_clean`` re-validate the engine's URL: an unsafe target raises before any
    connection is opened (the engine below would fail to connect anyway; the error must be the guard's, not a network one)."""
    from sqlalchemy import create_engine

    from tests import db_state

    monkeypatch.delenv("LMF_TEST_DB_ALLOWED_HOSTS", raising=False)
    eng = create_engine(url)
    with pytest.raises(UnsafeTestDatabase):
        db_state.truncate_all(eng)
    db_state._ACTIVE.clear()
    with pytest.raises(UnsafeTestDatabase):
        db_state.check_and_clean(eng, "unit")      # the read-only probe is guarded too: no connection to a non-test target

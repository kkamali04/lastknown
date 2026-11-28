"""Privacy boundaries and successful-backend warning retention in the retest driver."""
import importlib.util
from pathlib import Path
import subprocess

spec=importlib.util.spec_from_file_location("evidence_retest",Path(__file__).with_name("run.py"))
driver=importlib.util.module_from_spec(spec); spec.loader.exec_module(driver)


def test_scope_is_preserved_only_for_existing_profile_queries(monkeypatch):
    monkeypatch.setenv("RECALL_AGENT","test-agent")
    monkeypatch.setenv("RECALL_PROJECT","test-project")
    monkeypatch.setenv("RECALL_TEAM","test-team")
    monkeypatch.setenv("RECALL_DB","unrelated-location")
    clean=driver.environment(Path("isolated"))
    scoped=driver.environment(Path("explicit-profile"),True)
    assert not any(k in clean for k in driver.SCOPE_KEYS)
    assert [scoped[k] for k in driver.SCOPE_KEYS]==["test-agent","test-project","test-team"]
    assert "RECALL_DB" not in scoped


def test_a_successful_query_retains_stderr_and_scope(monkeypatch):
    monkeypatch.setenv("RECALL_AGENT","test-agent")
    def run(args,**kwargs):
        assert kwargs["env"]["RECALL_AGENT"]=="test-agent"
        assert args[-2:]==["--","--context"]
        return subprocess.CompletedProcess(args,0,"[]","bge: no vectors stored; keyword fallback\n")
    monkeypatch.setattr(driver.subprocess,"run",run)
    hits,elapsed,warning=driver.query(Path("recall"),Path("profile"),"--context",1200,preserve_scope=True)
    assert hits==[] and elapsed>=0 and "no vectors stored" in warning

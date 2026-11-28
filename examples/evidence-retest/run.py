#!/usr/bin/env python3
"""One-pass evidence retest. Python 3.10+, stdlib only. No downloads or embeddings.

Default: synthetic notes in a temporary HOME. Optional --quiz/--quiz-home runs
queries against an explicitly selected existing profile without index/embed/save.
Only private-review.json contains private query/output text; report.json omits it.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import tempfile
import time


SCOPE_KEYS = ("RECALL_AGENT", "RECALL_PROJECT", "RECALL_TEAM")


def environment(home, preserve_scope=False):
    env = {k: v for k, v in os.environ.items() if not k.startswith("RECALL_")}
    if preserve_scope:
        env.update({k: os.environ[k] for k in SCOPE_KEYS if k in os.environ})
    env.update(HOME=str(home), USERPROFILE=str(home), NO_COLOR="1")
    return env


def execute(binary, home, args, preserve_scope=False):
    started = time.perf_counter()
    p = subprocess.run([str(binary), *args], env=environment(home, preserve_scope),
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    return p, round(time.perf_counter() - started, 6)


def require(binary, home, args):
    p, elapsed = execute(binary, home, args)
    if p.returncode:
        raise RuntimeError(f"synthetic command failed ({p.returncode}): {args!r}\n{p.stderr}")
    return p.stdout, elapsed


def query(binary, home, text, context=None, channels="fts5", preserve_scope=False):
    args = ["--color", "never", "query", "--no-daemon", "-c", channels, "-k", "5", "--json"]
    if context is not None:
        args += ["--context", str(context)]
    proc, elapsed = execute(binary, home, args + ["--", text], preserve_scope)
    if proc.returncode:
        raise RuntimeError(f"query failed ({proc.returncode}); stderr: {proc.stderr}")
    hits = json.loads(proc.stdout)
    if not isinstance(hits, list):
        raise RuntimeError("query did not return a JSON list")
    return hits, elapsed, proc.stderr


def identity(hits):
    return [{k: h.get(k) for k in ("doc_id", "id", "vault_path", "rank", "score", "scores", "ranks", "rrf", "source")} for h in hits]


def synthetic(binary, home, updated, repeats):
    home.mkdir(); vault = home.parent / (home.name + "-notes"); vault.mkdir()
    note = vault / "gateway.md"
    body = ("# Signal gateway\n\nThe gateway is a small request router maintained for internal tooling "
            "and development automation.\n\nOperator setting: PORT=43127.\nOnly reader: background worker.\n"
            "Private address: 192.168.44.23.\n\n" + "A separate background section. " * 130 + "\nDistant appendix: violet.\n")
    note.write_text(body, encoding="utf-8")
    require(binary, home, ["settings", "set", "vault", str(vault)])
    require(binary, home, ["index"])
    default, _, _ = query(binary, home, "Signal gateway")
    compact, _, _ = query(binary, home, "Signal gateway", 0 if updated else None)
    check = {}
    def checkit(name, value):
        check[name] = bool(value)
    checkit("compact_hides_nearby_answer", compact and "43127" not in compact[0].get("snippet", ""))
    checkit("default_shows_nearby_answer", default and "43127" in default[0].get("snippet", ""))
    checkit("stored_ip_stays_masked", default and "192.168.44.23" not in json.dumps(default))
    checkit("redacted_address_marker_visible", default and "[IP]" in default[0].get("snippet", ""))
    checkit("redaction_locations_present", default and default[0].get("redactions"))
    timings = []
    if updated:
        for n in (64, 1200, 2400, 8192):
            hits, _, _ = query(binary, home, "Signal gateway", n)
            checkit(f"context_{n}_bounded", hits and all(len(h.get("snippet", "")) <= n for h in hits))
            checkit(f"context_{n}_ranking_unchanged", identity(hits) == identity(compact))
    for _ in range(repeats):
        _, elapsed, _ = query(binary, home, "Signal gateway")
        timings.append(elapsed)
    time.sleep(1.1)
    note.write_text(body.replace("43127", "43128"), encoding="utf-8")
    changed, _, _ = query(binary, home, "Signal gateway")
    checkit("answer_edit_flagged_stale", changed and changed[0].get("stale") is True)
    checkit("indexed_answer_not_silently_replaced", changed and "43127" in changed[0].get("snippet", ""))
    note.write_text(body.replace("violet", "orange"), encoding="utf-8")
    distant, _, _ = query(binary, home, "Signal gateway")
    checkit("distant_edit_passage_unchanged", distant and distant[0].get("stale") is False
            and "passage unchanged" in distant[0].get("stale_note", ""))
    note.unlink()
    gone, _, _ = query(binary, home, "Signal gateway")
    checkit("deleted_source_flagged", gone and gone[0].get("deleted") is True)
    return {"checks": check, "all_candidate_checks_pass": all(check.values()) if updated else None,
            "query_seconds": timings, "median_seconds": statistics.median(timings) if timings else None,
            "timing_contract": "fresh CLI process per query, warm OS cache, FTS5 only; synthetic, not a quality benchmark"}


def binary_info(binary, home):
    version, _ = require(binary, home, ["--version"])
    return {"version": version.strip(), "sha256": hashlib.sha256(binary.read_bytes()).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--candidate", required=True, type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("--output", required=True, type=Path, help="new directory; never overwritten")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--quiz", type=Path, help='optional JSON list: [{"id":"P1","query":"..."}]; no automatic answer grading')
    p.add_argument("--quiz-home", type=Path, help="HOME of an existing indexed profile, only with --quiz")
    p.add_argument("--channels", choices=["fts5", "bge", "fts5,bge"], default="fts5,bge")
    a = p.parse_args()
    if not 1 <= a.repeats <= 30: p.error("--repeats must be 1..30")
    if bool(a.quiz) != bool(a.quiz_home): p.error("--quiz and --quiz-home must be supplied together")
    for binary in [a.candidate, a.baseline]:
        if binary and not binary.is_file(): p.error(f"binary does not exist: {binary}")
    if not shutil.which("rg"): p.error("ripgrep (rg) is required on PATH for indexing")
    a.candidate = a.candidate.resolve()
    if a.baseline: a.baseline = a.baseline.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    report = {"schema": 1, "platform": {"system": platform.system(), "release": platform.release(), "machine": platform.machine(), "python": platform.python_version()},
              "ranking_changes_intended": False, "private_text_in_report": False}
    with tempfile.TemporaryDirectory(prefix="lastknown-evidence-") as tmp:
        root = Path(tmp)
        report["candidate"] = binary_info(a.candidate, root)
        report["candidate"]["synthetic"] = synthetic(a.candidate, root / "candidate", True, a.repeats)
        if a.baseline:
            report["baseline"] = binary_info(a.baseline, root)
            report["baseline"]["synthetic"] = synthetic(a.baseline, root / "baseline", False, a.repeats)
    if a.quiz:
        if not (a.quiz_home / ".recall" / "recall.db").is_file(): p.error("--quiz-home has no .recall/recall.db")
        items = json.loads(a.quiz.read_text(encoding="utf-8-sig"))
        if not isinstance(items, list) or not 1 <= len(items) <= 200: p.error("quiz must contain 1..200 questions")
        private = []; summary = []; quiz_valid = True
        scope = {k: os.environ.get(k, "") for k in SCOPE_KEYS}
        report["quiz_scope"] = {"mode": "scoped" if any(scope.values()) else "operator",
                                "identity_sha256": hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest()}
        knobs = {}
        for key in ("stale_penalty", "recency_boost", "freshness_check"):
            proc, _ = execute(a.candidate, a.quiz_home, ["settings", "get", key], preserve_scope=True)
            value = proc.stdout.strip()
            knobs[key] = value if value in ("on", "off", "true", "false", "lazy") or value.replace(".", "", 1).isdigit() else "unavailable"
        report["quiz_ranking_settings"] = knobs
        for i, item in enumerate(items):
            if not isinstance(item, dict) or not isinstance(item.get("query"), str): p.error("each question needs query text")
            row = {"question": i + 1}; outputs = {}; warnings = {}; errors = {}
            for name, context in [("compact", 0), ("default", 1200), ("long", 2400)]:
                try:
                    hits, elapsed, stderr = query(a.candidate, a.quiz_home, item["query"], context, a.channels, preserve_scope=True)
                except (RuntimeError, subprocess.TimeoutExpired, OSError, json.JSONDecodeError) as error:
                    # Preserve other questions when one fails; private error text
                    # stays local while the shared report includes only its hash.
                    detail = str(error); errors[name] = detail; quiz_valid = False
                    outputs[name] = []; warnings[name] = ""
                    row[name] = {"execution_error": True, "error_sha256": hashlib.sha256(detail.encode()).hexdigest()}
                    continue
                outputs[name] = hits
                warnings[name] = stderr
                degraded = any(marker in stderr.lower() for marker in ("onnx runtime", "no vectors stored", "not compiled", "unknown channel", "bge: failed", "bge unavailable", "rescue"))
                if degraded: quiz_valid = False
                row[name] = {"seconds": elapsed, "hits": len(hits), "shown_characters": [len(h.get("snippet", "")) for h in hits],
                             "stale": [h.get("stale") for h in hits], "context_selection": [h.get("context", {}).get("selection") for h in hits],
                             "stderr_present": bool(stderr), "stderr_sha256": hashlib.sha256(stderr.encode()).hexdigest(), "degraded_backend_warning": degraded}
            row["ranking_identical"] = None if errors else identity(outputs["compact"]) == identity(outputs["default"]) == identity(outputs["long"])
            summary.append(row); private.append({"question": i + 1, "original": item, "outputs": outputs, "stderr": warnings, "errors": errors})
        report["quiz"] = {"channels": a.channels, "execution_valid": quiz_valid, "questions": summary, "answer_scores": "not graded; read private-review.json using the frozen original key"}
        (a.output / "private-review.json").write_text(json.dumps(private, ensure_ascii=False, indent=2), encoding="utf-8")
    (a.output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    passed = report["candidate"]["synthetic"]["all_candidate_checks_pass"]
    print(f"Synthetic candidate checks: {'PASS' if passed else 'FAIL'}. Report: {a.output / 'report.json'}")
    if a.quiz: print("Private query/excerpt text remains in private-review.json. Do not share it without reviewing it.")
    if a.quiz and not quiz_valid: print("Quiz execution had errors or channel warnings; the consolidated report retains them.")
    return 0 if passed and (not a.quiz or quiz_valid) else 1


if __name__ == "__main__":
    raise SystemExit(main())

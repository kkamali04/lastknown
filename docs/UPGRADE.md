# Upgrade and retest: 0.1.1-alpha.1

This update changes evidence excerpts across the CLI, daemon, MCP and UI. It uses
the existing index and BGE embeddings. Do not re-index or re-embed merely to upgrade.
Pulling source alone does not update an installed binary or MCP server.

## Update an existing alpha installation

1. Locate the actual executable, HOME/profile, configured notes folder and MCP server
   used by the client. Record the version and executable SHA256. A separate benchmark
   HOME is a separate profile; keep it selected explicitly when running that quiz.
2. Download the matching package and `SHA256SUMS.txt` from
   [v0.1.1-alpha.1](https://github.com/kkamali04/lastknown/releases/tag/v0.1.1-alpha.1).
   Check the archive SHA256 before extraction, then verify its `MANIFEST-SHA256.txt`
   and `BUILD-INFO.json`. macOS Apple Silicon uses `lastknown-macos-arm64.tar.gz`.
   Intel Mac has no validated package. Extract the whole archive into a new directory.
3. Run its `examples/evidence-retest/run.py` against the packaged
   `prebuilt/release/recall` (`recall.exe` on Windows), with a new output directory.
   This uses disposable synthetic notes. Stop on a failure; keep the incumbent installed.
4. Stop the existing daemon with its current executable's `daemon down` command and
   close the running Lastknown UI/MCP connection. Preserve only the small incumbent
   executable and `mcp/recall_mcp.py` in a local rollback directory, recording their
   hashes and original paths. No copy of notes, database or model cache is required
   for this update. Do not delete the incumbent until both replacements are ready.
5. For the standard alpha layout, replace `~/.recall/bin/recall` (or `recall.exe`)
   with the verified package's `prebuilt/release/recall`, and replace
   `~/.recall/mcp/recall_mcp.py` with its `mcp/recall_mcp.py`. Retain executable
   permission on Unix. The pinned ORT/model and MCP requirement range are unchanged
   from v0.1.0-alpha.1, so retain the existing runtime, model and venv. For a custom
   layout, update the actual paths discovered in step 1. If the client points at
   an old checkout's server, update only its Lastknown server path to the installed
   matching server, preserving unrelated client entries.
6. Check the installed `--version` is `0.1.1-alpha.1` and its SHA256 equals
   `BUILD-INFO.json`'s `binary_sha256`. Run `doctor embed`, then the package's
   `mcp/smoke_handshake.py --server /actual/installed/recall_mcp.py` with the
   existing venv Python and `RECALL_EXE` set to the updated executable. Reconnect
   the client. Restart the daemon only if it was running before the update.

Keep the original settings, environment, notes folder, database, model files, capture
choices and autostart configuration. The fresh-install wrapper sets a vault and
rewrites `env.sh`/`env.ps1`; use the selective replacement above for this upgrade.

The native release workflow validates a fresh install on each listed platform. The
selective upgrade also needs the checks above on the existing installation. Reusing
the old index has been exercised locally; private-corpus answer quality needs its
own quiz. Neither check establishes support for every OS version.

## Roll back

Stop the updated daemon/UI/MCP connection. Restore both saved files to their original
paths, check their recorded hashes/version, and reconnect the client. Restart the
old daemon only if previously used. Settings and corpus remain in place. Alternatively,
obtain matching files from the immutable
[v0.1.0-alpha.1 package](https://github.com/kkamali04/lastknown/releases/tag/v0.1.0-alpha.1).
A Git revert changes source; it does not replace an already installed runtime.
`--context 0` keeps compact excerpts on the new runtime without a rollback.

## One prompt for the testing agent

> Update my existing Lastknown installation to the prebuilt v0.1.1-alpha.1 release
> from https://github.com/kkamali04/lastknown. Read docs/UPGRADE.md and follow its
> checksum, isolated smoke test, installed binary/MCP replacement and rollback steps.
> Detect my Mac architecture; use the Apple Silicon package if it matches. Preserve
> my notes, index, embeddings, settings, original quiz/results and capture/autostart
> choices. Do not run index/embed, change privacy settings or enable new hooks.
>
> Then perform the one-pass retest described in examples/evidence-retest/README.md,
> using the original 20 questions, frozen key, original benchmark HOME, fts5,bge and
> top 5. Collect context 0/1200/2400 in one run. Score the full shown text with the
> original PASS/PARTIAL/FAIL/LIE rubric; keep answer-file@1/@5 and answer-visible
> scores separate. Mark C5's stale source/key and any backend warnings explicitly.
> Do not silently replace missing original quiz material or call a new quiz the
> old benchmark. Any edited-source probes must use disposable copies of the notes.
>
> Return one consolidated report: installed version/hash, synthetic results,
> per-question scores, rank/order changes, freshness/redaction issues and failures.
> Share report.json and an anonymized score table; keep private-review.json, raw
> questions, paths and corpus local. If a step is blocked, record it once and finish
> the remaining safe checks. No full benchmark rebuild or MemPalace rerun is needed.

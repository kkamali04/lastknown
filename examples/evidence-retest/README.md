# One-pass evidence retest

This is a focused check of the 0.1.1-alpha.1 evidence-context candidate. It does not
re-run MemPalace, download models, rebuild a private corpus or enable capture/hooks.
The default test only writes synthetic notes in a temporary profile and removes it
afterward. Python 3.10+, ripgrep and a candidate binary are required.

```sh
python3 examples/evidence-retest/run.py --candidate /absolute/path/to/recall --output ./evidence-result
# Optional unchanged alpha binary, evaluated in its own synthetic profile:
python3 examples/evidence-retest/run.py --candidate /path/to/new/recall --baseline /path/to/old/recall --output ./evidence-comparison
```

On Windows use `py` and paths to `recall.exe`. The output directory must be new.
The candidate should pass all synthetic checks: nearby answer visibility, unchanged
ranks/scores at different context budgets, masked addresses, redaction locations,
expanded-passage freshness, distant edits and deleted files. Baseline failures are
recorded as observations, not as a candidate test failure. Timings are a fresh CLI
process per query with warm OS cache, five repetitions, FTS5 only on a tiny synthetic
corpus. They are not the private comparison's timings or an accuracy benchmark.
The incumbent may correctly report an unchanged compact passage when an answer
outside that passage was edited; the expanded candidate must flag the included
answer as changed. That difference is expected, rather than an incumbent safety fault.

For the original quiz, an agent can convert the existing 20 questions into a local
JSON file with this shape. Keep the original answer key and question order frozen.

```json
[{"id":"P1","query":"Which local port does the model gateway listen on?"}]
```

Then run once against the **same existing indexed profile**:

```sh
python3 examples/evidence-retest/run.py --candidate /path/to/new/recall --output ./quiz-result --quiz ./questions-private.json --quiz-home /path/to/the-original-test-HOME --channels fts5,bge
```

`--quiz-home` is the HOME directory containing `.recall/recall.db`, not `.recall`
itself. It is an explicit opt-in to use that profile. Only `query --no-daemon` and
three read-only `settings get` probes run there; the CLI can perform its normal
schema initialization and error logging.
No `index`, `embed`, `save`, settings update or daemon operation is run on it.
The existing local model/runtime must already work. The script removes inherited
overrides except `RECALL_AGENT`, `RECALL_PROJECT` and `RECALL_TEAM`, which preserve
the quiz reader's scope. Use the durable settings from the original test profile.
Shared scope metadata contains a mode and identity hash, not the names.

The quiz runs each question at 0, 1200 and 2400 characters. `report.json` includes
versions, binary hashes, OS/architecture, mechanical checks, result counts, timing,
freshness flags, ranking settings, safe warning indicators and rank parity; it omits
queries, file paths and excerpts. A nonzero `stale_penalty` can reorder final results
when a longer excerpt changes freshness, so assess parity under the recorded settings.
`private-review.json` contains the queries, complete hits and stderr **for local scoring**.
Do not send that private file without inspecting it. The script does not infer PASS
from substring matching or silently update a stale answer key.

## One message for the testing agent

> Please complete this as one bounded retest and return one consolidated report.
> Use the supplied 0.1.1-alpha.1 candidate; verify `--version` and record its SHA256.
> Preserve the installed incumbent binary, its original outputs, quiz and index.
> Run the synthetic check above first. If no native candidate binary was supplied,
> build the supplied source separately using `cargo build --release --locked --jobs 2`;
> do not install it over the incumbent or re-index/re-embed the corpus. If a build or
> dependency fails, record the exact blocker once and finish the evidence collection
> that remains possible. Do not repeatedly request private corpus contents.
>
> Locate the existing 20-question quiz, frozen answer key and original raw results
> from the previous comparison. Convert questions to the JSON shape above and run
> the three context budgets against the original test HOME, same corpus and settings,
> with fts5,bge and top 5. Check warnings for unavailable BGE; keyword fallback is not
> a valid hybrid run. Record unchanged document order/scores separately from excerpts.
>
> Read each complete top-five output and score the original PASS/PARTIAL/FAIL/LIE
> rubric, keeping answer-document@1, answer-document@5 and answer-visible scores
> separate. Return one row per question and budget, first answer-file rank, visible
> outcome, excerpt character count, redaction impact and stale/superseded issues.
> Mark C5's stale source/key explicitly; don't repair its answer silently. If original
> quiz material is unavailable, report that limit and the synthetic result; do not
> invent replacement questions and call them the original benchmark.
>
> Repeat the three edited-source freshness probes only on disposable copies, never
> the original notes. Record the exact commands, pre/post file hashes and the three
> outcomes: passage changed, file changed/passage intact, fresh. Report any unchecked
> outcome separately. No need to rerun MemPalace if its version/configuration/corpus
> and original outputs are unchanged; otherwise label a new run independently.
>
> For performance, distinguish a fresh CLI process from a warm daemon and a warm OS
> cache from a cold cache. Use repeated queries, report median/p95, and measure peak
> RSS/swap before asserting memory pressure. Do not infer swapping from long build
> time. No full re-embedding or expensive benchmark is needed for this excerpt patch.
>
> Return `report.json`, the scored question table, commands/versions/settings summary,
> warnings, failures and qualifications together. Keep raw private text and originals
> local. Do not publish, install hooks, enable background loops or send credentials.

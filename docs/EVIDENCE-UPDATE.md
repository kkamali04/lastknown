# Evidence context candidate: 0.1.1-alpha.1

An external 20-question private-corpus comparison found Lastknown often retrieved
the answer file while its short excerpt stopped before the answer. This update
addresses that display defect without changing the retrieval ranker, embedding model or privacy
defaults. It does not establish a new benchmark score.

- CLI excerpts default to 1200 characters; `--context 2400` expands them and
  `--context 0` preserves compact output. No index rebuild is needed.
- Semantic evidence starts at the best matching current indexed BGE chunk when
  valid chunk offsets and a matching embedding hash are available. Deep passages
  are returned in bounded text windows. SQLite may internally materialize a whole
  field; this is not a peak-memory guarantee or a low-memory fix.
- Freshness covers the passage actually shown. Changed source text is never silently
  substituted for indexed evidence. The optional nonzero `stale_penalty` can reorder
  results when expanded passages change the freshness outcome; the default is zero.
- The daemon carries the context budget and metadata. Restart an old daemon when
  upgrading; an incompatible daemon reply falls back to the CLI's local query path.
- MCP preserves longer excerpts, source dates, redaction locations and warnings.
  The local UI preserves paragraph breaks.
- Status says “last successful refresh” to distinguish refresh history from indexing.

The external rank CSV supports answer-document coverage at 5 of **18/20 Lastknown
versus 16/20 MemPalace**, but first-hit coverage was **11/20 versus 13/20**. It does
not support a general claim that Lastknown ranks better. The earlier visible-answer
scores remain historical; longer excerpts must be scored by reading the new outputs.
One question's answer key and source note were themselves stale. Retrieval cannot
recover a fact that was never written to the indexed sources.

Separate follow-ups remain: configurable LAN-address redaction, repeated-boilerplate
ranking, current-note preference, finer embedding progress and measured low-memory
behavior. This candidate does not fix them. The report's Mac swapping claim was not
measured, and its interrupted/resumed build time is not a clean full-build benchmark.

Run the [one-pass retest](../examples/evidence-retest/README.md) in a temporary profile.
Its synthetic checks establish mechanics only; the original private quiz is needed
to measure answer quality on that corpus.

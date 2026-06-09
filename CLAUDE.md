# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A two-stage data pipeline that turns the raw, sectioned text of the Azerbaijani Criminal Code
(Azərbaycan Respublikasının Cinayət Məcəlləsi) into a cleaned-up retrieval dataset annotated with
cross-references between clauses (e.g. "bu Məcəllənin 83-cü maddəsində..." → a structured
reference to article 83).

## Environment & commands

- Python 3.12, dependencies: `openai`, `tqdm`, `python-dotenv`, `openpyxl`, `numpy`.
  Install with `python -m pip install openai tqdm python-dotenv openpyxl numpy`.
- Key scripts: `embed_clauses.py`, `retrieve.py`, `generate.py`, `evaluate.py`, `extract_references.py`.
- `extract_references.py` requires `OPENAI_API_KEY` in `settings.env` (loaded via `python-dotenv`).
  **Never print, log, or commit the contents of `settings.env`** — it holds a live API key.
- There is no test suite, linter, or build step — these are standalone one-shot data-processing scripts
  run directly with `python <script>.py`.

## Pipeline architecture

```
data/prepared_data_with_references.ndjson   ← provided; starting point for all scripts
        │
        ├──▶ embed_clauses.py  →  data/embeddings.npy
        └──▶ retrieve.py / generate.py / evaluate.py
```

### `extract_references.py`: LLM-based reference extraction

For each clause in `prepared_data.jsonl`, sends the clause text to OpenAI
(`MODEL = "gpt-4o-2024-11-20"`, `temperature=0`, fixed `SEED` for reproducibility) and asks it to
return a structured list of `{title, section}` references to *other* articles/clauses mentioned in
the text, via `response_format={"type": "json_schema", ...}` (`REFERENCE_SCHEMA`, strict mode).

Key implementation details:
- **Concurrency**: `ThreadPoolExecutor` (configurable via `--workers`, default 10) — the OpenAI
  client is synchronous, so threads (not asyncio) drive parallel requests.
- **Resumability**: results are appended as they complete to `data/references_checkpoint.jsonl`
  (`{"idx": <row index>, "references": [...]}`). On startup, already-checkpointed indices are
  skipped, so an interrupted run can simply be re-launched. **Delete the checkpoint file (and the
  output file) before reprocessing everything from scratch** — e.g. after switching `MODEL` or
  materially changing `SYSTEM_PROMPT`, since stale entries would otherwise be skipped rather than
  redone.
- **Testing**: `--limit N` restricts to the first N rows — useful for validating prompt changes
  cheaply before a full run over all clauses.
- **Output** (`data/prepared_data_with_references.ndjson`): same shape as the input plus
  `metadata.references`, e.g.
  `{"content": ..., "metadata": {"title": ..., "section": ..., "references": [{"title": ..., "section": "83"}]}}`.

### `SYSTEM_PROMPT` — domain rules baked into the prompt

The prompt (written in Azerbaijani, since the source text is Azerbaijani) encodes several
domain-specific extraction rules that were tuned against real failure cases — read it before
changing extraction behavior:
- The clause's own leading section number (e.g. `"18.4.3."`) is its identifier, not a reference —
  must be excluded. (The row's own `section` is interpolated into the prompt so the model can
  recognize and skip it.)
- Comma/"və"-separated lists of article numbers must be split into separate reference objects.
- Hyphenated numbers like `"74-1"`, `"104-1"` are single amendment-article identifiers (akin to
  "article 104¹"), not ranges or arithmetic.
- Numeric ranges ("72 - 74-cü maddələrində") must be **expanded** into individual consecutive
  references (`72`, `73`, `74`), not kept as a literal span.
- Vague phrases without a concrete article number ("müvafiq maddələr", "müxtəlif maddələr") must
  yield no reference.
- The prompt includes few-shot examples for each of the above — when adjusting extraction
  behavior, prefer adding/adjusting an example over just restating a rule in prose.

# Legal Retrieval — Reference Aware Retrieval (RAR)

A retrieval-augmented generation (RAG) pipeline for legal question answering,
with a benchmarked comparison of two context-building strategies: a plain RAG
baseline and **Reference Aware Retrieval (RAR)**, our main approach.

---

## Approach

The system answers natural-language legal questions by retrieving relevant clauses
from a structured legal corpus and passing them as context to a language model.
Two strategies are compared:

| Mode       | Context strategy                                         |
| ---------- | -------------------------------------------------------- |
| **simple** | Raw top-k retrieved clause chunks                        |
| **RAR**    | Full article expansion + depth-1 cross-reference content |

### Simple (baseline)

The retrieved clause texts are concatenated directly as context. The model sees
only the matched fragments — no surrounding statutory structure.

### Reference Aware Retrieval (RAR)

For each retrieved clause the system:

1. Fetches **all clauses of the same parent article** so the model sees the full
   article, not just the matched line.
2. For every cross-reference found in those clauses, inlines the **referenced
   clause or article text** directly beneath it, labelled `[İstinad — N.M]`.

This ensures the model has access to closed lists, general rules, and the
conditional chains that frequently determine the correct legal answer — without
increasing the retrieval recall requirement.

### Reference extraction — `extract_references.py`

Each clause is sent to `gpt-4o-2024-11-20` with a domain-tuned prompt that
handles:

- Comma/`və`-separated article lists → split into individual references
- Hyphenated amendment articles (`74-1`) treated as single identifiers
- Numeric ranges (`72 - 74`) expanded into consecutive references
- Vague phrases without a concrete number → no reference extracted

Results are checkpointed to `data/references_checkpoint.jsonl`; interrupted runs
resume from where they left off.

### Embedding & retrieval

`embed_clauses.py` embeds each clause with `text-embedding-3-small` (batch size 100) and saves the L2-normalised matrix. At query time `retrieve.py` embeds the
question with the same model and returns top-k by cosine similarity (dot product
of normalised vectors).

---

## Benchmark

**Dataset:** `data/Legal-QA-Benchmark.xlsx` — 78 questions over the Azerbaijani
Criminal Code (_Azərbaycan Respublikasının Cinayət Məcəlləsi_), each with:

- A question in Azerbaijani and English
- A ground-truth answer citing the specific clause(s)
- The authoritative clause IDs used to derive the answer

**Evaluation (`evaluate.py`):** For each question the pipeline generates an answer,
then an LLM judge (`gpt-4o-2024-11-20`) compares it to the ground truth and assigns
one of three verdicts:

| Verdict       | Criteria                                                                                           |
| ------------- | -------------------------------------------------------------------------------------------------- |
| **correct**   | Same conclusion as ground truth, correct article citations                                         |
| **partial**   | Correct conclusion but missing/wrong citations, or minor gaps                                      |
| **incorrect** | Wrong conclusion, wrong articles, or "cannot answer" despite ground truth having a concrete answer |

The composite **score** is `correct + 0.5 × partial`.

---

## Results

Both modes evaluated over all 78 questions with `--top-k 10`.

|            | correct    | partial    | incorrect  | **score**    |
| ---------- | ---------- | ---------- | ---------- | ------------ |
| **simple** | 8 (10.3%)  | 8 (10.3%)  | 62 (79.5%) | **15.4%**    |
| **RAR**    | 23 (29.5%) | 15 (19.2%) | 40 (51.3%) | **39.1%**    |
| _delta_    | +15        | +7         | −22        | **+23.7 pp** |

RAR more than doubles the score, gaining on 27 of the 29 questions where the two
modes disagree. The remaining 2 regressions are cases where inlining extra
reference content introduced distracting material that led the model to the wrong
clause.

The absolute score (39.1%) leaves room for improvement. The dominant failure mode
is retrieval: when the correct clause is not in the top-10, context expansion
cannot recover it. Secondary failure modes are multi-step reasoning chains and
questions that require synthesising three or more clauses from different articles.

---

## Reproducing

> **API key required.** Create `settings.env` in the project root:
>
> ```
> OPENAI_API_KEY=sk-...
> ```

```bash
# 1. Install dependencies
python -m pip install openai tqdm python-dotenv openpyxl numpy

# 2. Embed all clauses  (reads data/prepared_data_with_references.ndjson)
python embed_clauses.py

# 3. Run a single question
python generate.py "Cinayətin əcnəbiyə qarşı törədilməsi cəzanı ağırlaşdıran hal kimi nəzərə alınır mı?"

# 4. Evaluate both modes
python evaluate.py --mode rar    --top-k 10
python evaluate.py --mode simple --top-k 10

# 5. Compare
python evaluate.py --compare
```

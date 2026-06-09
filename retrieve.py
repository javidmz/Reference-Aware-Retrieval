import argparse
import json
import os
import re

import numpy as np
import openpyxl
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv("settings.env")

DATA_PATH = os.path.join("data", "prepared_data_with_references.ndjson")
EMBEDDINGS_PATH = os.path.join("data", "embeddings.npy")
BENCHMARK_PATH = os.path.join("data", "Legal-QA-Benchmark.xlsx")
EMBEDDING_MODEL = "text-embedding-3-small"

client = OpenAI()


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


USED_CLAUSE_PATTERN = re.compile(r"\d+(?:[.\-]\d+)*")


def load_benchmark_questions(path=BENCHMARK_PATH):
    workbook = openpyxl.load_workbook(path, read_only=True)
    sheet = workbook.worksheets[0]
    rows = sheet.iter_rows(values_only=True)
    header = next(rows)
    questions = []
    for row in rows:
        if row[0] is None:
            continue
        record = dict(zip(header, row))
        questions.append({
            "id": record["ID"],
            "question_aze": record["question_aze"],
            "question_en": record["question_en"],
            # used_clauses is stored as a JSON-array-looking string, but a few
            # rows have typos (missing quotes/brackets) that break json.loads —
            # extracting clause-id-shaped tokens directly is robust to both.
            "used_clauses": USED_CLAUSE_PATTERN.findall(record["used_clauses"]),
            "answer_aze": (record.get("answer_aze") or "").strip(),
            "answer_en": (record.get("answer_en") or "").strip(),
        })
    return questions


def load_index():
    """Loads clause rows together with their L2-normalized embeddings, so that
    a dot product against a normalized query vector gives cosine similarity."""
    rows = load_rows(DATA_PATH)
    embeddings = np.load(EMBEDDINGS_PATH)
    if len(rows) != embeddings.shape[0]:
        raise RuntimeError(
            f"{DATA_PATH} has {len(rows)} rows but {EMBEDDINGS_PATH} has {embeddings.shape[0]} "
            f"embeddings — rebuild the index with embed_clauses.py"
        )
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return rows, embeddings / norms


def embed_query(query):
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    vector = np.array(response.data[0].embedding, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def search(query, rows, normalized_embeddings, top_k=5):
    query_vector = embed_query(query)
    scores = normalized_embeddings @ query_vector
    top_indices = np.argsort(-scores)[:top_k]
    return [
        {
            "score": float(scores[i]),
            "title": rows[i]["metadata"]["title"],
            "section": rows[i]["metadata"]["section"],
            "content": rows[i]["content"],
        }
        for i in top_indices
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("query", nargs="?", help="Qulluq mövqeyindən asılı olaraq cinayət törətmiş şəxs cəzadan azad edilə bilər mi?")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--benchmark", action="store_true",
        help=f"Run every question_aze from {BENCHMARK_PATH} through search instead of a single query",
    )
    args = parser.parse_args()
    if not args.benchmark and not args.query:
        parser.error("query is required unless --benchmark is given")

    rows, normalized_embeddings = load_index()

    if args.benchmark:
        for question in load_benchmark_questions():
            print(f"\n=== {question['id']}: {question['question_aze']} ===")
            for hit in search(question["question_aze"], rows, normalized_embeddings, top_k=args.top_k):
                print(f"[{hit['score']:.3f}] {hit['section']} — {hit['content'][:200]}")
    else:
        for hit in search(args.query, rows, normalized_embeddings, top_k=args.top_k):
            print(f"[{hit['score']:.3f}] {hit['section']} — {hit['content'][:200]}")

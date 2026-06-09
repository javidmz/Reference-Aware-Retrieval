import argparse
import json
import os

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv("settings.env")

INPUT_PATH = os.path.join("data", "prepared_data_with_references.ndjson")
EMBEDDINGS_PATH = os.path.join("data", "embeddings.npy")
EMBEDDING_MODEL = "text-embedding-3-small"
BATCH_SIZE = 100

client = OpenAI()


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def embed_batch(texts):
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only embed first N rows (for testing)")
    args = parser.parse_args()

    rows = load_rows(INPUT_PATH)
    if args.limit:
        rows = rows[: args.limit]
    texts = [row["content"] for row in rows]

    embeddings = []
    for i in tqdm(range(0, len(texts), BATCH_SIZE)):
        embeddings.extend(embed_batch(texts[i:i + BATCH_SIZE]))

    matrix = np.array(embeddings, dtype=np.float32)
    np.save(EMBEDDINGS_PATH, matrix)
    print(f"Wrote {matrix.shape[0]} embeddings ({matrix.shape[1]}-dim) to {EMBEDDINGS_PATH}")

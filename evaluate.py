import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

from generate import build_clause_indexes, generate_answer
from retrieve import load_benchmark_questions, load_index, search

load_dotenv("settings.env")

JUDGE_MODEL = "gpt-4o-2024-11-20"


def paths_for_mode(mode):
    return (
        os.path.join("data", f"eval_checkpoint_{mode}.jsonl"),
        os.path.join("data", f"eval_results_{mode}.jsonl"),
    )

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator for a legal question-answering system about the Azerbaijani Criminal Code.

You will be given a question, a ground-truth answer, and a generated answer — all in Azerbaijani.

Assign one of three verdicts:
- "correct"   — the generated answer reaches the same conclusion as the ground truth and cites the correct articles/clauses; minor wording differences are fine.
- "partial"   — the conclusion is correct but key article citations are missing or wrong, OR the answer has minor factual gaps that do not change the main point.
- "incorrect" — the conclusion is wrong, the wrong articles are cited, or the answer is meaningfully misleading.

IMPORTANT — retrieval failures are always "incorrect":
If the generated answer states that the provided texts do not contain the information, or that the question cannot be answered from the given context (e.g. "mətnlərdə ... yoxdur", "kifayət qədər məlumat yoxdur", "cavablandırmaq mümkün deyil"), while the ground truth gives a concrete answer, the verdict MUST be "incorrect" — even if the generated conclusion happens to match by coincidence. A system that admits it cannot find the answer has failed, regardless of whether the guess is right.

Respond with JSON only."""

JUDGE_SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "evaluation",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "verdict": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
                "reason": {"type": "string"},
            },
            "required": ["verdict", "reason"],
            "additionalProperties": False,
        },
    },
}

client = OpenAI()


def judge_answer(question, ground_truth, generated_answer):
    user_content = (
        f"Question:\n{question}\n\n"
        f"Ground truth:\n{ground_truth}\n\n"
        f"Generated answer:\n{generated_answer}"
    )
    completion = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        response_format=JUDGE_SCHEMA,
        temperature=0,
    )
    return json.loads(completion.choices[0].message.content)


def load_checkpoint(path):
    seen = {}
    if not os.path.exists(path):
        return seen
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                record = json.loads(line)
                seen[record["id"]] = record
    return seen


def process_question(question, rows, normalized_embeddings, by_key, by_article, mode, top_k):
    hits = search(question["question_aze"], rows, normalized_embeddings, top_k=top_k)
    generated_answer, _ = generate_answer(question["question_aze"], hits, mode, by_key, by_article)
    judgment = judge_answer(question["question_aze"], question["answer_aze"], generated_answer)
    return {
        "id": question["id"],
        "question_aze": question["question_aze"],
        "answer_aze": question["answer_aze"],
        "used_clauses": question["used_clauses"],
        "generated_answer": generated_answer,
        "verdict": judgment["verdict"],
        "reason": judgment["reason"],
    }


def print_summary(results, mode):
    counts = {"correct": 0, "partial": 0, "incorrect": 0}
    for r in results:
        counts[r.get("verdict", "incorrect")] += 1
    n = len(results)
    print(f"\n=== {mode:8s}  ({n} questions) ===")
    for verdict in ("correct", "partial", "incorrect"):
        c = counts[verdict]
        print(f"  {verdict:10s}  {c:3d} / {n}  ({100 * c / n:.1f}%)")
    score = (counts["correct"] + 0.5 * counts["partial"]) / n * 100
    print(f"  {'score':10s}  correct + 0.5 × partial = {score:.1f}%")
    return counts, score


def compare_modes():
    results = {}
    for mode in ("simple", "rar"):
        _, results_path = paths_for_mode(mode)
        if not os.path.exists(results_path):
            print(f"No results file for mode '{mode}' ({results_path}). Run that mode first.")
            return
        with open(results_path, encoding="utf-8") as f:
            results[mode] = [json.loads(l) for l in f if l.strip()]

    counts = {}
    scores = {}
    for mode in ("simple", "rar"):
        counts[mode], scores[mode] = print_summary(results[mode], mode)

    # Per-question diff: cases where verdicts differ
    by_id = {mode: {r["id"]: r for r in results[mode]} for mode in ("simple", "rar")}
    common_ids = sorted(set(by_id["simple"]) & set(by_id["rar"]),
                        key=lambda qid: list(by_id["rar"]).index(qid)
                        if qid in by_id["rar"] else 9999)

    changed = [(qid, by_id["simple"][qid]["verdict"], by_id["rar"][qid]["verdict"])
               for qid in common_ids
               if by_id["simple"][qid]["verdict"] != by_id["rar"][qid]["verdict"]]

    if changed:
        print(f"\n--- Questions where verdict differs ({len(changed)}) ---")
        print(f"  {'ID':<14}  {'simple':10}  {'rar':10}")
        for qid, sv, ev in changed:
            print(f"  {qid:<14}  {sv:10}  {ev:10}")
    else:
        print("\nNo verdict differences between modes.")

    delta = scores["rar"] - scores["simple"]
    print(f"\nScore delta (RAR − simple): {delta:+.1f}pp")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline against the benchmark")
    parser.add_argument("--mode", choices=["simple", "rar"], default="rar",
                        help="simple = raw retrieved chunks; rar = Reference Aware Retrieval, full articles + references (default)")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions")
    parser.add_argument("--workers", type=int, default=5, help="Parallel API calls (default 5)")
    parser.add_argument("--fresh", action="store_true",
                        help="Ignore existing checkpoint and reprocess everything from scratch")
    parser.add_argument("--compare", action="store_true",
                        help="Print side-by-side summary of already-completed simple vs rar runs")
    args = parser.parse_args()

    if args.compare:
        compare_modes()
        return

    checkpoint_path, results_path = paths_for_mode(args.mode)

    rows, normalized_embeddings = load_index()
    by_key, by_article = build_clause_indexes(rows)
    questions = load_benchmark_questions()
    if args.limit:
        questions = questions[: args.limit]

    checkpoint = {} if args.fresh else load_checkpoint(checkpoint_path)
    pending = [q for q in questions if q["id"] not in checkpoint]

    if checkpoint:
        print(f"Resuming: {len(checkpoint)} already evaluated, {len(pending)} remaining.")
    print(f"Mode: {args.mode} | top-k: {args.top_k} | workers: {args.workers}")

    completed_results = list(checkpoint.values())

    checkpoint_file = open(checkpoint_path, "a", encoding="utf-8")
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(
                    process_question,
                    q, rows, normalized_embeddings, by_key, by_article, args.mode, args.top_k,
                ): q
                for q in pending
            }
            with tqdm(total=len(pending), desc="Evaluating", unit="q") as pbar:
                for future in as_completed(futures):
                    q = futures[future]
                    try:
                        result = future.result()
                    except Exception as exc:
                        print(f"\nError on {q['id']}: {exc}", file=sys.stderr)
                        pbar.update(1)
                        continue
                    checkpoint_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                    checkpoint_file.flush()
                    completed_results.append(result)
                    pbar.update(1)
    finally:
        checkpoint_file.close()

    # Re-sort into original question order
    order = {q["id"]: i for i, q in enumerate(questions)}
    completed_results.sort(key=lambda r: order.get(r["id"], 9999))

    with open(results_path, "w", encoding="utf-8") as f:
        for r in completed_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print_summary(completed_results, args.mode)
    print(f"\nResults written to {results_path}")


if __name__ == "__main__":
    main()

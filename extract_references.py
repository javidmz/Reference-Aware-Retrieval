import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv("settings.env")

INPUT_PATH = os.path.join("data", "prepared_data.jsonl")
OUTPUT_PATH = os.path.join("data", "prepared_data_with_references.ndjson")
CHECKPOINT_PATH = os.path.join("data", "references_checkpoint.jsonl")
MODEL = "gpt-4o-2024-11-20"
SEED = 42

SYSTEM_PROMPT = """Sənə Azərbaycan Respublikasının Cinayət Məcəlləsindən bir maddə/bənd mətni veriləcək.
Sənin vəzifən bu mətndə digər maddələrə/bəndlərə edilən KONKRET istinadları tapmaqdır.

Qaydalar:
- Mətnin əvvəlində gələn "{section}." nömrəsi bu maddənin/bəndin ÖZ identifikatorudur (başlıq nömrəsidir), istinad DEYİL — onu nəticəyə DAXİL ETMƏ.
- Mətni SONUNA QƏDƏR diqqətlə oxu və hər bir "N-ci/-cü/-üncü maddə(sində/sinin)" və ya "N-ci bənd(ində)" formasını yoxla. Bir cümlədə bir neçə istinad ola bilər — heç birini buraxma.
- Vergüllə və ya "və" ilə sadalanan siyahıların hər bir elementi AYRI istinad kimi çıxarılmalıdır (məsələn "73.2, 73-1.1 və 73-2-ci maddələrində" -> üç ayrı istinad: "73.2", "73-1.1", "73-2").
- "74-1", "104-1", "162-1" kimi defisli nömrələr TƏK BİR maddə identifikatorudur (qanuna sonradan əlavə olunmuş maddəni bildirir, məsələn "104 prim"), onları iki ayrı ədəd kimi şərh ETMƏ.
- "72 - 74-cü maddələrində" kimi ARALIQ (diapazon) ifadələrini AYRI-AYRI ardıcıl maddə istinadlarına ÇEVİR (məsələn "72 - 74" -> "72", "73", "74" — hər biri üçün ayrı obyekt).
- "müvafiq maddələr", "müxtəlif maddələr", "bu fəslin maddələri" kimi konkret nömrəsi olmayan ümumi ifadələri NƏZƏRƏ ALMA.
- Hər istinad üçün:
  - "section": istinad edilən maddənin/bəndin nömrəsi, mətndə göründüyü kimi (məsələn "83", "18.4", "30.4", "104-1").
  - "title": istinad edilən sənədin adı. Əgər "bu Məcəllə" sözü ilə və ya sənəd adı göstərilmədən istinad edilibsə, cari sənədin adını istifadə et: "{title}". Əgər başqa bir qanun/məcəllə adı konkret çəkilibsə, onun adını istifadə et.
- Əgər mətndə heç bir konkret istinad yoxdursa, boş massiv qaytar.

Nümunələr:
Mətn: "6.2. Bu Məcəllənin 6.1-ci maddəsində nəzərdə tutulmuş əsaslara görə heç kəs cinayət məsuliyyətinə cəlb edilə bilməz."
Nəticə: {{"references": [{{"title": "AZƏRBAYCAN RESPUBLİKASININ CİNAYƏT MƏCƏLLƏSİ", "section": "6.1"}}]}}

Mətn: "3. Şəxs bu Məcəllənin 73.2, 73-1.1, 73-1.2 və 73-2-ci maddələrində nəzərdə tutulan hallarda cəzadan azad edilir."
Nəticə: {{"references": [{{"title": "AZƏRBAYCAN RESPUBLİKASININ CİNAYƏT MƏCƏLLƏSİ", "section": "73.2"}}, {{"title": "AZƏRBAYCAN RESPUBLİKASININ CİNAYƏT MƏCƏLLƏSİ", "section": "73-1.1"}}, {{"title": "AZƏRBAYCAN RESPUBLİKASININ CİNAYƏT MƏCƏLLƏSİ", "section": "73-1.2"}}, {{"title": "AZƏRBAYCAN RESPUBLİKASININ CİNAYƏT MƏCƏLLƏSİ", "section": "73-2"}}]}}

Mətn: "1. Şəxs bu Məcəllənin 72 - 74-cü maddələrində nəzərdə tutulmuş qaydada cinayət məsuliyyətindən yalnız bir dəfə azad edilir."
Nəticə: {{"references": [{{"title": "AZƏRBAYCAN RESPUBLİKASININ CİNAYƏT MƏCƏLLƏSİ", "section": "72"}}, {{"title": "AZƏRBAYCAN RESPUBLİKASININ CİNAYƏT MƏCƏLLƏSİ", "section": "73"}}, {{"title": "AZƏRBAYCAN RESPUBLİKASININ CİNAYƏT MƏCƏLLƏSİ", "section": "74"}}]}}

Mətn: "18.5. Bu Məcəllə ilə nəzərdə tutulmuş əsaslarla və hədlərdə cinayətlərin residivinə görə daha sərt cəza tətbiq edilir."
Nəticə: {{"references": []}}

Cavabı yalnız verilmiş JSON sxemi ilə qaytar."""

REFERENCE_SCHEMA = {
    "name": "extracted_references",
    "schema": {
        "type": "object",
        "properties": {
            "references": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "section": {"type": "string"},
                    },
                    "required": ["title", "section"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["references"],
        "additionalProperties": False,
    },
    "strict": True,
}

client = OpenAI()
checkpoint_lock = threading.Lock()


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_checkpoint(path):
    done = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    entry = json.loads(line)
                    done[entry["idx"]] = entry["references"]
    return done


def append_checkpoint(path, idx, references):
    with checkpoint_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"idx": idx, "references": references}, ensure_ascii=False) + "\n")


def extract_references(content, title, section):
    completion = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT.format(title=title, section=section)},
            {"role": "user", "content": content},
        ],
        response_format={"type": "json_schema", "json_schema": REFERENCE_SCHEMA},
        temperature=0,
        seed=SEED,
    )
    data = json.loads(completion.choices[0].message.content)
    return data.get("references", [])


def process_row(idx, row):
    content = row["content"]
    title = row["metadata"]["title"]
    section = row["metadata"]["section"]
    last_err = None
    for attempt in range(5):
        try:
            return idx, extract_references(content, title, section)
        except Exception as e:
            last_err = e
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Row {idx} failed after retries: {last_err}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only process first N rows (for testing)")
    parser.add_argument("--workers", type=int, default=10, help="Number of concurrent requests")
    args = parser.parse_args()

    rows = load_rows(INPUT_PATH)
    if args.limit:
        rows = rows[: args.limit]

    done = load_checkpoint(CHECKPOINT_PATH)
    todo = [(i, r) for i, r in enumerate(rows) if i not in done]

    print(f"{len(rows)} total rows, {len(done)} already in checkpoint, {len(todo)} to process")

    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(process_row, idx, row): idx for idx, row in todo}
            for future in tqdm(as_completed(futures), total=len(futures)):
                idx = futures[future]
                try:
                    idx, references = future.result()
                except Exception as e:
                    print(f"\n[ERROR] {e}")
                    continue
                done[idx] = references
                append_checkpoint(CHECKPOINT_PATH, idx, references)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        for idx, row in enumerate(rows):
            row["metadata"]["references"] = done.get(idx, [])
            out.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(rows)} rows to {OUTPUT_PATH}")
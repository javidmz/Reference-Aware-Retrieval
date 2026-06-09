import argparse

from dotenv import load_dotenv
from openai import OpenAI

from retrieve import load_index, search

load_dotenv("settings.env")

GENERATION_MODEL = "gpt-4o-2024-11-20"

SYSTEM_PROMPT = """Sən Azərbaycan Respublikasının Cinayət Məcəlləsi üzrə hüquqi sual-cavab köməkçisisən.

Sənə bir sual və Məcəllədən götürülmüş mətn parçaları veriləcək. Bu parçalar "=== Maddə N ===" başlığı altında tam maddələri (bütün bəndləri ilə birgə), bəzən isə həmin bəndlərin istinad etdiyi digər maddə/bəndlərin mətnini "[İstinad — N.M]" başlığı altında ehtiva edir.

Qaydalar:
- Cavabını YALNIZ verilmiş mətnlərə əsaslandır, kənar bilikdən istifadə ETMƏ və heç nə uydurma.
- Tez-tez cavabı tapmaq üçün bir neçə bəndi birləşdirib məntiqi nəticə çıxarmaq lazım gəlir: məsələn, bir bənd qapalı siyahı və ya şərt müəyyən edir, başqa bir bənd isə "bu siyahıda/şərtdə göstərilməyən hallar nəzərə alınmır (tətbiq olunmur)" kimi ümumi qayda bildirir — belə hallarda axtarılan halın siyahıda OLMAMASI özü cavabdır; sualın söz-be-söz təkrarını mətndə axtarma, mənanı və əlaqəni izlə.
- Cavabını qısa və birbaşa qur: ilk cümlədən etibarən həm nəticəni ("Bəli", "Xeyr" və ya birbaşa cavab), həm də əsas istinadı birlikdə ver — məsələn: "Xeyr, Cinayət Məcəlləsinin 61.2-ci maddəsinə əsasən..." və ya "Bəli, 83.1-ci maddəyə görə...". Nəticəni istinaddan ayırma.
- Hər bir iddia üçün konkret maddə/bənd nömrəsini mütləq göstər; ümumi ifadələrlə ("bu maddəyə görə", "həmin bəndə əsasən") kifayətlənmə — konkret nömrəni (məsələn "61.1", "83.2") yazılı şəkildə göstər.
- Əgər verilmiş mətnlərdə sualı cavablandırmaq üçün kifayət qədər məlumat yoxdursa, bunu açıq şəkildə bildir — təxmin etmə.
- Cavabı Azərbaycan dilində yaz."""

client = OpenAI()


def article_id(section):
    """The Maddə (article) identifier a clause belongs to, e.g. "102.3" -> "102",
    "52-1.2" -> "52-1", "72.Q.1" -> "72"."""
    return section.split(".", 1)[0]


def build_clause_indexes(rows):
    by_key = {}
    by_article = {}
    for record in rows:
        title = record["metadata"]["title"]
        section = record["metadata"]["section"]
        by_key[(title, section)] = record
        by_article.setdefault((title, article_id(section)), []).append(record)
    return by_key, by_article


def build_simple_context(hits):
    return "\n\n".join(hit["content"] for hit in hits)


def resolve_reference_content(ref_title, ref_section, by_key, by_article):
    if "." not in ref_section:
        clauses = by_article.get((ref_title, ref_section))
        return "\n".join(clause["content"] for clause in clauses) if clauses else None
    record = by_key.get((ref_title, ref_section))
    return record["content"] if record else None


def build_expanded_context(hits, by_key, by_article):
    seen_articles = set()
    seen_references = set()
    blocks = []

    for hit in hits:
        article_key = (hit["title"], article_id(hit["section"]))
        if article_key in seen_articles:
            continue
        seen_articles.add(article_key)

        lines = [f"=== Maddə {article_key[1]} ==="]
        for clause in by_article.get(article_key, []):
            lines.append(clause["content"])
            for ref in clause["metadata"].get("references", []):
                ref_key = (ref["title"], ref["section"])
                ref_article_key = (ref["title"], article_id(ref["section"]))
                if ref_article_key == article_key:
                    continue  # neighboring clause — already covered by this expansion
                if ref_key in seen_references:
                    continue  # already shown earlier in this context
                content = resolve_reference_content(ref["title"], ref["section"], by_key, by_article)
                if content is None:
                    continue
                seen_references.add(ref_key)
                lines.append(f"  [İstinad — {ref['section']}]\n  {content}")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks)


def generate_answer(question, hits, mode, by_key, by_article):
    context = build_simple_context(hits) if mode == "simple" else build_expanded_context(hits, by_key, by_article)
    completion = client.chat.completions.create(
        model=GENERATION_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Mətn parçaları:\n{context}\n\nSual: {question}"},
        ],
        temperature=0,
    )
    return completion.choices[0].message.content, context


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question", help="Cinayətin əcnəbiyə qarşı törədilməsi cəzanı ağırlaşdıran hal kimi nəzərə alınır mı?")
    parser.add_argument(
        "--mode", choices=["simple", "rar"], default="rar",
        help="simple = raw retrieved chunks only; rar = Reference Aware Retrieval, full articles + depth-1 references",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--show-context", action="store_true", help="Print the assembled context before the answer")
    args = parser.parse_args()

    rows, normalized_embeddings = load_index()
    by_key, by_article = build_clause_indexes(rows)

    hits = search(args.question, rows, normalized_embeddings, top_k=args.top_k)
    answer, context = generate_answer(args.question, hits, args.mode, by_key, by_article)

    if args.show_context:
        print("--- Context ---")
        print(context)
        print()
    print("--- Answer ---")
    print(answer)

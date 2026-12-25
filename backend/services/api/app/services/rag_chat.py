import re
from rank_bm25 import BM25Okapi


DISCLAIMERS = {
    "en": "Verify on the official portal. The issuing department makes the final eligibility decision.",
    "hi": "कृपया आधिकारिक पोर्टल पर सत्यापित करें। अंतिम पात्रता निर्णय संबंधित विभाग द्वारा किया जाता है।",
    "mr": "कृपया अधिकृत पोर्टलवर पडताळणी करा. अंतिम पात्रतेचा निर्णय संबंधित विभागाद्वारे घेतला जातो.",
}


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def answer_query(query: str, schemes: list[dict], language: str = "en", top_k: int = 3) -> dict:
    passages = []
    corpus_tokens = []

    for scheme in schemes:
        if scheme.get("status", "active") != "active":
            continue
        for sec_name, content in scheme.get("sections", {}).items():
            full_text = f"{scheme['name']} {scheme['category']} {sec_name} {content}"
            passages.append({
                "scheme_id": scheme["scheme_id"],
                "scheme_name": scheme["name"],
                "section": sec_name,
                "content": content,
                "official_source_url": scheme["official_source_url"],
            })
            corpus_tokens.append(_tokenize(full_text))

    if not passages:
        return {
            "answer": "No active schemes are currently indexed.",
            "citations": [],
            "grounded": True,
            "language": language,
            "disclaimer": DISCLAIMERS.get(language, DISCLAIMERS["en"]),
        }

    bm25 = BM25Okapi(corpus_tokens)
    q_tokens = _tokenize(query)
    scores = bm25.get_scores(q_tokens)

    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    selected = []
    seen_schemes = set()

    # Diversity-aware selection (penalize overlapping passages from same scheme unless needed)
    for idx in ranked_indices:
        if scores[idx] <= 0:
            break
        p = passages[idx]
        if p["scheme_id"] not in seen_schemes or len(selected) < 2:
            selected.append((float(scores[idx]), p))
            seen_schemes.add(p["scheme_id"])
        if len(selected) >= top_k:
            break

    if not selected:
        return {
            "answer": "No matching official scheme facts were found for your question. Missing information remains unresolved—please specify a scheme name or check the official portal.",
            "citations": [],
            "grounded": True,
            "language": language,
            "disclaimer": DISCLAIMERS.get(language, DISCLAIMERS["en"]),
        }

    answer_lines = []
    citations = []
    for score, p in selected:
        answer_lines.append(f"[{p['scheme_name']} — {p['section'].title()}]: {p['content']}")
        citations.append({
            "scheme_id": p["scheme_id"],
            "scheme_name": p["scheme_name"],
            "section": p["section"],
            "relevance_score": round(score, 3),
            "official_source_url": p["official_source_url"],
        })

    return {
        "answer": "\n".join(answer_lines),
        "citations": citations,
        "grounded": True,
        "language": language,
        "disclaimer": DISCLAIMERS.get(language, DISCLAIMERS["en"]),
    }

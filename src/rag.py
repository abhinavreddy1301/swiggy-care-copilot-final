"""Part D: chunking, embeddings, the plain-file vector store, retrieval and grounded answers.

Library module. The evaluation that writes docs/rag_report.md is src/rag_experiments.py.
"""
import json
import os
import re

import numpy as np

from src.text import STOP_WORDS, clean_text, embed

POLICIES_MD = os.path.join("data", "raw", "policies.md")
STORE_PATH = os.path.join("data", "processed", "policy_store.jsonl")
FIXED_SIZE = 200
SECTION_RE = re.compile(r"^## (P\d{2}) - (.+)$", re.MULTILINE)
# Minimum top-1 cosine score for the context to count as sufficient. Chosen in
# docs/rag_report.md section 5 from a separate calibration set (not the 15 evaluation questions).
MIN_SCORE = 0.24


def load_handbook(path=POLICIES_MD):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_spans(text):
    """[(policy_id, start, end)] character spans of each '## Pxx' section in the handbook text."""
    heads = list(SECTION_RE.finditer(text))
    return [(m.group(1), m.start(), heads[i + 1].start() if i + 1 < len(heads) else len(text))
            for i, m in enumerate(heads)]


def section_chunks(text=None):
    """One chunk per policy section: {'chunk_id': 'P01', 'policy_id': 'P01', 'title', 'text'}.

    The chunk text starts with 'P01 - <title>.' so the policy ID travels with the content.
    """
    text = text if text is not None else load_handbook()
    chunks = []
    for pid, start, end in section_spans(text):
        block = text[start:end].strip()
        head, _, body = block.partition("\n")
        title = SECTION_RE.match(head).group(2)
        chunks.append({"chunk_id": pid, "policy_id": pid, "title": title,
                       "text": f"{pid} - {title}. {' '.join(body.split())}"})
    assert len(chunks) == 12, f"expected 12 policy sections, found {len(chunks)}"
    return chunks


def fixed_chunks(text=None, size=FIXED_SIZE):
    """Cut the whole handbook into consecutive chunks of `size` characters (the last one may be shorter).

    Each chunk records its character span and the policy sections it overlaps.
    """
    text = text if text is not None else load_handbook()
    spans = section_spans(text)
    out = []
    for i, start in enumerate(range(0, len(text), size)):
        end = min(start + size, len(text))
        overlaps = [pid for pid, s, e in spans if start < e and end > s]
        out.append({"chunk_id": f"F{i:03d}", "start": start, "end": end, "policies": overlaps,
                    "text": text[start:end]})
    return out


def cosine_sim(a, b):
    """Cosine similarity of two vectors: dot(a, b) / (|a| * |b|)."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = np.sqrt(np.dot(a, a)), np.sqrt(np.dot(b, b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def build_store(chunks, path=STORE_PATH):
    """Embed chunks and write one JSON line per chunk: chunk_id, policy_id, text, vector."""
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape[1] == 384
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            f.write(json.dumps({"chunk_id": c["chunk_id"], "policy_id": c.get("policy_id"), "text": c["text"],
                                "vector": [round(float(x), 8) for x in v]}) + "\n")
    return path


_store_cache = {}


def load_store(path=STORE_PATH):
    """Read the plain-file store: list of entries with numpy vectors."""
    if path not in _store_cache:
        with open(path, encoding="utf-8") as f:
            entries = [json.loads(line) for line in f if line.strip()]
        for e in entries:
            e["vector"] = np.asarray(e["vector"], dtype=np.float32)
        _store_cache[path] = entries
    return _store_cache[path]


def in_memory_store(chunks):
    """Store-like list (with vectors) for chunks that are not persisted, e.g. the fixed-size chunks."""
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape[1] == 384
    return [{**c, "vector": v} for c, v in zip(chunks, vecs)]


# Translate common complaint language into handbook vocabulary. These hints
# affect only the query vector. They supply neither policy IDs nor answer text.
_CARE_TERMS = (
    (r"\b(?:late|delayed|overdue|waiting|wait|took forever)\b", r"\b(?:food|order|meal|delivery|rider|courier)\b",
     "late delivery compensation after promised ETA"),
    (r"\b(?:unresolved|unsolved|unanswered|ignored|no response|no reply|still open|"
     r"(?:nobody|no one|never|not)\s+(?:has\s+)?(?:solved|resolved|answered|helped|responded|fixed))\b",
     r"\b(?:complaint|ticket|support|case|issue|care|problem)\b", "unresolved ticket escalation"),
    (r"\b(?:cold|soggy|stale|spoiled|rotten|burnt|undercooked|hair|unhygienic|spilled)\b",
     r"\b(?:food|meal|dish|order|delivery|delivered|arrived|rice|curry|biryani|pizza|soup)\b",
     "food quality complaint"),
)


def expand_query(query):
    """Add a search hint only when a symptom and its domain context agree."""
    text = query.lower()
    for symptom, context, hint in _CARE_TERMS:
        if re.search(symptom, text) and re.search(context, text) and hint.lower() not in text:
            return f"{query} {hint}"
    return query


def retrieve(query, k=3, store=None, *, expand=True):
    """Embed the query, score every chunk by cosine similarity, return the top k in descending order.

    Set expand=False for the unmodified query baseline.
    store: a list of entries with 'chunk_id', 'text' and 'vector' (default: the persisted section store).
    Returns [{'chunk_id', 'policy_id', 'text', 'score'}].
    """
    store = store if store is not None else load_store()
    q = embed([expand_query(query) if expand else query])[0]
    scored = [{"chunk_id": e["chunk_id"], "policy_id": e.get("policy_id"), "text": e["text"],
               "score": cosine_sim(q, e["vector"])} for e in store]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def _keywords(s):
    return {w for w in clean_text(s) if w not in STOP_WORDS}


def keyword_retrieve(query, chunks, k=3):
    """Keyword baseline: score = number of distinct query words (lowercased, stop words removed) found in
    the chunk's words. Ties keep handbook order (stable sort)."""
    q = _keywords(query)
    scored = [{"chunk_id": c["chunk_id"], "policy_id": c.get("policy_id"), "text": c["text"],
               "score": len(q & set(clean_text(c["text"])))} for c in chunks]
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def answer_details(query, k=3, min_score=MIN_SCORE):
    """Retrieve, decide sufficiency with MIN_SCORE, build the prompt and call the mock LLM."""
    from src.llm import build_prompt, mock_llm
    hits = retrieve(query, k=k)
    sufficient = bool(hits) and hits[0]["score"] >= min_score
    chunks = [{"source": h["policy_id"], "text": h["text"]} for h in hits] if sufficient else []
    prompt = build_prompt(query, chunks, history=None, sufficient=sufficient)
    return {"answer": mock_llm(prompt), "hits": hits, "sufficient": sufficient, "prompt": prompt}


def answer(query):
    """Grounded answer to a policy question (string)."""
    return answer_details(query)["answer"]

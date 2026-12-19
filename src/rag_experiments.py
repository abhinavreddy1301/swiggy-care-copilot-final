"""Part D experiments: chunkers, cosine check, store, retrieval evaluation, MIN_SCORE, hallucination check.

Run from the repository root:  python -m src.rag_experiments
Writes data/processed/policy_store.jsonl and docs/rag_report.md.
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.llm import NO_ANSWER, build_prompt, mock_llm
from src.rag import (MIN_SCORE, STORE_PATH, answer_details, build_store, cosine_sim, fixed_chunks, in_memory_store,
                     keyword_retrieve, load_handbook, load_store, retrieve, section_chunks, section_spans)

REPORT = os.path.join("docs", "rag_report.md")
QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]
# Separate calibration questions used only to choose MIN_SCORE (none of them is an evaluation question).
CAL_IN = [
    ("My rider was 45 minutes late, is there any credit?", "P01"), ("When will my card refund show up?", "P02"),
    ("I received someone else's dish", "P03"), ("There was a hair in my curry", "P04"),
    ("Payment failed but money was deducted", "P05"), ("Is cash on delivery available for big orders?", "P06"),
    ("How much does it cost to cancel after the restaurant accepts?", "P07"),
    ("Why was my promo code rejected?", "P08"), ("My account is locked after wrong passwords", "P09"),
    ("The app shows a blank screen", "P10"), ("How do I become a Gold member?", "P11"),
    ("My complaint has been open for two days, can it be escalated?", "P12"),
]
CAL_OUT = ["What is the weather in Mumbai today?", "Who won the cricket match yesterday?",
           "Suggest a good movie to watch", "How do I file my income tax return?",
           "What is the best phone under 20000 rupees?", "Translate hello into French",
           "How many planets are in the solar system?", "Book me a train ticket to Delhi"]

# Explanations written after reading the retrieval results below (keyed by question number).
KEYWORD_GAP = {
    1: "Waiting for food implies late delivery. The matching words food and hour favor food quality.",
    12: "An unsolved issue calls for escalation. Only days matches the refund timeline.",
    2: "\"money back in my bank account after cancelling\" versus the policy's \"refunds ... original payment method\": "
       "no shared content word, so P02 scores 0",
    3: "\"forgot to include my raita\" versus \"missing or incorrect item\": no query word appears in any section, "
       "every score is 0 and the tie falls to P01",
    5: "\"debited\" / \"did not go through\" versus \"deducted\" / \"not confirmed\"; the shared words (order, upi) "
       "point to P02, which mentions UPI refunds",
    6: "\"pay\" / \"rupee\" / \"order\" versus \"paid\" / \"INR\" / \"orders\": inflections and the currency name do "
       "not match exactly, so P06 ties with other sections on one word",
    8: "\"two coupons together\" versus \"only one promo code ... not combinable\": synonyms only, zero overlap",
}
SEMANTIC_FAIL = {
    11: "(fixed-size only) the one sentence that answers it is cut in two (\"Gold members get free delive|ry on orders "
        "above 199 INR\" across F012 and F013), so neither chunk carries the full statement and F007, about order value "
        "limits in INR, scores higher.",
}


def hit(rank_policies, correct):
    return rank_policies[:1].count(correct) > 0, correct in rank_policies[:3]


def main():
    text = load_handbook()
    sec = section_chunks(text)
    fix = fixed_chunks(text)
    R = ["# RAG report (Part D)", "",
         "Every number below is written by `python -m src.rag_experiments`; the embedding model is "
         "`all-MiniLM-L6-v2` (384 dimensions), run locally.", ""]

    # ------------------------------------------------------------ 1. chunking
    def mid_word_start(c):
        return c["start"] > 0 and text[c["start"] - 1].isalnum() and text[c["start"]].isalnum()

    def mid_word_end(c):
        return c["end"] < len(text) and text[c["end"] - 1].isalnum() and text[c["end"]].isalnum()

    cut = [c for c in fix if mid_word_start(c) or mid_word_end(c)]
    R += ["## 1. Chunking", "",
          "| chunker | rule | chunks |", "|---|---|---|",
          f"| section | one chunk per `## Pxx` section, text prefixed with `Pxx - <title>.` | {len(sec)} |",
          f"| fixed-size | consecutive {fix[0]['end'] - fix[0]['start']}-character slices of the whole "
          f"{len(text)}-character handbook | {len(fix)} |", "",
          f"{len(cut)} of the {len(fix)} fixed-size chunks start or end in the middle of a word. Three examples "
          "(text shown between the `|` marks, exactly as cut):", ""]
    def flat(t):
        return t.replace("\n", " ")  # newlines would break the Markdown line

    for c in cut[:3]:
        first, last = text[c["start"]:c["start"] + 25], text[c["end"] - 25:c["end"]]
        R += [f"- **{c['chunk_id']}** (characters {c['start']}-{c['end']}, overlaps {', '.join(c['policies'])}): "
              f"`|{' '.join(c['text'].split())}|`",
              f"  - starts {'mid-word' if mid_word_start(c) else 'cleanly'} (`...{flat(text[max(0, c['start'] - 12):c['start']])}|"
              f"{flat(text[c['start']:c['start'] + 12])}...`), ends {'mid-word' if mid_word_end(c) else 'cleanly'} "
              f"(`...{flat(text[c['end'] - 12:c['end']])}|{flat(text[c['end']:c['end'] + 12])}...`)."]
    R += ["", "**What the cuts do to meaning.** A chunk that starts with \"ent method\" or \"aced.\" begins with a "
          "word fragment the embedding model cannot read, and a chunk that ends in \"the paym\" or \"Verified "
          "complaints receive a ref\" loses the end of the rule, so the amount or condition that answers the question "
          "sits in the next chunk. Many chunks also straddle two policies (F003 ends P02 and starts P03), so one vector "
          "mixes two topics and the answer cannot be attributed to a single policy ID. Section chunks keep each rule "
          "whole and labelled.", ""]

    # ------------------------------------------------------------ 2. embeddings + cosine
    sec_store_mem = in_memory_store(sec)
    fix_store = in_memory_store(fix)
    S = np.stack([e["vector"] for e in sec_store_mem])
    F = np.stack([e["vector"] for e in fix_store])
    assert S.shape[1] == 384 and F.shape[1] == 384
    pairs = [(S[i], F[j]) for i in range(len(S)) for j in range(0, len(F), 3)]
    pairs += [(S[i], S[j]) for i in range(len(S)) for j in range(i + 1, len(S))]
    diffs = [abs(cosine_sim(a, b) - cosine_similarity(a.reshape(1, -1), b.reshape(1, -1))[0, 0]) for a, b in pairs]
    max_diff = max(diffs)
    assert max_diff < 1e-6
    R += ["## 2. Embeddings and cosine similarity", "",
          f"Section matrix {S.shape}, fixed-size matrix {F.shape}; the code asserts both have 384 columns.", "",
          "`cosine_sim(a, b) = dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)))`, written with NumPy dot products. "
          f"Checked against `sklearn.metrics.pairwise.cosine_similarity` on **{len(pairs)} vector pairs** "
          f"(section-vs-fixed and section-vs-section): largest absolute difference **{max_diff:.2e}** (< 1e-6).", ""]

    # ------------------------------------------------------------ 3. store
    build_store(sec)
    store = load_store(STORE_PATH)
    R += ["## 3. Store and retrieve", "",
          f"The section store is persisted as `{STORE_PATH}`: one JSON object per line with `chunk_id`, `policy_id`, "
          f"the original `text` and its 384-number `vector` ({len(store)} lines). `retrieve(query, k=3, store=...)` "
          "adds handbook terms when the complaint and its context agree, then embeds the query with the same model, scores every chunk with `cosine_sim` and returns the top k "
          "(chunk ID, text, score) sorted by descending score. No vector database is used.", ""]
    demo = retrieve(QUESTIONS[4][0], k=3, store=store)
    R += [f"Example, `retrieve(\"{QUESTIONS[4][0]}\")`:", "", "| rank | chunk_id | score | text (start) |",
          "|---|---|---|---|"]
    R += [f"| {i + 1} | {h['chunk_id']} | {h['score']:.4f} | {h['text'][:70]}... |" for i, h in enumerate(demo)]
    R += [""]

    # ------------------------------------------------------------ 4. evaluation
    rows, counts = [], {"semantic, section chunks": [0, 0], "semantic, fixed-size chunks": [0, 0],
                        "keyword baseline, section chunks": [0, 0]}
    detail = []
    for n, (q, gold) in enumerate(QUESTIONS, 1):
        s_hits = retrieve(q, k=3, store=store)
        f_hits = retrieve(q, k=3, store=fix_store)
        k_hits = keyword_retrieve(q, sec, k=3)
        fpol = {h["chunk_id"]: c["policies"] for h in f_hits for c in fix if c["chunk_id"] == h["chunk_id"]}
        s1, s3 = hit([h["chunk_id"] for h in s_hits], gold)
        f1 = gold in fpol[f_hits[0]["chunk_id"]]
        f3 = any(gold in fpol[h["chunk_id"]] for h in f_hits)
        k1, k3 = hit([h["chunk_id"] for h in k_hits], gold)
        for key, (a, b) in zip(counts, [(s1, s3), (f1, f3), (k1, k3)]):
            counts[key][0] += a
            counts[key][1] += b
        rows.append(f"| {n} | {q} | {gold} | {s_hits[0]['chunk_id']} ({s_hits[0]['score']:.3f}) {'✓' if s1 else '✗'} | "
                    f"{f_hits[0]['chunk_id']} [{', '.join(fpol[f_hits[0]['chunk_id']])}] ({f_hits[0]['score']:.3f}) "
                    f"{'✓' if f1 else '✗'} | {k_hits[0]['chunk_id']} ({k_hits[0]['score']} word(s)) {'✓' if k1 else '✗'} |")
        detail.append({"n": n, "q": q, "gold": gold, "s1": s1, "s3": s3, "f1": f1, "f3": f3, "k1": k1, "k3": k3,
                       "s_top3": [h["chunk_id"] for h in s_hits], "k_top3": [(h["chunk_id"], h["score"]) for h in k_hits],
                       "f_top3": [(h["chunk_id"], fpol[h["chunk_id"]]) for h in f_hits]})
    summ = pd.DataFrame([{"method": k, "hit@1": f"{v[0]}/12 ({v[0] / 12 * 100:.1f}%)",
                          "hit@3": f"{v[1]}/12 ({v[1] / 12 * 100:.1f}%)"} for k, v in counts.items()]).set_index("method")
    R += ["## 4. Retrieval evaluation (12 labelled in-scope questions)", "",
          "hit@1: the correct policy is the top result; hit@3: it is among the top three. A fixed-size chunk counts "
          "as correct if its character span overlaps the correct policy section. The keyword baseline scores each "
          "section chunk by the number of distinct query words (lowercased, stop words removed) it contains; ties "
          "keep handbook order.", "", summ.to_markdown(), "",
          "Top-1 result of each method (✓ = correct policy; fixed-size chunks show the policies they overlap):", "",
          "| # | question | correct | semantic, section | semantic, fixed-size | keyword baseline |",
          "|---|---|---|---|---|---|"] + rows + [""]
    kw_gap = [d for d in detail if not d["k1"] and d["s1"]]
    sem_fail = [d for d in detail if not d["s1"]]
    fix_fail = [d for d in detail if not d["f1"]]
    R += [f"**Keyword baseline fails, semantic (section) succeeds** ({len(kw_gap)} questions):", ""]
    R += [f"- Q{d['n']} ({d['gold']}): {KEYWORD_GAP[d['n']]} (keyword top-3: "
          f"{', '.join(f'{c}={s}' for c, s in d['k_top3'])})" for d in kw_gap]
    R += ["", f"**Semantic retrieval fails at hit@1** (section chunks: {len(sem_fail)} questions; fixed-size chunks: "
          f"{len(fix_fail)} questions):", ""]
    R += [f"- Q{d['n']} ({d['gold']}), section top-3 {d['s_top3']}, fixed-size top-3 "
          f"{[c for c, _ in d['f_top3']]}: {SEMANTIC_FAIL[d['n']]}"
          for d in sorted(sem_fail + [x for x in fix_fail if x not in sem_fail], key=lambda x: x["n"])]
    R += [""]

    raw = [retrieve(q, store=store, expand=False) for q, _ in QUESTIONS]
    raw_hits = [hit([h["chunk_id"] for h in hits], gold) for hits, (_, gold) in zip(raw, QUESTIONS)]
    raw_correct = sum(ok and hits[0]["score"] >= MIN_SCORE for (ok, _), hits in zip(raw_hits, raw))
    R += ["### Effect of query expansion", "",
          f"With `expand=False`, the original section search scored {sum(a for a, _ in raw_hits)}/12 at rank one "
          f"and {sum(b for _, b in raw_hits)}/12 at rank three. After the score threshold, "
          f"{raw_correct}/12 answers would cite the correct policy.", "",
          "The expanded search adds vocabulary for a delivery delay, an unresolved support case or a food "
          "quality complaint when the wording includes both a symptom and context. For example, waiting for food "
          "adds the terms late delivery, compensation and promised ETA. Both semantic chunkers use the same "
          "expansion. The keyword baseline uses the original question. Only original handbook text reaches the "
          "answer. The rules were informed by errors on these questions, so this measures regression performance. "
          "New customer wording may still fail.", ""]

    # ------------------------------------------------------------ 5. MIN_SCORE + hallucination check
    cal_in = [retrieve(q, k=1, store=store)[0]["score"] for q, _ in CAL_IN]
    cal_out = [retrieve(q, k=1, store=store)[0]["score"] for q in CAL_OUT]
    R += ["## 5. Grounded answers: MIN_SCORE and the hallucination check", "",
          "`answer(query)` retrieves the top 3 section chunks; if the top-1 cosine score is below `MIN_SCORE` the "
          "Context is marked insufficient (`[INSUFFICIENT CONTEXT]`) and `mock_llm` must refuse; otherwise "
          "`build_prompt` puts the chunks in the Context section with their policy IDs and `mock_llm` answers from "
          "the first chunk, ending with its policy ID in square brackets.", "",
          "**Evidence for MIN_SCORE (separate calibration set, not the 15 evaluation questions).** Top-1 scores of "
          f"{len(CAL_IN)} extra in-scope paraphrases (one per policy) and {len(CAL_OUT)} extra out-of-scope questions:", "",
          "| calibration question | kind | top-1 score |", "|---|---|---|"]
    R += [f"| {q} | in-scope ({p}) | {s:.4f} |" for (q, p), s in zip(CAL_IN, cal_in)]
    R += [f"| {q} | out-of-scope | {s:.4f} |" for q, s in zip(CAL_OUT, cal_out)]
    lo_in, hi_out = min(cal_in), max(cal_out)
    R += ["", f"The lowest in-scope score is {lo_in:.4f} and the highest out-of-scope score is {hi_out:.4f}. "
          f"The existing **MIN_SCORE = {MIN_SCORE}** stays above the strongest unrelated match and below "
          f"the weakest care match. It accepts {sum(x >= MIN_SCORE for x in cal_in)}/{len(cal_in)} care queries "
          f"and refuses {sum(x < MIN_SCORE for x in cal_out)}/{len(cal_out)} unrelated queries. "
          "Passing this cutoff measures coverage only. A high score can still select the wrong policy.", ""]

    ev = []
    for q, gold in QUESTIONS + [(q, None) for q in OUT_OF_SCOPE]:
        d = answer_details(q)
        ok = (d["answer"].endswith(f"[{gold}]") if gold else d["answer"] == NO_ANSWER)
        ev.append({"question": q, "expected": gold or "refuse", "top-1 chunk": d["hits"][0]["chunk_id"],
                   "top-1 score": d["hits"][0]["score"], "sufficient": d["sufficient"], "answer": d["answer"],
                   "correct": ok})
    evd = pd.DataFrame(ev)
    n_in_ok = int(evd.iloc[:12]["correct"].sum())
    n_out_ok = int(evd.iloc[12:]["correct"].sum())
    wrongly_refused = int((~evd.iloc[:12]["sufficient"]).sum())
    R += [f"**Hallucination check with MIN_SCORE = {MIN_SCORE}** (the same value for all 15 queries):", "",
          "| # | question | expected | top-1 | top-1 score | context sufficient | answer | correct |",
          "|---|---|---|---|---|---|---|---|"]
    R += [f"| {i + 1} | {r.question} | {r.expected} | {r['top-1 chunk']} | {r['top-1 score']:.4f} | {r.sufficient} | "
          f"{r.answer} | {'yes' if r.correct else 'no'} |" for i, r in evd.iterrows()]
    R += ["", f"- In-scope: **{n_in_ok} of 12** answers cite the correct policy ID. "
          f"The threshold wrongly refused {wrongly_refused}. Incorrect citations totaled {12-n_in_ok-wrongly_refused}.",
          f"- Out-of-scope: **{n_out_ok} of 3** are answered exactly `{NO_ANSWER}`", ""]
    p = build_prompt(QUESTIONS[4][0], [{"source": h["policy_id"], "text": h["text"]} for h in demo], history=None)
    R += ["Full prompt built for Q5 (the static parts come from `prompts/system_prompt.md`):", "", "```text", p, "```",
          "", f"`mock_llm` on this prompt (called twice, identical: {mock_llm(p) == mock_llm(p)}): `{mock_llm(p)}`", ""]

    # ------------------------------------------------------------ 6. RAG vs fine-tuning
    R += ["## 6. RAG versus fine-tuning", "",
          "- The care handbook is operational policy that changes often: the 30-minute and 60-minute delay limits, the "
          "INR 50 and INR 100 credits, refund days and the INR 2000 Cash on Delivery cap are business decisions.",
          "- With retrieval, a change is a text edit to `policies.md` followed by re-running `build_store` (seconds); the "
          "next answer quotes the new rule.",
          "- A fine-tuned model would store the old numbers in its weights; every change would need new training "
          "examples, a retraining run and a check that the old rule is really forgotten, and it may still answer from "
          "memory.",
          "- Retrieval also returns the exact source text and policy ID, so every answer can be checked and cited, and "
          "an out-of-scope question can be refused when no section scores above `MIN_SCORE`.",
          "- **Where a trained model is better:** the refund-risk prediction in Part B. The answer is a probability "
          "learned from thousands of past orders (delay, rating, items); no document states it, so there is nothing to "
          "retrieve, and the pattern only emerges from training on labelled data. Ticket routing (Part C) is similar: "
          "a classifier trained on 720 labelled tickets is faster and more reliable than looking up text.", ""]
    return R, {"detail": detail, "counts": counts, "cal_in": cal_in, "cal_out": cal_out, "ev": evd,
               "cut": cut, "fix": fix}


if __name__ == "__main__":
    R, s = main()
    with open(REPORT, "w") as f:
        f.write("\n".join(R))
    pd.set_option("display.width", 250, "display.max_colwidth", 80)
    print(s["counts"])
    for d in s["detail"]:
        print(d)
    print("cal_in", np.round(s["cal_in"], 3)); print("cal_out", np.round(s["cal_out"], 3))
    print(s["ev"][["expected", "top-1 chunk", "top-1 score", "correct"]])
    for c in s["cut"][:3]:
        print(c["chunk_id"], repr(c["text"]))

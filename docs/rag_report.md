# RAG report (Part D)

Every number below is written by `python -m src.rag_experiments`; the embedding model is `all-MiniLM-L6-v2` (384 dimensions), run locally.

## 1. Chunking

| chunker | rule | chunks |
|---|---|---|
| section | one chunk per `## Pxx` section, text prefixed with `Pxx - <title>.` | 12 |
| fixed-size | consecutive 200-character slices of the whole 2976-character handbook | 15 |

11 of the 15 fixed-size chunks start or end in the middle of a word. Three examples (text shown between the `|` marks, exactly as cut):

- **F001** (characters 200-400, overlaps P01, P02): `|more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. ## P02 - Refund Timelines Approved refunds go back to the original paym|`
  - starts cleanly (`...0 minutes or| more after ...`), ends mid-word (`...riginal paym|ent method. ...`).
- **F002** (characters 400-600, overlaps P02): `|ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl|`
  - starts mid-word (`...riginal paym|ent method. ...`), ends mid-word (`...order was pl|aced.  ## P0...`).
- **F003** (characters 600-800, overlaps P02, P03): `|aced. ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery|`
  - starts mid-word (`...order was pl|aced.  ## P0...`), ends cleanly (`...ent delivery|, whichever ...`).

**What the cuts do to meaning.** A chunk that starts with "ent method" or "aced." begins with a word fragment the embedding model cannot read, and a chunk that ends in "the paym" or "Verified complaints receive a ref" loses the end of the rule, so the amount or condition that answers the question sits in the next chunk. Many chunks also straddle two policies (F003 ends P02 and starts P03), so one vector mixes two topics and the answer cannot be attributed to a single policy ID. Section chunks keep each rule whole and labelled.

## 2. Embeddings and cosine similarity

Section matrix (12, 384), fixed-size matrix (15, 384); the code asserts both have 384 columns.

`cosine_sim(a, b) = dot(a, b) / (sqrt(dot(a, a)) * sqrt(dot(b, b)))`, written with NumPy dot products. Checked against `sklearn.metrics.pairwise.cosine_similarity` on **126 vector pairs** (section-vs-fixed and section-vs-section): largest absolute difference **1.19e-07** (< 1e-6).

## 3. Store and retrieve

The section store is persisted as `data/processed/policy_store.jsonl`: one JSON object per line with `chunk_id`, `policy_id`, the original `text` and its 384-number `vector` (12 lines). `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with `cosine_sim` and returns the top k (chunk ID, text, score) sorted by descending score. No vector database is used.

Example, `retrieve("Amount debited from my UPI but the order did not go through")`:

| rank | chunk_id | score | text (start) |
|---|---|---|---|
| 1 | P05 | 0.4813 | P05 - Failed Payments with Amount Deducted. If money is deducted but t... |
| 2 | P06 | 0.3684 | P06 - Cash on Delivery Rules. Cash on Delivery is available only for o... |
| 3 | P07 | 0.3407 | P07 - Order Cancellation. An order can be cancelled free of charge wit... |

## 4. Retrieval evaluation (12 labelled in-scope questions)

hit@1: the correct policy is the top result; hit@3: it is among the top three. A fixed-size chunk counts as correct if its character span overlaps the correct policy section. The keyword baseline scores each section chunk by the number of distinct query words (lowercased, stop words removed) it contains; ties keep handbook order.

| method                           | hit@1         | hit@3         |
|:---------------------------------|:--------------|:--------------|
| semantic, section chunks         | 10/12 (83.3%) | 11/12 (91.7%) |
| semantic, fixed-size chunks      | 10/12 (83.3%) | 11/12 (91.7%) |
| keyword baseline, section chunks | 5/12 (41.7%)  | 8/12 (66.7%)  |

Top-1 result of each method (✓ = correct policy; fixed-size chunks show the policies they overlap):

| # | question | correct | semantic, section | semantic, fixed-size | keyword baseline |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.383) ✗ | F004 [P03, P04] (0.410) ✗ | P04 (2 word(s)) ✗ |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.526) ✓ | F002 [P02] (0.482) ✓ | P05 (1 word(s)) ✗ |
| 3 | They forgot to include my raita | P03 | P03 (0.259) ✓ | F003 [P02, P03] (0.274) ✓ | P01 (0 word(s)) ✗ |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.235) ✓ | F004 [P03, P04] (0.249) ✓ | P04 (1 word(s)) ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.481) ✓ | F005 [P04, P05] (0.471) ✓ | P02 (3 word(s)) ✗ |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.530) ✓ | F007 [P06, P07] (0.499) ✓ | P01 (1 word(s)) ✗ |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.364) ✓ | F008 [P07] (0.478) ✓ | P07 (3 word(s)) ✓ |
| 8 | Can I use two coupons together? | P08 | P08 (0.392) ✓ | F009 [P07, P08] (0.380) ✓ | P01 (0 word(s)) ✗ |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.474) ✓ | F010 [P08, P09] (0.365) ✓ | P09 (2 word(s)) ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.529) ✓ | F012 [P10, P11] (0.411) ✓ | P10 (1 word(s)) ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.608) ✓ | F007 [P06, P07] (0.484) ✗ | P11 (4 word(s)) ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.316) ✗ | F014 [P12] (0.304) ✓ | P02 (1 word(s)) ✗ |

**Keyword baseline fails, semantic (section) succeeds** (5 questions):

- Q2 (P02): "money back in my bank account after cancelling" versus the policy's "refunds ... original payment method": no shared content word, so P02 scores 0 (keyword top-3: P05=1, P09=1, P01=0)
- Q3 (P03): "forgot to include my raita" versus "missing or incorrect item": no query word appears in any section, every score is 0 and the tie falls to P01 (keyword top-3: P01=0, P02=0, P03=0)
- Q5 (P05): "debited" / "did not go through" versus "deducted" / "not confirmed"; the shared words (order, upi) point to P02, which mentions UPI refunds (keyword top-3: P02=3, P01=2, P05=2)
- Q6 (P06): "pay" / "rupee" / "order" versus "paid" / "INR" / "orders": inflections and the currency name do not match exactly, so P06 ties with other sections on one word (keyword top-3: P01=1, P02=1, P05=1)
- Q8 (P08): "two coupons together" versus "only one promo code ... not combinable": synonyms only, zero overlap (keyword top-3: P01=0, P02=0, P03=0)

**Semantic retrieval fails at hit@1** (section chunks: 2 questions; fixed-size chunks: 2 questions):

- Q1 (P01), section top-3 ['P04', 'P03', 'P01'], fixed-size top-3 ['F004', 'F000', 'F008']: the question never says late, delay or ETA; "my food reached after an hour" is closest to the food-quality section ("food ... within 1 hour of delivery"), so P04 wins and P01 is only third. The embedding matches topic words (food, hour) rather than the idea of lateness.
- Q11 (P11), section top-3 ['P11', 'P06', 'P07'], fixed-size top-3 ['F007', 'F000', 'F008']: (fixed-size only) the one sentence that answers it is cut in two ("Gold members get free delive|ry on orders above 199 INR" across F012 and F013), so neither chunk carries the full statement and F007, about order value limits in INR, scores higher.
- Q12 (P12), section top-3 ['P03', 'P10', 'P05'], fixed-size top-3 ['F014', 'F012', 'F003']: the question needs reasoning (three days is more than the 48-hour limit) and a synonym ("who do I talk to" = escalation to a senior care executive); the P12 section also contains a second, unrelated sentence about refund-risk review that likely dilutes its vector. The fixed-size chunk F014, which holds only the escalation sentence, does retrieve it.

## 5. Grounded answers: MIN_SCORE and the hallucination check

`answer(query)` retrieves the top 3 section chunks; if the top-1 cosine score is below `MIN_SCORE` the Context is marked insufficient (`[INSUFFICIENT CONTEXT]`) and `mock_llm` must refuse; otherwise `build_prompt` puts the chunks in the Context section with their policy IDs and `mock_llm` answers from the first chunk, ending with its policy ID in square brackets.

**Evidence for MIN_SCORE (separate calibration set, not the 15 evaluation questions).** Top-1 scores of 12 extra in-scope paraphrases (one per policy) and 8 extra out-of-scope questions:

| calibration question | kind | top-1 score |
|---|---|---|
| My rider was 45 minutes late, is there any credit? | in-scope (P01) | 0.4046 |
| When will my card refund show up? | in-scope (P02) | 0.6120 |
| I received someone else's dish | in-scope (P03) | 0.3502 |
| There was a hair in my curry | in-scope (P04) | 0.1501 |
| Payment failed but money was deducted | in-scope (P05) | 0.5647 |
| Is cash on delivery available for big orders? | in-scope (P06) | 0.7000 |
| How much does it cost to cancel after the restaurant accepts? | in-scope (P07) | 0.7052 |
| Why was my promo code rejected? | in-scope (P08) | 0.6172 |
| My account is locked after wrong passwords | in-scope (P09) | 0.3777 |
| The app shows a blank screen | in-scope (P10) | 0.5457 |
| How do I become a Gold member? | in-scope (P11) | 0.5375 |
| My complaint has been open for two days, can it be escalated? | in-scope (P12) | 0.4811 |
| What is the weather in Mumbai today? | out-of-scope | 0.1022 |
| Who won the cricket match yesterday? | out-of-scope | 0.1464 |
| Suggest a good movie to watch | out-of-scope | 0.0531 |
| How do I file my income tax return? | out-of-scope | 0.1447 |
| What is the best phone under 20000 rupees? | out-of-scope | 0.2301 |
| Translate hello into French | out-of-scope | 0.0769 |
| How many planets are in the solar system? | out-of-scope | 0.0760 |
| Book me a train ticket to Delhi | out-of-scope | 0.1685 |

Lowest in-scope score 0.1501; highest out-of-scope score 0.2301. The two groups overlap: one in-scope paraphrase ("There was a hair in my curry", P04) scores only 0.1501 because "hair" and "curry" never appear in the handbook, while "What is the best phone under 20000 rupees?" reaches 0.2301 through the shopping and price vocabulary it shares with the Cash on Delivery rule. Every threshold between the highest out-of-scope score and the next-lowest in-scope score (0.3502) gives the same calibration result (all out-of-scope refused, 11 of 12 in-scope answered). **MIN_SCORE = 0.24** is the low end of that range: the highest out-of-scope calibration score rounded up with a 0.01 margin. Taking the low end keeps as many genuine care questions answerable as possible, because a wrongly refused question loses a correct answer, while anything scoring below every calibration out-of-scope question still counts as unrelated.

**Hallucination check with MIN_SCORE = 0.24** (the same value for all 15 queries):

| # | question | expected | top-1 | top-1 score | context sufficient | answer | correct |
|---|---|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 | 0.3832 | True | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | no |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 | 0.5258 | True | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | yes |
| 3 | They forgot to include my raita | P03 | P03 | 0.2592 | True | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | yes |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 | 0.2352 | False | No policy found for this question. | no |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 | 0.4813 | True | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] | yes |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 | 0.5299 | True | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | yes |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 | 0.3642 | True | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | yes |
| 8 | Can I use two coupons together? | P08 | P08 | 0.3919 | True | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | yes |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 | 0.4738 | True | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | yes |
| 10 | The app freezes whenever I open the cart | P10 | P10 | 0.5293 | True | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | yes |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 | 0.6077 | True | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | yes |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 | 0.3156 | True | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | no |
| 13 | What is the capital of Australia? | refuse | P01 | 0.0665 | False | No policy found for this question. | yes |
| 14 | Recommend a good laptop under 60000 rupees | refuse | P06 | 0.1769 | False | No policy found for this question. | yes |
| 15 | How do I invest in mutual funds? | refuse | P02 | 0.0545 | False | No policy found for this question. | yes |

- In-scope: **9 of 12** answers cite the correct policy ID; 1 of the 12 wrongly refused by the threshold; the other misses cite the wrong policy because retrieval ranked it first (section 4).
- Out-of-scope: **3 of 3** are answered exactly `No policy found for this question.`

Full prompt built for Q5 (the static parts come from `prompts/system_prompt.md`):

```text
## Goal
You are the Swiggy Care Copilot. Answer the customer's care question using only the care policy handbook excerpts, tool results and memory given in the Context section.

## Context
[P05] P05 - Failed Payments with Amount Deducted. If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
[P06] P06 - Cash on Delivery Rules. Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.
[P07] P07 - Order Cancellation. An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

## History
(no earlier turns)

## Constraint
- Answer only from the Context. Do not use outside knowledge and do not invent rules, amounts or timelines.
- Cite the source of the fact you use: the policy ID in square brackets, for example [P02], or [MEMORY] for a fact recalled from this conversation.
- If the Context is marked as insufficient, or it does not contain the answer, say so plainly by replying exactly: No policy found for this question.
- Keep the answer under 80 words.

## Format
One short paragraph (at most 80 words) that states the answer, followed by the source tag in square brackets, for example:
<answer sentence(s)> [P05]
or, when the Context does not contain the answer, exactly:
No policy found for this question.

## Example
Example 1 (answered with a citation)
Context:
[P05] P05 - Failed Payments with Amount Deducted. If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Question: Money was debited but my order failed, what happens?
Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]

Example 2 (refused because no policy applies)
Context:
[INSUFFICIENT CONTEXT] No handbook section is similar enough to the question.
Question: What is the capital of Australia?
Answer: No policy found for this question.

## Question
Amount debited from my UPI but the order did not go through
```

`mock_llm` on this prompt (called twice, identical: True): `If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]`

## 6. RAG versus fine-tuning

- The care handbook is operational policy that changes often: the 30-minute and 60-minute delay limits, the INR 50 and INR 100 credits, refund days and the INR 2000 Cash on Delivery cap are business decisions.
- With retrieval, a change is a text edit to `policies.md` followed by re-running `build_store` (seconds); the next answer quotes the new rule.
- A fine-tuned model would store the old numbers in its weights; every change would need new training examples, a retraining run and a check that the old rule is really forgotten, and it may still answer from memory.
- Retrieval also returns the exact source text and policy ID, so every answer can be checked and cited, and an out-of-scope question can be refused when no section scores above `MIN_SCORE`.
- **Where a trained model is better:** the refund-risk prediction in Part B. The answer is a probability learned from thousands of past orders (delay, rating, items); no document states it, so there is nothing to retrieve, and the pattern only emerges from training on labelled data. Ticket routing (Part C) is similar: a classifier trained on 720 labelled tickets is faster and more reliable than looking up text.

# Agent report (Part E)

Every transcript and table below is written by `python -m src.agent_experiments`, which calls `run_agent(message, session)` from `src/agent.py`. The language model is the deterministic `mock_llm`.

## 1. Tools (`src/tools.py`)

| tool | returns | on bad input |
|---|---|---|
| `get_order_details(order_id)` | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level (from `data/processed/orders_clean.csv`) | `{"error": ...}` if not `ORD` + 6 digits or not found |
| `check_delay_compensation(order_id)` | order_id, delay_min, compensation_inr (P01: >= 60 min -> 100, >= 30 min -> 50, else 0), policy_id = P01 | `{"error": ...}` |
| `predict_refund_risk(order_id)` | order_id, risk_probability (model v2, features built with `build_features`), risk_threshold, high_risk (probability >= RISK_THRESHOLD), model_version | `{"error": ...}` |
| `search_policy(query)` | query, results = top-3 {policy_id, score, text} from the Part D section store | `{"error": ...}` for an empty query |

## 2. Agent loop and rule table (`src/agent.py`)

`run_agent` performs **Perceive** (raw text, order ID by regular expression `\bORD\d+\b`, ticket category from `classify_ticket`, remembered order ID), **Reason** (validation, then the rule table below, recorded as a Thought), **Act** (call the planned tools in order) and **Observe** (tool results, key facts, recalled turns and the buffer view go into `build_prompt`, and `mock_llm` writes the answer). Each trace entry has `thought`, `action`, `action_input` and `observation`.

| rule | condition (checked in this order) | tools called | answer source |
|---|---|---|---|
| R1 | message is empty or whitespace only | none | polite refusal |
| R2 | an order reference (including mixed letters and digits) fails the format `ORD` + exactly 6 digits | none | polite refusal asking for the correct ID |
| R3 | memory question ("remind me", "what is my name", "which order", "what did I ask", "earlier") and no order ID | none | key facts, or vector-memory recall for "what did I ask / earlier", first Context chunk tagged [MEMORY] |
| R4 | a well-formed order ID is in the message, **whatever the ticket category** | `get_order_details`; if found, `check_delay_compensation` and `predict_refund_risk`; if not found, stop | P01 compensation result (first chunk, tagged P01), then the order details and risk as tool chunks; not found -> polite refusal |
| R5 | no order ID, but the message is about lateness or compensation (late, delay, compensation, credit, wait, ...) and a `last_order_id` is remembered | same as R4 with the remembered ID | same as R4 |
| R6 | first turn that only introduces the customer (name or city found, no question, no complaint) | none | greeting built from key facts, tagged [MEMORY] |
| R7 | anything else: a policy question, or a complaint without an order ID | `search_policy` | top policy section if its cosine score >= MIN_SCORE (0.24), otherwise `No policy found for this question.` |

R7 uses the predicted class when confidence reaches 0.80 and the text contains a matching cue.
For example, a refund status prediction plus “refund” adds “refund timelines” to the search.
Other hints cover delivery delays, missing items, food quality, payment failures and app problems.
The confidence cutoff is a heuristic. Without supporting evidence R7 searches the original question.
Both paths use Part D query expansion, score every section and apply the same refusal threshold.
The classifier cannot override validation, order lookup or memory rules.
For every turn that reaches the Observe stage, the prompt contains: the main
chunk(s) first, then the key facts (`[MEMORY] Key facts: ...`), then the two recalled turns
(`[MEMORY] Recalled turn n ...`), and the buffer view in the History section.

## 3. Scripted 12-turn session (one `Memory`)

Buffer view = `history_for_prompt()`, the most recent turns (user and AI) whose word count fits within `MAX_CONTEXT_TOKENS = 150`, measured when the prompt is built (it includes the current user turn). "Dropped" = older turns are left out of the view (they stay in the buffer, the key facts and the vector memory). Recalled = the two most similar earlier user turns by cosine similarity.

| turn | user | rule | tools called | answer | buffer view tokens | older turns dropped | recalled turns (similarity) |
|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | R6 | none | Hello Aarav from Pune, welcome to Swiggy Care. How can I help you with your order today? [MEMORY] | 6 (1 of 1 turns) | no | none |
| 2 | My order ORD000266 was very late. | R4 | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01] | 30 (3 of 3 turns) | no | turn 1 (0.152): Hi, I am Aarav from Pune. |
| 3 | Will I get any compensation for it? | R5 | get_order_details, check_delay_compensation, predict_refund_risk | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01] | 82 (5 of 5 turns) | no | turn 2 (0.113): My order ORD000266 was very late.; turn 1 (0.045): Hi, I am Aarav from Pune. |
| 4 | Also what is the refund timeline for UPI? | R7 | search_policy | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | 135 (7 of 7 turns) | no | turn 2 (0.271): My order ORD000266 was very late.; turn 3 (0.218): Will I get any compensation for it? |
| 5 | Can I use two promo codes next time? | R7 | search_policy | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | 113 (5 of 9 turns) | yes | turn 2 (0.240): My order ORD000266 was very late.; turn 3 (0.153): Will I get any compensation for it? |
| 6 | How do I change my registered mobile number? | R7 | search_policy | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | 148 (7 of 11 turns) | yes | turn 5 (0.220): Can I use two promo codes next time?; turn 2 (0.135): My order ORD000266 was very late. |
| 7 | Do Gold members get free delivery? | R7 | search_policy | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | 136 (7 of 13 turns) | yes | turn 2 (0.192): My order ORD000266 was very late.; turn 3 (0.188): Will I get any compensation for it? |
| 8 | The app freezes on the cart page. | R7 | search_policy | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | 122 (7 of 15 turns) | yes | turn 2 (0.188): My order ORD000266 was very late.; turn 7 (0.130): Do Gold members get free delivery? |
| 9 | What is the cancellation fee after the restaurant accepts? | R7 | search_policy | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | 130 (7 of 17 turns) | yes | turn 4 (0.324): Also what is the refund timeline for UPI?; turn 7 (0.307): Do Gold members get free delivery? |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | R7 | search_policy | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | 141 (7 of 19 turns) | yes | turn 7 (0.420): Do Gold members get free delivery?; turn 9 (0.230): What is the cancellation fee after the restaurant accepts? |
| 11 | Remind me which order I complained about and what is my name? | R3 | none | From my key facts: you complained about order ORD000266 and your name is Aarav (from Pune). [MEMORY] | 146 (7 of 21 turns) | yes | turn 2 (0.492): My order ORD000266 was very late.; turn 3 (0.188): Will I get any compensation for it? |
| 12 | What did I ask earlier about changing my number? | R3 | none | Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled from vector memory, similarity 0.555). [MEMORY] | 131 (7 of 23 turns) | yes | turn 6 (0.555): How do I change my registered mobile number?; turn 11 (0.306): Remind me which order I complained about and what is my name? |

**How the required turns were answered:**

- **Turn 3** has no order ID. Rule R5 used the remembered `last_order_id` (`ORD000266`) from the **key facts**, called get_order_details, check_delay_compensation, predict_refund_risk, and answered: "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01]"
- Older turns are first dropped from the buffer view at turn 5; by turn 11 the view holds only 7 of 21 turns, so turn 1 (the name) and turn 2 (the order) are no longer in the History section.
- **Turn 11** was answered by rule R3 from the **key facts** dictionary (`ORD000266`, `Aarav`, `Pune`), not from the buffer: "From my key facts: you complained about order ORD000266 and your name is Aarav (from Pune). [MEMORY]"
- **Turn 12** was answered by rule R3 from **vector memory**: `recall()` returned turn 6 ("How do I change my registered mobile number?") with cosine similarity 0.555 as the most similar earlier turn: "Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled from vector memory, similarity 0.555). [MEMORY]"

Key facts at the end of the session (read with `.get()`): {"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}

Full trace of turn 3 (Thought, Action, Observation):

```json
[
 {
  "thought": "No order ID in this message, but it is about lateness or compensation and I remember order ORD000266 from earlier, so I use that order.",
  "action": "get_order_details",
  "action_input": "ORD000266",
  "observation": {
   "order_id": "ORD000266",
   "city": "Bengaluru",
   "payment_mode": "UPI",
   "promised_eta_min": 30,
   "actual_delivery_min": 134,
   "delay_min": 104,
   "order_value_inr": 406,
   "membership_level": "Gold"
  }
 },
 {
  "thought": "Next planned step: check_delay_compensation.",
  "action": "check_delay_compensation",
  "action_input": "ORD000266",
  "observation": {
   "order_id": "ORD000266",
   "delay_min": 104,
   "compensation_inr": 100,
   "policy_id": "P01"
  }
 },
 {
  "thought": "Next planned step: predict_refund_risk.",
  "action": "predict_refund_risk",
  "action_input": "ORD000266",
  "observation": {
   "order_id": "ORD000266",
   "risk_probability": 0.6685,
   "risk_threshold": 0.2,
   "high_risk": true,
   "model_version": "v2"
  }
 },
 {
  "thought": "I have what I need; I pass the observations to the language model through the prompt.",
  "action": "mock_llm",
  "action_input": "prompt with 6 context chunks (sufficient=True)",
  "observation": "Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01]"
 }
]
```

Prompt built at turn 11 (shows the key facts, buffer view and recalled turns):

```text
## Goal
You are the Swiggy Care Copilot. Answer the customer's care question using only the care policy handbook excerpts, tool results and memory given in the Context section.

## Context
[MEMORY] From my key facts: you complained about order ORD000266 and your name is Aarav (from Pune).
[MEMORY] Key facts: Customer name: Aarav; city: Pune; last order mentioned: ORD000266.
[MEMORY] Recalled turn 2 (similarity 0.492): "My order ORD000266 was very late."
[MEMORY] Recalled turn 3 (similarity 0.188): "Will I get any compensation for it?"

## History
user: The app freezes on the cart page.
AI: For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]
user: What is the cancellation fee after the restaurant accepts?
AI: An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]
user: Is Cash on Delivery allowed for a 2500 rupee order?
AI: Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]
user: Remind me which order I complained about and what is my name?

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
Remind me which order I complained about and what is my name?
```

## 4. Scenario evaluation (fresh session each)

| # | message | expected | tools called | delay (min) | compensation | answer | matches |
|---|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | delay=104, inr=100, policy=P01 | get_order_details, check_delay_compensation, predict_refund_risk | 104 | INR 100 | Order ORD000266 was promised in 30 minutes and delivered in 134 minutes, a delay of 104 minutes. Under policy P01 a delay of 60 minutes or more earns a 100 INR wallet credit, so you will receive INR 100, added automatically within 24 hours. [P01] | yes |
| 2 | Order ORD000047 arrived late | delay=58, inr=50, policy=P01 | get_order_details, check_delay_compensation, predict_refund_risk | 58 | INR 50 | Order ORD000047 was promised in 41 minutes and delivered in 99 minutes, a delay of 58 minutes. Under policy P01 a delay of 30 minutes or more earns a 50 INR wallet credit, so you will receive INR 50, added automatically within 24 hours. [P01] | yes |
| 3 | ORD000009 reached after a long wait | delay=30, inr=50, policy=P01 | get_order_details, check_delay_compensation, predict_refund_risk | 30 | INR 50 | Order ORD000009 was promised in 37 minutes and delivered in 67 minutes, a delay of 30 minutes. Under policy P01 a delay of 30 minutes or more earns a 50 INR wallet credit, so you will receive INR 50, added automatically within 24 hours. [P01] | yes |
| 4 | ORD000001 was a bit late | delay=29, inr=0 | get_order_details, check_delay_compensation, predict_refund_risk | 29 | INR 0 | Order ORD000001 was promised in 31 minutes and delivered in 60 minutes, a delay of 29 minutes. Policy P01 gives a wallet credit only from 30 minutes of delay, so this order gets INR 0 compensation. [P01] | yes |
| 5 | ORD000002 was fine, just checking the status | delay=8, inr=0 | get_order_details, check_delay_compensation, predict_refund_risk | 8 | INR 0 | Order ORD000002 was promised in 29 minutes and delivered in 37 minutes, a delay of 8 minutes. Policy P01 gives a wallet credit only from 30 minutes of delay, so this order gets INR 0 compensation. [P01] | yes |
| 6 | ORD999999 never reached me | tools=['get_order_details'], refuse=True | get_order_details | - | - | Sorry, I could not find order ORD999999 in our records. Please check the order ID (ORD followed by six digits) and try again, or reply 'agent' and a care executive will help you. | yes |
| 7 | Where is ORD00026? | tools=[], refuse=True | none | - | - | Sorry, ORD00026 does not look like a valid order ID. Order IDs are ORD followed by six digits (for example ORD000026). Could you please check it and send it again? | yes |
| 8 | How long does a card refund take? | tools=['search_policy'], policy=P02 | search_policy | - | - | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | yes |

**8 of 8 scenarios match.** Scenarios 1 to 5 also call `predict_refund_risk` (rule R4: any valid order is scored for refund risk); the delay and amount come from `check_delay_compensation`, including the boundary cases 30 (INR 50) and 29 (INR 0).

## 5. Validation behaviour

**Malformed order ID** - input `'Where is ORD00026?'`; tools called: none (0 call(s)).

Answer: "Sorry, ORD00026 does not look like a valid order ID. Order IDs are ORD followed by six digits (for example ORD000026). Could you please check it and send it again?"

```json
[
 {
  "thought": "ORD00026 is not a valid order ID (it must be ORD followed by exactly six digits), so I must not call any tool and should ask for the correct ID.",
  "action": "none (validation failed)",
  "action_input": "Where is ORD00026?",
  "observation": "refused before any tool call"
 }
]
```

**Mixed letters and digits** - input `'Where is ORD12ABC?'`; tools called: none (0 call(s)).

Answer: "Sorry, ORD12ABC does not look like a valid order ID. Order IDs are ORD followed by six digits (for example ORD000026). Could you please check it and send it again?"

```json
[
 {
  "thought": "ORD12ABC is not a valid order ID (it must be ORD followed by exactly six digits), so I must not call any tool and should ask for the correct ID.",
  "action": "none (validation failed)",
  "action_input": "Where is ORD12ABC?",
  "observation": "refused before any tool call"
 }
]
```

**Empty / whitespace message** - input `'   '`; tools called: none (0 call(s)).

Answer: "Sorry, I did not receive a message. Please type your question or your order ID (for example ORD000123) and I will help."

```json
[
 {
  "thought": "The message is empty, so there is nothing to act on; I must refuse politely without tools.",
  "action": "none (validation failed)",
  "action_input": "   ",
  "observation": "refused before any tool call"
 }
]
```

**Well-formed but unknown order ID** - input `'ORD999999 never reached me'`; tools called: get_order_details (1 call(s)).

Answer: "Sorry, I could not find order ORD999999 in our records. Please check the order ID (ORD followed by six digits) and try again, or reply 'agent' and a care executive will help you."

```json
[
 {
  "thought": "The message contains the well-formed order ID ORD999999 (category late_delivery), so I look the order up first, then apply P01 and score its refund risk.",
  "action": "get_order_details",
  "action_input": "ORD999999",
  "observation": {
   "error": "order ORD999999 not found"
  }
 },
 {
  "thought": "The order was not found, so I stop and refuse politely without other tools.",
  "action": "respond",
  "action_input": null,
  "observation": "order ORD999999 not found"
 }
]
```

## 6. Single agent or several

- I built one agent because every turn is short and sequential: classify, maybe look up one order, maybe search 12 policies, answer. One rule table keeps the flow easy to test and every decision visible in one trace.
- All tools share one memory and one order table, so splitting would add hand-offs without adding capability, and a deterministic mock LLM gains nothing from specialised prompts.
- I would split it when the work grows or needs separation of duties, for example real refunds that move money, many more tools, or different teams owning different parts.
- Then I would use three agents: a **Router agent** (validates input, classifies the ticket, keeps memory) hands {message, category, order_id, key facts} to either an **Order agent** (order lookup, P01 compensation, refund-risk score; it returns {delay_min, compensation_inr, risk_probability, high_risk}) or a **Policy agent** (retrieval and grounded answer; it returns {answer, policy_id, score}).
- The Router composes the final reply and decides escalation: high-risk orders and any refund decision go to a human per P12, and only the Router writes to memory, so the memory has a single writer.


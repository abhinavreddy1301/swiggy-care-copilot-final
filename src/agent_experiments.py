"""Part E experiments: scripted 12-turn session, scenario evaluation and invalid inputs.

Run from the repository root:  python -m src.agent_experiments
Writes docs/agent_report.md.
"""
import json
import os

from src.agent import run_agent
from src.memory import MAX_CONTEXT_TOKENS, Memory

REPORT = os.path.join("docs", "agent_report.md")
SCRIPT = ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
          "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?",
          "How do I change my registered mobile number?", "Do Gold members get free delivery?",
          "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
          "Is Cash on Delivery allowed for a 2500 rupee order?",
          "Remind me which order I complained about and what is my name?",
          "What did I ask earlier about changing my number?"]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100, "policy": "P01"}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50, "policy": "P01"}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50, "policy": "P01"}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"tools": ["get_order_details"], "refuse": True}),
    ("Where is ORD00026?", {"tools": [], "refuse": True}),
    ("How long does a card refund take?", {"tools": ["search_policy"], "policy": "P02"}),
]
RULES = """| rule | condition (checked in this order) | tools called | answer source |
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
(`[MEMORY] Recalled turn n ...`), and the buffer view in the History section."""


def tools_str(r):
    return ", ".join(r["tools_called"]) or "none"


def main():
    R = ["# Agent report (Part E)", "",
         "Every transcript and table below is written by `python -m src.agent_experiments`, which calls "
         "`run_agent(message, session)` from `src/agent.py`. The language model is the deterministic `mock_llm`.", "",
         "## 1. Tools (`src/tools.py`)", "",
         "| tool | returns | on bad input |", "|---|---|---|",
         "| `get_order_details(order_id)` | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, "
         "delay_min, order_value_inr, membership_level (from `data/processed/orders_clean.csv`) | "
         "`{\"error\": ...}` if not `ORD` + 6 digits or not found |",
         "| `check_delay_compensation(order_id)` | order_id, delay_min, compensation_inr (P01: >= 60 min -> 100, "
         ">= 30 min -> 50, else 0), policy_id = P01 | `{\"error\": ...}` |",
         "| `predict_refund_risk(order_id)` | order_id, risk_probability (model v2, features built with "
         "`build_features`), risk_threshold, high_risk (probability >= RISK_THRESHOLD), model_version | "
         "`{\"error\": ...}` |",
         "| `search_policy(query)` | query, results = top-3 {policy_id, score, text} from the Part D section store | "
         "`{\"error\": ...}` for an empty query |", "",
         "## 2. Agent loop and rule table (`src/agent.py`)", "",
         "`run_agent` performs **Perceive** (raw text, order ID by regular expression `\\bORD\\d+\\b`, ticket "
         "category from `classify_ticket`, remembered order ID), **Reason** (validation, then the rule table below, "
         "recorded as a Thought), **Act** (call the planned tools in order) and **Observe** (tool results, key facts, "
         "recalled turns and the buffer view go into `build_prompt`, and `mock_llm` writes the answer). Each trace "
         "entry has `thought`, `action`, `action_input` and `observation`.", "", RULES, ""]

    # ------------------------------------------------------------ 3. scripted session
    m = Memory()
    rows, full = [], []
    for i, msg in enumerate(SCRIPT, 1):
        r = run_agent(msg, m)
        b = r["buffer_at_prompt"]
        rec = "; ".join(f"turn {x['turn']} ({x['score']:.3f}): {x['text']}" for x in r["recalled"]) or "none"
        rows.append(f"| {i} | {msg} | {r['rule']} | {tools_str(r)} | {r['answer']} | {b['view_tokens']} "
                    f"({b['turns_in_view']} of {b['turns_in_buffer']} turns) | {'yes' if b['older_turns_dropped'] else 'no'} | {rec} |")
        full.append((i, msg, r))
    assert all(f[2]["buffer_at_prompt"]["view_tokens"] <= MAX_CONTEXT_TOKENS for f in full)
    t3, t11, t12 = full[2][2], full[10][2], full[11][2]
    R += ["## 3. Scripted 12-turn session (one `Memory`)", "",
          f"Buffer view = `history_for_prompt()`, the most recent turns (user and AI) whose word count fits within "
          f"`MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}`, measured when the prompt is built (it includes the current "
          "user turn). \"Dropped\" = older turns are left out of the view (they stay in the buffer, the key facts and "
          "the vector memory). Recalled = the two most similar earlier user turns by cosine similarity.", "",
          "| turn | user | rule | tools called | answer | buffer view tokens | older turns dropped | recalled turns (similarity) |",
          "|---|---|---|---|---|---|---|---|"] + rows + [""]
    first_drop = next(i for i, _, r in full if r["buffer_at_prompt"]["older_turns_dropped"])
    rec12 = t12["recalled"][0]
    R += ["**How the required turns were answered:**", "",
          f"- **Turn 3** has no order ID. Rule R5 used the remembered `last_order_id` "
          f"(`{t3['perceived']['remembered_order_id']}`) from the **key facts**, called "
          f"{tools_str(t3)}, and answered: \"{t3['answer']}\"",
          f"- Older turns are first dropped from the buffer view at turn {first_drop}; by turn 11 the view holds only "
          f"{t11['buffer_at_prompt']['turns_in_view']} of {t11['buffer_at_prompt']['turns_in_buffer']} turns, so turn 1 "
          "(the name) and turn 2 (the order) are no longer in the History section.",
          f"- **Turn 11** was answered by rule R3 from the **key facts** dictionary (`{t11['perceived']['remembered_order_id']}`, "
          f"`{m.get_fact('name', '?')}`, `{m.get_fact('city', '?')}`), not from the buffer: \"{t11['answer']}\"",
          f"- **Turn 12** was answered by rule R3 from **vector memory**: `recall()` returned turn {rec12['turn']} "
          f"(\"{rec12['text']}\") with cosine similarity {rec12['score']:.3f} as the most similar earlier turn: "
          f"\"{t12['answer']}\"", "",
          "Key facts at the end of the session (read with `.get()`): " + json.dumps(m.facts), "",
          "Full trace of turn 3 (Thought, Action, Observation):", "", "```json",
          json.dumps(t3["trace"], indent=1, default=str), "```", "",
          "Prompt built at turn 11 (shows the key facts, buffer view and recalled turns):", "", "```text",
          t11["prompt"], "```", ""]

    # ------------------------------------------------------------ 4. scenarios
    srows, ok_all = [], 0
    for n, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        comp = next((t["observation"] for t in r["trace"] if t["action"] == "check_delay_compensation"), None)
        delay = comp["delay_min"] if comp else None
        inr = comp["compensation_inr"] if comp else None
        checks = []
        if "delay" in exp:
            checks += [delay == exp["delay"], inr == exp["inr"]]
        if "policy" in exp:
            checks.append(r["answer"].endswith(f"[{exp['policy']}]"))
        if "tools" in exp:
            checks.append(r["tools_called"] == exp["tools"])
        if exp.get("refuse"):
            checks.append(r["answer"].startswith("Sorry"))
        ok = all(checks)
        ok_all += ok
        expected = ", ".join(f"{k}={v}" for k, v in exp.items())
        srows.append(f"| {n} | {msg} | {expected} | {tools_str(r)} | {delay if delay is not None else '-'} | "
                     f"{('INR ' + str(inr)) if inr is not None else '-'} | {r['answer']} | {'yes' if ok else 'NO'} |")
    R += ["## 4. Scenario evaluation (fresh session each)", "",
          "| # | message | expected | tools called | delay (min) | compensation | answer | matches |",
          "|---|---|---|---|---|---|---|---|"] + srows + ["", f"**{ok_all} of {len(SCENARIOS)} scenarios match.** "
          "Scenarios 1 to 5 also call `predict_refund_risk` (rule R4: any valid order is scored for refund risk); "
          "the delay and amount come from `check_delay_compensation`, including the boundary cases 30 (INR 50) and 29 "
          "(INR 0).", ""]

    # ------------------------------------------------------------ 5. invalid inputs
    R += ["## 5. Validation behaviour", ""]
    for label, msg in [("Malformed order ID", "Where is ORD00026?"),
                       ("Mixed letters and digits", "Where is ORD12ABC?"), ("Empty / whitespace message", "   "),
                       ("Well-formed but unknown order ID", "ORD999999 never reached me")]:
        r = run_agent(msg, Memory())
        R += [f"**{label}** - input `{msg!r}`; tools called: {tools_str(r)} ({len(r['tools_called'])} call(s)).", "",
              f"Answer: \"{r['answer']}\"", "", "```json", json.dumps(r["trace"], indent=1, default=str), "```", ""]

    # ------------------------------------------------------------ 6. single vs multi agent
    R += ["## 6. Single agent or several", "",
          "- I built one agent because every turn is short and sequential: classify, maybe look up one order, maybe "
          "search 12 policies, answer. One rule table keeps the flow easy to test and every decision visible in one trace.",
          "- All tools share one memory and one order table, so splitting would add hand-offs without adding capability, "
          "and a deterministic mock LLM gains nothing from specialised prompts.",
          "- I would split it when the work grows or needs separation of duties, for example real refunds that move "
          "money, many more tools, or different teams owning different parts.",
          "- Then I would use three agents: a **Router agent** (validates input, classifies the ticket, keeps memory) "
          "hands {message, category, order_id, key facts} to either an **Order agent** (order lookup, P01 "
          "compensation, refund-risk score; it returns {delay_min, compensation_inr, risk_probability, high_risk}) or a "
          "**Policy agent** (retrieval and grounded answer; it returns {answer, policy_id, score}).",
          "- The Router composes the final reply and decides escalation: high-risk orders and any refund decision go to "
          "a human per P12, and only the Router writes to memory, so the memory has a single writer.", ""]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(R) + "\n")
    print("\n".join(rows)); print("\n".join(srows))


if __name__ == "__main__":
    main()

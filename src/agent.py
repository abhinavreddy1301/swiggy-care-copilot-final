"""Part E: the care agent (Perceive -> Reason -> Act -> Observe) with tools and memory.

run_agent(message, session) returns {"answer", "trace", "tools_called", "perceived", "rule", "recalled",
"buffer"}. Every trace entry has the keys thought, action, action_input, observation.

Rule table (checked top to bottom; the first rule that matches decides the tools). It is documented
in docs/agent_report.md and implemented in `reason` below.

| rule | condition                                                             | tools                                                         |
| R1   | message empty or whitespace                                           | none -> polite refusal                                        |
| R2   | malformed order reference (including mixed letters and digits)         | none -> polite refusal                                        |
| R3   | memory question ("remind me", "what is my name", "what did I ask"...) | none -> answer from key facts or vector recall, tag [MEMORY]  |
| R4   | well-formed order ID in the message (any category)                    | get_order_details; if found: check_delay_compensation,        |
|      |                                                                       | predict_refund_risk; if not found: stop -> polite refusal     |
| R5   | no ID, but the message is about lateness / compensation and a         | same as R4 with the remembered ID                             |
|      | remembered last_order_id exists                                       |                                                               |
| R6   | introduction only (name or city stated, no question, no complaint)    | none -> greeting from key facts, tag [MEMORY]                 |
| R7   | policy search, focused by supported high-confidence categories        | search_policy (answer only if top-1 score >= MIN_SCORE)       |
"""
import re

from src.llm import NO_ANSWER, build_prompt, mock_llm
from src.memory import Memory
from src.rag import MIN_SCORE
from src.text import classify_ticket
from src.tools import TOOLS
from src.order_ids import parse_order_ids

MEMORY_Q = re.compile(r"\b(remind me|what is my name|what's my name|who am i|which order|what did i (ask|say)|"
                      r"earlier|previously|before about)\b", re.IGNORECASE)
RECALL_Q = re.compile(r"\b(what did i (ask|say)|earlier|previously|before about)\b", re.IGNORECASE)
LATENESS = re.compile(r"\b(late|delay\w*|compensat\w*|credit|wait\w*|long time|reached after|took (so )?long|"
                      r"never reached|not (arrived|reached)|what do i get)\b", re.IGNORECASE)
QUESTION = re.compile(r"\?|^\s*(how|what|when|where|why|can|could|do|does|is|are|will|should|which)\b", re.IGNORECASE)
COMPLAINT = re.compile(r"\b(late|missing|wrong|cold|stale|crash\w*|freez\w*|debited|deducted|refund|cancel\w*|"
                       r"charged|not working|stuck)\b", re.IGNORECASE)

POLITE_EMPTY = ("Sorry, I did not receive a message. Please type your question or your order ID "
                "(for example ORD000123) and I will help.")


# A six-class classifier must pick a category even for unrelated requests.
# Require both confidence and supporting language before adding a topic.
MIN_ROUTE_CONFIDENCE = 0.80
POLICY_ROUTES = {
    "late_delivery": (r"late|delay\w*|wait\w*|forever|overdue|eta|rider", "late delivery compensation after promised ETA"),
    "wrong_or_missing_item": (r"missing|wrong|forgot\w*|absent|instead|incomplete|someone else's", "missing or incorrect item"),
    "food_quality": (r"cold|stale|soggy|burnt|spilled|rotten|hair|undercooked|inedible", "food quality complaint"),
    "payment_failure": (r"debited|deducted|charged|failed|declined|unpaid|pending", "failed payment amount deducted"),
    "refund_status": (r"refund\w*|money back|credited", "refund timelines"),
    "app_or_account": (r"app|crash\w*|freez\w*|screen", "app problems"),
}


def policy_query(p):
    """Use a supported ticket topic to focus search. Always search all sections."""
    route = POLICY_ROUTES.get(p["category"])
    text = p["text"]
    if route and (p["category_confidence"] or 0) >= MIN_ROUTE_CONFIDENCE:
        cues, topic = route
        if re.search(rf"\b(?:{cues})\b", text, re.I) and topic.lower() not in text.lower():
            return f"{text} {topic}"
    return text


def perceive(message, memory):
    text = "" if message is None else str(message)
    valid, malformed = parse_order_ids(text)
    category, confidence = classify_ticket(text) if text.strip() else (None, None)
    return {"text": text, "order_id": valid[0] if valid else None, "malformed_ids": malformed,
            "category": category, "category_confidence": round(confidence, 4) if confidence is not None else None,
            "remembered_order_id": memory.get_fact("last_order_id", None) if memory else None}


def reason(p, memory):
    """Return (rule, thought, plan) where plan is the ordered list of (tool, argument)."""
    text = p["text"]
    if not text.strip():
        return "R1", "The message is empty, so there is nothing to act on; I must refuse politely without tools.", []
    if p["malformed_ids"]:
        bad = p["malformed_ids"][0]
        return "R2", (f"{bad} is not a valid order ID (it must be ORD followed by exactly six digits), so I must not "
                      "call any tool and should ask for the correct ID."), []
    if MEMORY_Q.search(text) and not p["order_id"]:
        kind = "vector recall of earlier turns" if RECALL_Q.search(text) else "the key facts"
        return "R3", f"This is a question about the conversation itself, so I answer from memory ({kind}).", []
    if p["order_id"]:
        oid = p["order_id"]
        return "R4", (f"The message contains the well-formed order ID {oid} (category {p['category']}), so I look the "
                      "order up first, then apply P01 and score its refund risk."), [
            ("get_order_details", oid), ("check_delay_compensation", oid), ("predict_refund_risk", oid)]
    if LATENESS.search(text) and p["remembered_order_id"]:
        oid = p["remembered_order_id"]
        return "R5", (f"No order ID in this message, but it is about lateness or compensation and I remember order "
                      f"{oid} from earlier, so I use that order."), [
            ("get_order_details", oid), ("check_delay_compensation", oid), ("predict_refund_risk", oid)]
    if (memory and memory.get_fact("name", None) or memory and memory.get_fact("city", None)) \
            and not QUESTION.search(text) and not COMPLAINT.search(text) and memory.user_turns <= 1:
        return "R6", "The customer is introducing themselves; I greet them using the key facts.", []
    query = policy_query(p)
    mode = "category-guided" if query != text else "general"
    return "R7", f"Use {mode} policy search (category {p['category']}).", [("search_policy", query)]


def _comp_chunk(details, comp):
    d, amt = comp["delay_min"], comp["compensation_inr"]
    head = (f"Order {comp['order_id']} was promised in {details['promised_eta_min']} minutes and delivered in "
            f"{details['actual_delivery_min']} minutes, a delay of {d} minutes.")
    if amt:
        rule = "60 minutes or more" if d >= 60 else "30 minutes or more"
        return head + (f" Under policy P01 a delay of {rule} earns a {amt} INR wallet credit, so you will receive "
                       f"INR {amt}, added automatically within 24 hours.")
    if d > 0:
        return head + (f" Policy P01 gives a wallet credit only from 30 minutes of delay, so this order gets INR 0 "
                       "compensation.")
    return head.replace(", a delay of", ", which is a delay of") + " The order was on time, so P01 gives INR 0 compensation."


def run_agent(message, session=None):
    """Run one turn of the care agent.

    session: a Memory instance (a new one is created if None). Returns a dictionary with the answer,
    the trace (thought/action/action_input/observation per step), the tools called, the perceived input,
    the rule used, recalled turns and the buffer-view statistics.
    """
    memory = session if session is not None else Memory()
    trace, tools_called = [], []

    # ---------------- Perceive
    p = perceive(message, memory)
    turn = memory.add_user(p["text"]) if p["text"].strip() else None
    recalled = memory.recall(p["text"], k=2, exclude_turn=turn) if turn and len(memory.vectors) > 1 else []

    # ---------------- Reason
    rule, thought, plan = reason(p, memory)

    def finish(answer):
        if turn:
            memory.add_ai(answer)
        return {"answer": answer, "trace": trace, "tools_called": tools_called, "perceived": p, "rule": rule,
                "recalled": recalled, "buffer": memory.buffer_view_stats(), "turn": turn}

    if rule in ("R1", "R2"):
        trace.append({"thought": thought, "action": "none (validation failed)", "action_input": p["text"],
                      "observation": "refused before any tool call"})
        if rule == "R1":
            return finish(POLITE_EMPTY)
        bad = p["malformed_ids"][0]
        return finish(f"Sorry, {bad} does not look like a valid order ID. Order IDs are ORD followed by six digits "
                      "(for example ORD000026). Could you please check it and send it again?")

    # ---------------- Act
    obs = {}
    for tool, arg in plan:
        result = TOOLS[tool](arg)
        tools_called.append(tool)
        obs[tool] = result
        trace.append({"thought": thought if len(trace) == 0 else f"Next planned step: {tool}.",
                      "action": tool, "action_input": arg, "observation": result})
        if tool == "get_order_details" and "error" in result:
            # unknown order: stop here, no further tool calls
            answer = (f"Sorry, I could not find order {arg} in our records. Please check the order ID (ORD followed "
                      "by six digits) and try again, or reply 'agent' and a care executive will help you.")
            trace.append({"thought": "The order was not found, so I stop and refuse politely without other tools.",
                          "action": "respond", "action_input": None, "observation": result["error"]})
            return finish(answer)
    if not plan:
        trace.append({"thought": thought, "action": "none (answer from memory)", "action_input": p["text"],
                      "observation": {"key_facts": dict(memory.facts), "recalled": recalled}})

    # ---------------- Observe: build the Context and call the mock LLM
    chunks, sufficient = [], True
    facts_chunk = {"source": "MEMORY", "text": "Key facts: " + memory.key_facts_text()}
    recall_chunks = [{"source": "MEMORY", "text": f"Recalled turn {r['turn']} (similarity {r['score']:.3f}): "
                                                  f"\"{r['text']}\""} for r in recalled]
    if rule in ("R4", "R5"):
        details, comp, risk = obs["get_order_details"], obs["check_delay_compensation"], obs["predict_refund_risk"]
        chunks.append({"source": "P01", "text": _comp_chunk(details, comp)})
        chunks.append({"source": "TOOL get_order_details", "text": str(details)})
        chunks.append({"source": "TOOL predict_refund_risk", "text": str(risk)})
    elif rule == "R3":
        if RECALL_Q.search(p["text"]) and recalled:
            r = recalled[0]
            chunks.append({"source": "MEMORY",
                           "text": f"Earlier, in turn {r['turn']}, you asked: \"{r['text']}\" (recalled from vector "
                                   f"memory, similarity {r['score']:.3f})."})
        else:
            oid = memory.get_fact("last_order_id", None)
            name = memory.get_fact("name", None)
            parts = [f"you complained about order {oid}" if oid else "you have not mentioned an order yet",
                     f"your name is {name}" if name else "you have not told me your name"]
            city = memory.get_fact("city", None)
            chunks.append({"source": "MEMORY", "text": "From my key facts: " + " and ".join(parts) +
                           (f" (from {city})." if city and name else ".")})
    elif rule == "R6":
        name, city = memory.get_fact("name", "there"), memory.get_fact("city", None)
        chunks.append({"source": "MEMORY", "text": f"Hello {name}" + (f" from {city}" if city else "") +
                       ", welcome to Swiggy Care. How can I help you with your order today?"})
    else:  # R7
        res = obs["search_policy"]["results"]
        sufficient = bool(res) and res[0]["score"] >= MIN_SCORE
        chunks += [{"source": r["policy_id"], "text": r["text"]} for r in res]
    chunks += [facts_chunk] + recall_chunks
    buffer_at_prompt = memory.buffer_view_stats()
    prompt = build_prompt(p["text"], chunks, history=memory.history_for_prompt(), sufficient=sufficient)
    answer = mock_llm(prompt)
    trace.append({"thought": "I have what I need; I pass the observations to the language model through the prompt.",
                  "action": "mock_llm", "action_input": f"prompt with {len(chunks)} context chunks "
                                                        f"(sufficient={sufficient})",
                  "observation": answer})
    result = finish(answer)
    result["prompt"] = prompt
    result["buffer_at_prompt"] = buffer_at_prompt
    return result


if __name__ == "__main__":
    m = Memory()
    for msg in ["Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?"]:
        r = run_agent(msg, m)
        print(msg, "->", r["answer"], r["tools_called"])
    print(NO_ANSWER)

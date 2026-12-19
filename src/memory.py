"""Part E: conversation memory with a buffer, key facts and vector memory."""
import re

from src.order_ids import parse_order_ids
from src.rag import cosine_sim
from src.text import embed

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words

NAME_RE = re.compile(r"\b(?:I am|I'm|[Mm]y name is)\s+([A-Z][a-zA-Z]+)")
CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")


def count_tokens(text):
    return len(str(text).split())


class Memory:
    """Three memory parts for one conversation.

    buffer : list of {"role": "user" | "AI", "text": str}, every turn, never truncated.
    facts  : dict with name, city, last_order_id (read with .get() and a default).
    vectors: list of {"turn", "text", "vector"} for every user turn (all-MiniLM-L6-v2).
    """

    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []
        self.user_turns = 0

    # ---------------------------------------------------------- writes
    def update_facts(self, text):
        """Update key facts from a user message; returns the facts that changed."""
        changed = {}
        m = NAME_RE.search(text)
        if m and m.group(1).lower() not in {"not", "very", "waiting", "still", "from"}:
            changed["name"] = m.group(1)
        m = CITY_RE.search(text)
        if m:
            changed["city"] = m.group(1)
        ids, malformed = parse_order_ids(text)
        if ids and not malformed:
            changed["last_order_id"] = ids[-1]
        self.facts.update(changed)
        return changed

    def add_user(self, text):
        """Store a user turn in the buffer, key facts and vector memory; returns its turn number."""
        self.user_turns += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_facts(text)
        self.vectors.append({"turn": self.user_turns, "text": text, "vector": embed([text])[0]})
        return self.user_turns

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text})

    # ---------------------------------------------------------- reads
    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    def key_facts_text(self):
        return (f"Customer name: {self.facts.get('name', 'unknown')}; city: {self.facts.get('city', 'unknown')}; "
                f"last order mentioned: {self.facts.get('last_order_id', 'none')}.")

    def recall(self, query, k=2, exclude_turn=None):
        """The k past user turns most similar to `query` by cosine similarity: [{turn, text, score}]."""
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])}
                  for v in self.vectors if v["turn"] != exclude_turn]
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    def history_for_prompt(self, max_tokens=MAX_CONTEXT_TOKENS):
        """The most recent turns whose total word count fits within max_tokens (chronological order).

        Older turns are left out of this view only; the buffer, key facts and vector memory keep them.
        """
        view, used = [], 0
        for turn in reversed(self.buffer):
            n = count_tokens(turn["text"])
            if used + n > max_tokens:
                break
            view.append(turn)
            used += n
        return list(reversed(view))

    def buffer_view_stats(self):
        view = self.history_for_prompt()
        return {"turns_in_view": len(view), "turns_in_buffer": len(self.buffer),
                "view_tokens": sum(count_tokens(t["text"]) for t in view),
                "older_turns_dropped": len(view) < len(self.buffer)}

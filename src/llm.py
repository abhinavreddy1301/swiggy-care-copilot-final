"""Part D: prompt builder and a deterministic mock LLM (no network, no API key).

build_prompt(query, chunks, history) -> one prompt string with the labelled sections
    Goal, Context, History, Constraint, Format, Example, Question.
mock_llm(prompt) -> an answer built only from the first Context chunk, ending with its source tag,
    or exactly "No policy found for this question." when the Context is marked insufficient.
"""
import os
import re

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
NO_ANSWER = "No policy found for this question."
INSUFFICIENT_MARKER = "[INSUFFICIENT CONTEXT]"
MAX_WORDS = 80


def _static_sections(path=SYSTEM_PROMPT_PATH):
    """Parse prompts/system_prompt.md into {section name: body}."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    parts = re.split(r"^## (\w+)\s*$", text, flags=re.MULTILINE)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


def _one_line(s):
    return " ".join(str(s).split())


def build_prompt(query, chunks, history=None, sufficient=True):
    """Assemble the prompt.

    chunks: list of {'source': tag, 'text': str}; tag is a policy ID such as 'P05' or 'MEMORY'.
        Each is written as one line '[<tag>] <text>' in the Context section, in the given order.
    history: optional list of {'role', 'text'} turns (the memory buffer view).
    sufficient: False (or an empty chunk list) marks the Context as insufficient: the first Context line is
        then the [INSUFFICIENT CONTEXT] marker (any [MEMORY] chunks are kept after it).
    """
    s = _static_sections()
    lines = [f"[{c['source']}] {_one_line(c['text'])}" for c in (chunks or [])]
    if not (sufficient and chunks):
        # the marker comes first; any memory lines the agent passes stay in the prompt below it
        lines = [f"{INSUFFICIENT_MARKER} No handbook section or tool result is relevant enough to answer."] + \
                [ln for ln in lines if ln.startswith("[MEMORY]")]
    ctx = "\n".join(lines)
    hist = "\n".join(f"{t['role']}: {_one_line(t['text'])}" for t in (history or [])) or "(no earlier turns)"
    return "\n\n".join([
        "## Goal\n" + s["Goal"],
        "## Context\n" + ctx,
        "## History\n" + hist,
        "## Constraint\n" + s["Constraint"],
        "## Format\n" + s["Format"],
        "## Example\n" + s["Example"],
        "## Question\n" + _one_line(query),
    ])


def _context_lines(prompt):
    m = re.search(r"^## Context\n(.*?)(?=^## |\Z)", prompt, flags=re.MULTILINE | re.DOTALL)
    return [ln.strip() for ln in (m.group(1) if m else "").splitlines() if ln.strip()]


def _shorten(text, limit):
    """Keep whole sentences while the answer stays within `limit` words."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    out, n = [], 0
    for sent in sentences:
        w = len(sent.split())
        if out and n + w > limit:
            break
        out.append(sent)
        n += w
    words = " ".join(out).split()
    return " ".join(words[:limit])


def mock_llm(prompt):
    """Deterministic stand-in for an LLM.

    Reads only the Context section of the prompt. If it is marked insufficient (or empty), returns
    exactly NO_ANSWER. Otherwise it answers from the first context chunk only: the chunk text (with a
    leading 'Pxx - Title.' header removed), shortened to whole sentences so the whole answer stays under
    80 words, followed by the chunk's source tag in square brackets, e.g. '... [P05]' or '... [MEMORY]'.
    """
    lines = _context_lines(prompt)
    if not lines or lines[0].startswith(INSUFFICIENT_MARKER):
        return NO_ANSWER
    m = re.match(r"^\[([^\]]+)\]\s*(.*)$", lines[0])
    if not m:
        return NO_ANSWER
    tag, text = m.group(1), m.group(2)
    text = re.sub(r"^P\d{2} - [^.]+\.\s*", "", text)  # drop the policy title prefix
    body = _shorten(text, MAX_WORDS - 2)
    return f"{body} [{tag}]"

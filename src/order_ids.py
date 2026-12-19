"""Shared order ID validation for the agent, memory and lookup tools."""
import re

ORDER_ID_RE = re.compile(r"ORD[0-9]{6}\Z")
# Match a whole candidate, including broken separators and mixed letters/digits.
# Leave ordinary words such as "order", "ordered" and "ordinary" alone.
_CANDIDATE = re.compile(
    r"\bORD(?!ER(?:S|ED|ING)?\b|INAR\w*\b|INAL\w*\b)"
    r"(?:[ \t]+(?=\d)|[-_#]?)\w+(?:-\w+)*\b"
    r"|\bORD\b",
    re.IGNORECASE,
)


def parse_order_ids(text):
    """Return valid and malformed references separately, normalizing case."""
    valid, malformed = [], []
    for token in _CANDIDATE.findall(text):
        token = token.upper()
        if ORDER_ID_RE.fullmatch(token):
            valid.append(token)
        else:
            malformed.append(token)
    return valid, malformed

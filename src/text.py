"""Part C: ticket text cleaning, embeddings and the routing classifier.

Library module (imported by the agent in Part E and the API in Part F). The experiments that
train both classifiers and write docs/text_report.md live in src/text_experiments.py.
"""
import json
import math
import os
import re
from collections import Counter

import numpy as np

# ------------------------------------------------------------------ cleaning
URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
ORDER_REF_RE = re.compile(r"(order\s*)?#?\s*ord\d+")       # e.g. "order #ord000123" (text is lowercased first)
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#\w+")
NON_LETTER_RE = re.compile(r"[^a-z\s]")                    # punctuation and digits

NEGATIONS = {"no", "not", "nor", "never", "nothing", "nobody", "none", "cannot"}


def clean_text(s):
    """Lowercase; remove web addresses, order references, mentions and hashtags; remove punctuation
    and digits; return the list of word tokens.

    Order references are removed before hashtags so that "order #ORD000123" disappears as a whole
    instead of leaving the word "order" behind.
    """
    s = str(s).lower()
    s = URL_RE.sub(" ", s)
    s = ORDER_REF_RE.sub(" ", s)
    s = MENTION_RE.sub(" ", s)
    s = HASHTAG_RE.sub(" ", s)
    s = NON_LETTER_RE.sub(" ", s)
    return s.split()


def light_clean(s):
    """clean_text joined back into a string: the 'lightly cleaned, not stemmed' input for embeddings."""
    return " ".join(clean_text(s))


def _stop_words():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    # keep negations: "not arrived", "never arrives" and "not confirmed" carry the complaint
    return frozenset(ENGLISH_STOP_WORDS) - NEGATIONS


STOP_WORDS = _stop_words()
_stemmer = None


def stem(word):
    global _stemmer
    if _stemmer is None:
        from nltk.stem import PorterStemmer
        _stemmer = PorterStemmer()
    return _stemmer.stem(word)


def preprocess(s):
    """clean_text, then remove scikit-learn English stop words (negations kept), then Porter stemming."""
    return [stem(w) for w in clean_text(s) if w not in STOP_WORDS]


# ------------------------------------------------------------------ manual TF-IDF
def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of `term` in document `doc_index`.

    corpus: list of token lists (or strings, which are split on whitespace).
    tf  = count(term in doc) / total terms in doc
    idf = ln(total documents / documents containing term)
    """
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    tf = Counter(doc)[term] / len(doc) if doc else 0.0
    df = sum(1 for d in docs if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(docs) / df)


# ------------------------------------------------------------------ embeddings
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
_embedder = None


def get_embedder():
    """The shared all-MiniLM-L6-v2 model (downloaded once from the Hugging Face hub, then cached)."""
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    return _embedder


def embed(texts):
    """Embed a list of strings -> float32 array of shape (n, 384)."""
    X = get_embedder().encode(list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    X = np.asarray(X, dtype=np.float32)
    assert X.shape[1] == EMBEDDING_DIM, f"expected {EMBEDDING_DIM} columns, got {X.shape[1]}"
    return X


# ------------------------------------------------------------------ classifier 2 network
def make_mlp(n_in=EMBEDDING_DIM, n_hidden=128, n_out=6, dropout=0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(n_hidden, n_out))


# ------------------------------------------------------------------ routing
TFIDF_MODEL = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_WEIGHTS = os.path.join("models", "ticket_mlp_v1.pt")
MLP_META = os.path.join("models", "ticket_mlp_v1.json")
# Chosen in docs/text_report.md section 6 (made on the test set, as the brief allows).
ROUTING_CLASSIFIER = "mlp"
_routing = {}


def _load_tfidf():
    if "tfidf" not in _routing:
        import joblib
        _routing["tfidf"] = joblib.load(TFIDF_MODEL)
    return _routing["tfidf"]


def _load_mlp():
    if "mlp" not in _routing:
        import torch
        with open(MLP_META) as f:
            meta = json.load(f)
        net = make_mlp(n_hidden=meta["n_hidden"], n_out=len(meta["classes"]), dropout=meta["dropout"])
        net.load_state_dict(torch.load(MLP_WEIGHTS, map_location="cpu"))
        net.eval()
        _routing["mlp"] = (net, meta["classes"])
    return _routing["mlp"]


def classify_ticket(text, classifier=None):
    """Route a ticket: return (category, confidence) from the chosen classifier.

    confidence is the predicted class probability (softmax for the network, predict_proba for TF-IDF).
    """
    which = classifier or ROUTING_CLASSIFIER
    if which == "tfidf":
        pipe = _load_tfidf()
        proba = pipe.predict_proba([str(text)])[0]
        i = int(np.argmax(proba))
        return str(pipe.classes_[i]), float(proba[i])
    import torch
    net, classes = _load_mlp()
    with torch.no_grad():
        p = torch.softmax(net(torch.from_numpy(embed([light_clean(text)]))), dim=1)[0].numpy()
    i = int(np.argmax(p))
    return classes[i], float(p[i])

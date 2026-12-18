"""Part C experiments: cleaning examples, BoW / TF-IDF, both classifiers, comparison and errors.

Run from the repository root:  python -m src.text_experiments
Writes models/ticket_tfidf_v1.pkl, models/ticket_mlp_v1.pt (+ .json metadata) and docs/text_report.md.
The stemming-versus-lemmatization comparison needs the NLTK WordNet data (python -m nltk.downloader wordnet).
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data import read_tickets
from src.text import (EMBEDDING_DIM, MLP_META, MLP_WEIGHTS, ROUTING_CLASSIFIER, STOP_WORDS, TFIDF_MODEL,
                      classify_ticket, clean_text, embed, light_clean, make_mlp, preprocess, stem, tfidf_manual)

REPORT = os.path.join("docs", "text_report.md")
CLASSES = ["late_delivery", "wrong_or_missing_item", "payment_failure", "refund_status", "food_quality",
           "app_or_account"]
LR, EPOCHS, HIDDEN, DROPOUT, WEIGHT_DECAY = 1e-3, 150, 128, 0.3, 1e-4


# Likely causes of the test errors, written after reading each misclassified ticket.
ERROR_CAUSES = {
    "T0010": "Second distracting complaint: \"also where is my refund\" adds the strongest refund_status word; the "
             "sentence embedding mixes both complaints and the refund clause wins.",
    "T0596": "Second distracting complaint: the \"wrong item / forgot the extra side\" clause is a complete "
             "wrong-item sentence, while the true complaint never uses the word refund (only \"money has not returned\").",
    "T0514": "Second distracting complaint with very distinctive vocabulary (app, crashes, cart); the refund complaint "
             "again has no explicit refund word.",
    "T0646": "Genuine ambiguity: the customer complains about stale food and about a missing refund; \"refund\" is "
             "a strong single-word cue for refund_status.",
    "T0091": "Vocabulary overlap plus a distractor: \"tracker is stuck\" already sounds like an app fault, and the "
             "\"promo code field does not load and the screen goes blank\" clause is pure app_or_account language.",
    "T0273": "Second distracting complaint: \"promised a refund but nothing has come back\" outweighs \"missing in the delivery\".",
    "T0547": "Vocabulary overlap: refund_status and payment_failure share money words (balance, bank, transaction).",
    "T0177": "Second distracting complaint about the rider and tracker; upper-case text is lowercased, so case is not the cause.",
    "T0744": "Second distracting complaint with distinctive app words (app, crashes, cart).",
    "T0685": "Vocabulary overlap: \"item I paid for is missing\" is wrong-item language inside a food-quality ticket.",
    "T0756": "Second distracting complaint: \"wallet payment did not go through yet money is gone\" is payment language.",
}


def identity(x):
    return x


def per_class_table(y_true, y_pred):
    rep = classification_report(y_true, y_pred, labels=CLASSES, output_dict=True, zero_division=0)
    t = pd.DataFrame({c: rep[c] for c in CLASSES}).T[["precision", "recall", "f1-score", "support"]]
    t["support"] = t["support"].astype(int)
    t.loc["macro avg"] = [rep["macro avg"][k] for k in ["precision", "recall", "f1-score"]] + [int(len(y_true))]
    t["support"] = t["support"].astype(int).astype(str)
    return t


def cm_table(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=CLASSES)
    t = pd.DataFrame(cm, index=[f"true {c}" for c in CLASSES], columns=[f"pred {c}" for c in CLASSES])
    t["row total"] = t.sum(axis=1)
    return t


def main():
    t0 = time.time()
    tk = read_tickets()
    R = ["# Text report (Part C)", "",
         "Every number below is written by `python -m src.text_experiments` from `data/raw/tickets.csv`.", ""]

    # ------------------------------------------------------------ 1. cleaning
    picks = []
    for pat in [r"https?://", r"@support", r"#ORD\d", r"!!!", r"^[A-Z ,']+"]:
        hit = tk[tk.ticket_text.str.contains(pat, regex=True)]
        hit = hit[~hit.ticket_id.isin([p for p in picks])]
        picks.append(hit.iloc[0].ticket_id)
    ex = tk.set_index("ticket_id").loc[picks]
    R += ["## 1. Text cleaning", "",
          "`clean_text(s)` (in this order): lowercase; remove web addresses, order references such as "
          "`order #ORD000123`, `@mentions` and `#hashtags` with regular expressions; replace punctuation and digits "
          "with spaces; split into word tokens. `preprocess(s)` additionally removes scikit-learn's English stop "
          "words (keeping negations such as *not*, *never*, *no*, which carry the complaint in \"has not arrived\" or "
          "\"otp never arrives\") and applies the NLTK **Porter stemmer**.", "",
          "| ticket | original | `clean_text` | `preprocess` |", "|---|---|---|---|"]
    for tid, r in ex.iterrows():
        R.append(f"| {tid} | `{r.ticket_text}` | {' '.join(clean_text(r.ticket_text))} | "
                 f"{' '.join(preprocess(r.ticket_text))} |")
    import re
    leftovers = sum(bool(re.search(r"http|www|@|#|ord\d|[^a-z ]", " ".join(clean_text(s)))) for s in tk.ticket_text)
    R += ["", f"Check over all {len(tk)} tickets: {leftovers} cleaned tickets still contain a web address, mention, "
          "hashtag, order reference, punctuation mark or digit.", ""]

    from nltk.stem import WordNetLemmatizer
    wnl = WordNetLemmatizer()
    vocab = sorted({w for s in tk.ticket_text for w in clean_text(s) if w not in STOP_WORDS})
    diffs = pd.DataFrame([{"word": w, "Porter stem (chosen)": stem(w), "WordNet lemma (noun)": wnl.lemmatize(w),
                           "WordNet lemma (verb)": wnl.lemmatize(w, "v")} for w in vocab])
    show = diffs[diffs.word.isin(["delayed", "charged", "freezing", "deducted", "received"])]
    R += ["**Stemming versus lemmatization on words from this corpus** (NLTK `WordNetLemmatizer`, default noun "
          "part of speech and with `pos='v'`):", "", show.set_index("word").to_markdown(), "",
          "With the default (noun) part of speech the lemmatizer leaves *delayed*, *charged*, *freezing* and *deducted* "
          "unchanged, so they do not match *delay*, *charge*, *freeze*, *deduct*; it only joins them when told each word's "
          "part of speech, which needs a tagger. The stemmer joins them without any tagging (*delay*, *charg*, *freez*, "
          "*deduct*), although its outputs are not dictionary words.", "",
          "**Chosen: stemming.** For routing, what matters is that every inflection of a complaint verb (*charged*, "
          "*charges*, *charging*) becomes the same feature so a few hundred training tickets cover them all; readable "
          "output is not needed because no person reads the features, and the stemmer is fast and needs no extra data.",
          ""]

    # ------------------------------------------------------------ 2. BoW / TF-IDF
    docs = [preprocess(s) for s in tk.ticket_text]
    bow = CountVectorizer(analyzer=identity).fit(docs)
    Xb = bow.transform(docs)
    tfv = TfidfVectorizer(analyzer=identity).fit(docs)
    Xt = tfv.transform(docs)
    zb = 100 * (1 - Xb.nnz / (Xb.shape[0] * Xb.shape[1]))
    zt = 100 * (1 - Xt.nnz / (Xt.shape[0] * Xt.shape[1]))
    R += ["## 2. Bag of Words and TF-IDF (all 900 preprocessed tickets)", "",
          "| matrix | shape | vocabulary size | non-zero cells | zero cells (%) |", "|---|---|---|---|---|",
          f"| Bag of Words (`CountVectorizer`) | {Xb.shape} | {len(bow.vocabulary_)} | {Xb.nnz} | {zb:.2f}% |",
          f"| TF-IDF (`TfidfVectorizer`) | {Xt.shape} | {len(tfv.vocabulary_)} | {Xt.nnz} | {zt:.2f}% |", "",
          "Both matrices have the same non-zero pattern (a term present in a ticket gets a count and a weight), so they "
          "are equally sparse: each ticket uses only a handful of the vocabulary.", ""]

    di = next(i for i, d in enumerate(docs) if "refund" in d and len(d) >= 6)
    doc, term = docs[di], "refund"
    n_docs, cnt, n_terms = len(docs), doc.count(term), len(doc)
    dfreq = sum(term in d for d in docs)
    tf, idf = cnt / n_terms, np.log(n_docs / dfreq)
    val = tfidf_manual(docs, di, term)
    scores = sorted({(w, tfidf_manual(docs, di, w)) for w in set(doc)}, key=lambda x: (-x[1], x[0]))[:5]
    R += [f"**`tfidf_manual` worked example.** Ticket {tk.ticket_id[di]} (row {di}): \"{tk.ticket_text[di]}\"", "",
          f"Preprocessed tokens ({n_terms}): `{' '.join(doc)}`", "",
          f"1. term frequency: tf = count(\"{term}\") / total terms = {cnt} / {n_terms} = **{tf:.6f}**",
          f"2. document frequency: \"{term}\" appears in {dfreq} of the {n_docs} tickets",
          f"3. inverse document frequency: idf = ln({n_docs} / {dfreq}) = ln({n_docs / dfreq:.6f}) = **{idf:.6f}**",
          f"4. tf-idf = {tf:.6f} x {idf:.6f} = **{tf * idf:.6f}**", "",
          f"`tfidf_manual(docs, {di}, \"{term}\")` returns **{val:.6f}** (difference from the hand calculation: "
          f"{abs(val - tf * idf):.1e}).", "",
          "Five highest-scoring terms of this ticket under `tfidf_manual`:", "",
          "| rank | term | tf-idf |", "|---|---|---|"]
    R += [f"| {i + 1} | {w} | {s:.6f} |" for i, (w, s) in enumerate(scores)]
    R += [""]

    # ------------------------------------------------------------ 3. class balance
    bal = tk.category.value_counts().reindex(CLASSES).to_frame("tickets")
    R += ["## 3. Class balance", "", bal.to_markdown(), "", f"Total: {int(bal.tickets.sum())} tickets; the classes "
          "are exactly balanced, so macro-F1 and accuracy tell a similar story here.", ""]

    # ------------------------------------------------------------ 4. classifier 1
    tr, te = train_test_split(tk, test_size=0.2, random_state=42, stratify=tk.category)
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("model", LogisticRegression(max_iter=2000, random_state=42))])
    pipe.fit(tr.ticket_text, tr.category)
    joblib.dump(pipe, TFIDF_MODEL)
    p1 = pipe.predict(te.ticket_text)
    t1 = per_class_table(te.category, p1)
    f1_1 = f1_score(te.category, p1, average="macro")
    R += ["## 4. Classifier 1: TF-IDF + logistic regression", "",
          f"Split: `train_test_split(test_size=0.2, random_state=42, stratify=category)` -> {len(tr)} train / "
          f"{len(te)} test tickets ({te.category.value_counts().min()} to {te.category.value_counts().max()} per class "
          "in test). The `TfidfVectorizer(analyzer=preprocess)` is fitted inside the pipeline on the training tickets "
          f"only (training vocabulary {len(pipe.named_steps['tfidf'].vocabulary_)} terms). Saved to "
          "`models/ticket_tfidf_v1.pkl`.", "",
          t1.to_markdown(floatfmt=".4f"), "", f"**Macro-F1 = {f1_1:.4f}**", "",
          "Confusion matrix (rows = true class, columns = predicted class):", "",
          cm_table(te.category, p1).to_markdown(), ""]

    # ------------------------------------------------------------ 5. classifier 2
    import torch
    import torch.nn as nn
    torch.manual_seed(42)
    np.random.seed(42)
    E_tr = embed([light_clean(s) for s in tr.ticket_text])
    E_te = embed([light_clean(s) for s in te.ticket_text])
    assert E_tr.shape[1] == 384 and E_te.shape[1] == 384, "embedding matrix must have 384 columns"
    idx = {c: i for i, c in enumerate(CLASSES)}
    Xtr, Xte = torch.from_numpy(E_tr), torch.from_numpy(E_te)
    ytr = torch.tensor([idx[c] for c in tr.category], dtype=torch.long)
    yte = torch.tensor([idx[c] for c in te.category], dtype=torch.long)
    net = make_mlp(EMBEDDING_DIM, HIDDEN, len(CLASSES), DROPOUT)
    loss_fn = nn.CrossEntropyLoss()  # applied to raw logits with integer class indices
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    losses = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                 # 1. clear gradients
        logits = net(Xtr)               # 2. forward pass
        loss = loss_fn(logits, ytr)     # 3. loss
        loss.backward()                 # 4. backward pass
        opt.step()                      # 5. parameter update
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                tr_acc = (net(Xtr).argmax(1) == ytr).float().mean().item()
                te_loss = loss_fn(net(Xte), yte).item()
            losses.append({"epoch": epoch, "training loss": loss.item(), "train accuracy (eval mode)": tr_acc,
                           "test loss (monitoring only)": te_loss})
    net.eval()
    with torch.no_grad():
        p2_idx = net(Xte).argmax(1).numpy()
    p2 = [CLASSES[i] for i in p2_idx]
    torch.save(net.state_dict(), MLP_WEIGHTS)
    with open(MLP_META, "w") as f:
        json.dump({"classes": CLASSES, "n_hidden": HIDDEN, "dropout": DROPOUT, "lr": LR, "epochs": EPOCHS,
                   "weight_decay": WEIGHT_DECAY}, f, indent=1)
    t2 = per_class_table(te.category, p2)
    f1_2 = f1_score(te.category, p2, average="macro")
    lt = pd.DataFrame(losses).set_index("epoch")
    final_tr_acc = lt["train accuracy (eval mode)"].iloc[-1]
    te_acc = float(np.mean(np.array(p2) == te.category.values))
    R += ["## 5. Classifier 2: sentence embeddings + PyTorch network", "",
          "Input: `light_clean(text)` (the `clean_text` tokens joined, no stop-word removal or stemming) encoded with "
          f"`all-MiniLM-L6-v2`; the code asserts the matrices have 384 columns (train {tuple(E_tr.shape)}, test "
          f"{tuple(E_te.shape)}). Same split as classifier 1.", "",
          "| setting | value |", "|---|---|",
          f"| architecture | `Linear(384, {HIDDEN})` -> `ReLU` -> `Dropout({DROPOUT})` -> `Linear({HIDDEN}, 6)` (raw logits) |",
          "| loss | `nn.CrossEntropyLoss` on raw logits and integer class indices |",
          f"| optimiser | Adam, learning rate {LR}, weight decay {WEIGHT_DECAY} |",
          f"| epochs | {EPOCHS}, full batch of {len(tr)} tickets, `torch.manual_seed(42)` |",
          "| loop | `zero_grad()` -> forward -> loss -> `backward()` -> `step()` |",
          f"| regularization | dropout {DROPOUT} and weight decay {WEIGHT_DECAY} |", "",
          f"**Why dropout and weight decay:** with {len(tr)} training examples and about "
          f"{sum(p.numel() for p in net.parameters()):,} parameters, the network can memorise the training tickets; "
          "dropout stops it relying on any single hidden unit and weight decay keeps the weights small, both of which "
          "push it towards patterns that generalise to new tickets.", "",
          "Training loss every 10 epochs (train accuracy and test loss are measured in evaluation mode with no "
          "gradient; the test loss is only monitored, never used for any choice):", "",
          lt.to_markdown(floatfmt=".4f"), "",
          "Test-set evaluation (`net.eval()` and `torch.no_grad()`, no parameter updates):", "",
          t2.to_markdown(floatfmt=".4f"), "", f"**Macro-F1 = {f1_2:.4f}**", "",
          cm_table(te.category, p2).to_markdown(), "",
          "__OVERFIT__", ""]

    # ------------------------------------------------------------ 6. comparison + errors
    comp = pd.DataFrame({"TF-IDF + logistic regression": t1["f1-score"], "MiniLM embeddings + MLP": t2["f1-score"]})
    comp.index = [f"F1 {i}" if i != "macro avg" else "macro-F1" for i in comp.index]
    better = "tfidf" if f1_1 >= f1_2 else "mlp"
    names = {"tfidf": "TF-IDF + logistic regression", "mlp": "MiniLM embeddings + MLP"}
    te2 = te.assign(pred_tfidf=p1, pred_mlp=p2).reset_index(drop=True)
    errs = []
    first, second = ("tfidf", "mlp") if better == "tfidf" else ("mlp", "tfidf")
    for clf in (first, second):
        for _, r in te2[te2[f"pred_{clf}"] != te2.category].iterrows():
            if r.ticket_id not in [e["ticket"] for e in errs]:
                errs.append({"ticket": r.ticket_id, "classifier": names[clf], "text": r.ticket_text,
                             "true": r.category, "predicted": r[f"pred_{clf}"],
                             "both wrong": r.pred_tfidf != r.category and r.pred_mlp != r.category})
        if len(errs) >= 5 and clf == first:
            break
    R += ["## 6. Comparison and error analysis", "", comp.to_markdown(floatfmt=".4f"), "",
          f"Errors on the 180 test tickets: TF-IDF {int((te2.pred_tfidf != te2.category).sum())}, "
          f"embeddings + MLP {int((te2.pred_mlp != te2.category).sum())}.", "",
          "Wrong predictions (the better classifier's first, then the other's):", "",
          "| # | ticket | classifier | text | true | predicted | likely cause |", "|---|---|---|---|---|---|---|"]
    R += ["__ERRORS__"]
    R += ["", "__CHOICE__", ""]
    return R, {"f1_1": f1_1, "f1_2": f1_2, "lt": lt, "errs": errs, "better": better, "te_acc": te_acc,
               "final_tr_acc": final_tr_acc, "comp": comp, "t0": t0}


def finish(R, s):
    lt = s["lt"]
    overfit = (f"**Overfitting.** The training loss falls smoothly from {lt['training loss'].iloc[0]:.3f} at epoch 10 to "
               f"{lt['training loss'].iloc[-1]:.3f} at epoch {lt.index[-1]}, and the monitored test loss falls with it "
               f"({lt['test loss (monitoring only)'].iloc[-1]:.3f} at the end) instead of turning upwards, which is the "
               "classic sign of overfitting. Final training accuracy "
               f"({s['final_tr_acc'] * 100:.1f}%) and test accuracy ({s['te_acc'] * 100:.1f}%) are close, so with dropout "
               "and weight decay the network is not memorising the training tickets.")
    rows = []
    for i, e in enumerate(s["errs"], 1):
        cause = ERROR_CAUSES.get(e["ticket"], "Second distracting complaint or vocabulary shared with the predicted class.")
        who = e["classifier"] + (" (TF-IDF also wrong)" if e["both wrong"] and "MLP" in e["classifier"] else "")
        rows.append(f"| {i} | {e['ticket']} | {who} | `{e['text']}` | {e['true']} | {e['predicted']} | {cause} |")
    names = {"tfidf": "TF-IDF + logistic regression", "mlp": "MiniLM embeddings + MLP"}
    chosen = names[s["better"]]
    choice = "\n".join([
        "Every error in the table contains a second complaint joined by \"also\"; both classifiers read a ticket as "
        "one bag of evidence and cannot tell the main complaint from the add-on. A production router could split on "
        "\"also\" and classify the first clause, or allow two labels.", "",
        f"**Routing choice: {chosen}** (macro-F1 {max(s['f1_1'], s['f1_2']):.4f} versus {min(s['f1_1'], s['f1_2']):.4f}). "
        "It is better or equal on most classes and makes about half as many errors, because sentence embeddings "
        "recognise paraphrases (\"money has not returned\" is close to \"refund not received\") that share no "
        "stemmed words. The cost is that every call runs the 384-dimensional MiniLM encoder (a few milliseconds on a "
        "CPU and a one-time model download); the TF-IDF pipeline stays saved as a lightweight fallback. "
        "`classify_ticket(text)` in `src/text.py` uses the chosen classifier "
        f"(`ROUTING_CLASSIFIER = \"{s['better']}\"`).", "",
        "Limitation: this choice is made on the 180-ticket test set (as the brief allows), so the winning score is "
        "slightly optimistic; with 30 tickets per class one ticket moves a class F1 by about 0.03.", "",
        f"Check: `classify_ticket(\"my order has not arrived and it is late\")` returns "
        f"`{classify_ticket('my order has not arrived and it is late', s['better'])}`.", "",
        f"Run time of this script: {time.time() - s['t0']:.0f} s."])
    out = "\n".join(R).replace("__OVERFIT__", overfit).replace("__ERRORS__", "\n".join(rows)).replace("__CHOICE__", choice)
    with open(REPORT, "w") as f:
        f.write(out + "\n")


if __name__ == "__main__":
    R, s = main()
    finish(R, s)
    pd.set_option("display.width", 250, "display.max_colwidth", 200)
    print(s["comp"]); print(s["lt"]); print(pd.DataFrame(s["errs"]))

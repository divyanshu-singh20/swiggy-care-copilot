"""Part C: ticket text cleaning, Bag of Words / TF-IDF, two ticket classifiers and classify_ticket().

Usage:
    python -m src.text            # TF-IDF part + embedding/MLP part, writes docs/text_report.md and models
"""
import json
import math
import os
import re
from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBED_DIM = 384
TFIDF_MODEL = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL = os.path.join("models", "ticket_mlp_v1.pt")
TEXT_RESULTS = os.path.join("data", "processed", "text_results.json")
SEED = 42

# Which classifier classify_ticket() uses (decided in Part C task 6, see docs/text_report.md).
ROUTING_CLASSIFIER = "mlp"

_ORDER_REF = re.compile(r"(?:order\s*)?#?\s*ord\d+")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_STEMMER = PorterStemmer()
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)


def clean_text(s):
    """Lowercase; remove web addresses, order references, mentions, hashtags; remove punctuation and digits;
    tokenise on whitespace. Returns a list of word tokens."""
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)      # before hashtags, so 'order #ord000123' goes as one unit
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_ALPHA.sub(" ", s)
    return s.split()


def light_clean(s):
    """clean_text joined back into a string (no stop-word removal, no stemming) for sentence embeddings."""
    return " ".join(clean_text(s))


def preprocess(s):
    """clean_text, then drop scikit-learn English stop words, then Porter-stem. Returns a list of tokens."""
    return [_STEMMER.stem(t) for t in clean_text(s) if t not in STOP_WORDS]


def tfidf_manual(corpus, doc_index, term):
    """TF-IDF of term in corpus[doc_index].
    corpus: list of token lists. tf = count(term in doc) / len(doc); idf = ln(N / df(term)); returns tf * idf."""
    doc = corpus[doc_index]
    tf = doc.count(term) / len(doc)
    df = sum(1 for d in corpus if term in d)
    return tf * math.log(len(corpus) / df)


# ------------------------------------------------------------------ sentence embeddings (reused by Parts D and E)
@lru_cache(maxsize=1)
def get_encoder():
    """Load all-MiniLM-L6-v2 once (downloaded from the Hugging Face hub on first use, then cached locally)."""
    from sentence_transformers import SentenceTransformer
    # SCC_EMBED_MODEL may point at a local copy of the same model (offline runs); default is the public hub name.
    return SentenceTransformer(os.environ.get("SCC_EMBED_MODEL", EMBED_MODEL_NAME), device="cpu")


def embed(texts):
    """Encode a list of strings into an (n, 384) float32 matrix."""
    m = get_encoder().encode(list(texts), batch_size=64, show_progress_bar=False, convert_to_numpy=True)
    assert m.shape[1] == EMBED_DIM, m.shape
    return m.astype(np.float32)


# ------------------------------------------------------------------ PyTorch MLP
def make_mlp(n_in=EMBED_DIM, n_hidden=128, n_out=6, dropout=0.3):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(n_in, n_hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(n_hidden, n_out))


@lru_cache(maxsize=1)
def _load_tfidf():
    import joblib
    return joblib.load(TFIDF_MODEL)


@lru_cache(maxsize=1)
def _load_mlp():
    import torch
    ck = torch.load(MLP_MODEL, map_location="cpu")
    net = make_mlp(n_hidden=ck["n_hidden"], n_out=len(ck["classes"]), dropout=ck["dropout"])
    net.load_state_dict(ck["state_dict"])
    net.eval()
    return net, ck["classes"]


def classify_ticket(text, method=None):
    """Route a ticket: returns (category, confidence) using the classifier chosen in Part C task 6."""
    method = method or ROUTING_CLASSIFIER
    if not str(text).strip():
        raise ValueError("empty ticket text")
    if method == "tfidf":
        pipe = _load_tfidf()
        proba = pipe.predict_proba([text])[0]
        i = int(np.argmax(proba))
        return str(pipe.classes_[i]), float(proba[i])
    import torch
    net, classes = _load_mlp()
    with torch.no_grad():
        p = torch.softmax(net(torch.from_numpy(embed([light_clean(text)]))), dim=1)[0].numpy()
    i = int(np.argmax(p))
    return classes[i], float(p[i])


# ------------------------------------------------------------------ report pipeline
def _per_class(y, pred, classes):
    from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    return {"p": p, "r": r, "f": f, "s": s, "macro": f1_score(y, pred, average="macro"),
            "cm": confusion_matrix(y, pred, labels=classes)}


def _metric_md(m, classes):
    from src.md import rows_to_md
    rows = [[c, m["p"][i], m["r"][i], m["f"][i], int(m["s"][i])] for i, c in enumerate(classes)]
    rows.append(["**macro-F1**", "", "", m["macro"], int(m["s"].sum())])
    cm = rows_to_md(["true \\ predicted"] + classes, [[c] + list(map(int, m["cm"][i])) for i, c in enumerate(classes)])
    return rows_to_md(["category", "precision", "recall", "F1", "support"], rows) + "\n\n" + cm


_CUE_WORDS = {
    "refund_status": ["refund", "money back", "cancel"], "payment_failure": ["debited", "deducted", "charged", "payment", "money", "balance", "paid"],
    "late_delivery": ["late", "delay", "waiting", "rider", "delivery partner", "eta", "tracker"],
    "wrong_or_missing_item": ["missing", "wrong", "not in the package", "absent", "packed"],
    "food_quality": ["cold", "stale", "spilled", "quality", "burnt", "taste"],
    "app_or_account": ["app", "log in", "otp", "account", "promo code", "address", "screen"],
}


def likely_cause(text, true, pred):
    """Short, rule-based explanation for one routing error (used in the error-analysis table)."""
    t = text.lower()
    if ", also " in t:
        clause = t.split(", also ", 1)[1].split(",")[0].split(" order #")[0]
        return f"second distracting complaint ('also {clause[:60]}') is a {pred} complaint and outweighs the main one"
    hits = [w for w in _CUE_WORDS.get(pred, []) if w in t]
    if hits:
        return f"vocabulary overlap: words like '{hits[0]}' are typical of {pred} even though the issue is {true}"
    return f"ambiguity: short or generic wording with no strong {true} cue word"


def main():
    import joblib
    import torch
    import torch.nn as nn
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline

    from src.data import read_tickets
    from src.md import rows_to_md
    # Use the functions from the importable module (not __main__) so the saved pipeline can be loaded anywhere.
    from src.text import preprocess

    tk = read_tickets()
    texts = tk["ticket_text"].tolist()
    cleaned = [clean_text(t) for t in texts]
    for toks in cleaned:  # acceptance check on all 900 tickets
        j = " ".join(toks)
        assert not re.search(r"http|www\.|@|#|ord\d|[^a-z ]", j), j
    prep = [preprocess(t) for t in texts]
    L = ["# Text report (Part C)", "", "All numbers are printed by `python -m src.text` (random_state=42).", ""]

    # 1. cleaning
    from nltk.stem import WordNetLemmatizer
    try:
        lem = WordNetLemmatizer()
        lem.lemmatize("test")
    except LookupError:
        lem = None
    show = [i for i, t in enumerate(texts) if ("#" in t or "http" in t or "@" in t or t.isupper() or "!!!" in t)][:5]
    L += ["## 1. Cleaning", "",
          "`clean_text(s)` applies, in this order: lowercase; remove web addresses (`https?://...`, `www...`); remove "
          "order references such as `order #ORD000123` (done before hashtags so the whole reference goes); remove "
          "mentions (`@word`) and hashtags (`#word`); replace every non-letter (punctuation and digits) with a space; split "
          "on whitespace. `preprocess(s)` then drops scikit-learn's built-in English stop words and applies the NLTK "
          "**Porter stemmer**. The check that no web address, mention, hashtag, order reference, punctuation mark or digit "
          "is left passes on all 900 tickets (asserted in code).", "",
          rows_to_md(["original ticket", "clean_text", "preprocess"],
                     [["`" + texts[i].replace("|", "/").replace("`", "'") + "`", " ".join(cleaned[i]), " ".join(prep[i])] for i in show]),
          "", "(Original tickets are shown as code so that the synthetic example web addresses are not rendered as links.)", ""]
    cmp_words = ["delivery", "quality", "charged", "received", "delayed"]
    rows = []
    for w in cmp_words:
        rows.append([w, _STEMMER.stem(w), lem.lemmatize(w) if lem else "n/a", lem.lemmatize(w, "v") if lem else "n/a"])
    L += ["Stemming versus lemmatization on words from this corpus (NLTK PorterStemmer vs WordNetLemmatizer):", "",
          rows_to_md(["word", "Porter stem", "lemma (default noun POS)", "lemma (verb POS)"], rows), "",
          "**Chosen: stemming.** For routing, what matters is that variants of one complaint word collapse to the same "
          "feature (refund/refunded, charge/charged, delay/delayed), whether or not the result is a real word "
          "('deliveri', 'qualiti'). The lemmatizer only merges 'delayed' or 'charged' when it is told the part of speech, "
          "which would need a POS tagger on short, ungrammatical, often all-caps tickets; the stemmer needs no dictionary "
          "or tagger, is fast and deterministic, and is free.", ""]

    # 2. BoW / TF-IDF
    joined = [" ".join(p) for p in prep]
    bow = CountVectorizer(analyzer=preprocess).fit(texts)
    Xb = bow.transform(texts)
    tfv = TfidfVectorizer(analyzer=preprocess).fit(texts)
    Xt = tfv.transform(texts)
    zero = lambda X: 100 * (1 - X.nnz / (X.shape[0] * X.shape[1]))
    doc_i = next(i for i, p in enumerate(prep) if "refund" in p and len(p) >= 6)
    term = "refund"
    doc = prep[doc_i]
    cnt, n_tok = doc.count(term), len(doc)
    dfc = sum(1 for d in prep if term in d)
    tf, idf = cnt / n_tok, math.log(len(prep) / dfc)
    val = tfidf_manual(prep, doc_i, term)
    top = sorted({(t, tfidf_manual(prep, doc_i, t)) for t in set(doc)}, key=lambda x: (-x[1], x[0]))[:5]
    L += ["## 2. Bag of Words and TF-IDF", "",
          rows_to_md(["matrix", "shape", "vocabulary size", "zero cells %"],
                     [["Bag of Words (CountVectorizer)", str(Xb.shape), len(bow.vocabulary_), zero(Xb)],
                      ["TF-IDF (TfidfVectorizer)", str(Xt.shape), len(tfv.vocabulary_), zero(Xt)]], nd=2), "",
          "Both use `preprocess` as the analyzer, so the vocabulary is the stemmed, stop-word-free tokens.", "",
          f"### tfidf_manual worked example: ticket index {doc_i} ({tk.ticket_id[doc_i]}), term `{term}`", "",
          f"- Original: \"{texts[doc_i]}\"",
          f"- Preprocessed tokens ({n_tok}): `{' '.join(doc)}`",
          f"- tf = count / total terms = {cnt} / {n_tok} = **{tf:.6f}**",
          f"- df = tickets containing `{term}` = {dfc}; idf = ln(N / df) = ln({len(prep)} / {dfc}) = ln({len(prep) / dfc:.6f}) = **{idf:.6f}**",
          f"- tf-idf = {tf:.6f} x {idf:.6f} = **{tf * idf:.6f}**",
          f"- `tfidf_manual(corpus, {doc_i}, '{term}')` returns **{val:.6f}** (same to 6 decimals).", "",
          "Five highest-scoring terms of this ticket under `tfidf_manual`:", "",
          rows_to_md(["term", "tf-idf"], [[t, v] for t, v in top], nd=6), ""]

    # 3. balance
    vc = tk["category"].value_counts().sort_index()
    L += ["## 3. Class balance", "", rows_to_md(["category", "tickets"], [[k, int(v)] for k, v in vc.items()]), "",
          "The classes are perfectly balanced (150 each), so macro-F1 and accuracy tell a similar story.", ""]

    # 4. TF-IDF + LR
    classes = sorted(tk["category"].unique())
    idx_tr, idx_te = train_test_split(np.arange(len(tk)), test_size=0.2, random_state=SEED, stratify=tk["category"])
    ytr, yte = tk["category"].to_numpy()[idx_tr], tk["category"].to_numpy()[idx_te]
    pipe = Pipeline([("tfidf", TfidfVectorizer(analyzer=preprocess)),
                     ("clf", LogisticRegression(max_iter=2000, C=10, random_state=SEED))])
    pipe.fit([texts[i] for i in idx_tr], ytr)
    pred1 = pipe.predict([texts[i] for i in idx_te])
    m1 = _per_class(yte, pred1, classes)
    joblib.dump(pipe, TFIDF_MODEL)
    L += ["## 4. Classifier 1: TF-IDF + logistic regression", "",
          f"80/20 split stratified on category, random_state=42: {len(idx_tr)} train, {len(idx_te)} test tickets "
          "(30 per class in test). The TfidfVectorizer is inside the Pipeline, so it is fitted on training tickets only. "
          "LogisticRegression(C=10, max_iter=2000).", "",
          _metric_md(m1, classes), "", "Saved to `models/ticket_tfidf_v1.pkl`.", ""]
    assert (m1["cm"].sum(axis=1) == 30).all()

    # 5. embeddings + MLP
    emb_file = os.path.join("data", "processed", "ticket_embeddings.npy")
    E = embed([light_clean(t) for t in texts])
    assert E.shape == (len(texts), 384)
    np.save(emb_file, E)
    torch.manual_seed(SEED)
    cidx = {c: i for i, c in enumerate(classes)}
    Xtr_t, Xte_t = torch.from_numpy(E[idx_tr]), torch.from_numpy(E[idx_te])
    ytr_t = torch.tensor([cidx[c] for c in ytr]); yte_t = torch.tensor([cidx[c] for c in yte])
    HIDDEN, DROPOUT, LR, WD, EPOCHS = 128, 0.3, 1e-3, 1e-4, 200
    net = make_mlp(n_hidden=HIDDEN, dropout=DROPOUT)
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WD)
    loss_rows = []
    for epoch in range(1, EPOCHS + 1):
        net.train()
        opt.zero_grad()                  # 1. clear gradients
        logits = net(Xtr_t)              # 2. forward pass (raw logits)
        loss = loss_fn(logits, ytr_t)    # 3. loss on raw logits + integer class indices
        loss.backward()                  # 4. backward pass
        opt.step()                       # 5. parameter update
        if epoch % 10 == 0:
            net.eval()
            with torch.no_grad():
                te_loss = loss_fn(net(Xte_t), yte_t).item()
                tr_acc = (net(Xtr_t).argmax(1) == ytr_t).float().mean().item()
                te_acc = (net(Xte_t).argmax(1) == yte_t).float().mean().item()
            loss_rows.append([epoch, loss.item(), te_loss, tr_acc, te_acc])
    net.eval()
    with torch.no_grad():
        pred2 = [classes[i] for i in net(Xte_t).argmax(1).tolist()]
    m2 = _per_class(yte, np.array(pred2), classes)
    torch.save({"state_dict": net.state_dict(), "classes": classes, "n_hidden": HIDDEN, "dropout": DROPOUT}, MLP_MODEL)
    last = loss_rows[-1]
    L += ["## 5. Classifier 2: sentence embeddings + PyTorch network", "",
          "Tickets are lightly cleaned with `clean_text` (no stop-word removal, no stemming) and encoded with "
          f"`all-MiniLM-L6-v2`; the code asserts the matrix is {E.shape[0]} x {E.shape[1]} (384 columns). Same split as "
          "classifier 1.", "",
          f"- Network: `Linear(384, {HIDDEN}) -> ReLU -> Dropout({DROPOUT}) -> Linear({HIDDEN}, 6)`; "
          "`nn.CrossEntropyLoss` on raw logits with integer class indices.",
          f"- Optimiser: Adam, learning rate {LR}, weight_decay {WD}; {EPOCHS} full-batch epochs; torch.manual_seed(42).",
          "- Loop per epoch: `zero_grad()` -> forward -> loss -> `backward()` -> `step()`, in that order.",
          f"- Regularization: **dropout {DROPOUT}** (randomly silences hidden units so the network cannot rely on a few "
          "co-adapted features of only 720 examples) plus a small **weight decay** (L2 penalty on weights).",
          "- Test evaluation runs after `net.eval()` (dropout off) inside `torch.no_grad()`, so no gradients or updates.", "",
          "Training loss every 10 epochs (test loss and accuracies are measured in eval mode for the overfitting check only; "
          "nothing is tuned on them):", "",
          rows_to_md(["epoch", "train loss", "test loss", "train acc", "test acc"], loss_rows), "",
          f"The training loss falls steadily from {loss_rows[0][1]:.3f} to {last[1]:.3f} and the test loss follows it "
          f"down to {last[2]:.3f}, so the network is still learning general patterns rather than memorising. The final gap "
          f"between train accuracy ({last[3]:.3f}) and test accuracy ({last[4]:.3f}) is "
          f"{'small, so there is little overfitting' if last[3] - last[4] < 0.08 else 'noticeable, a sign of some overfitting that dropout and weight decay only partly control'}.",
          "", _metric_md(m2, classes), "", "Weights saved to `models/ticket_mlp_v1.pt`.", ""]

    # 6. compare + errors
    rows = [[c, m1["f"][i], m2["f"][i]] for i, c in enumerate(classes)] + [["**macro-F1**", m1["macro"], m2["macro"]]]
    better = "tfidf" if m1["macro"] >= m2["macro"] else "mlp"
    names = {"tfidf": "TF-IDF + logistic regression", "mlp": "MiniLM embeddings + MLP"}
    test_texts = [texts[i] for i in idx_te]
    errs = []
    first, second = (pred1, np.array(pred2)) if better == "tfidf" else (np.array(pred2), pred1)
    fn, sn = (names["tfidf"], names["mlp"]) if better == "tfidf" else (names["mlp"], names["tfidf"])
    for j in range(len(yte)):
        if first[j] != yte[j]:
            errs.append([test_texts[j], str(yte[j]), str(first[j]), fn + (" (both)" if second[j] != yte[j] else "")])
    for j in range(len(yte)):
        if len(errs) >= 8:
            break
        if second[j] != yte[j] and first[j] == yte[j]:
            errs.append([test_texts[j], str(yte[j]), str(second[j]), sn])
    L += ["## 6. Comparison and error analysis", "",
          rows_to_md(["category", "F1 TF-IDF + LR", "F1 MiniLM + MLP"], rows), "",
          "Misclassified test tickets (better classifier's errors first):", "",
          rows_to_md(["ticket text", "true", "predicted", "classifier", "likely cause"],
                     [[e[0].replace("|", "/"), e[1], e[2], e[3], likely_cause(e[0], e[1], e[2])] for e in errs]), "",
          f"Errors on the test set: TF-IDF + LR {int((pred1 != yte).sum())}, MiniLM + MLP {int((np.array(pred2) != yte).sum())} "
          "(of 180). Almost every error carries a second complaint joined with 'also', which the generator adds to about a "
          "quarter of tickets; a single-label classifier must pick one, and a long or vivid second clause can win.", ""]
    # Prefer the simpler, faster TF-IDF model unless the MLP is clearly better (> 0.02 macro-F1).
    routing_choice = "mlp" if m2["macro"] > m1["macro"] + 0.02 else "tfidf"
    if routing_choice == "tfidf":
        why = ("its test macro-F1 is " + f"{m1['macro']:.4f} versus {m2['macro']:.4f} for the MLP"
               + (", so the MLP is not clearly better" if m2["macro"] > m1["macro"] else "")
               + ". It is also cheaper and more transparent for live routing: it needs no embedding model at request "
               "time, scores a ticket in about a millisecond, and its per-word coefficients can be inspected when a route "
               "looks wrong")
    else:
        why = (f"its test macro-F1 is {m2['macro']:.4f} versus {m1['macro']:.4f} for TF-IDF, a clear gain; sentence "
               "embeddings understand paraphrases that share no words with the training tickets, which matters for live "
               "customer messages, and the embedding model is loaded anyway for policy retrieval")
    s_ = open(__file__).read()
    s_ = re.sub(r'^ROUTING_CLASSIFIER = .*$', f'ROUTING_CLASSIFIER = "{routing_choice}"', s_, flags=re.M)
    open(__file__, "w").write(s_)
    L += [f"**Routing choice: {names[routing_choice]}** (`ROUTING_CLASSIFIER = '{routing_choice}'` in `src/text.py`), "
          f"because {why}. The choice is made by looking at the test set, as the brief allows for this one decision; a "
          "fresh labelled sample should confirm it.", ""]
    json.dump({"tfidf_macro": m1["macro"], "mlp_macro": m2["macro"], "tfidf_f1": dict(zip(classes, m1["f"].tolist())),
               "mlp_f1": dict(zip(classes, m2["f"].tolist())), "errors": errs, "better": better},
              open(TEXT_RESULTS, "w"), indent=2)
    open(os.path.join("docs", "text_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("macro tfidf", m1["macro"], "mlp", m2["macro"])
    for e in errs:
        print(e)


if __name__ == "__main__":
    main()

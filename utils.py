"""Shared helpers: data loading, scorers (cosine similarity of sentence pairs), metrics,
bootstrap confidence intervals and timing.  Used by run_experiments.py and cascade.py."""
import re, time
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score, f1_score, accuracy_score
from sklearn.feature_extraction.text import TfidfVectorizer

RNG = np.random.default_rng(42)
STSB_BIN_THRESHOLD = 3.0          # gold >= threshold counts as 'similar' for ROC-AUC (state it in the paper)
STOP_WORDS = None                 # set to 'english' or a list to change TF-IDF preprocessing
TOKEN = re.compile(r"[A-Za-z0-9']+")


def load_data():
    from datasets import load_dataset
    st = load_dataset("sentence-transformers/stsb")
    sts = {k: (list(st[k]["sentence1"]), list(st[k]["sentence2"]), np.array(st[k]["score"], float) * 5.0)
           for k in ("train", "validation", "test")}          # this copy stores scores in [0,1]
    mr = load_dataset("nyu-mll/glue", "mrpc")
    mrpc = {}
    for k in ("train", "validation", "test"):
        y = np.array(mr[k]["label"])
        assert (y >= 0).all(), f"MRPC {k} has hidden labels"
        mrpc[k] = (list(mr[k]["sentence1"]), list(mr[k]["sentence2"]), y)
    return {"STS-B": sts, "MRPC": mrpc}

def cos_rows(a, b):
    na = np.linalg.norm(a, axis=1); nb = np.linalg.norm(b, axis=1)
    return np.sum(a * b, axis=1) / np.maximum(na * nb, 1e-12)

def tokens(s): return TOKEN.findall(s.lower())

def make_tfidf(fit_texts):
    vec = TfidfVectorizer(stop_words=STOP_WORDS, lowercase=True).fit(fit_texts)   # fit on TRAIN sentences only
    def score(s1, s2):
        a = vec.transform(s1); b = vec.transform(s2)
        return np.asarray(a.multiply(b).sum(axis=1)).ravel() / np.maximum(
            np.sqrt(np.asarray(a.multiply(a).sum(axis=1)).ravel() * np.asarray(b.multiply(b).sum(axis=1)).ravel()), 1e-12)
    return score

def make_static(kv):
    dim = kv.vector_size
    def emb(sents):
        out = np.zeros((len(sents), dim), np.float32)
        for i, s in enumerate(sents):
            vs = [kv[t] if t in kv else kv[t.lower()] for t in tokens(s) if (t in kv or t.lower() in kv)]
            if vs: out[i] = np.mean(vs, axis=0)
        return out
    return lambda s1, s2: cos_rows(emb(s1), emb(s2))

def make_st(model, batch):
    def score(s1, s2):
        a = model.encode(s1, batch_size=batch, convert_to_numpy=True, show_progress_bar=False)
        b = model.encode(s2, batch_size=batch, convert_to_numpy=True, show_progress_bar=False)
        return cos_rows(a, b)
    return score

def best_threshold(scores, y):
    cand = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 197)))
    f = [f1_score(y, scores >= t, average="macro") for t in cand]
    return float(cand[int(np.argmax(f))])

def sts_metrics(sc, y):
    return {"pearson": pearsonr(sc, y)[0], "spearman": spearmanr(sc, y)[0],
            "auc": roc_auc_score(y >= STSB_BIN_THRESHOLD, sc)}

def mrpc_metrics(sc, y, thr):
    p = sc >= thr
    return {"spearman": spearmanr(sc, y)[0], "auc": roc_auc_score(y, sc),
            "accuracy": accuracy_score(y, p), "f1_paraphrase": f1_score(y, p), "macro_f1": f1_score(y, p, average="macro")}

def majority_baseline(y):
    p = np.ones_like(y)
    return {"accuracy": accuracy_score(y, p), "f1_paraphrase": f1_score(y, p), "macro_f1": f1_score(y, p, average="macro")}

def boot_indices(n, B=1000):
    return RNG.integers(0, n, size=(B, n))

def ci(fn, idx):
    v = np.array([fn(i) for i in idx]); return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

def paired_p(fa, fb, idx):
    """one-sided paired bootstrap: P(metric_a <= metric_b); small p => a better than b."""
    d = np.array([fa(i) - fb(i) for i in idx]); return float(np.mean(d <= 0))

def throughput(fn, n_pairs, repeats):
    fn()                                  # warm-up (not counted)
    t = []
    for _ in range(repeats):
        a = time.perf_counter(); fn(); t.append(time.perf_counter() - a)
    return {"pairs_per_sec_mean": float(n_pairs / np.mean(t)), "pairs_per_sec_std": float(n_pairs / np.mean(t) ** 2 * np.std(t)), "runs": repeats}

def expected_cascade_tp(t1, t2, p): return 1.0 / (1.0 / t1 + p / t2)

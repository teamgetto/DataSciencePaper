"""Two-stage TF-IDF -> SBERT cascade: band selection on the validation split and evaluation on the test split."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
from sklearn.isotonic import IsotonicRegression
from utils import (best_threshold, sts_metrics, mrpc_metrics, throughput, expected_cascade_tp)

def select_band(s1_val, evalfn, max_esc, grid=25):
    """Pick (lo, hi) on VALIDATION data: best evalfn(in_band_mask) with escalation rate <= max_esc."""
    qs = np.quantile(s1_val, np.linspace(0, 1, grid + 1))
    best = None
    for i in range(grid):
        for j in range(i + 1, grid + 1):
            lo, hi = qs[i], qs[j]
            m = (s1_val >= lo) & (s1_val <= hi)
            if m.mean() > max_esc or m.mean() == 0: continue
            v = evalfn(m)
            if best is None or v > best[0]: best = (v, float(lo), float(hi), float(m.mean()))
    return best

def mrpc_from_pred(score, pred, y):
    return {"spearman": spearmanr(score, y)[0], "auc": roc_auc_score(y, score), "accuracy": accuracy_score(y, pred),
            "f1_paraphrase": f1_score(y, pred), "macro_f1": f1_score(y, pred, average="macro")}

def run_cascade(dname, va, te, s1v, s2v, stage1, stage2, max_esc, repeats, t1, t2):
    """Two variants. raw_mixed_scores = manuscript's original design (TF-IDF score kept outside the band, SBERT score inside,
    one global threshold for MRPC). calibrated = STS-B: TF-IDF score mapped to the SBERT scale by isotonic regression fitted on
    validation; MRPC: one threshold per stage, both tuned on validation. Band limits come from the validation split only."""
    calib = IsotonicRegression(out_of_bounds="clip").fit(s1v, s2v)
    def final_val(m, cal):
        out = calib.predict(s1v) if cal else s1v.copy(); out[m] = s2v[m]; return out
    def val_score(m, cal):
        if dname == "STS-B": return spearmanr(final_val(m, cal), va[2])[0]
        if not cal:
            o = final_val(m, False); return f1_score(va[2], o >= best_threshold(o, va[2]), average="macro")
        pred = np.where(m, s2v >= (best_threshold(s2v[m], va[2][m]) if m.sum() > 20 else 0.5), s1v >= (best_threshold(s1v[~m], va[2][~m]) if (~m).sum() > 20 else 0.5))
        return f1_score(va[2], pred, average="macro")
    C = {}
    for variant, cal in (("raw_mixed_scores", False), ("calibrated", True)):
        best = select_band(s1v, lambda m: val_score(m, cal), max_esc)
        _, lo, hi, p_val = best
        mv = (s1v >= lo) & (s1v <= hi)
        if dname == "MRPC":
            if cal:
                t_hi = best_threshold(s2v[mv], va[2][mv]); t_lo = best_threshold(s1v[~mv], va[2][~mv])
            else:
                t_glob = best_threshold(final_val(mv, False), va[2])
        def run():
            s1 = stage1(te[0], te[1]); m = (s1 >= lo) & (s1 <= hi)
            s2 = None
            if m.any():
                ii = np.where(m)[0]; s2 = stage2([te[0][i] for i in ii], [te[1][i] for i in ii])
            return s1, m, ii if m.any() else None, s2
        s1, m, ii, s2 = run()
        out = (calib.predict(s1) if cal else s1.copy())
        if s2 is not None: out[ii] = s2
        if dname == "STS-B": met = sts_metrics(out, te[2])
        elif cal:
            pred = s1 >= t_lo
            if s2 is not None: pred[ii] = s2 >= t_hi
            met = mrpc_from_pred(out, pred, te[2])
        else:
            met = mrpc_metrics(out, te[2], t_glob)
        C[variant] = {"band": [lo, hi], "val_escalation": p_val, "test_escalation": float(m.mean()), "metrics": met,
                      "throughput": throughput(run, len(te[2]), repeats),
                      "expected_throughput_from_standalone": expected_cascade_tp(t1, t2, float(m.mean()))}
    return C

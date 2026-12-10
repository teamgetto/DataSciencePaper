#!/usr/bin/env python3
"""Re-run of all experiments for the semantic-similarity manuscript.

Usage:  python run_experiments.py --out results --batch 64 --repeats 5 --boot 1000
        python run_experiments.py --out results_gpu --device cuda      # GPU timings
Outputs: <out>/results.json and <out>/tables.md
"""
import argparse, json, os, platform
from utils import (STSB_BIN_THRESHOLD, load_data, make_tfidf, make_static, make_st, best_threshold, sts_metrics,
                   mrpc_metrics, majority_baseline, boot_indices, ci, paired_p, throughput)
from cascade import run_cascade


def main(a):
    os.makedirs(a.out, exist_ok=True)
    import gensim.downloader as gd, sentence_transformers as stm, torch, sklearn, gensim
    from sentence_transformers import SentenceTransformer, models
    env = {"platform": platform.platform(), "processor": platform.processor(), "python": platform.python_version(),
           "torch": torch.__version__, "sentence_transformers": stm.__version__, "sklearn": sklearn.__version__,
           "gensim": gensim.__version__, "threads": torch.get_num_threads(), "device": a.device, "batch": a.batch}
    data = load_data()
    sbert_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=a.device)
    bert = SentenceTransformer(modules=[models.Transformer("bert-base-uncased"), models.Pooling(768, "mean")], device=a.device)
    encoders = {"SBERT": make_st(sbert_model, a.batch), "BERT-base (mean pool, no sim. fine-tuning)": make_st(bert, a.batch)}
    for name in a.extra: encoders[name.split("/")[-1]] = make_st(SentenceTransformer(name, device=a.device), a.batch)
    static = {"Word2Vec": make_static(gd.load(a.w2v)), "GloVe": make_static(gd.load(a.glove))}
    res = {"env": env, "bin_threshold_stsb": STSB_BIN_THRESHOLD, "datasets": {}}

    for dname, d in data.items():
        tr, va, te = d["train"], d["validation"], d["test"]
        tfidf = make_tfidf(tr[0] + tr[1])
        methods = {"TF-IDF": tfidf, **static, **encoders}
        R = {"n_test": len(te[2]), "methods": {}}
        s_val = {m: f(va[0], va[1]) for m, f in methods.items()}
        s_te = {m: f(te[0], te[1]) for m, f in methods.items()}
        idx = boot_indices(len(te[2]), a.boot)
        thr = {m: best_threshold(s_val[m], va[2]) for m in methods} if dname == "MRPC" else {}
        def metric_fn(m, key):
            if dname == "STS-B": return lambda i: sts_metrics(s_te[m][i], te[2][i])[key]
            return lambda i: mrpc_metrics(s_te[m][i], te[2][i], thr[m])[key]
        for m in methods:
            full = sts_metrics(s_te[m], te[2]) if dname == "STS-B" else mrpc_metrics(s_te[m], te[2], thr[m])
            R["methods"][m] = {"metrics": full, "ci95": {k: ci(metric_fn(m, k), idx[:a.boot]) for k in full},
                               "threshold": thr.get(m),
                               "p_vs_SBERT": {k: paired_p(metric_fn("SBERT", k), metric_fn(m, k), idx[:a.boot]) for k in full} if m != "SBERT" else None,
                               "throughput": throughput(lambda f=methods[m]: f(te[0], te[1]), len(te[2]), a.repeats)}
        if dname == "MRPC": R["majority_baseline"] = majority_baseline(te[2])

        # ---- cascade: band selected on validation only
        R["cascade"] = run_cascade(dname, va, te, s_val["TF-IDF"], s_val["SBERT"], tfidf, encoders["SBERT"], a.max_escalation, a.repeats,
                                   R["methods"]["TF-IDF"]["throughput"]["pairs_per_sec_mean"], R["methods"]["SBERT"]["throughput"]["pairs_per_sec_mean"])
        res["datasets"][dname] = R
        print(dname, "done")
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=2, default=float)
    write_tables(res, a.out)

def write_tables(res, out):
    L = []
    for dname, R in res["datasets"].items():
        L.append(f"\n### {dname} (n_test={R['n_test']})\n")
        keys = list(next(iter(R["methods"].values()))["metrics"].keys())
        L.append("| Method | " + " | ".join(keys) + " | pairs/s |"); L.append("|" + "---|" * (len(keys) + 2))
        for m, v in R["methods"].items():
            L.append(f"| {m} | " + " | ".join(f"{v['metrics'][k]:.3f} [{v['ci95'][k][0]:.3f}, {v['ci95'][k][1]:.3f}]" for k in keys) + f" | {v['throughput']['pairs_per_sec_mean']:.0f} |")
        if "majority_baseline" in R: L.append("| Majority class | " + " | ".join(f"{R['majority_baseline'].get(k, float('nan')):.3f}" for k in keys) + " | - |")
        for var, c in R["cascade"].items():
            L.append(f"\nCascade ({var}): band={c['band']}, escalated {c['test_escalation']:.1%}, metrics={ {k: round(v,3) for k,v in c['metrics'].items()} }, "
                     f"measured {c['throughput']['pairs_per_sec_mean']:.0f} pairs/s vs expected {c['expected_throughput_from_standalone']:.0f} pairs/s")
    open(os.path.join(out, "tables.md"), "w").write("Environment: " + json.dumps(res["env"]) + "\n" + "\n".join(L))


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results")
    ap.add_argument("--batch", type=int, default=64, help="encoding batch size")
    ap.add_argument("--repeats", type=int, default=5, help="timed repetitions per method and dataset")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for 95%% CIs and paired tests")
    ap.add_argument("--max-escalation", dest="max_escalation", type=float, default=0.30,
                    help="cascade: maximum fraction of validation pairs escalated to SBERT")
    ap.add_argument("--w2v", default="word2vec-google-news-300")
    ap.add_argument("--glove", default="glove-wiki-gigaword-300")
    ap.add_argument("--extra", nargs="*", default=["sentence-transformers/all-mpnet-base-v2",
                                                   "sentence-transformers/paraphrase-MiniLM-L6-v2"])
    ap.add_argument("--device", default="cpu", help="'cpu' for the main tables, 'cuda' for GPU timings")
    return ap.parse_args()


if __name__ == "__main__":
    main(parse_args())

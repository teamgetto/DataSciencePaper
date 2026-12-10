# Semantic similarity experiments (TF-IDF, Word2Vec, GloVe, SBERT, cascade)

Code for the manuscript "Semantic Similarity in NLP: Comparing Text Representation Methods and a TF-IDF-SBERT Cascade Architecture".

## Files
- `utils.py`: data loading (STS-B via `sentence-transformers/stsb`, MRPC via `nyu-mll/glue`), scorers, metrics, bootstrap CIs, timing.
- `cascade.py`: the two-stage TF-IDF -> SBERT cascade (raw and calibrated variants; band selected on validation data only).
- `run_experiments.py`: runs all methods on both datasets and writes `results/results.json` and `results/tables.md`.

## Run
```
pip install -r requirements.txt
python run_experiments.py --out results --batch 64 --repeats 5 --boot 1000
```
Use `--device cuda` (and another `--out`) for GPU timings. Run everything on one machine; timings include tokenization and encoding and exclude model loading and TF-IDF fitting.

## Settings used in the paper
Python 3.13, scikit-learn 1.6.1, gensim 4.4.0, sentence-transformers 5.7.0, PyTorch 2.14.1; Google Colab VM (AMD EPYC 7B12, 2 vCPUs, 12 GB RAM), PyTorch single thread; batch size 64; bootstrap seed 42 (1,000 resamples); 5 timed runs; Word2Vec `word2vec-google-news-300`, GloVe `glove-wiki-gigaword-300`; TF-IDF fitted on training sentences, no stop-word removal.

# Results

Every number and picture from the consumer complaint project, saved stage by stage. Training runs on Kaggle (GPU T4). The dataset is Kaggle `shashwatwork/consume-complaints-dataset-fo-nlp` (CFPB complaints, March 2020 to March 2021, 5 classes, already lowercased, lemmatized and stripped of punctuation).

| File | Stage | What it holds | Where it came from |
|---|---|---|---|
| `stage1_data_report.json` | 1 | Rows, missing texts, copies, class counts, words per complaint and per class, how clean the file already is | Kaggle output, run of 2026-11-19 |
| `stage1_classes_and_lengths.png` | 1 | Complaints per class and the words-per-complaint histogram | Same run |
| `stage1_3_output.txt` | 1-3 | Printed output of stages 1 to 3, including samples and the before/after cleaning example | Pasted output, same run |
| `stage2_split_report.json` | 2 | Rows dropped, pile sizes, class mix per pile, class weights, before/after examples | Same run |
| `stop_words.json` | 2 | The exact 314 stop words, the app loads this same file | Same run |
| `stage3_tokens.json` | 3 | MAX_LEN, vocab coverage, unknown-word share, one complaint as ids | Same run |
| `vocab.json` | 3 | The 20k-word vocabulary in order, the app needs it to make the same ids | Same run |
| `stage4_rnns.json` | 4 | SimpleRNN, LSTM, GRU: parameters, curves per epoch, valid scores per class, confusion matrices | Same run, GPU |
| `stage4_curves.png` | 4 | Loss, valid accuracy and valid macro F1 per epoch for the 3 models | Same run |
| `cm_valid_SimpleRNN.png`, `cm_valid_LSTM.png`, `cm_valid_GRU.png` | 4 | One confusion matrix per model on valid | Same run |
| `stage5_distilbert.json` | 5 | DistilBERT: parameters, size, train loss every 200 steps, valid scores per epoch and per class, confusion matrix | Kaggle saved version, GPU T4 x2, `RUN_RNNS = False` |
| `cm_valid_DistilBERT.png` | 5 | DistilBERT confusion matrix on valid | Same run |
| `stage6_comparison.json` | 6 | All 4 models: laptop re-check of valid macro F1, CPU ms per complaint, weights size, the picking rule and the winner | `compare_and_export.ipynb` on my laptop, 2 CPU threads |
| `stage6_comparison.png` | 6 | Macro F1 per model, F1 per team, score against CPU speed | Same run |
| `stage7_test.json` | 7 | DistilBERT on the test pile (once): scores, per team, confusion matrix, confidence groups, near-copy check, 6 hand-written complaints | `compare_and_export.ipynb` on my laptop |
| `cm_test_DistilBERT.png` | 7 | DistilBERT confusion matrix on test | Same run |
| `stage8_onnx.json` | 8 | ONNX export: sizes, tokenizer check, ONNX against PyTorch, both int8 kinds on all of valid, CPU ms for one complaint | `compare_and_export.ipynb` on my laptop |

The trained models are in `../models/` (DistilBERT goes in `../models/distilbert/`) and the piles in `../data/`. Both stay out of the repository.

## Main results so far

- 162,421 rows, 37,939 exact copies. After cleaning, dropping copies and ambiguous texts: 122,854 complaints (train 98,283, valid 12,285, test 12,286).
- Credit reporting went from 56.1% to 44.6%, since most copies were credit reporting letters.
- MAX_LEN 230, the 20k vocabulary covers 99.67% of train words, 0.51% unknown words in valid.

| Valid (12,285) | SimpleRNN | LSTM | GRU | DistilBERT |
|---|---|---|---|---|
| Macro F1 | 0.7734 | 0.8150 | 0.8228 | **0.8397** |
| Accuracy | 0.7954 | 0.8259 | 0.8340 | **0.8486** |
| Weighted F1 | 0.7978 | 0.8282 | 0.8361 | **0.8500** |
| Best epoch / epochs run | 6 / 9 | 4 / 7 | 2 / 5 | 2 / 2 |
| Training minutes | 1.8 | 1.0 | 0.7 | 37.2 |
| Parameters | 2,593,541 | 2,692,229 | 2,659,717 | 66,957,317 |
| GPU ms per complaint (batched) | 0.091 | 0.040 | 0.036 | 3.568 |
| Laptop re-check, macro F1 | 0.7734 | 0.8150 | 0.8228 | 0.8397 |
| CPU ms per complaint, median (2 threads) | 183.9* | 340.1* | 282.4* | 82.8 |
| Weights MB (float32) | 10.4 | 10.8 | 10.6 | 267.8 |

DistilBERT ran twice with the same seed: 0.8373 macro F1 in the editor, 0.8397 in the saved version that wrote these files. GPU fp16 training isn't exactly repeatable, so gaps of about 0.003 are noise.

\* The RNN CPU times are mostly Keras-on-PyTorch overhead: a plain PyTorch GRU of the same size took 22 ms for one complaint over 230 slots and 6 ms over its 50 real words. Stage 8 measures the real app speed with ONNX.

**Stage 6 winner: DistilBERT** (rule: best valid macro F1 with at most 300 ms per complaint). Next best: GRU.

## Final test (stage 7, DistilBERT, 12,286 complaints, used once)

- Macro F1 **0.8435** (valid 0.8397), accuracy 0.8502, weighted F1 0.8515.
- Confidence: 64.3% of complaints get 90% or more and are right 95.7% of the time. Under 70% (15.7% of complaints) it's right about half the time, so the app flags those.
- 19.6% of test complaints have a near-copy (TF-IDF similarity 0.9+) in train. Without them macro F1 is 0.8430, so they don't inflate the score.
- 6 hand-written complaints: all right, and surer when the text is first cleaned like the dataset (NLTK stop words removed, WordNet base forms).

## The app's model (stage 8)

- `app/model/distilbert_int8.onnx`: DistilBERT, per-channel int8, 67.6 MB (from 267.8 MB).
- Valid macro F1 0.8372 against PyTorch 0.8397 (drop 0.0025, the rule allowed 0.005). Default per-tensor int8 dropped 0.0059 and failed the rule.
- Same team as PyTorch for 98.2% of 500 valid complaints.
- One complaint on 2 CPU threads: 12.9 ms median, 44.0 ms for the slowest 5% (full-size ONNX 33.6 ms, PyTorch 39.7 ms, same run).
- The stage 7 test score (0.8435) is for the PyTorch model. The int8 model wasn't scored on test, test stays used once.

# Écho · NLP Emotion Detection

Écho classifies short English messages into six emotions and recommends a next step for a customer support agent. The project compares recurrent neural networks, evaluates the effect of Word2Vec fine-tuning and class balancing, and serves a saved classifier through a French-language Streamlit interface.

The active local model from the documented run is **Word2Vec CBOW + LSTM with SMOTE**. It achieved **90.50% accuracy** and **87.20% Macro-F1** on 2,000 held-out messages. The application also applies a triage rule for explicit concern and routes ambiguous scores to human review. [Evaluation report](reports/README.md)

## Contents

- [Quick start](#quick-start)
- [Using Écho](#using-écho)
- [Dataset and preprocessing](#dataset-and-preprocessing)
- [Experiments and class balance](#experiments-and-class-balance)
- [Results](#results)
- [Reproducing the experiments](#reproducing-the-experiments)
- [Deployment files](#deployment-files)
- [Repository map](#repository-map)
- [Tests and troubleshooting](#tests-and-troubleshooting)
- [Scope and limitations](#scope-and-limitations)

## Quick start

Run the commands from the repository root. Python **3.12** was used for the SMOTE run and provides a prebuilt Windows wheel for the pinned Gensim version.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m src.prepare_data
.venv\Scripts\python.exe -m src.train_experiments --model cbow_lstm
.venv\Scripts\python.exe -m src.evaluate --model cbow_lstm
.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit, usually `http://localhost:8501`. The first preparation run downloads the corpus. Training takes several minutes on a CPU. With an existing compatible inference bundle at the paths below, start directly with the Streamlit command. For the recorded benchmark, use the shared preprocessing release where available. A freshly generated release can produce different metrics.

## Using Écho

Use **Message individuel** to paste one English message. Use **Importer un fichier** for batches of up to 1,000 messages and 1 MiB. A UTF-8 TXT file contains one message per line. A UTF-8 CSV contains a column named `text`:

```csv
text
"I'm worried about my order arriving late."
"Thanks for sorting this out, I'm happy with the result."
```

The application shows the emotion retained for triage, the recommended action, and the six raw model probabilities. It reports invalid input per row and flags truncated messages or unknown words. It rejects empty messages, messages with fewer than two normalized words, and inputs whose analyzed tokens are all outside the vocabulary.

| Emotion | Action in the application |
|---|---|
| `sadness` | Reply empathetically and propose a commercial gesture |
| `joy` | Thank the customer and invite them to leave a review |
| `love` | Consider the customer for the ambassador program |
| `anger` | Escalate to a senior adviser as a priority |
| `fear` | Reassure the customer and route them to dedicated senior support |
| `surprise` | Request manual review and share feedback with the product team |

A direct affirmative expression such as “I’m a little worried about…” can determine the retained emotion even when the classifier favors another label. For other inputs, Écho requests a human review when the highest score is below 50%. The chart always shows the classifier’s original probability distribution.

## Dataset and preprocessing

The corpus contains short English messages with six emotion labels. The loader uses the official `split` configuration and pins new downloads to revision `cab853a1dbdf4c42c2b3ef2173804746df8825fe`. The precise upstream revision of the earlier shared preprocessing release was not independently established. [Hugging Face Emotion dataset](https://huggingface.co/datasets/dair-ai/emotion)

| Partition | Original records | Cleaned benchmark records | Purpose |
|---|---:|---:|---|
| Train | 16,000 | 15,923 | Fit representations and classifiers |
| Validation | 2,000 | 1,993 | Early stopping and model selection |
| Test | 2,000 | 2,000 | Final comparison |

The EDA checks missing values, duplicates, contradictory labels and overlap across splits. It also covers class frequencies, message lengths, word clouds and ambiguous examples. [EDA notebook](notebooks/01_data_acquisition_eda.ipynb)

Preparation normalizes case and whitespace, expands negative contractions, and preserves negation terms such as `not` and `never`. It removes invalid and duplicate rows, resolves conflicting labels through filtering, and checks for overlap between partitions. The reference run preserves official split assignments after cleaning. For a fresh stratified partition, use `python -m src.prepare_data --stratified` in a separate checkout and train each model on that release. [Preprocessing notebook](notebooks/02_preprocessing.ipynb)

Keras `TextVectorization` fits only on training messages. The reference vocabulary has **15,179 entries**, including padding ID 0 and unknown-token ID 1. The sequence length of **41** comes from the training length percentile. The pipeline saves the exact vocabulary, configuration, encoded arrays and a SHA-256 manifest. Inference reconstructs the vectorizer from those files without fitting it again.

## Experiments and class balance

| Representation | SimpleRNN | LSTM |
|---|---|---|
| Trainable Keras embedding | `keras_simple_rnn` | `keras_lstm` |
| Word2Vec CBOW | `cbow_simple_rnn` | `cbow_lstm` |
| Word2Vec Skip-Gram | `skipgram_simple_rnn` | `skipgram_lstm` |

The shared protocol uses seed 42, 100-dimensional embeddings, 64 recurrent units, dropout of 0.2, Adam with a learning rate of 0.001 and batches of 64. It allows up to 20 epochs and restores the weights from the lowest validation loss after early stopping with patience 3.

Gensim learns CBOW and Skip-Gram vectors from train tokens using a context window of 5, minimum count of 2, and 10 Word2Vec epochs. Vectors are aligned with the Keras vocabulary. Padding uses a zero vector, while uncovered words and the unknown token receive seeded random initializations. The six main configurations learn or fine-tune their embeddings. Two frozen SimpleRNN controls isolate the effect of fine-tuning.

### SMOTE for sequence embeddings

The training CLI defaults to SMOTE. It fits TF-IDF on the training split and finds up to five same-class neighbors by cosine distance. During training, it interpolates the embedding sequences of a sampled same-class pair using a random coefficient. It masks padding and keeps integer token IDs as the saved classifier’s inference input.

| Emotion | Original train | Train with SMOTE |
|---|---:|---:|
| Sadness | 4,661 | 5,340 |
| Joy | 5,340 | 5,340 |
| Love | 1,283 | 5,340 |
| Anger | 2,152 | 5,340 |
| Fear | 1,923 | 5,340 |
| Surprise | 564 | 5,340 |
| **Total** | **15,923** | **32,040** |

The SMOTE run uses no class weights. Validation and test preserve their natural class proportions. The full historical benchmark used class weights, and the recorded SMOTE comparison retrains the CBOW LSTM. [Resampling counts](reports/evaluation_smote/cbow_lstm/training_distribution.csv)

## Results

### Historical benchmark with class weights

| Model | Test accuracy | Test Macro-F1 |
|---|---:|---:|
| Keras SimpleRNN | 82.20% | 73.65% |
| Keras LSTM | 88.45% | 84.16% |
| CBOW SimpleRNN | 86.90% | 82.13% |
| CBOW LSTM | 90.95% | 86.80% |
| Skip-Gram SimpleRNN | 84.05% | 78.07% |
| Skip-Gram LSTM | 91.40% | 87.06% |
| CBOW SimpleRNN, frozen | 20.70% | 18.96% |
| Skip-Gram SimpleRNN, frozen | 31.70% | 25.70% |

### CBOW LSTM balancing comparison

| Balancing method | Accuracy | Macro-F1 | Weighted-F1 | Anger recall | Fear recall |
|---|---:|---:|---:|---:|---:|
| Class weights | 90.95% | 86.80% | 91.14% | 89.82% | 88.84% |
| SMOTE | 90.50% | 87.20% | 90.70% | 90.91% | 85.27% |

SMOTE raises test Macro-F1 by 0.40 percentage points. It recovers three more anger messages and misses eight more fear messages on this test split. The confusion analysis looks at errors such as joy being labeled love and fear being labeled surprise. The exported metrics measure the classifier’s predictions before Écho’s triage rules. [Metrics, confusion matrices and error analysis](reports/README.md)

The evaluator ranks candidates on validation using an equally weighted average of Macro-F1 and the mean recall for anger and fear. It then reports held-out accuracy, per-class precision, recall and F1, Macro-F1, Weighted-F1, and confusion matrices. A targeted evaluation with `--model cbow_lstm` ranks only the requested candidate.

## Reproducing the experiments

After preparing the data, run these commands with the virtual environment active:

```powershell
python -m src.train_experiments
python -m src.evaluate
python -m src.diagnostics
```

These commands train all six SMOTE configurations and the two frozen controls, choose among the six main candidates, and export learning curves, class proportions, cosine neighbors and PCA projections. A full run takes longer than the quick-start run. Use `--method cbow` to train one embedding family, `--model cbow_lstm` to train or evaluate one candidate, and `--force` to retrain compatible saved experiments.

To reproduce the historical balancing strategy:

```powershell
python -m src.train_experiments --balance class_weights
python -m src.evaluate --balance class_weights
python -m src.diagnostics --balance class_weights
```

Historical reports are under `reports/evaluation/`. The targeted SMOTE comparison writes to `reports/evaluation_smote/cbow_lstm/`. A successful evaluation updates `artifacts/models/selection.json`, which tells Streamlit which saved classifier to load.

## Deployment files

Keep these files from the same preprocessing and training release at their original paths:

| File | Purpose |
|---|---|
| `artifacts/models/selection.json` | Selected experiment and integrity hashes |
| `artifacts/models/<selected model>/model.keras` | Saved classifier |
| `artifacts/config/manifest.json` | Artifact checksums |
| `artifacts/config/preprocessing.json` | Input length, label order and vectorizer settings |
| `artifacts/tokenizer/vocabulary.json` | Exact training vocabulary and token order |

GitHub contains source code, notebooks and evaluation reports. Processed datasets and generated model binaries are excluded from Git. Generate the bundle with the quick-start commands or copy it from a compatible run. The Streamlit application can serve predictions with the five files above, without loading the training or test datasets.

## Repository map

| Path | Contents |
|---|---|
| [app.py](app.py) | Streamlit interface and batch display |
| [src/prepare_data.py](src/prepare_data.py) | Dataset preparation and artifact generation |
| [src/preprocessing.py](src/preprocessing.py) | Normalization, encoding and artifact validation |
| [src/train_experiments.py](src/train_experiments.py) | Training entry point for the model families |
| [src/smote.py](src/smote.py) | Same-class neighbor pairing and training-only interpolation |
| [src/evaluate.py](src/evaluate.py) | Validation ranking and held-out metrics |
| [src/diagnostics.py](src/diagnostics.py) | Learning curves and embedding diagnostics |
| [src/inference.py](src/inference.py) | Model loading, input checks and triage policy |
| [notebooks/](notebooks/) | EDA, preprocessing and six model experiments |
| [reports/](reports/) | Class reports, plots, comparisons and error examples |
| [tests/](tests/) | Automated regression tests |

## Tests and troubleshooting

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

- **Gensim asks for C++ build tools on Windows.** Use a Python 3.12 virtual environment and reinstall the requirements there.
- **Écho cannot load a model.** Check that the deployment files above exist, and run the evaluator for the experiment you want to serve.
- **An artifact checksum fails.** Restore the matching model and preprocessing release or regenerate the preparation artifacts and retrain.
- **A CSV cannot be read.** Save it as UTF-8 with a header named `text`. Quote messages that contain commas.

## Scope and limitations

The corpus contains informal emotion-related messages. Measure performance on annotated customer-support messages before relying on automatic routing in a live queue. The benchmark uses one fixed seed. The default review threshold is a triage decision, and model scores can be overconfident. Track the recalls for anger and fear separately because errors in those classes may delay escalation.

## Contributors

- Mohammed Mehdi Saibat
- Ayoub Errak

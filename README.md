# NLP Emotion Detection

An NLP project for classifying English messages into six emotions using recurrent neural networks and multiple word embedding techniques.

## Objectives

- Automatically classify emotions in customer messages.
- Compare Keras Embedding, Word2Vec CBOW and Word2Vec Skip-Gram.
- Evaluate SimpleRNN and LSTM architectures under consistent experimental conditions.
- Recommend customer-support actions through a Streamlit application.

## Dataset

The project uses the Hugging Face `dair-ai/emotion` dataset with its original `split` configuration.

| Split | Original samples | Cleaned samples |
|---|---:|---:|
| Training | 16,000 | 15,923 |
| Validation | 2,000 | 1,993 |
| Testing | 2,000 | 2,000 |

- Vocabulary size: 15,179
- Maximum sequence length: 41
- Number of classes: 6

Future dataset acquisitions use revision `cab853a1dbdf4c42c2b3ef2173804746df8825fe`. The exact source revision of the existing preprocessing release has not been independently established.

## Business Actions

| Emotion | Recommended action |
|---|---|
| Sadness | Empathetic response and commercial gesture |
| Joy | Loyalty follow-up and review request |
| Love | Ambassador program consideration |
| Anger | Priority escalation |
| Fear | Reassurance and dedicated support |
| Surprise | Manual analysis and product feedback |

## Technologies

Python, TensorFlow, Keras, Gensim, Hugging Face Datasets, Pandas, NumPy, Scikit-learn, Matplotlib and Seaborn.

## Installation

Tested Python version: 3.13.15.

Create a virtual environment and install the pinned dependencies.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Preprocessing

The preprocessing pipeline implements text normalization, negation preservation, duplicate removal, cross-split leakage prevention, training-only vocabulary construction, numerical encoding, padding and balanced class weighting.

To generate preprocessing artifacts:

```powershell
python -m src.prepare_data
```

For the current collaborative experiments, both developers must use the same distributed preprocessing release instead of independently regenerating artifacts.

## Model Experiments

| Embedding technique | SimpleRNN | LSTM |
|---|---|---|
| Keras Embedding | Planned | Planned |
| Word2Vec CBOW | Planned | Planned |
| Word2Vec Skip-Gram | Planned | Planned |

All six experiments use a common training protocol, including fixed random seeds, class weighting and validation-based early stopping.

## Project Structure

```text
src/          Reusable pipeline functions
notebooks/    Exploratory analysis and experiments
tests/        Automated unit tests
data/         Local datasets
artifacts/    Generated preprocessing and model artifacts
reports/      Evaluation results and figures
```

## Testing

```powershell
python -m unittest discover -s tests -v
```

## Collaboration

Development takes place on independent feature branches. Shared utilities are integrated through pull requests. Generated datasets and model binaries are distributed separately from GitHub.

## Limitations

The dataset contains informal emotion-related messages rather than verified customer-support conversations. Performance on this dataset does not guarantee equivalent performance in a production environment.

## Contributors

- Mohammed Mehdi Saibat
- Ayoub Errak

## Project Status

Data acquisition, EDA and preprocessing completed. Shared training protocol implemented. Model development, evaluation and application integration are upcoming.
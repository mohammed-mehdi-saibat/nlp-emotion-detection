"""Load the selected classifier and process individual or batch messages."""

import re
from io import StringIO

import numpy as np
import pandas as pd
from tensorflow import keras

from src.preprocessing import (
    get_file_hash,
    load_json,
    normalize_text,
    restore_vectorizer,
)

ACTIONS = {
    "sadness": "Répondre avec empathie et proposer un geste commercial.",
    "joy": "Remercier le client et lui proposer de laisser un avis.",
    "love": "Inviter le client à rejoindre le programme ambassadeur.",
    "anger": "Escalader en priorité vers un conseiller senior.",
    "fear": "Rassurer le client et le diriger vers un conseiller senior dédié.",
    "surprise": "Faire relire le message et transmettre le retour à l’équipe produit.",
}
MAX_FILE_BYTES = 1024 * 1024
MAX_MESSAGES = 1000
MIN_ACTION_SCORE = 0.50
REVIEW_ACTION = "Faire relire le message par un conseiller avant de choisir une action."
EXPLICIT_WORRY = re.compile(
    r"(?:^|[.!?;,]\s*|\band\s+)\s*"
    r"(?:i\s+am|i['’]m|i\s+feel|we\s+are|we['’]re)\s+"
    r"(?:(?:a little|a bit|really|very|quite|rather|so|extremely)\s+)?"
    r"(?:worried|concerned|anxious)\s+(?:about|that)\b",
    re.IGNORECASE,
)


def parse_messages(content, filename):
    """Read UTF-8 text (one message per line) or a CSV with a text column."""
    if not content or len(content) > MAX_FILE_BYTES:
        raise ValueError("Le fichier doit contenir entre 1 octet et 1 Mio.")
    decoded = content.decode("utf-8-sig")
    if "\0" in decoded:
        raise ValueError("Le fichier contient des caractères binaires.")
    extension = filename.lower().rsplit(".", 1)[-1]
    if extension == "txt":
        messages = decoded.splitlines()
    elif extension == "csv":
        table = pd.read_csv(
            StringIO(decoded),
            dtype=str,
            keep_default_na=False,
            skip_blank_lines=False,
        )
        if not isinstance(table.index, pd.RangeIndex):
            raise ValueError("Le CSV contient plus de champs que son en-tête.")
        if "text" not in table:
            raise ValueError("Le CSV doit contenir une colonne nommée text.")
        messages = table["text"].tolist()
    else:
        raise ValueError("Choisis un fichier .txt ou .csv.")
    if not 1 <= len(messages) <= MAX_MESSAGES:
        raise ValueError(
            f"Le fichier doit contenir entre 1 et {MAX_MESSAGES} messages."
        )
    return messages


class EmotionClassifier:
    def __init__(self, root):
        models = root / "artifacts/models"
        selection = load_json(models / "selection.json")
        self.name = selection["model"]
        model_path = models / self.name / "model.keras"
        release = root / "artifacts/config/manifest.json"
        if get_file_hash(release) != selection["manifest_sha256"]:
            raise ValueError(
                "Le modèle et le prétraitement proviennent de versions différentes."
            )
        if get_file_hash(model_path) != selection["model_sha256"]:
            raise ValueError("Le modèle sélectionné a changé. Relance l’évaluation.")
        manifest = load_json(release)
        config_path = "artifacts/config/preprocessing.json"
        vocab_path = "artifacts/tokenizer/vocabulary.json"
        for path in (config_path, vocab_path):
            if get_file_hash(root / path) != manifest[path]:
                raise ValueError(f"Artefact de prétraitement modifié : {path}")
        self.config = load_json(root / config_path)
        self.labels = self.config["label_names"]
        self.vectorizer = restore_vectorizer(self.config, load_json(root / vocab_path))
        self.model = keras.models.load_model(model_path, compile=False)
        if self.model.input_shape[-1] != self.config[
            "max_length"
        ] or self.model.output_shape[-1] != len(self.labels):
            raise ValueError("Les dimensions du modèle et du prétraitement diffèrent.")

    def predict(self, messages):
        if not messages:
            return []
        cleaned = [normalize_text(message) for message in messages]
        sequences = self.vectorizer(np.array(cleaned, dtype=str)).numpy()
        results, valid = [], []
        for index, (message, normalized, sequence) in enumerate(
            zip(messages, cleaned, sequences)
        ):
            result = {"text": message}
            tokens = sequence[sequence != self.config["padding_id"]]
            if not normalized:
                result["error"] = "Message vide après nettoyage."
            elif len(normalized.split()) < 2:
                result["error"] = "Saisis au moins deux mots."
            elif np.all(tokens == self.config["oov_id"]):
                result["error"] = "Tous les mots analysés sont hors vocabulaire."
            else:
                valid.append(index)
                result["oov"] = int(np.sum(tokens == self.config["oov_id"]))
                result["truncated"] = (
                    len(normalized.split()) > self.config["max_length"]
                )
            results.append(result)
        if valid:
            probabilities = self.model.predict(
                sequences[valid], batch_size=64, verbose=0
            )
            for index, scores in zip(valid, probabilities):
                best = int(np.argmax(scores))
                label = self.labels[best]
                needs_review = float(scores[best]) < MIN_ACTION_SCORE
                explicit_worry = bool(EXPLICIT_WORRY.search(messages[index]))
                if explicit_worry:
                    label = "fear"
                    needs_review = False
                results[index].update(
                    emotion=label,
                    explicit_worry=explicit_worry,
                    needs_review=needs_review,
                    action=REVIEW_ACTION if needs_review else ACTIONS[label],
                    probabilities={
                        name: float(score) for name, score in zip(self.labels, scores)
                    },
                )
        return results

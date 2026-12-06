"""Streamlit interface for the customer support team."""

from pathlib import Path

import pandas as pd
import streamlit as st

from src.inference import MIN_ACTION_SCORE, EmotionClassifier, parse_messages

ROOT = Path(__file__).resolve().parent
EMOTIONS = {
    "sadness": "Tristesse",
    "joy": "Joie",
    "love": "Attachement",
    "anger": "Colère",
    "fear": "Inquiétude",
    "surprise": "Surprise",
}


@st.cache_resource
def load_classifier_for_triage(selection_contents):
    return EmotionClassifier(ROOT)


def show_result(result):
    if "error" in result:
        st.warning(result["error"])
        return

    emotion = result["emotion"]
    action, chart = st.columns([1, 1.7], vertical_alignment="center")
    with action:
        with st.container(border=True):
            if result.get("needs_review"):
                st.subheader("À vérifier")
                st.caption(
                    f"Le meilleur score est inférieur à {MIN_ACTION_SCORE:.0%}. "
                    "Vérifie l’émotion avant d’agir."
                )
            else:
                st.caption("Émotion retenue")
                st.subheader(EMOTIONS[emotion])
                if result.get("explicit_worry"):
                    st.caption("Le message exprime directement une inquiétude.")
            st.markdown("**Action recommandée**")
            st.write(result["action"])
            if result["oov"]:
                st.caption(f"Mots hors vocabulaire : {result['oov']}")
            if result["truncated"]:
                st.caption("Le modèle a analysé le début du message.")
    with chart:
        st.markdown("**Probabilités du modèle seul**")
        for label, score in sorted(
            result["probabilities"].items(), key=lambda item: -item[1]
        ):
            st.progress(score, text=f"{EMOTIONS[label]} · {score:.1%}")


def show_batch(results):
    rows = []
    for index, result in enumerate(results, 1):
        rows.append(
            {
                "Ligne": index,
                "Message": result["text"],
                "Émotion": (
                    "À vérifier"
                    if result.get("needs_review")
                    else EMOTIONS.get(result.get("emotion"), "")
                ),
                "Action ou erreur": result.get("action", result.get("error")),
                "Mots inconnus": result.get("oov"),
                **{
                    EMOTIONS[key]: score
                    for key, score in result.get("probabilities", {}).items()
                },
            }
        )
    table = pd.DataFrame(rows)
    probability_columns = {
        label: st.column_config.NumberColumn(format="percent")
        for label in EMOTIONS.values()
        if label in table
    }
    st.dataframe(table, hide_index=True, column_config=probability_columns)
    st.caption(
        f"{sum('emotion' in result for result in results)}/{len(results)} messages analysés"
    )
    valid = [index for index, result in enumerate(results) if "emotion" in result]
    if valid:
        selected = st.selectbox(
            "Afficher les probabilités du message",
            valid,
            format_func=lambda i: f"Ligne {i + 1}",
        )
        show_result(results[selected])


def main():
    st.set_page_config(
        page_title="Écho | Relation client", page_icon="🌿", layout="wide"
    )
    st.html("""
    <style>
    .block-container {max-width: 1080px; padding-top: 3.5rem;}
    .echo-header {
        background: radial-gradient(ellipse at 97% 20%, #317d66 0%, transparent 55%),
                    linear-gradient(125deg, #092e28, #154e40);
        color: #fdf7e5; padding: clamp(1.6rem, 5vw, 3.8rem);
        border-radius: 1.8rem .45rem 1.8rem .45rem; margin-bottom: 1.5rem;
        border-bottom: 5px solid #e8ba70;
    }
    .echo-header h1 {
        color: #fff8e8; font: 500 clamp(3rem, 9vw, 6rem)/1 Georgia, serif;
        letter-spacing: -.065em; padding: 0; margin: 0 0 .75rem;
    }
    .echo-header p {margin: 0; color: #e4f0e8; font-size: 1rem;}
    </style>
    <header class="echo-header">
      <h1>Écho</h1>
      <p>Analyse des émotions dans les messages clients en anglais</p>
    </header>
    """)
    try:
        selection = ROOT / "artifacts/models/selection.json"
        classifier = load_classifier_for_triage(selection.read_bytes())
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Impossible de charger le modèle ou ses artefacts. {error}")
        st.code(
            "python -m src.train_experiments\npython -m src.evaluate",
            language="powershell",
        )
        return
    st.caption(f"Modèle actif · {classifier.name}")

    single, batch = st.tabs(["Message individuel", "Importer un fichier"])
    with single:
        with st.form("message"):
            message = st.text_area(
                "Message client",
                height=120,
                max_chars=10000,
                placeholder="I am worried my order won't arrive in time.",
            )
            submitted = st.form_submit_button("Analyser le message", type="primary")
        if submitted:
            st.session_state["single_result"] = classifier.predict([message])[0]
        if "single_result" in st.session_state:
            show_result(st.session_state["single_result"])
    with batch:
        with st.form("batch"):
            upload = st.file_uploader(
                "Fichier UTF-8",
                type=["txt", "csv"],
                help="TXT avec un message par ligne ou CSV avec une colonne text.",
            )
            submitted = st.form_submit_button("Analyser le fichier", type="primary")
        if submitted:
            st.session_state.pop("batch_results", None)
            try:
                if upload is None:
                    raise ValueError("Choisis un fichier à analyser.")
                messages = parse_messages(upload.getvalue(), upload.name)
                st.session_state["batch_results"] = classifier.predict(messages)
            except ValueError as error:
                st.error(f"Import impossible. {error}")
        if "batch_results" in st.session_state:
            show_batch(st.session_state["batch_results"])


if __name__ == "__main__":
    main()

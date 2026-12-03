
import streamlit as st
from summarizer import (
    extractive_summary,
    abstractive_summary,
    rouge,
    split_sentences
)

# Page configuration
st.set_page_config(
    page_title="Text Summarizer",
    page_icon="📝",
    layout="wide"
)

# Application heading
st.title("📝 Text Summarization System")
st.caption("Extractive (TextRank) vs Abstractive (DistilBART)")

# Input text
text = st.text_area("Paste your article", height=250)

# Reference summary
ref = st.text_area(
    "Reference summary (optional, for ROUGE scores)",
    height=80
)

# Select summarization method
method = st.radio(
    "Method",
    ["Extractive", "Abstractive", "Compare both"],
    horizontal=True
)

# Dynamic sentence slider
total_sentences = len(split_sentences(text))

if total_sentences >= 2:
    n = st.slider(
        "Sentences (extractive)",
        min_value=1,
        max_value=total_sentences,
        value=min(3, total_sentences)
    )
elif total_sentences == 1:
    n = 1
    st.caption("Only one sentence detected. The extractive summary will contain one sentence.")
else:
    n = 1
    st.caption("Enter your article to activate the extractive sentence slider.")

# Summarization button
if st.button("Summarize", type="primary"):

    if not text.strip():
        st.warning("Please enter some text before summarizing.")

    else:
        st.write(
            f"Input: {len(text.split())} words, "
            f"{total_sentences} sentences"
        )

        results = {}

        # Extractive summarization
        if method in ("Extractive", "Compare both"):
            summ, scores = extractive_summary(
                text,
                n,
                return_scores=True
            )
            results["Extractive"] = summ

        # Abstractive summarization
        if method in ("Abstractive", "Compare both"):
            with st.spinner(
                "Running transformer (first run downloads the model)..."
            ):
                results["Abstractive"] = abstractive_summary(text)

        # Display results
        cols = st.columns(len(results))

        for col, (name, summary) in zip(cols, results.items()):
            with col:
                st.subheader(name)
                st.write(summary)

                compression = (
                    1 - len(summary.split()) / len(text.split())
                ) * 100

                st.caption(
                    f"{len(summary.split())} words | "
                    f"Compression: {compression:.0f}%"
                )

                if ref.strip():
                    st.write("ROUGE Evaluation")
                    st.json(rouge(ref, summary))

        # TextRank sentence scores
        if "Extractive" in results:
            with st.expander("How sentences were scored (TextRank)"):
                for sent, sc, picked in scores:
                    status = "✅" if picked else "▫️"
                    st.markdown(
                        f"{status} `{sc:.3f}` {sent}"
                    )

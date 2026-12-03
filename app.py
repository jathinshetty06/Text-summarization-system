import streamlit as st
from summarizer import extractive_summary, abstractive_summary, rouge, split_sentences

st.set_page_config(page_title="Text Summarizer", page_icon="📝", layout="wide")
st.title("📝 Text Summarization System")
st.caption("Extractive (TextRank) vs Abstractive (DistilBART)")

text = st.text_area("Paste your article", height=250)
ref = st.text_area("Reference summary (optional, for ROUGE scores)", height=80)
method = st.radio("Method", ["Extractive", "Abstractive", "Compare both"], horizontal=True)
total_sentences = len(split_sentences(text))

max_sentences = max(1, total_sentences)

n = st.slider(
    "Sentences (extractive)",
    min_value=1,
    max_value=max_sentences,
    value=min(3, max_sentences)
)

if st.button("Summarize", type="primary") and text.strip():
    st.write(f"Input: {len(text.split())} words, {len(split_sentences(text))} sentences")
    results = {}
    if method in ("Extractive", "Compare both"):
        summ, scores = extractive_summary(text, n, return_scores=True)
        results["Extractive"] = summ
    if method in ("Abstractive", "Compare both"):
        with st.spinner("Running transformer (first run downloads the model)..."):
            results["Abstractive"] = abstractive_summary(text)

    cols = st.columns(len(results))
    for col, (name, s) in zip(cols, results.items()):
        col.subheader(name)
        col.write(s)
        col.caption(f"{len(s.split())} words | compression {1 - len(s.split())/len(text.split()):.0%}")
        if ref.strip():
            col.json(rouge(ref, s))

    if "Extractive" in results:
        with st.expander("How sentences were scored (TextRank)"):
            for sent, sc, picked in scores:
                st.markdown(f"{'✅' if picked else '▫️'} `{sc:.3f}` {sent}")

"""Text Summarization System: extractive (TextRank) + abstractive (BART)."""
import re
import networkx as nx
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------- Preprocessing ----------
def split_sentences(text):
    text = re.sub(r"\s+", " ", text.strip())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    return [p.strip() for p in parts if len(p.split()) >= 4]


# ---------- Extractive: TextRank ----------
def extractive_summary(text, num_sentences=3, return_scores=False):
    sents = split_sentences(text)
    if len(sents) <= num_sentences:
        return (" ".join(sents), []) if return_scores else " ".join(sents)

    # 1. Represent each sentence as a TF-IDF vector
    tfidf = TfidfVectorizer(stop_words="english").fit_transform(sents)
    # 2. Sentence-to-sentence similarity matrix
    sim = cosine_similarity(tfidf)
    # 3. Build graph (nodes = sentences, edges = similarity) and run PageRank
    graph = nx.from_numpy_array(sim)
    scores = nx.pagerank(graph)
    # 4. Pick top-N sentences, restore original order for readability
    top = sorted(sorted(scores, key=scores.get, reverse=True)[:num_sentences])
    summary = " ".join(sents[i] for i in top)
    if return_scores:
        return summary, [(sents[i], scores[i], i in top) for i in range(len(sents))]
    return summary


# ---------- Abstractive: BART ----------
_pipe = None


def abstractive_summary(text, max_length=130, min_length=30):
    global _pipe

    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch

    model_name = "sshleifer/distilbart-cnn-12-6"

    if _pipe is None:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        _pipe = (tokenizer, model)

    tokenizer, model = _pipe

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=max_length,
            min_length=min_length,
            num_beams=4,
            early_stopping=True
        )

    return tokenizer.decode(summary_ids[0], skip_special_tokens=True)

# ---------- Evaluation ----------
def rouge(reference, candidate):
    from rouge_score import rouge_scorer
    sc = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r = sc.score(reference, candidate)
    return {k: round(v.fmeasure, 4) for k, v in r.items()}


if __name__ == "__main__":
    import sys
    text = open(sys.argv[1]).read() if len(sys.argv) > 1 else open("sample.txt").read()
    print("EXTRACTIVE:\n", extractive_summary(text, 3), "\n")
    print("ABSTRACTIVE:\n", abstractive_summary(text))

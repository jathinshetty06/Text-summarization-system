import time
import streamlit as st
from summarizer import (extractive_summary, abstractive_summary, rouge,
                        split_sentences)

st.set_page_config(page_title="Text Summarization System", page_icon="📝",
                   layout="wide", initial_sidebar_state="expanded")

# ---------------------------------------------------------------- styling
st.markdown("""
<style>
.stApp{background:#060A14;}
.stApp::before{content:"";position:fixed;inset:-20%;z-index:0;pointer-events:none;
 background:radial-gradient(40% 35% at 20% 20%,rgba(45,226,208,.22),transparent 70%),
            radial-gradient(35% 30% at 85% 80%,rgba(255,181,74,.18),transparent 70%);
 filter:blur(40px);animation:drift 18s ease-in-out infinite alternate;}
@keyframes drift{to{transform:translate(6%,4%) scale(1.12);}}
header[data-testid="stHeader"]{background:transparent;}
.block-container{padding-top:1.6rem;max-width:1200px;position:relative;z-index:1;}
.hero h1{font:700 clamp(2rem,5vw,3.2rem)/1.1 Georgia,serif;margin:0;letter-spacing:-.02em;
 background:linear-gradient(90deg,#EDF2FB,#2DE2D0 55%,#FFB54A);-webkit-background-clip:text;
 -webkit-text-fill-color:transparent;animation:rise .9s both;}
.hero p{color:#93A0B8;margin:.4rem 0 1rem;animation:rise 1.2s both;}
@keyframes rise{from{opacity:0;transform:translateY(14px);filter:blur(6px);}to{opacity:1;transform:none;filter:none;}}
.pipe{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:.3rem 0 1.2rem;}
.pipe span{padding:5px 12px;border-radius:20px;border:1px solid #26334F;color:#EDF2FB;font-size:.85rem;
 animation:lit 10s infinite;animation-delay:calc(var(--i)*1s);}
.pipe .e{--c:#2DE2D0}.pipe .a{--c:#FFB54A}.pipe b{color:#93A0B8;font-weight:400;}
@keyframes lit{0%,10%{border-color:var(--c);box-shadow:0 0 16px var(--c);background:rgba(255,255,255,.06)}
 22%,100%{border-color:#26334F;box-shadow:none;background:none}}
.card{background:rgba(16,24,42,.72);border:1px solid #26334F;border-radius:16px;padding:18px 20px;
 backdrop-filter:blur(10px);animation:rise .7s both;}
.card.e{border-color:#2DE2D0;box-shadow:0 0 32px -14px #2DE2D0;}
.card.a{border-color:#FFB54A;box-shadow:0 0 32px -14px #FFB54A;}
.card h4{margin:0 0 .5rem;font-family:Georgia,serif;}
.kpi{display:flex;gap:12px;flex-wrap:wrap;margin:.6rem 0 1rem;}
.kpi div{flex:1;min-width:130px;background:rgba(16,24,42,.72);border:1px solid #26334F;border-radius:14px;
 padding:12px;text-align:center;animation:rise .8s both;}
.kpi b{display:block;font:700 1.9rem Georgia,serif;color:#2DE2D0;}.kpi small{color:#93A0B8;}
.sent{border:1px solid #26334F;border-radius:12px;padding:10px 12px;margin-bottom:8px;position:relative;overflow:hidden;
 background:rgba(16,24,42,.6);animation:rise .6s both;}
.sent.pick{border-color:#2DE2D0;box-shadow:0 0 18px -6px #2DE2D0;}
.sent i{position:absolute;left:0;bottom:0;height:3px;background:linear-gradient(90deg,#2DE2D0,#FFB54A);
 width:0;animation:grow 1.2s .2s forwards;}
@keyframes grow{to{width:var(--w);}}
.sent small{color:#93A0B8;display:block;margin-bottom:3px;}
.stButton>button{border-radius:12px;font-weight:700;border:0;
 background:linear-gradient(90deg,#2DE2D0,#7C9BFF);color:#060A14;transition:.25s;}
.stButton>button:hover{transform:translateY(-2px);box-shadow:0 8px 24px -8px #2DE2D0;color:#060A14;}
section[data-testid="stSidebar"]{background:rgba(10,16,30,.95);border-right:1px solid #26334F;}
</style>
""", unsafe_allow_html=True)

SAMPLE = ("Artificial intelligence has transformed many industries over the past decade. "
          "In healthcare, machine learning models now help doctors detect diseases from medical images with "
          "accuracy rivaling human experts. Banks use AI to detect fraudulent transactions in real time, "
          "saving billions of dollars every year. Self-driving cars rely on deep learning to interpret sensor "
          "data and make split-second decisions on the road. However, the rapid growth of AI also raises serious "
          "concerns. Critics worry about job displacement as automation takes over repetitive tasks. There are "
          "also questions about bias, since models trained on skewed data can produce unfair outcomes. Privacy is "
          "another issue, because AI systems often need huge amounts of personal data. Governments around the "
          "world are beginning to draft regulations to ensure that AI is developed responsibly. Researchers argue "
          "that transparency and human oversight will be essential to building public trust in these technologies.")

st.session_state.setdefault("text", "")

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### ⚙️ Control room")
    method = st.radio("Method", ["Extractive", "Abstractive", "Compare both"], index=2)
    n = st.slider("Sentences in extractive summary", 1, 8, 3)
    st.markdown("---")
    up = st.file_uploader("Or upload a .txt file", type=["txt"])
    if up is not None:
        st.session_state["text"] = up.read().decode("utf-8", errors="ignore")
    if st.button("Load sample article", use_container_width=True):
        st.session_state["text"] = SAMPLE
    st.caption("Extractive = TextRank · Abstractive = DistilBART")

# ---------------------------------------------------------------- hero
st.markdown("""
<div class="hero"><h1>Text Summarization System</h1>
<p>From a wall of text to a few sentences: extractive and abstractive NLP, side by side.</p></div>
<div class="pipe">
<span class="e" style="--i:0">Split</span><span class="e" style="--i:1">TF-IDF</span><span class="e" style="--i:2">Graph</span>
<span class="e" style="--i:3">PageRank</span><span class="e" style="--i:4">Pick</span><b>|</b>
<span class="a" style="--i:5">Tokenize</span><span class="a" style="--i:6">Embed</span><span class="a" style="--i:7">Encode</span>
<span class="a" style="--i:8">Decode</span><span class="a" style="--i:9">Write</span></div>
""", unsafe_allow_html=True)

col_in, col_ref = st.columns([3, 2])
with col_in:
    text = st.text_area("Paste your article", key="text", height=230,
                        placeholder="Paste a long article here, or load the sample from the sidebar…")
with col_ref:
    ref = st.text_area("Reference summary (optional, enables ROUGE)", height=230,
                       placeholder="Write a short human summary to score the output.")

go = st.button("✨ Summarize", type="primary", use_container_width=True)


def typewriter(s):
    for w in s.split(" "):
        yield w + " "
        time.sleep(0.03)


def kpis(src, out, secs):
    ratio = 1 - len(out.split()) / max(1, len(src.split()))
    st.markdown(f"""<div class="kpi"><div><b>{len(src.split())}</b><small>words in</small></div>
    <div><b>{len(out.split())}</b><small>words out</small></div>
    <div><b>{ratio:.0%}</b><small>shorter</small></div>
    <div><b>{secs:.2f}s</b><small>time taken</small></div></div>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- run
if go:
    if len(split_sentences(text)) < 2:
        st.warning("Please paste a longer text (at least two full sentences).")
        st.stop()

    results = {}
    if method in ("Extractive", "Compare both"):
        t0 = time.perf_counter()
        summ, scores = extractive_summary(text, n, return_scores=True)
        results["Extractive"] = (summ, time.perf_counter() - t0, scores)
    if method in ("Abstractive", "Compare both"):
        with st.status("Running DistilBART…", expanded=True) as s:
            st.write("Tokenizing and chunking the text")
            st.write("Loading model (first run downloads about 1 GB)")
            t0 = time.perf_counter()
            summ = abstractive_summary(text)
            st.write("Decoder finished writing the summary")
            s.update(label="Abstractive summary ready", state="complete", expanded=False)
        results["Abstractive"] = (summ, time.perf_counter() - t0, None)

    tab_sum, tab_score, tab_eval = st.tabs(["📝 Summaries", "🔥 How sentences scored", "📊 ROUGE evaluation"])

    with tab_sum:
        cols = st.columns(len(results))
        for col, (name, (summ, secs, _)) in zip(cols, results.items()):
            with col:
                cls = "e" if name == "Extractive" else "a"
                st.markdown(f'<div class="card {cls}"><h4>{name}</h4></div>', unsafe_allow_html=True)
                st.write_stream(typewriter(summ))
                kpis(text, summ, secs)
        if len(results) == 2:
            st.download_button("⬇️ Download both summaries",
                               "\n\n".join(f"[{k}]\n{v[0]}" for k, v in results.items()),
                               file_name="summaries.txt", use_container_width=True)

    with tab_score:
        if "Extractive" in results:
            sc = results["Extractive"][2]
            top = max(x[1] for x in sc) or 1
            st.caption("Longer glowing bars mean a higher TextRank score. Green-bordered cards were selected.")
            for i, (sent, v, picked) in enumerate(sc):
                st.markdown(f'<div class="sent {"pick" if picked else ""}" style="animation-delay:{i*.12}s">'
                            f'<small>S{i+1} · score {v:.4f}{" · selected" if picked else ""}</small>{sent}'
                            f'<i style="--w:{v/top*100:.0f}%"></i></div>', unsafe_allow_html=True)
        else:
            st.info("Sentence scores are shown for the extractive method. Choose Extractive or Compare both.")

    with tab_eval:
        if ref.strip():
            cols = st.columns(len(results))
            table = {}
            for col, (name, (summ, _, _)) in zip(cols, results.items()):
                r = rouge(ref, summ)
                table[name] = r
                with col:
                    st.markdown(f"**{name}**")
                    a, b, c = st.columns(3)
                    a.metric("ROUGE-1", r["rouge1"]); b.metric("ROUGE-2", r["rouge2"]); c.metric("ROUGE-L", r["rougeL"])
            if len(table) == 2:
                import pandas as pd
                st.bar_chart(pd.DataFrame(table))
        else:
            st.info("Add a reference summary above to see ROUGE scores.")
else:
    st.markdown('<div class="card"><h4>Ready when you are</h4>Load the sample article from the sidebar, '
                'or paste your own text, then press <b>Summarize</b>.</div>', unsafe_allow_html=True)
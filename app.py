import os
import arxiv
import gradio as gr
import chromadb
from google import genai
from google.genai import types

# ── Config ────────────────────────────────────────────────────────────────────
EMBED_MODEL  = "gemini-embedding-001"
CHAT_MODEL = "gemini-2.0-flash-lite"
MAX_PAPERS   = 15   # fetch up to 15, return top N to user

# ── Setup ─────────────────────────────────────────────────────────────────────
client        = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
chroma_client = chromadb.Client()
collection    = None


# ── Step 1: Fetch papers from Arxiv ──────────────────────────────────────────

def fetch_papers(topic: str, max_results: int = MAX_PAPERS) -> list[dict]:
    """Fetch papers from Arxiv for a given topic."""
    search = arxiv.Search(
        query          = topic,
        max_results    = max_results,
        sort_by        = arxiv.SortCriterion.SubmittedDate,
        sort_order     = arxiv.SortOrder.Descending,
    )
    papers = []
    for result in search.results():
        papers.append({
            "id":       result.entry_id,
            "title":    result.title,
            "authors":  ", ".join(a.name for a in result.authors[:3]),
            "abstract": result.summary.replace("\n", " "),
            "url":      result.pdf_url,
            "date":     result.published.strftime("%b %Y"),
        })
    return papers


# ── Step 2: Embed and index abstracts ─────────────────────────────────────────

def index_papers(papers: list[dict]) -> chromadb.Collection:
    """Embed paper abstracts and store in ChromaDB."""
    global collection
    try:
        chroma_client.delete_collection("arxiv_papers")
    except Exception:
        pass
    collection = chroma_client.create_collection("arxiv_papers")

    for i, paper in enumerate(papers):
        text_to_embed = f"{paper['title']}. {paper['abstract']}"
        result = client.models.embed_content(
            model    = EMBED_MODEL,
            contents = text_to_embed,
        )
        collection.add(
            documents  = [text_to_embed],
            embeddings = [result.embeddings[0].values],
            ids        = [str(i)],
            metadatas  = [{"title": paper["title"], "url": paper["url"],
                           "authors": paper["authors"], "date": paper["date"],
                           "abstract": paper["abstract"]}],
        )
    return collection


# ── Step 3: Retrieve most relevant papers ─────────────────────────────────────

def retrieve_relevant(query: str, top_k: int) -> list[dict]:
    """Find the top-K most relevant papers for the query."""
    result = client.models.embed_content(
        model    = EMBED_MODEL,
        contents = query,
    )
    results = collection.query(
        query_embeddings = [result.embeddings[0].values],
        n_results        = top_k,
        include          = ["metadatas", "distances"],
    )
    papers = []
    for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
        relevance = round((1 - dist) * 100)
        papers.append({**meta, "relevance": max(relevance, 1)})
    return papers


# ── Step 4: Summarize each paper ──────────────────────────────────────────────

def summarize_paper(paper: dict, topic: str) -> str:
    """Generate a plain-English 3-sentence summary of a paper."""
    prompt = (
        f"You are summarizing a research paper for a technical product manager "
        f"interested in '{topic}'.\n\n"
        f"Paper: {paper['title']}\n"
        f"Abstract: {paper['abstract']}\n\n"
        f"Write exactly 3 sentences:\n"
        f"1. What the paper does (one sentence)\n"
        f"2. The key finding or contribution (one sentence)\n"
        f"3. Why it matters for someone building AI products (one sentence)\n\n"
        f"Be direct. No fluff. No 'This paper...' opener."
    )
    response = client.models.generate_content(
        model    = CHAT_MODEL,
        contents = prompt,
    )
    return response.text.strip()


# ── Step 5: Generate overall digest ───────────────────────────────────────────

def generate_digest(papers: list[dict], topic: str) -> str:
    """Synthesize a 3-bullet digest across all retrieved papers."""
    titles_and_abstracts = "\n\n".join(
        f"- {p['title']}: {p['abstract'][:300]}" for p in papers
    )
    prompt = (
        f"Based on these recent Arxiv papers about '{topic}':\n\n"
        f"{titles_and_abstracts}\n\n"
        f"Write a 3-bullet synthesis (one paragraph each) covering:\n"
        f"• The dominant theme or trend across these papers\n"
        f"• The most practically useful finding for AI builders\n"
        f"• What gap or open problem still exists\n\n"
        f"Be specific. Reference paper titles where relevant."
    )
    response = client.models.generate_content(
        model    = CHAT_MODEL,
        contents = prompt,
    )
    return response.text.strip()


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_curator(topic: str, top_k: int, progress=gr.Progress()) -> tuple:
    """Full agentic pipeline: fetch → index → retrieve → summarize → digest."""
    if not topic.strip():
        return "", "", "Please enter a topic."

    try:
        # Phase 1: Fetch
        progress(0.1, desc="Fetching papers from Arxiv...")
        papers = fetch_papers(topic, max_results=MAX_PAPERS)
        if not papers:
            return "", "", "No papers found for this topic. Try a different query."

        # Phase 2: Index
        progress(0.3, desc=f"Indexing {len(papers)} papers...")
        index_papers(papers)

        # Phase 3: Retrieve
        progress(0.5, desc="Finding most relevant papers...")
        top_k     = min(top_k, len(papers))
        relevant  = retrieve_relevant(topic, top_k=top_k)

        # Phase 4: Summarize each paper
        progress(0.6, desc="Summarizing papers...")
        results_md = ""
        import time
        for i, paper in enumerate(relevant):
                progress(0.6 + (i / len(relevant)) * 0.25,
                       desc=f"Summarizing paper {i+1} of {len(relevant)}...")
                summary = summarize_paper(paper, topic)
                time.sleep(12)  # stay under 5 requests/minute
                results_md += (
                f"### {i+1}. {paper['title']}\n"
                f"**{paper['authors']}** · {paper['date']} · "
                f"⭐ {paper['relevance']}% match\n\n"
                f"{summary}\n\n"
                f"[📄 Read Paper]({paper['url']})\n\n---\n\n"
                )

        # Phase 5: Digest
        progress(0.9, desc="Generating digest...")
        digest = generate_digest(relevant, topic)
        digest_md = f"## What's Happening in '{topic}'\n\n{digest}"

        status = f"✓ Fetched {len(papers)} papers · Showing top {top_k} most relevant"
        progress(1.0, desc="Done!")
        return results_md, digest_md, status

    except Exception as e:
        return "", "", f"✗ Error: {str(e)}"


# ── Gradio UI ─────────────────────────────────────────────────────────────────

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,400;0,700;1,400&family=IBM+Plex+Mono:wght@300;400;500&family=IBM+Plex+Sans:wght@300;400&display=swap');

body, .gradio-container {
    background: #0a0a0a !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
}
.gradio-container { max-width: 980px !important; margin: 0 auto !important; padding: 2rem !important; }

#header { text-align: center; padding: 3rem 0 2rem; border-bottom: 1px solid #1e1e1e; margin-bottom: 2rem; }
#header h1 { font-family: 'Playfair Display', serif !important; font-size: 2.8rem !important; color: #f0ece4 !important; font-weight: 400 !important; letter-spacing: -0.02em; margin-bottom: 0.5rem; }
#header h1 em { font-style: italic; color: #c9a84c; }
#header p { font-family: 'IBM Plex Mono', monospace; font-size: 0.75rem; color: #555; letter-spacing: 0.1em; text-transform: uppercase; }

#topic-box textarea { background: #111 !important; color: #d6d0c4 !important; border: 1px solid #2a2a2a !important; border-radius: 6px !important; font-family: 'IBM Plex Mono', monospace !important; font-size: 0.9rem !important; }
#topic-box textarea:focus { border-color: #c9a84c !important; }

#search-btn { background: #c9a84c !important; color: #0a0a0a !important; border: none !important; border-radius: 6px !important; font-family: 'IBM Plex Mono', monospace !important; font-weight: 500 !important; font-size: 0.8rem !important; letter-spacing: 0.08em !important; }
#search-btn:hover { background: #d4b660 !important; }

#status-box { background: #111 !important; border: 1px solid #1e1e1e !important; border-radius: 6px !important; color: #7eb8a4 !important; font-family: 'IBM Plex Mono', monospace !important; font-size: 0.78rem !important; }

#papers-out, #digest-out { background: #0f0f0f !important; border: 1px solid #1e1e1e !important; border-radius: 8px !important; color: #d6d0c4 !important; }

.gr-slider input { accent-color: #c9a84c !important; }
"""

topic_suggestions = [
    "RAG and retrieval augmented generation",
    "LLM agents and tool use",
    "multimodal large language models",
    "AI alignment and safety",
    "vector databases and embeddings",
    "fine-tuning large language models",
]

with gr.Blocks(title="Arxiv Paper Curator", css=CSS) as demo:

    gr.HTML("""
    <div id="header">
        <h1>Arxiv Paper <em>Curator</em></h1>
        <p>Agentic RAG · Fetch · Index · Retrieve · Summarize</p>
    </div>
    """)

    with gr.Row():
        with gr.Column(scale=4):
            topic = gr.Textbox(
                placeholder="e.g. RAG and retrieval augmented generation",
                label="Research Topic",
                elem_id="topic-box",
            )
        with gr.Column(scale=1):
            top_k = gr.Slider(
                minimum=1, maximum=5, value=5, step=1,
                label="Top papers",
            )
        with gr.Column(scale=1):
            search_btn = gr.Button("Curate →", elem_id="search-btn")

    gr.Examples(
        examples=[[s] for s in topic_suggestions],
        inputs=topic,
        label="Try these topics",
    )

    status = gr.Textbox(
        label="", interactive=False,
        placeholder="Status will appear here...",
        elem_id="status-box",
    )

    with gr.Tabs():
        with gr.Tab("📄 Papers"):
            papers_out = gr.Markdown(elem_id="papers-out")
        with gr.Tab("🧠 Digest"):
            digest_out = gr.Markdown(elem_id="digest-out")

    search_btn.click(
        fn=run_curator,
        inputs=[topic, top_k],
        outputs=[papers_out, digest_out, status],
    )
    topic.submit(
        fn=run_curator,
        inputs=[topic, top_k],
        outputs=[papers_out, digest_out, status],
    )

if __name__ == "__main__":
    demo.launch()

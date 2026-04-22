---
title: Arxiv Paper Curator
emoji: 🔬
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 5.23.0
app_file: app.py
pinned: false
---

# Arxiv Paper Curator — Agentic RAG

An agentic RAG system that fetches, indexes, retrieves and summarizes the latest AI research papers from Arxiv.

## How it works

```
Topic entered
    → Agent fetches latest papers from Arxiv API
    → Abstracts embedded and indexed in ChromaDB
    → Query matched against vectors → top papers retrieved
    → Each paper summarized by Gemini in plain English
    → Cross-paper digest synthesized
```

## Stack
- Gradio 5.23
- Arxiv API (free, no auth)
- Google Gemini 2.5 Flash (free tier)
- ChromaDB (in-memory)
- google-genai SDK

## Setup

```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"
python3 app.py
```

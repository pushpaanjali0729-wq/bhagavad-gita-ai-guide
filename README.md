# 🕉️ Bhagavad Gita AI Guide

A Retrieval-Augmented Generation (RAG) assistant that connects Bhagavad Gita verses with everyday problems such as exam stress, career confusion, fear of failure, relationships, and decision-making.

## How it works

1. **Safety check**: crisis language gets a supportive helpline message instead of AI guidance.
2. **Topic detection**: keywords identify themes such as academics, fear, or decisions.
3. **Retrieval**: the question is embedded (Sentence Transformers) and matched against verses with FAISS. Verses whose themes match the detected topics get a relevance boost.
4. **Generation**: Llama 3 (via Ollama) writes a answer using only the retrieved verses, with citations.
5. **Citation check**: any verse reference the model invents is flagged to the user.
6. **Fallback**: if Ollama or the index is unavailable, the app still shows the most relevant verses.

## Setup

```bash
python -m venv venv
source venv/bin/activate            # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Install Ollama from https://ollama.com, then in another terminal:

```bash
ollama pull llama3
ollama serve
```

Build the semantic index (first run downloads the MiniLM model, about 90 MB):

```bash
python build_index.py
```

Run the app:

```bash
streamlit run app.py
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Project structure

```
bhagavad-gita-ai-guide/
├── app.py                  # Streamlit UI (chat, verse cards, verse of the day)
├── build_index.py          # Builds the FAISS index from the dataset
├── config.py               # All settings in one place
├── requirements.txt
├── data/gita_verses.csv    # Verse knowledge base
├── index/                  # Generated FAISS index (git-ignored)
├── assets/style.css        # Sage / cream / ivory theme
├── .streamlit/config.toml  # Streamlit theme
├── src/
│   ├── data_loader.py      # Load and validate the dataset
│   ├── embedder.py         # Sentence Transformers wrapper
│   ├── vector_store.py     # FAISS build/save/load with staleness check
│   ├── retriever.py        # Semantic search + keyword/topic fallback + re-ranking
│   ├── emotion.py          # Topic/emotion detection
│   ├── safety.py           # Crisis detection and helpline message
│   ├── prompts.py          # System prompt, context formatting, citation parser
│   ├── llm.py              # Ollama client with error handling
│   ├── daily_verse.py      # Deterministic verse of the day
│   └── rag_pipeline.py     # Orchestrates the whole pipeline
└── tests/test_core.py
```

## Adding verses

Append rows to `data/gita_verses.csv` with columns `chapter, verse, sanskrit, english_meaning, themes, source_note`. Use `;` between themes. Allowed themes: `academic, career, fear, relationships, motivation, decision, emotions, growth`. Then run `python build_index.py` again.

## Important notes

- The starter dataset has 19 verses. The English meanings are original paraphrases. Before a public release, replace them with a licensed or public-domain scholarly translation and verify every reference.
- The app is a reflective guide, not a replacement for professional mental health, medical, legal, or financial help.
- Change the model with `OLLAMA_MODEL=mistral streamlit run app.py` (or any model you have pulled).

## Roadmap

Telugu and Hindi interface and verse translations, voice input and output, conversation export, and a larger verse corpus.

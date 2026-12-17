# Hybrid RAG

A Streamlit app that answers questions over a PDF using hybrid retrieval (dense + BM25) in Qdrant.

## Features

- Hybrid search: dense embeddings (`embed-v4.0`) + BM25 sparse vectors fused with Reciprocal Rank Fusion (RRF)
- Default document pre-loaded into the `hyb_RAG` Qdrant collection
- Upload your own PDF from the UI and ask questions on it
- Answers are generated only from retrieved context

## Requirements

- Python 3.12+
- Qdrant running locally on `http://localhost:6333`
- API keys:
  - `COHERE_API_KEY` (for embeddings)
  - `OPENAI_API_KEY` and `BASE_URL` (for the OpenAI-compatible chat model)

Start Qdrant with Docker if it is not running:

```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Setup

A virtual environment `.venv` is already created with the required packages. To recreate it:

```bash
python3 -m venv .venv
.venv/bin/pip install streamlit qdrant-client langchain-community langchain-text-splitters langchain-cohere langchain-openai cohere pymupdf python-dotenv
```

Create a `.env` file in this folder:

```env
COHERE_API_KEY=your_cohere_key
OPENAI_API_KEY=your_openai_key
BASE_URL=your_openai_compatible_base_url
```

## Run

```bash
.venv/bin/streamlit run main.py
```

Open the URL Streamlit prints (usually `http://localhost:8501`).

## Usage

1. Optionally upload a PDF using the file uploader.
   - The first upload is chunked, embedded, and stored in a Qdrant collection named `upload_<hash>`.
   - Later runs reuse the same collection for the same file.
   - Without an upload, queries use the default `hyb_RAG` collection.
2. Type a question and click **Ask**.
3. The app retrieves the top 5 chunks using hybrid search and generates an answer from them.

## Files

- `main.py` — Streamlit app and RAG pipeline
- `06_Hybrid_RAG.ipynb` — original notebook
- `.env` — API keys (do not commit)
- `.venv/` — Python virtual environment

## How It Works

1. PDF pages are loaded with `PyMuPDFLoader`.
2. Text is split into chunks of 800 characters with 120 overlap.
3. Chunks are embedded with Cohere (`embed-v4.0`, 1536 dimensions) and stored in Qdrant together with BM25 sparse vectors.
4. On a query, dense and BM25 prefetches (20 results each) are fused with RRF, and the top 5 chunks form the context.
5. The LLM answers from that context only.

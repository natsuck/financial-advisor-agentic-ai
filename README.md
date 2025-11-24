# Agentic Financial Advisor

This repository contains a small ChatGPT-like financial advisor agent that uses Ollama embeddings and Chroma for vector memory. The conversational loop is implemented in `src/main.py` and the vector persistence layer is in `src/vector.py`.

**What it does**
- Accepts user questions in a chat loop.
- Uses a small conversation history plus vector-retrieved past Q&A as context.
- Stores Q&A pairs in a Chroma vector store (persisted on disk) so future queries can retrieve related past interactions.

**Files of interest**
- `src/main.py` — main interactive chat loop (Conversation + vector retrieval + LLM invocation).
- `src/vector.py` — `VectorStore` wrapper around Chroma + OllamaEmbeddings.
- `chroma_data/` — directory used by Chroma to persist embeddings (created at runtime).

## Prerequisites
- Python 3.10+ (3.11 recommended)
- Ollama installed and running locally (for `OllamaEmbeddings` and `OllamaLLM`); see Ollama docs.
- Models pulled into Ollama:
  - Embedding model used in `src/vector.py`: `mxbai-embed-large` (or the model name you prefer)
  - LLM model used in `src/main.py`: `llama3.2` (or the model you prefer)

## Install Python dependencies
Install required packages (example — adjust as needed):

PowerShell
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install langchain-ollama langchain-chroma langchain-core
```

If you prefer a `requirements.txt`, create one with the packages above and run:

```
pip install -r requirements.txt
```

## Starting Ollama and pulling models
Before running the app, ensure Ollama daemon is running and the models are available. Example CLI commands (depends on your Ollama installation):

```
ollama pull mxbai-embed-large
ollama pull llama3.2
ollama serve
```

Adjust the model names if you use different ones.

## Run the chat agent
From the project root (PowerShell):

```
python src\main.py
```

- Type your question and press Enter. Type `q` to quit.
- The script keeps the last few exchanges in memory and also retrieves relevant past Q&A from the vector store.

## Notes & Troubleshooting
- `persist_directory`: `src/vector.py` defaults to `./chroma_data`. Make sure the process can create and write to that directory.
- If you get errors about missing methods like `persist()`, they may be due to changes in the Chroma client API. The code is written to use `add_documents` and Chroma's internal persistence; if your Chroma version uses `add_texts`, update `src/vector.py` accordingly.
- If embeddings or LLM calls fail, verify Ollama is running and that the model names match your local Ollama images.

## Customization
- Change how many past exchanges are kept in memory by editing the slice in `src/main.py` (default keeps last 5 exchanges).
- Change number of retrieved vector documents by adjusting `k` in the search calls.
- Swap embedding or LLM models by editing the model names in `src/vector.py` and `src/main.py`.

## Next steps (optional)
- Add a `requirements.txt` and pin versions for reproducibility.
- Add unit tests for `VectorStore` methods.
- Add a simple web UI (Flask/FastAPI + JavaScript) for a nicer chat interface.

---

If you want, I can also create a `requirements.txt` with pinned versions, or add a simple `run.ps1` script to automate venv creation and running the app.
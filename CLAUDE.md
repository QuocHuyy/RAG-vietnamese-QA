# CLAUDE.md

Guidance for Claude Code (and other AI coding assistants) working in this repository.

## Project overview

A Vietnamese-language document Question-Answering system built on Retrieval Augmented
Generation (RAG). It ingests Vietnamese PDF documents, indexes them in a vector database,
and answers natural-language questions in Vietnamese using an LLM constrained to the
retrieved document context.

Pipeline: `PDF docs → chunking → embedding → ChromaDB → retriever + LLM → answer`

Core stack:
- **LangChain** (LCEL) — orchestrates the retrieval + generation chain
- **ChromaDB** (via `langchain-chroma`) — vector store for chunk similarity search
- **Qwen2.5-3B-Instruct** (HuggingFace `transformers`) — local LLM that generates answers
- **sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2** — embedding model
- **Gradio** — web UI (`app.py`)

The project originated as a Google Colab notebook (`RAG.ipynb`) and was later split into
the `src/` package plus `main.py`/`app.py` entry points. The notebook still contains a
near-duplicate, cell-by-cell copy of the same code for Colab use — see "Notebook sync"
below.

## Repository layout

```
.
├── RAG.ipynb              # Colab notebook; duplicates src/, main.py, app.py cell-by-cell
├── README.md               # Vietnamese-language docs (overview, install, usage, config)
├── app.py                  # Gradio web UI entry point (port 7860)
├── main.py                 # Console entry point (build_rag_system, answer_question)
├── requirements.txt        # Python deps, minimum versions only (no lockfile)
├── setup.sh                # Installs deps, creates data dirs, reminds about HF_TOKEN
└── src/
    ├── base/
    │   ├── document_loader.py   # SimpleLoader (PyPDFLoader) + TextSplitter (chunking)
    │   ├── text_processor.py    # clean_vietnamese_text(): NFC normalize, strip control chars
    │   ├── vector_database.py   # VectorDB: Chroma + HuggingFaceEmbeddings wrapper
    │   └── llm_manager.py       # get_hf_llm(): loads Qwen2.5-3B-Instruct as a HF pipeline
    ├── rag/
    │   └── rag_chain.py         # OfflineRAG (prompt + LCEL chain) + FocusedAnswerParser
    └── utils/
        └── data_downloader.py   # download_sample_pdfs(): fetches 4 sample PDFs via wget
```

There is no `tests/`, no lint config, no `Dockerfile`, no CI (`.github/workflows`), and no
`.env`/`.env.example` in the repo.

## Architecture / RAG pipeline

1. **Ingestion** — `download_sample_pdfs()` (`src/utils/data_downloader.py`) fetches 4
   sample Vietnamese PDFs into a data directory (default under `data_source/...`, created
   at runtime — not checked into git).
2. **Loading** — `SimpleLoader` (`src/base/document_loader.py`) globs `*.pdf` in a
   directory and loads each with `PyPDFLoader(..., extract_images=True)`, running every
   page through `clean_vietnamese_text`.
3. **Cleaning** — `clean_vietnamese_text()` (`src/base/text_processor.py`) NFC-normalizes
   Unicode (critical for Vietnamese diacritics), strips control characters, collapses
   whitespace.
4. **Chunking** — `TextSplitter` wraps `RecursiveCharacterTextSplitter`
   (`chunk_size=400`, `chunk_overlap=120`, separators `["\n\n", "\n", " ", ""]`).
5. **Embedding + vector store** — `VectorDB` (`src/base/vector_database.py`) wraps
   `Chroma` + `HuggingFaceEmbeddings`. Collection name defaults to `"vietnamese_docs"`.
   If constructed with no documents, it loads an existing persisted collection instead of
   rebuilding. `get_retriever()` returns a similarity retriever (`k=4` by default).
6. **LLM** — `get_hf_llm()` (`src/base/llm_manager.py`) loads
   `Qwen/Qwen2.5-3B-Instruct` via `transformers` (`torch_dtype=torch.float16`,
   `device_map="auto"`) and wraps it in `HuggingFacePipeline`
   (`temperature=0.2`, `max_new_tokens=450`, `top_p=0.75`).
7. **Chain assembly** — `OfflineRAG` (`src/rag/rag_chain.py`) builds an LCEL chain:
   `{"context": retriever | format_docs, "question": RunnablePassthrough()} | prompt | llm | answer_parser`.
   The prompt is a Vietnamese instruction template that restricts the model to the
   supplied context and requires it to answer "Không có thông tin" when the context
   doesn't contain the answer.
8. **Output parsing** — `FocusedAnswerParser` extracts the text after `[TRẢ LỜI]:`,
   strips bullet markers, and truncates to at most 5 sentences.

`main.py` wires all of the above via `build_rag_system(data_dir, persist_dir)` and
`answer_question(rag_chain, question)`. `app.py` exposes the same pipeline through a
Gradio `Blocks` UI.

## Known issue: hardcoded paths

`main.py` and `app.py` each hardcode a different `PROJECT_ROOT` and call `os.chdir()` at
import time:
- `main.py`: `/Users/quochuyy/Desktop/RAG_langchain` (a developer's local machine)
- `app.py`: `/content/rag_langchain` (Colab's filesystem)

Neither path exists in a normal git checkout (including this one). The default
`persist_dir` for the vector DB (`/content/chroma_data`) is similarly Colab-specific.
**If you're asked to make the app actually runnable outside Colab, fix these paths first**
(e.g. derive `PROJECT_ROOT` from `__file__`, or make it configurable) — otherwise `python
main.py` / `python app.py` will fail immediately on `os.chdir`.

## Setup and running

```bash
# Install
bash setup.sh                    # or: pip install -r requirements.txt

# Required: HuggingFace token (to pull Qwen2.5-3B-Instruct and the embedding model)
export HF_TOKEN="your_token_here"

# Run
python main.py    # console demo: builds the RAG system, downloads sample PDFs, asks one hardcoded question
python app.py      # Gradio UI at http://localhost:7860
```

Programmatic usage:
```python
from main import build_rag_system, answer_question
rag_chain = build_rag_system(data_dir="/path/to/pdf/folder")
answer = answer_question(rag_chain, "RAG là gì?")
```

No API keys for a hosted LLM provider are needed — Qwen runs locally via
`transformers`/`torch`.

## Testing and linting

There are currently no tests and no lint/format tooling configured in this repository. If
you add tests, there's no existing convention to match — a reasonable default is `pytest`
with a `tests/` directory mirroring the `src/` layout. If you add linting, note the
codebase has no `pyproject.toml` yet.

## Conventions to follow

- **Vietnamese-first documentation**: docstrings, inline comments, print/log messages, and
  UI text throughout `src/`, `main.py`, and `app.py` are written in Vietnamese, while
  identifiers (function/class/variable names) are English. Match this when editing or
  extending existing modules.
- **Docstring style**: Google-style docstrings (Vietnamese prose, `Args:`/`Returns:`/`Raises:`
  sections) on nearly every function and class in `src/`.
- **Emoji in output**: `main.py`, `app.py`, and the README use emoji for status/section
  markers (✓, 🚀, 📝, ⚠️). This is an established stylistic pattern, not accidental.
- **Notebook sync**: `RAG.ipynb` duplicates the `src/`/`main.py`/`app.py` code cell-by-cell
  for Colab use. There's no tooling that keeps them in sync — if you make a substantive
  change to a module under `src/`, consider whether the corresponding notebook cell should
  be updated too, but don't block a fix on it unless asked.
- No CI, no branch protections, no PR template exist yet — none to defer to.

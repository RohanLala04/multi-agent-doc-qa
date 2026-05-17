# Multi-Agent Document Q&A with LangChain and Local LLMs

A multi-agent document question-answering system that orchestrates three specialized agents — **Retrieval**, **Summarization**, and **Response Generation** — through LangChain, with vector embeddings and local LLM inference via Ollama (Llama 3.2).

## Architecture

```
                    ┌─────────────────────────────────┐
                    │      MultiAgentCoordinator       │
                    │   (orchestration + shared context)│
                    └──────────┬──────────────────────┘
                               │
         ┌─────────────────────┼─────────────────────┐
         ▼                     ▼                     ▼
┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐
│ RetrievalAgent  │  │Summarization    │  │ ResponseAgent   │
│                 │→ │Agent            │→ │                 │
│ FAISS vector    │  │ Query-focused   │  │ Source-cited    │
│ similarity      │  │ distillation    │  │ answer          │
│ search          │  │ of chunks       │  │ generation      │
└─────────────────┘  └─────────────────┘  └─────────────────┘
         ↑
┌─────────────────┐
│ DocumentIngester│
│ Chunking +      │
│ Embedding +     │
│ FAISS indexing  │
└─────────────────┘
```

**Agent pipeline per query:**
1. **RetrievalAgent** — searches the FAISS vector store for the top-k most relevant chunks using cosine similarity on Ollama-generated embeddings
2. **SummarizationAgent** — receives the retrieved chunks + original query, produces a focused 3-5 sentence summary via LLM
3. **ResponseAgent** — receives the summary + source metadata + original query, generates a final cited answer via LLM

Agents share context through the coordinator, which passes outputs from each stage to the next.

## Prerequisites

- **Python 3.10+**
- **Docker** (for Ollama container) or [Ollama installed locally](https://ollama.com/)

## Setup

### 1. Start Ollama

**Option A — Docker (recommended):**
```bash
docker compose up -d
docker exec ollama-server ollama pull llama3.2
```

**Option B — Local Ollama:**
```bash
ollama pull llama3.2
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Create sample documents

```bash
python create_sample_docs.py
```
This generates 5 AI/ML topic documents in `data/` (~2,000 words each) covering machine learning basics, transformer architecture, RAG systems, LLM agents, and prompt engineering.

## Usage

### Interactive Q&A

```bash
python main.py --docs data/
```

Ingests all `.txt` files in `data/`, builds the vector store, and starts an interactive session:

```
Q: What is the attention mechanism in transformers?

Query: What is the attention mechanism in transformers?
============================================================
Retrieved 5 chunks from: transformer_architecture.txt

Summary:
The attention mechanism allows each position in a sequence to attend to all
other positions. Each token is projected into Query, Key, and Value vectors...

Answer:
The attention mechanism is the core innovation of the Transformer architecture.
It works by projecting each input token into three vectors — Query (Q), Key (K),
and Value (V) — and computing attention scores as scaled dot products...
[Source: transformer_architecture.txt]
```

### Single query

```bash
python main.py --docs data/ --query "How does RAG reduce hallucination?"
```

### Configuration

```bash
python main.py --docs data/ \
    --model llama3.2 \
    --top-k 5 \
    --chunk-size 500 \
    --save-store vectorstore/ \
    --log logs/queries.json
```

| Flag | Default | Description |
|------|---------|-------------|
| `--docs` | — | Document files or directories to ingest |
| `--load-store` | — | Load a saved FAISS vector store |
| `--save-store` | `vectorstore/` | Where to persist the vector store |
| `--query` | — | Single query (skips interactive mode) |
| `--model` | `llama3.2` | Ollama model name |
| `--top-k` | `5` | Number of chunks to retrieve |
| `--chunk-size` | `500` | Text chunk size in characters |
| `--log` | `logs/queries.json` | Query log output path |

### Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `llama3.2` | Model for inference |
| `EMBEDDING_MODEL` | `llama3.2` | Model for embeddings |

## Evaluation

The evaluation framework runs 27 test queries across the 5 sample documents, measuring:

- **Source retrieval accuracy** — does the correct document appear in top-k?
- **Keyword recall** — do expected keywords appear in the answer?
- **Per-stage latency** — retrieval, summarization, response generation (ms)

```bash
python evaluate.py
```

```
[ 1/27] What is supervised learning?...                    ✓ (recall=100%, 3420ms)
[ 2/27] Explain the difference between classification...   ✓ (recall=100%, 2891ms)
...
============================================================
EVALUATION SUMMARY
============================================================
  Source Retrieval Accuracy:  25/27 (93%)
  Average Keyword Recall:     87.2%
  Average Latency (total):    3150ms
    - Retrieval:              45ms
    - Summarization:          1520ms
    - Response Generation:    1585ms
```

Full results are saved to `eval_report.json`.

## Project Structure

```
├── agents.py              # Core: agent definitions + coordinator
├── main.py                # CLI interface (interactive + single query)
├── evaluate.py            # Evaluation framework (27 test cases)
├── create_sample_docs.py  # Sample document generator
├── docker-compose.yml     # Ollama container setup
├── requirements.txt
├── .gitignore
└── data/                  # Sample documents (generated)
    ├── machine_learning_basics.txt
    ├── transformer_architecture.txt
    ├── rag_systems.txt
    ├── llm_agents.txt
    └── prompt_engineering.txt
```

## Key Design Decisions

- **Local-only inference** — all LLM calls go through Ollama, no cloud API keys needed, no data leaves the machine
- **FAISS for vector storage** — runs in-process, no separate database server, fast for document-scale corpora
- **Agent separation** — each agent has a single responsibility with its own prompt template, making them independently testable and swappable
- **Shared context passing** — the coordinator passes structured outputs between agents (not raw text), enabling traceability through the pipeline

## Tech Stack

- **Python 3.10+**
- **LangChain** — agent framework, prompt templates, LLM chains
- **FAISS** — vector similarity search
- **Ollama** — local LLM inference server
- **Llama 3.2** — language model (via Ollama)
- **Docker** — containerized Ollama deployment

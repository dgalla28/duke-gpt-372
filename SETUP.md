# Setup

## Prerequisites

- macOS or Linux (Windows should work but is untested)
- Python 3.13 (3.11 and 3.12 also work; 3.14 is too new for some ML wheels as of April 2026)
- ~2 GB disk for model downloads (sentence-transformer BGE, cross-encoder, toxic-bert)
- An OpenAI API key with access to `gpt-4.1-mini`, `gpt-4.1`, and `text-embedding-3-small`. I paid for my own key out of pocket. If you want to use an OpenAI-compatible proxy instead, set `OPENAI_BASE_URL` to the proxy's `/v1` endpoint.

## Install

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## API credentials

Create a `.env` file in the project root:

```
OPENAI_API_KEY=sk-...
# optional: only set OPENAI_BASE_URL if you're routing through a proxy
# OPENAI_BASE_URL=https://your-proxy.example.com/v1
```

`.env` is gitignored.

## Build the knowledge base

```bash
python -m src.scrape_duke   # 34 seed URLs -> data/raw/
python -m src.crawl_duke    # one level deep, up to 150 pages total
python -m src.chunk         # builds both fixed and paragraph chunk sets
python -m src.index         # builds all 4 (chunker, embedder) FAISS indices
```

The crawler respects a per-request sleep, sets a descriptive User-Agent, and stays on `duke.edu` subdomains. `data/raw/` and `data/processed/` are gitignored because the raw scraped content is regenerable from the scripts.

## Run

```bash
streamlit run src/app.py
```

Opens a chat UI at `http://localhost:8501`. Run from the project root so the `src` package is importable.

## Run evaluations

```bash
python -m src.eval.run_prompt_eval        # 3 prompt variants -> docs/prompt_eval.md
python -m src.eval.run_retrieval_eval     # 10-config retrieval ablation -> docs/retrieval_eval.md
python -m src.eval.run_answer_eval        # full pipeline on 24 Q -> docs/answer_eval.md
python -m src.eval.error_analysis         # charts + failure categorization -> docs/error_analysis.md
```

All evaluations are small (dozens of API calls each) and finish in a few minutes on an Apple Silicon laptop.

## Troubleshooting

- **`ModuleNotFoundError: No module named 'src'`**: you ran Streamlit from a subdirectory. Change to the project root and re-run.
- **Streamlit console spam about `torchvision`**: Streamlit's file-watcher tries to introspect every `transformers` submodule, and many of them expect `torchvision`. The messages are harmless. `.streamlit/config.toml` disables the watcher to silence them.
- **`429` from the LLM**: you've hit OpenAI's rate limits or your account is out of credit. Check your OpenAI dashboard.

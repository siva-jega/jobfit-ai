# JobFit

[Explore all 32 sample matches in your browser](https://siva-jega.github.io/portfolio/demos/jobfit.html) · [Read the evaluation](evals/results/latest.md)

[![ci](https://github.com/siva-jega/jobfit-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/siva-jega/jobfit-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![MCP server](https://img.shields.io/badge/MCP-server-8A2BE2)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Resume-to-job matching that explains itself.** JobFit extracts skills from a resume and a job description, scores the fit, and shows exactly which must-haves are matched, substitutable or missing. It runs as a CLI, a FastAPI service, and an **MCP server** that Claude Desktop or any MCP-capable agent can call as tools.

The dictionary and lexical extractors are evaluated on hand-labeled examples, including a held-out split. LLM evaluation is optional and requires a configured model.

```text
$ JOBFIT_EMBEDDINGS=tfidf jobfit match examples/resume.txt examples/job.txt
Fit score: 52.8/100 (skills 57%, text 28%)
Matched: AWS, Docker, FastAPI, Kubernetes, Large Language Models, PostgreSQL, Python
Close substitutes: LangChain for LangGraph, Milvus for Pinecone, Milvus for pgvector
Missing must-haves: AI Agents, LLM Evaluation, Retrieval-Augmented Generation, Semantic Search
Missing nice-to-haves: Model Context Protocol
```

## Why

Keyword filters treat "k8s" and "Kubernetes" as different skills, read "we go to market fast" as the Go language, and give no credit for Milvus when a job asks for Pinecone. JobFit fixes those three problems and makes each decision visible.

## How it works

```mermaid
flowchart LR
    R[Resume PDF / DOCX / text] --> X
    J[Job description] --> S[Split must-have vs nice-to-have] --> X
    X{Skill extractor} -->|dictionary| T[(Skill taxonomy<br/>127 skills, aliases,<br/>categories)]
    X -->|lexical| T
    X -->|LLM + grounding| T
    T --> M[Matcher<br/>exact = 1.0, substitute = 0.5,<br/>must-haves weigh 2x]
    E[Embedding similarity<br/>bge-small / TF-IDF] --> M
    M --> O[Score + matched / substituted / missing]
    O --> CLI & API[FastAPI] & MCP[MCP server]
```

**Three interchangeable extractors**, all mapping onto one taxonomy so they can be compared fairly:

| Extractor | How | Needs |
|---|---|---|
| `dictionary` | Case-insensitive whole-word search for canonical names. The baseline: how first-generation resume parsers behave. | nothing |
| `lexical` (default) | Aliases and abbreviations, case-sensitive matching for ambiguous words (Go, React, Helm), negative context ("go to"), fuzzy matching for typos, implied parents (AWS Lambda → AWS). Deterministic, under 1 ms per document. | nothing |
| `llm` | Structured outputs against a strict JSON schema. Every skill must quote its **evidence** from the text; anything not found verbatim is dropped and counted as a hallucination. Unknown skills are kept as `unmapped`, not discarded. | any OpenAI-compatible endpoint, including local **Ollama** (free) |

**The matcher** splits the job into must-have and nice-to-have sections (headers like "Requirements:" / "Nice to have:" and inline phrases like "is a plus"), gives full credit for exact matches and half credit for substitutes in the same category (Milvus for Pinecone, GCP for AWS), weighs must-haves 2x, and blends in 15% whole-document similarity.

## Results

From `jobfit eval` (full output in [`evals/results/latest.md`](evals/results/latest.md)):

**Skill extraction**

| Split | Docs | Extractor | Precision | Recall | F1 | False positives on negative docs |
|---|---|---|---|---|---|---|
| holdout | 30 | dictionary (baseline) | 0.914 | 0.464 | 0.615 | 3 |
| holdout | 30 | **lexical** | **0.964** | **0.783** | **0.864** | **1** |
| dev | 48 | dictionary (baseline) | 0.976 | 0.691 | 0.809 | 3 |
| dev | 48 | lexical | 0.989 | 0.989 | 0.989 | 0 |

**Resume ranking** (4 jobs × 8 resumes, graded relevance)

| Method | NDCG@3 | MRR |
|---|---|---|
| Text similarity only (keyword-ATS style) | 0.909 | 1.000 |
| JobFit skill matcher | 1.000 | 1.000 |

**Read these honestly:**
- `dev` was written alongside the taxonomy, so its aliases were tuned against it. **The `holdout` number is the real one.** It was written after the taxonomy was frozen and is never used for tuning.
- The lexical extractor's remaining misses are paraphrases with no alias: "EKS" (Kubernetes), "GH Actions", "TS", "transcription", bare "agents". That gap is what the grounded LLM extractor is for. Run `jobfit eval --extractor lexical --extractor llm` with a local model to measure it.
- The datasets are small, synthetic and labeled by one person. The ranking set is too small to separate methods with confidence. Contributions of real, anonymized job descriptions are welcome.

## Quick start

```bash
git clone https://github.com/siva-jega/jobfit-ai && cd jobfit-ai
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev,embeddings]"

jobfit extract "Built RAG on k8s with Postgres and LangGraph"
jobfit match examples/resume.txt examples/job.txt   # PDF, DOCX, text files or quoted strings
jobfit eval                                # dictionary vs lexical on both splits
jobfit serve                               # http://127.0.0.1:8000/docs
```

### Use the LLM extractor for free with Ollama

```bash
ollama pull llama3.1:8b
export JOBFIT_LLM_BASE_URL=http://localhost:11434/v1
export JOBFIT_LLM_MODEL=llama3.1:8b
jobfit eval --extractor lexical --extractor llm
```

Or use OpenAI: set `OPENAI_API_KEY` and `JOBFIT_LLM_MODEL=gpt-4o-mini`.

### Use it from Claude Desktop (MCP)

Add to `claude_desktop_config.json`:

```json
{ "mcpServers": { "jobfit": { "command": "jobfit", "args": ["mcp"] } } }
```

Tools exposed: `extract_skills`, `match_resume_to_job`, `skill_gap_report`, `read_resume_file`. Then ask: *"Read ~/resume.pdf and tell me what I'm missing for this job: …"*

### Docker

```bash
docker build -t jobfit . && docker run -p 8000:8000 jobfit
```

## API

| Method | Path | Body |
|---|---|---|
| GET | `/health` | |
| POST | `/extract` | `{"text": "...", "extractor": "lexical"}` |
| POST | `/match` | `{"resume_text": "...", "job_text": "...", "extractor": "lexical"}` |

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `JOBFIT_EMBEDDINGS` | `fastembed` | `fastembed` (dense, bge-small) or `tfidf` (no download). Falls back to TF-IDF automatically. |
| `JOBFIT_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | fastembed model |
| `JOBFIT_LLM_BASE_URL` | unset (OpenAI) | OpenAI-compatible endpoint, e.g. Ollama |
| `JOBFIT_LLM_MODEL` | `gpt-4o-mini` | model for the `llm` extractor |
| `OPENAI_API_KEY` | | required for OpenAI, not for Ollama |

## Project layout

```text
src/jobfit/
  taxonomy.py          skill names, aliases, categories, implied parents
  data/skills.json     the taxonomy (127 skills)
  extract/             dictionary (baseline), lexical, llm (grounded structured outputs)
  match.py             requirement parsing + explainable scoring
  embeddings.py        fastembed / TF-IDF similarity
  evals.py             P/R/F1, hallucination rate, NDCG@3, MRR
  api.py  cli.py  mcp_server.py
evals/datasets/        extraction_v1 (dev), extraction_holdout_v1, matching_v1
tests/                 31 tests; CI gates on holdout F1
examples/              sample resume and job description used in this README
```

## Testing and CI

`pytest` runs offline (TF-IDF similarity, a fake LLM client). GitHub Actions runs lint, tests and the eval harness on every push, and **fails the build if lexical holdout F1 drops below 0.80**, so taxonomy changes can't silently regress quality.

## Known limitations

- "Pinecone or pgvector" is treated as two requirements, not one either-or requirement.
- Skills outside the taxonomy are invisible to `dictionary` and `lexical` (the LLM extractor reports them as `unmapped`).
- English only.

## Roadmap

- Measure the LLM extractor on the holdout set with a local model and an API model; report cost and latency per document.
- Either-or requirement parsing.
- A larger, multi-annotator dataset with inter-annotator agreement.

## License

MIT

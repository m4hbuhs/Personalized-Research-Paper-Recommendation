# ScholarGraph: Personalized Academic Research Paper Recommendation System

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100+-009688.svg)](https://fastapi.tiangolo.com)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![LangChain](https://img.shields.io/badge/LangChain-Orchestration-1c3c3c.svg)](https://www.langchain.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-StateGraph-orange.svg)](https://langchain-ai.github.io/langgraph/)
[![Google Gemini](https://img.shields.io/badge/Google_Gemini-3.5_Flash--Lite-4285F4.svg)](https://ai.google.dev/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-black.svg)](https://smith.langchain.com/)

An end-to-end AI academic literature discovery and recommendation platform fusing **SciBERT dense semantic embeddings (768-d)** with **GraphSAGE inductive citation topology embeddings (128-d)**, orchestrated by a 4-stage **LangGraph StateGraph** agent with **Google Gemini 3.5 Flash-Lite** literature synthesis and **LangSmith** observability.

---

## Key Capabilities

- **Dual-Signal Hybrid Fusion ($\alpha$-Slider)**: Real-time parameterized fusion combining SciBERT conceptual similarity and GraphSAGE citation network affinity across **94,471 unique papers** and **92,081 graph nodes**.
- **Sub-15ms FAISS Semantic Retrieval**: 56,433 L2-normalized SciBERT vectors indexed via `faiss.IndexFlatIP`.
- **LangGraph Agentic Orchestration**: Structured 4-node workflow (`IntentAnalyzerNode` $\to$ `SemanticRetrieverNode` $\to$ `GraphSAGEFusionNode` $\to$ `ExplainabilityAgentNode`).
- **Gemini Research Advisor & Interactive Paper Mentor**: Automated top-recommendation literature synthesis plus a slide-out **Ask AI Drawer** grounded in paper abstracts and metadata.
- **Collaborative Academic Tools (All-in-One Workspace)**:
  - **Peer Discussion & Comments**: SQLite-backed per-paper Q&A threads with role badges and upvotes.
  - **My Research Library**: Track reading status (`To Read` / `Reading` / `Completed`), filter collections, save private highlights/notes, and run profile-centroid recommendations.
  - **1-Click Citations**: Instant formatted **BibTeX** (with `.bib` download), **APA (7th)**, and **IEEE** citations using hydrated author/venue metadata.
  - **Side-by-Side Comparison Modal**: Compare any 2 papers across metrics, citations, and abstracts with on-demand Gemini comparison insights.
  - **Interactive D3 Citation Subgraph**: Live 1-hop ego citation network with drag, zoom, and click-to-pivot navigation.

---

## Quantitative Benchmark & Visual Analytics

Evaluated across **1,000 held-out citation queries** (100 candidates per query: 1 true held-out citation + 99 non-cited candidates):

| Recommendation Methodology | Mean Reciprocal Rank (MRR) | Hits@5 | Hits@10 | Hits@20 | Link Pred ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Semantic-Only (SciBERT, $\alpha = 1.00$)** | 0.2334 | 29.40% | 37.10% | 44.80% | — |
| **Graph-Only (GraphSAGE, $\alpha = 0.00$)** | 0.8823 | 95.00% | 96.90% | 98.80% | 73.79%* |
| **Hybrid Recommender ($\alpha = 0.60$, Default)** | **0.4672** *(+100.2%)* | **53.30%** | **58.40%** | **71.00%** | **73.79%*** |

> **Result & Methodological Note**: Combining SciBERT with GraphSAGE delivers a **+100.2% relative MRR lift** (`0.2334` $\to$ `0.4672`) over pure semantic search while avoiding citation-only tunnel vision across cross-domain concepts. *GraphSAGE Link Prediction ROC-AUC (**73.79%**) and Average Precision (**67.63%**) were measured under a strict zero-leakage protocol using only the 85% training edges for message passing (`test_pos_sim = 0.5649` vs `test_neg_sim = 0.3178`).*

### Presentation Charts (`docs/figures/`)

| Training Convergence | Ranking Comparison |
| :---: | :---: |
| ![GraphSAGE Training Curves](docs/figures/01_graphsage_training_curves.png) | ![Ranking Comparison](docs/figures/03_ranking_benchmark_comparison.png) |

| Zero-Leakage Edge Discrimination | Alpha Sensitivity Sweep |
| :---: | :---: |
| ![Pos vs Neg Separation](docs/figures/02_positive_vs_negative_separation.png) | ![Alpha Sensitivity Sweep](docs/figures/04_alpha_sensitivity_sweep.png) |

| Corpus & Split Analytics | Qualitative Case Study Breakdown |
| :---: | :---: |
| ![Corpus Analytics](docs/figures/05_dataset_corpus_analytics.png) | ![Case Study Breakdown](docs/figures/06_case_study_signal_breakdown.png) |

Regenerate all 6 charts directly from workspace data:
```powershell
.\myenv\Scripts\python.exe -m experiments.generate_presentation_charts
```

---

## Mathematical Formulation

$$S_{\text{hybrid}}(q, c) = \alpha \cdot S_{\text{semantic}}(q, c) + (1 - \alpha) \cdot S_{\text{graph}}(q, c) + \beta \cdot P_{\text{citation}}(c)$$

- $S_{\text{semantic}}(q, c) = \langle \hat{\mathbf{e}}_q^{\text{SciBERT}}, \hat{\mathbf{e}}_c^{\text{SciBERT}} \rangle \in [0, 1]$
- $S_{\text{graph}}(q, c) = \frac{1 + \langle \mathbf{z}_q^{\text{GraphSAGE}}, \mathbf{z}_c^{\text{GraphSAGE}} \rangle}{2} \in [0, 1]$
- $P_{\text{citation}}(c) = \frac{\log(1 + \text{citations}_c)}{\log(1 + \text{max\_citations})}$, with $\beta = 0.05$ and adjustable default $\alpha = 0.60$.

---

## Project Structure

```
MajorProject/
├── backend/                                  # Production FastAPI Server & ML Engine
│   ├── app.py                                # REST API endpoints, discussions & AI mentor APIs
│   ├── hybrid_recommender.py                 # SciBERT + FAISS + GraphSAGE fusion & metadata hydration
│   ├── agentic_workflow.py                   # LangGraph StateGraph, Gemini 3.5 Flash-Lite & LangSmith
│   ├── discussions_db.py                     # SQLite persistence for peer discussions & upvotes
│   └── models/                               # Checkpoints, edge splits & evaluation JSONs
├── frontend/                                 # Minimalist All-in-One Workspace
│   └── index.html                            # Dashboard, D3 subgraph, Ask AI drawer, Compare & Cite modals
├── pipeline/                                 # Offline Data Preparation & Model Training
│   ├── dataset_collector.py                  # Corpus ingestion & metadata sanitization
│   ├── embedding.py                          # Batch SciBERT 768-d embedding computation
│   ├── build_faiss.py                        # FAISS IndexFlatIP builder
│   ├── build_graph.py                        # Citation network edge extraction
│   ├── preparegraph.py                       # Node feature alignment
│   ├── generate_graph_fallback_embeddings.py # 1-hop fallback feature generation
│   ├── train_graphsage.py                    # Leakage-safe PyTorch Geometric GraphSAGE training
│   └── evaluate_recommendation.py            # Comparative ranking evaluation script
├── experiments/                              # Diagnostics, Ablations & Chart Generation
│   ├── generate_presentation_charts.py       # Renders all 6 high-DPI Matplotlib presentation figures
│   ├── test_paired_eval.py                   # Paired link evaluation tests
│   └── diagnose_sim.py                       # Cosine similarity diagnostics
├── docs/figures/                             # High-DPI PNG charts for reports & presentations
├── docker/                                   # Nginx reverse proxy & web gateway container config
│   ├── Dockerfile.web                        # Nginx frontend container image
│   └── nginx.conf                            # Reverse proxy (/api -> FastAPI) & gzip config
├── Dockerfile                                # Backend FastAPI + SciBERT + GraphSAGE container
├── docker-compose.yml                        # Decoupled 2-container stack (web + api + volume)
├── .dockerignore                             # Excludes offline raw/training files (~900 MB saved)
├── .env.example                              # Template for Gemini & LangSmith API keys
├── PROJECT_REPORT_AND_ARCHITECTURE.md        # Detailed academic architecture & experimental report
├── requirements.txt                          # Python package dependencies
└── run_demo.py                               # CLI evaluation walkthrough script
```

---

## Quickstart Guide

### 1. Environment Setup
```powershell
git clone https://github.com/m4hbuhs/Personalized-Research-Paper-Recommendation.git
cd Personalized-Research-Paper-Recommendation

python -m venv myenv
.\myenv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure `.env`
```env
GOOGLE_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite

LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_AGENT_ID=research-agent
LANGSMITH_AGENT_ENVIRONMENT=local
```

### 3. Launch the Application
```powershell
# Recommended fastest launch (for viva / demos)
.\myenv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

# Development mode (scoped reload avoids watching myenv/ and data/)
.\myenv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload --reload-dir backend --reload-dir frontend
```

Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** (or **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)** for Swagger UI).

---

## Docker Deployment (Decoupled 2-Container Architecture)

ScholarGraph supports containerized deployment via Docker Compose, separating the presentation tier from the ML inference engine while persisting peer discussions in a dedicated Docker volume:

- **`web` (`scholargraph-web` — `nginx:alpine`)**: Serves `frontend/index.html` with gzip compression and reverse-proxies `/api/*` and `/docs` to the backend service on port **`8080`**.
- **`api` (`scholargraph-api` — `python:3.11-slim` + CUDA 12.8 PyTorch)**: Runs FastAPI, SciBERT (pre-cached inside image), FAISS, GraphSAGE embeddings, LangGraph, and SQLite persistence (`scholargraph_discussions` volume at `/app/db/discussions.db`).

```powershell
# Make sure Docker Desktop is running, then build & start both containers:
docker compose up --build

# Or run detached in the background:
docker compose up -d --build
```

Once the health check passes (~30s on initial load), open **[http://localhost:8080](http://localhost:8080)** (API Docs at **[http://localhost:8080/docs](http://localhost:8080/docs)**).

To stop the containers cleanly (preserving saved comments):
```powershell
docker compose down
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Index counts (`faiss_total_vectors`, `graph_nodes`, `metadata_count`) |
| `GET` | `/api/search?q={query}` | Fast token-ranked paper autocomplete across 94k+ papers |
| `POST` | `/api/recommend` | Dual-signal recommendation via LangGraph agent & Gemini briefing |
| `POST` | `/api/user/reading-list/recommend` | Personalized centroid recommendations from saved reading list |
| `GET` | `/api/paper/{paper_id}` | Full sanitized metadata including authors, venue, citations & graph status |
| `GET` | `/api/graph/subgraph/{paper_id}` | 1-hop ego citation network (`nodes`, `links`) for D3.js |
| `POST` | `/api/discussions/counts` | Batch fetch peer comment counts for recommendation cards |
| `GET/POST` | `/api/paper/{paper_id}/comments` | Fetch or post peer study notes & discussion comments (SQLite) |
| `POST` | `/api/comments/{comment_id}/upvote` | Increment comment helpfulness upvote counter |
| `POST` | `/api/paper/ask-ai` | Interactive Gemini Q&A grounded in paper abstract & metadata |
| `POST` | `/api/papers/compare-ai` | Gemini-synthesized 3-point side-by-side paper comparison |
| `GET` | `/api/evaluation` | Held-out MRR, Hits@K & GraphSAGE link prediction benchmarks |

---

## License

Developed for academic and educational research under the MIT License.

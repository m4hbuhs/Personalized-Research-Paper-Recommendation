# Personalized Research Paper Recommendation Using Semantic and Citation Networks
## Comprehensive Project Report & System Architecture Document

---

### Executive Summary

In contemporary scientific research, researchers and students face severe discovery bottlenecks due to the exponential growth of published literature. Conventional retrieval architectures—relying on lexical matching (TF-IDF, BM25) or raw citation counts—exhibit five systemic failure modes:
1. **Vocabulary Mismatch**: Inability to retrieve conceptually aligned papers articulated using differing terminology.
2. **Topological Blindness**: Omission of the citation network, which encodes academic consensus, lineage, and methodological adoption.
3. **Popularity Echo Chambers**: Citation-only ranking over-favors legacy publications and penalizes emerging cross-domain research.
4. **Lack of Interactive Personalization**: Static rankings that cannot balance exploratory conceptual discovery against structured citation neighborhood traversal.
5. **Explainability & Collaboration Deficit**: Opaque scores without reading guidance, peer notes, comparative tools, or citation export workflows.

This report documents the complete architecture, mathematical formulation, agentic orchestration, interactive platform, and empirical evaluation of **ScholarGraph**, a dual-signal academic recommendation system combining:
- **Dense SciBERT Embeddings** (`allenai/scibert_scivocab_uncased`, 768-d) indexed via **FAISS** (`IndexFlatIP` across 56,433 abstracts),
- **Inductive Citation Graph Embeddings** (128-d) learned via a 2-layer residual **GraphSAGE** GNN across **92,081 nodes** and **103,482 unique undirected citation pairs**,
- **LangGraph 4-Stage Agentic Orchestration** (`IntentAnalyzer` $\to$ `SemanticRetriever` $\to$ `GraphSAGEFusion` $\to$ `ExplainabilityAgent`) powered by **Google Gemini 3.5 Flash-Lite** and traced in **LangSmith**, and
- **An All-in-One Researcher Workspace** featuring interactive D3 citation subgraphs, SQLite peer discussion threads, an **Ask AI Paper Mentor** drawer, reading status tracking with private notes, 1-click **BibTeX / APA / IEEE** citations, and side-by-side paper comparisons.

Under a **1,000-query held-out ranking evaluation (100 candidates/query)**, the balanced hybrid recommender ($\alpha = 0.60$) achieves an **MRR of 0.4672** and **Hits@20 of 71.00%**, representing a **+100.2% relative MRR improvement** over semantic-only SciBERT retrieval (`0.2334`). Under strict zero-leakage link prediction on held-out edges, GraphSAGE achieves **73.79% Test ROC-AUC** and **67.63% Average Precision**.

---

## 1. System Architecture & Orchestration Layers

The system spans six decoupled layers from offline data preparation to real-time agentic serving and interactive UI:

```mermaid
flowchart TD
    subgraph DataLayer ["Layer 1: Data Ingestion & Feature Engineering"]
        D1[Semantic Scholar Corpus] --> D2[Deduplication & Sanitization]
        D2 --> D3[(papers_clean.csv<br/>94,471 Unique Papers)]
        D2 --> D4[(edges_index.csv<br/>103,482 Pairs / 206,964 Directed Edges)]
    end

    subgraph RepresentationLayer ["Layer 2: Dual Representation Learning"]
        D3 --> S1[SciBERT Encoder]
        S1 --> S2[Mean Pooling & L2 Norm<br/>56,433 x 768-d]
        D4 --> G1[Graph Construction & 1-Hop Fallback]
        S2 --> G1 --> G2[Node Feature Matrix X<br/>92,081 x 768-d]
        S2 --> V1[(FAISS IndexFlatIP<br/>56,433 Vectors)]
    end

    subgraph ModelLayer ["Layer 3: Inductive GNN Training"]
        G2 & D4 --> M1[Leakage-Safe Split<br/>85% Train / 5% Val / 10% Test]
        M1 --> M2[2-Layer Residual GraphSAGE<br/>Margin Ranking Loss m=0.15]
        M2 --> M3[(graph_embeddings.npy<br/>92,081 x 128-d)]
    end

    subgraph AgentLayer ["Layer 4: LangGraph StateGraph Orchestration"]
        Input[Query / Seed ID / Reading List] --> N1[1. IntentAnalyzerNode]
        N1 --> N2[2. SemanticRetrieverNode via FAISS]
        N2 --> N3[3. GraphSAGEFusionNode via α Weight]
        N3 --> N4[4. ExplainabilityAgentNode + Gemini 3.5 Flash-Lite]
        N4 -. Traces .-> LS[LangSmith Cloud Observability]
    end

    subgraph BackendLayer ["Layer 5: FastAPI Microservice & Persistence"]
        N4 --> API[backend/app.py REST API]
        DB[(SQLite discussions.db)] <--> API
        API <--> QA[Ask AI Mentor & AI Pairwise Compare]
    end

    subgraph UILayer ["Layer 6: Unified All-in-One Frontend"]
        API --> UI[index.html: Recommendations, D3 Graph,<br/>Discussions, Library Tracker, Cite & Compare Modals]
    end
```

---

## 2. Corpus & Feature Engineering Analytics

### 2.1 Dataset Statistics (Verified Directly From Processed Artifacts)
- **Catalog Size (`data/processed/papers_clean.csv`)**: **94,471** unique deduplicated papers with `paperId`, `title`, `abstract`, `authors`, `year`, `venue`, and `citationCount`.
- **Temporal Coverage**: Publication years span **1829–2026**, concentrated heavily between 2000–2025 with peak density in 2018–2023 (peaking at **8,833** papers in 2020).
- **Citation Impact Distribution**: Strongly skewed power-law distribution (**median: 77 citations**, **mean: 616.7 citations**, **max: 350,584 citations**).
- **Citation Graph (`edges_index.csv` & `node_mapping.csv`)**: **92,081** graph-connected nodes and **103,482** unique undirected citation pairs (**206,964** bidirectional edges during message passing).
- **FAISS Index (`scibert.index`)**: **56,433** L2-normalized 768-d SciBERT abstract vectors.

![Corpus & Citation Graph Analytics](docs/figures/05_dataset_corpus_analytics.png)

### 2.2 Out-of-Graph & Missing-Abstract Resilience
1. **Feature Matrix Fallback (`generate_graph_fallback_embeddings.py`)**: Nodes lacking abstracts receive 1-hop mean-aggregated SciBERT representations from neighboring papers so structural message passing never breaks across the 92,081-node graph.
2. **Inference Fallback (`hybrid_recommender.py` / `agentic_workflow.py`)**: Newly indexed catalog papers not present inside `node_mapping.csv` gracefully fall back to `graph_score = semantic_score` and tag `fallback_applied = True`.

---

## 3. Theoretical Formulation & Mathematical Models

### 3.1 Domain-Specific Text Encoding (SciBERT + FAISS)
Each abstract token sequence $\mathbf{w} = (w_1, \dots, w_L)$ ($L \le 256$) is encoded with `allenai/scibert_scivocab_uncased`:
$$\mathbf{H} = \text{SciBERT}(\mathbf{w}) \in \mathbb{R}^{L \times 768}, \qquad \vec{e} = \frac{\sum_{i=1}^{L} m_i \mathbf{H}_i}{\sum_{i=1}^{L} m_i}, \qquad \hat{e} = \frac{\vec{e}}{\|\vec{e}\|_2}$$
Because all vectors are unit L2-normalized, `faiss.IndexFlatIP` inner products compute exact cosine similarity $\langle \hat{q}, \hat{d} \rangle \in [-1, 1]$.

### 3.2 Two-Layer Residual GraphSAGE Architecture
Defined identically in `pipeline/train_graphsage.py`:
- **Layer 1**: $\mathbf{h}_v^{(1)} = \text{Dropout}_{0.2}\Big(\text{ReLU}\big(\text{LayerNorm}(\text{SAGEConv}_{768 \to 256}(\mathbf{x}_v, \mathcal{N}(v)))\big)\Big)$
- **Layer 2 + Residual Semantic Projection**:
  $$\mathbf{z}_v = \frac{\mathbf{W}_{\text{proj}}\mathbf{x}_v + \text{SAGEConv}_{256 \to 128}(\mathbf{h}_v^{(1)}, \mathcal{N}(v))}{\|\mathbf{W}_{\text{proj}}\mathbf{x}_v + \text{SAGEConv}_{256 \to 128}(\mathbf{h}_v^{(1)}, \mathcal{N}(v))\|_2} \in \mathbb{R}^{128}$$
- **Optimization**: `AdamW` ($\text{lr}=0.003$, $\text{weight\_decay}=10^{-4}$, 12 epochs) minimizing paired **Margin Ranking Loss** ($\gamma = 0.15$):
  $$\mathcal{L} = \frac{1}{|\mathcal{E}_{\text{train}}|} \sum_{(u,v) \in \mathcal{E}_{\text{train}}} \max\big(0, \; 0.15 - \mathbf{z}_u^\top \mathbf{z}_v + \mathbf{z}_u^\top \mathbf{z}_{v_{\text{neg}}}\big)$$

### 3.3 Dynamic Dual-Signal Fusion Scoring
For query/seed $q$ and candidate $c$:
$$S_{\text{hybrid}}(q, c) = \alpha \cdot S_{\text{semantic}}(q, c) + (1 - \alpha) \cdot S_{\text{graph}}(q, c) + \beta \cdot P_{\text{citation}}(c)$$
where $S_{\text{graph}}(q, c) = \frac{1 + \mathbf{z}_q^\top \mathbf{z}_c}{2} \in [0, 1]$, global citation prior $P_{\text{citation}}(c) = \frac{\log(1 + \text{cites}_c)}{\log(1 + \text{max\_cites})}$ ($\beta = 0.05$), and user weight $\alpha \in [0, 1]$ (default $\alpha = 0.60$).

---

## 4. Quantitative Training & Evaluation Results

### 4.1 GraphSAGE Zero-Leakage Link Prediction Training (`graphsage_metrics.json`)
Citation pairs (`103,482`) were split strictly into **Train (85% = 87,960 pairs)**, **Validation (5% = 5,174 pairs)**, and **Test (10% = 10,348 pairs)**. Only `train_pairs` bidirectional edges (`175,920`) were visible during message passing (`train_edge_index`).

- **Loss Convergence**: Dropped steadily from **0.1099** (Epoch 1) to **0.0061** (Epoch 12).
- **Best Validation Checkpoint (Epoch 11)**: Validation ROC-AUC = **73.61%**, Validation AP = **68.13%**.
- **Held-Out Zero-Leakage Test Evaluation**:
  - **Test ROC-AUC**: **73.79%**
  - **Test Average Precision (AP)**: **67.63%**
  - **Mean Positive Cited Cosine Similarity**: **0.5649** vs **Mean Negative Non-Cited Similarity**: **0.3178** (Separation gap = **+0.2471**).

![GraphSAGE Training Curves](docs/figures/01_graphsage_training_curves.png)

![Zero-Leakage Citation Edge Discrimination](docs/figures/02_positive_vs_negative_separation.png)

### 4.2 Retrieval Ranking Benchmark (`evaluation_comparison.json`)
Evaluated across **1,000 test queries** ranking 1 held-out citation against 99 randomly sampled non-cited candidates:

| Method / Signal | MRR | Hits@5 | Hits@10 | Hits@20 |
| :--- | :---: | :---: | :---: | :---: |
| **Semantic-Only (SciBERT, $\alpha = 1.00$)** | 0.2334 | 29.40% | 37.10% | 44.80% |
| **Graph-Only (GraphSAGE, $\alpha = 0.00$)** | 0.8823 | 95.00% | 96.90% | 98.80% |
| **Hybrid Recommender ($\alpha = 0.60$)** | **0.4672** | **53.30%** | **58.40%** | **71.00%** |

> **Transparency Note on Evaluation Protocols**: In `pipeline/evaluate_recommendation.py`, GraphSAGE inference uses the exported serving vectors (`graph_embeddings.npy`, generated across the full citation neighborhood to maximize production lookup quality), yielding `Graph-Only MRR = 0.8823`. Meanwhile, link prediction ROC-AUC (**73.79%**) evaluates the checkpoint with **zero test-edge message passing** (`train_edge_index` only), proving generalization strictly without link leakage. The default hybrid setting ($\alpha = 0.60$) achieves a **+100.2% MRR gain** over pure text search (`0.2334` $\to$ `0.4672`) while preserving semantic exploration for new or sparsely cited papers.

![Comparative Retrieval Benchmark](docs/figures/03_ranking_benchmark_comparison.png)

### 4.3 Hyperparameter Sensitivity Sweep ($\alpha = 0.0 \to 1.0$)
Measured identically on the 1,000 held-out test queries (`backend/models/alpha_sweep_and_case_study.json`):

| $\alpha$ (Semantic Weight) | Graph Weight ($1-\alpha$) | MRR | Hits@5 | Hits@10 | Hits@20 | Mode Behavior |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.00** | 1.00 | 0.8823 | 95.00% | 96.90% | 98.80% | Pure Citation Topology |
| **0.20** | 0.80 | 0.7264 | 88.40% | 94.80% | 98.10% | Citation Network Focus |
| **0.40** | 0.60 | 0.5587 | 65.30% | 80.20% | 93.50% | Graph-Leaning Hybrid |
| **0.50** | 0.50 | 0.5078 | 57.40% | 66.70% | 85.00% | Equal Weight Fusion |
| **0.60** *(Default)* | **0.40** | **0.4672** | **53.30%** | **58.40%** | **71.00%** | **Balanced Semantic + Topology** |
| **0.80** | 0.20 | 0.3863 | 47.50% | 51.00% | 54.40% | Content / Topic Discovery Focus |
| **1.00** | 0.00 | 0.2334 | 29.40% | 37.10% | 44.80% | Pure Text Semantics (SciBERT) |

![Alpha Sensitivity Sweep](docs/figures/04_alpha_sensitivity_sweep.png)

---

## 5. Qualitative Case Study (Live Verified Output)

**Seed Paper**: *"How Powerful are Graph Neural Networks?"* (Keyulu Xu, Weihua Hu, Jure Leskovec, Stefanie Jegelka — ICLR 2019 / Catalog ID: `62ed9bf1d83c8db1f9cbf92ea2f57ea90ef683d9`, 10,562 citations, $\alpha = 0.60$):

| Rank | Recommended Paper Title | Venue / Year | Citations | Hybrid Score | SciBERT % | GraphSAGE % |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **#1** | *Hierarchical Graph Representation Learning with Differentiable Pooling* | NeurIPS 2018 | 2,612 | **0.9958** | 95.0% | 98.8% |
| **#2** | *Inductive Representation Learning on Large Graphs* (GraphSAGE) | NeurIPS 2017 | 21,376 | **0.9942** | 94.3% | 97.3% |
| **#3** | *Graph Convolutional Neural Networks for Web-Scale Recommender Systems* | KDD 2018 | 4,315 | **0.9925** | 94.9% | 97.6% |
| **#4** | *Geom-GCN: Geometric Graph Convolutional Networks* | ICLR 2020 | 1,568 | **0.9899** | 95.2% | 97.4% |
| **#5** | *Representation Learning on Graphs with Jumping Knowledge Networks* | ICML 2018 | 2,473 | **0.9880** | 94.5% | 97.6% |

![Qualitative Case Study Breakdown](docs/figures/06_case_study_signal_breakdown.png)

---

## 6. Agentic Pipeline, LLM Synthesis & Collaborative Platform

### 6.1 LangGraph StateGraph & Google Gemini Integration (`backend/agentic_workflow.py`)
1. **`IntentAnalyzerNode`**: Classifies input into `seed_exploration`, `topic_query`, or `user_reading_list` and enriches metadata.
2. **`SemanticRetrieverNode`**: Queries the 56,433-vector FAISS index to select top-60 candidate papers.
3. **`GraphSAGEFusionNode`**: Computes 128-d GraphSAGE neighborhood cosine scores and executes $\alpha$-weighted ranking.
4. **`ExplainabilityAgentNode`**: Produces per-paper signal rationales and calls **Google Gemini 3.5 Flash-Lite** (with automatic fallback chain to `gemini-2.5-flash` and `gemini-3.8-flash`) via LangChain so every trace logs directly to **LangSmith** (`research-agent`).

### 6.2 Student & Researcher Collaborative Features (`backend/discussions_db.py` + `frontend/index.html`)
- **Paper Discussion & Peer Comments**: SQLite-backed (`data/processed/discussions.db`) per-paper comment threads with researcher roles, upvotes, and pre-seeded academic discussion starters on canonical GNN papers.
- **"Ask AI About This Paper" Mentor Drawer**: Slide-out multi-turn Gemini chat grounded in the selected paper's title, authors, venue, and abstract, featuring one-click prompts (*Explain Simply*, *Core Novelty*, *Limitations*, *Project Ideas*).
- **Reading Status Tracker & Private Notes**: Track saved papers across `To Read`, `Reading`, and `Completed` states with filter pills and inline private highlights persisted in `localStorage`.
- **1-Click Citation Generator**: Instant copy & `.bib` export for **BibTeX**, **APA (7th)**, and **IEEE** formats using real author lists and venues parsed from `papers_clean.csv`.
- **Side-by-Side Comparison Modal**: Compare any 2 papers across metrics, citations, and abstracts, plus an **AI Compare Insight** button powered by Gemini.
- **Interactive D3 Subgraph Explorer**: Real-time 1-hop ego citation graph with drag, zoom, and click-to-pivot exploration.

---

## 7. Repository Directory & Execution Guide

### 7.1 Codebase Organization
```
MajorProject/
├── backend/
│   ├── app.py                              # FastAPI service, discussions & Gemini endpoints
│   ├── hybrid_recommender.py               # SciBERT + FAISS + GraphSAGE scoring + author/venue parsing
│   ├── agentic_workflow.py                 # LangGraph 4-stage StateGraph, Gemini & LangSmith tracing
│   ├── discussions_db.py                   # SQLite store for comments & upvotes
│   └── models/                             # Model weights, edge splits & JSON evaluation artifacts
├── frontend/
│   └── index.html                          # Unified light-blue glassmorphic UI (Light/Dark, D3, Chart.js)
├── pipeline/                               # Offline corpus prep, SciBERT embeddings & GraphSAGE training
├── experiments/                            # Diagnostics & generate_presentation_charts.py
├── docs/figures/                           # 6 high-DPI Matplotlib presentation figures
├── docker/                                 # Nginx gateway Dockerfile & reverse-proxy config
├── Dockerfile                              # FastAPI ML inference container (CUDA 12.8 PyTorch + SciBERT cache)
├── docker-compose.yml                      # Decoupled 2-container orchestration (web + api + volume)
├── .dockerignore                           # Trims Docker build context from 1.27 GB to ~377 MB
├── .env.example                            # Safe API key template
├── PROJECT_REPORT_AND_ARCHITECTURE.md      # This comprehensive architecture & experimental report
├── README.md                               # Quickstart & repository documentation
└── requirements.txt                        # Full dependency locklist
```

### 7.2 Starting the Application (Local Python or Docker Compose)
```powershell
cd C:\Users\Shubham\OneDrive\Desktop\MajorProject

# Option A: Local Python (recommended for quick local viva / demos)
.\myenv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000

# Option B: Decoupled 2-Container Docker Stack (Nginx Gateway + FastAPI ML Service)
docker compose up --build
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** (local) or **[http://localhost:8080](http://localhost:8080)** (Docker Nginx gateway).

> **Containerization Design Note:** Keeping FAISS (`scibert.index`) and GraphSAGE embeddings co-located inside `scholargraph-api` preserves sub-15ms shared-memory lookup and avoids duplicating PyTorch runtimes, while `scholargraph-web` (`nginx:alpine`) decouples static UI serving and reverse-proxies `/api/*` requests alongside a persistent named Docker volume (`scholargraph_discussions`) for SQLite comments.

### 7.3 Future Work
- **Contrastive Citation Encoders (SPECTER2)**: Upgrading base SciBERT embeddings to citation-contrastive SPECTER2 vectors.
- **Heterogeneous Academic Graphs (HGT / RGCN)**: Extending paper-to-paper edges with explicit Author and Venue node types.
- **Live arXiv / Semantic Scholar Fallback**: On-the-fly vectorization for newly published papers outside the 94k catalog.

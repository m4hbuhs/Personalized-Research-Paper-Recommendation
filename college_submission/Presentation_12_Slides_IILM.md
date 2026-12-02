# IILM University B.Tech Major Project Presentation — 12-Slide Content Deck

> **Strict Template Compliance:**
> * **Total Slides:** **12 Slides** (`Slide 1` Title + `Slides 2–11` Content [`10 slides max`] + `Slide 12` Thank You)
> * **Contents Covered:** Abstract, Introduction & Problem Statement, Literature Review, Methodology & Architecture, Implementation, Results & Discussion, Conclusion & Future Work.
> * **Tip:** Paste each slide's bullets cleanly into your PowerPoint template (keep slides visual; use the **Speaker Notes** below each slide during your viva!). Replace `[SQUARE BRACKET]` items with your college details.

---

## SLIDE 1 — Title Slide (Beginning Slide)

* **Header:** School of Computer Science and Engineering — IILM University, Greater Noida
* **Program:** B.Tech (CSE) `[7th / 8th]` Semester
* **Presentation Type:** Major Project Presentation (`Session 2026-27`)
* **Project ID:** `[Enter Project ID from Allocation Sheet]`
* **Project Title:** **ScholarGraph: Personalized Academic Research Paper Recommendation Using Semantic Embeddings, Citation Networks, and Agentic AI**
* **Team Members:**
  * `[Student 1 Name]` (`[Roll No]`)
  * `[Student 2 Name]` (`[Roll No]`)
  * `[Student 3 Name]` (`[Roll No]`)
  * `[Student 4 Name]` (`[Roll No]`)
* **Project Guide:** `[Dr./Mr./Ms. Faculty Name]`, `[Designation]`

> **Speaker Notes (15s):** Introduce the team, project title (**ScholarGraph**), and state in one line: *"We built an AI-powered academic discovery and collaborative study platform that fuses SciBERT text semantics, GraphSAGE citation topology, and a 4-stage LangGraph + Gemini agent inside a GPU-enabled Docker stack."*

---

## SLIDE 2 — Contents

1. **Abstract** *(Slide 3)*
2. **Introduction and Problem Statement** *(Slide 4)*
3. **Literature Review & Research Gap** *(Slide 5)*
4. **Methodology & System Architecture** *(Slides 6–7)*
5. **Implementation (APIs, Collaborative UI & CUDA Docker)** *(Slide 8)*
6. **Results and Discussion (Benchmarks, Ablation & Case Study)** *(Slides 9–10)*
7. **Conclusion and Future Work** *(Slide 11)*
8. **Thank You & Live Demo** *(Slide 12)*

> **Speaker Notes (10s):** Briefly walk reviewers through the agenda: problem motivation, dual-signal ML + LangGraph architecture, containerized implementation, and empirical results.

---

## SLIDE 3 — Abstract

### Dual-Signal Discovery + Agentic AI + Academic Workspace
* **Core Challenge:** Traditional keyword search misses cross-terminology concepts, while citation-only sorting overlooks emerging work and lacks study tools.
* **Proposed Solution (`ScholarGraph`):**
  * **Semantic Signal:** `56,433` abstracts encoded via **SciBERT** (`768-d`) + indexed in **FAISS** (`IndexFlatIP`).
  * **Graph Signal:** **2-Layer Residual GraphSAGE** (`128-d`) over **92,081 nodes** & **103,482 unique citation pairs**.
  * **Agentic Synthesis:** 4-node **LangGraph** workflow + **Google Gemini 3.5 Flash-Lite** + **LangSmith** tracing.
  * **Research Workspace:** Interactive D3 citation graph, peer discussions, Ask-AI drawer, library status tracker, 1-click citations & paper comparison.

| Key Metric | Verified Result |
| :--- | :--- |
| Corpus / Citation Graph | **94,471 Papers** \| **92,081 Graph Nodes** |
| Hybrid MRR Lift ($\alpha = 0.60$) | **`0.4672` (`+100.2%`** vs. SciBERT `0.2334`) |
| Top-20 Retrieval Recall (`Hits@20`) | **`71.00%`** (vs. `44.80%` text-only) |
| Zero-Leakage Link Prediction (`ROC-AUC`) | **`73.79%`** (`Test AP: 67.63%`) |

> **Speaker Notes (45s):** Highlight the punchline numbers on the slide: fusing SciBERT with GraphSAGE doubles Mean Reciprocal Rank over text search alone (`0.2334` → `0.4672`) while delivering `73.79%` zero-leakage link prediction AUC.

---

## SLIDE 4 — Introduction and Problem Statement

### Why Academic Discovery Needs Dual Signals
* **Exponential Paper Growth:** Students and researchers struggle to separate foundational works from surface-level keyword hits.

#### Five Core Limitations of Existing Tools
1. **Vocabulary Mismatch:** BM25/TF-IDF misses semantically equivalent papers using different terminology.
2. **Topological Blindness:** Pure text models ignore citation lineage and co-citation communities.
3. **Popularity Echo Chambers:** Raw citation sorting over-ranks legacy papers (`>100k` cites) over recent innovations.
4. **Rigid Static Ranking:** Users cannot balance conceptual exploration against tight citation clusters.
5. **Fragmented Workflow:** No unified explainability, grounded paper Q&A, peer notes, or instant BibTeX/APA/IEEE formatting.

#### Project Objectives
* Curate a clean multi-decade CS corpus & citation graph with `100%` node feature coverage.
* Fuse **SciBERT + FAISS** semantics with leakage-safe **Residual GraphSAGE** via a live tunable $\alpha$-slider.
* Orchestrate recommendations & explanations using **LangGraph + Gemini** inside a GPU-ready **2-container Docker** app.

> **Speaker Notes (45s):** Emphasize that neither pure text nor pure citations works alone—our platform exposes an interactive $\alpha$-slider so the user controls that trade-off live.

---

## SLIDE 5 — Literature Review & Research Gap

### Evolution of Scientific Retrieval & Graph Learning
| Method / System | Mechanism | Strength | Gap Addressed by ScholarGraph |
| :--- | :--- | :--- | :--- |
| **BM25 / TF-IDF** | Exact lexical term matching | Fast & simple indexing | Fails on synonyms; zero graph context |
| **SciBERT [3] + FAISS [11]** | Scientific Transformer + `IndexFlatIP` | Captures scientific semantics | Ignores citation lineage (`MRR = 0.2334`) |
| **SPECTER [4]** | SciBERT trained on citation triplets | Strong document vectors | Fixed fusion weights; no user $\alpha$ control |
| **GCN [5] / GIN [7]** | Spectral / WL-bounded GNN layers | Structural message passing | Transductive GCN struggles with unseen nodes |
| **GraphSAGE [6] / PinSage [9]** | Inductive neighborhood sampling + margin loss | Scales cleanly to unseen nodes | Lacks natural-language synthesis & study UI |
| **ScholarGraph (Ours)** | **SciBERT + Residual GraphSAGE + LangGraph/Gemini** | **Tunable $\alpha$ fusion, explainable, interactive** | **Unifies dual ML + Agentic Q&A + Citations + Compare** |

#### Research Gaps Bridged
* **Tunable Real-Time Trade-Off** ($\alpha \in [0, 1]$) + **Out-of-Graph Resilience** (`graph_score = sem_score` fallback).
* **Strict Zero-Leakage Validation** separated cleanly from production full-graph inference.

> **Speaker Notes (45s):** Contrast SPECTER (fixed weights) and standard transductive GCN against our inductive Residual GraphSAGE + live tunable $\alpha$ fusion + workspace tools.

---

## SLIDE 6 — Methodology & Architecture (1/2): Corpus & System Design

### End-to-End 6-Layer Pipeline
1. **Data Curation (`pipeline/`):** `94,471` papers (`1829–2026`, Semantic Scholar) → `papers_clean.csv` & `206,964` bidirectional edges.
2. **Feature Coverage (`100%`):** `54,045` abstract SciBERT vectors + `38,036` title fallback SciBERT vectors = **`92,081 x 768-d`** (`0` missing).
3. **FAISS Index:** `56,433` normalized 768-d vectors indexed via `faiss.IndexFlatIP`.
4. **Inductive GNN:** Strict `85% / 5% / 10%` split (`87,960 / 5,174 / 10,348`) training Residual GraphSAGE (`128-d`).
5. **LangGraph Orchestrator:** `IntentAnalyzer` → `SemanticRetriever` → `GraphSAGEFusion` → `ExplainabilityAgent` (+ Gemini & LangSmith).
6. **Workspace UI & SQLite:** All-in-one SPA + `paper_comments` persistence.

![Corpus & Citation Graph Analytics](images/05_dataset_corpus_analytics.png)
*(Insert chart: `docs/figures/05_dataset_corpus_analytics.png` — shows 2000–2025 growth peaking at 8,833 papers in 2020, citation skew median 77, and 85/5/10 split.)*

> **Speaker Notes (50s):** Walk through the left-to-right data flow and point out how we prevented cold-start failures on missing abstracts via title fallback (`100%` node coverage).

---

## SLIDE 7 — Methodology & Architecture (2/2): Dual-Signal Math & LangGraph

### Neural Representations & Fusion Equations
* **SciBERT Mean Pooling (`768-d`):** L2-normalized token average (`MAX_LENGTH = 256`) searched via exact inner product `IndexFlatIP`.
* **2-Layer Residual GraphSAGE (`768 → 256 → 128`):**
  * Layer 1: `SAGEConv(mean)` → `LayerNorm(256)` → `ReLU` → `Dropout(0.2)`
  * Layer 2 + Residual Skip: $\mathbf{z}_v = \text{L2Norm}\big(\mathbf{W}_{\text{proj}}\mathbf{x}_v + \text{SAGEConv}_{256 \to 128}(\mathbf{h}_v^{(1)})\big)$
  * Loss: `MarginRankingLoss(margin = 0.15)`, `AdamW(lr = 0.003, weight_decay = 1e-4)`, `12 epochs`.
* **Dynamic Dual-Signal Score:**
  $$S_{\text{hybrid}}(q, c) = \alpha \cdot S_{\text{semantic}}(q, c) + (1 - \alpha) \cdot S_{\text{graph}}(q, c) + \beta \cdot P_{\text{citation}}(c)$$
  *(Default $\alpha = 0.60$, $\beta = 0.05$; Reading-List mode averages centroids across saved papers.)*

### 4-Stage LangGraph Workflow
![Slide 7: 4-Stage LangGraph Workflow](images/Slide_07_LangGraph_Pipeline.png)

> **Speaker Notes (55s):** Explain the residual skip projection $\mathbf{W}_{\text{proj}}\mathbf{x}_v$ (keeps semantic anchor intact while learning citation structure) and the 4 deterministic LangGraph stages ending with Gemini synthesis.

---

## SLIDE 8 — Implementation: Backend, Collaborative Workspace & Docker

### Decoupled 2-Container GPU Architecture (`docker-compose.yml`)
* **`scholargraph-web` (`nginx:alpine`, Port `8080`):** Serves compressed SPA (`frontend/index.html`, `111 KB`) and reverse-proxies `/api/*` (`120s` timeout) & `/docs` to FastAPI.
* **`scholargraph-api` (`python:3.11-slim` + CUDA `2.11.0+cu128`):** Co-locates FAISS, GraphSAGE, pre-cached SciBERT (`NVIDIA RTX 2050` verified), LangGraph, and persistent SQLite volume (`scholargraph_discussions:/app/db`).

### Production Features Implemented (`11` REST Endpoints)
* **Interactive D3 v7 Citation Subgraph:** 1-hop ego network (`206,964` edges) with drag, zoom & click-to-pivot.
* **Collaborative Academic Suite (`v2.0`):**
  * **Peer Discussions (`SQLite`):** Per-paper Q&A threads, academic role tags & upvote ranking.
  * **Ask-AI Mentor Drawer:** Slide-out multi-turn Gemini chat grounded in hydrated abstracts/authors/venues.
  * **My Research Library (`localStorage`):** `To Read` / `Reading` / `Completed` tags + inline private notes + centroid recommender.
  * **1-Click Citations & Side-by-Side Comparison:** Instant **BibTeX** (`.bib`), **APA (7th)**, **IEEE** + 2-paper AI comparison.

> *(Optional: paste a small screenshot crop from `http://localhost:8080` on the right side of this slide.)*

> **Speaker Notes (50s):** Explain *why* we chose a **2-container architecture** instead of splitting FAISS/PyTorch into extra microservices: keeps sub-15ms zero-copy tensor lookups while cleanly decoupling Nginx web serving and persisting SQLite comments in a Docker volume.

---

## SLIDE 9 — Results and Discussion (1/2): Zero-Leakage Training & Separation

### Leakage-Safe Link Prediction Evaluation
* Strictly withheld `10%` test pairs (`10,348`) and `5%` validation pairs (`5,174`) from GraphSAGE message passing (`train_edge_index` only).
* **Loss Convergence:** Margin loss decreased from **`0.1099` (Epoch 1)** to **`0.0061` (Epoch 12)**.
* **Best Checkpoint (Epoch 11):** Val ROC-AUC **`73.61%`**, Val AP **`68.13%`**.
* **Held-Out Zero-Leakage Test Metrics:**
  * **Test ROC-AUC:** **`73.79%`** \| **Test Average Precision:** **`67.63%`**
  * **Edge Cosine Gap:** Cited **`0.5649`** vs. Non-Cited **`0.3178`** (**`+0.2471`** clear separation).

| ![Training Curves](images/01_graphsage_training_curves.png) | ![Edge Separation](images/02_positive_vs_negative_separation.png) |
| :---: | :---: |
| *`docs/figures/01_graphsage_training_curves.png`* | *`docs/figures/02_positive_vs_negative_separation.png`* |

> **Speaker Notes (50s):** Point to the left chart showing smooth loss drop + ROC-AUC rising from `19.5%` (raw text inversion) to `73.79%`, and the right histogram showing positive cited pairs cleanly shifting right of random pairs.

---

## SLIDE 10 — Results and Discussion (2/2): Benchmarks, Alpha Sweep & Case Study

### 1,000-Query Ranking Benchmark (`100` Candidates/Query)
| Method / Signal | MRR | Hits@5 | Hits@10 | Hits@20 |
| :--- | :---: | :---: | :---: | :---: |
| **Semantic-Only (`α = 1.00`)** | `0.2334` | `29.40%` | `37.10%` | `44.80%` |
| **Hybrid (`α = 0.60`, Default)** | **`0.4672` (`+100.2%`)** | **`53.30%`** | **`58.40%`** | **`71.00%`** |
| **Graph-Only (`α = 0.00`)** | `0.8823` | `95.00%` | `96.90%` | `98.80%` |

### Visual Ablation & Live Case Study (*"How Powerful are Graph Neural Networks?"*, ICLR 2019)
* **Top-3 Ranked Matches (`α = 0.60`):** **#1** *DiffPool* (`0.9958`), **#2** *GraphSAGE* (`0.9942`), **#3** *PinSage / Web-Scale GCN* (`0.9925`).

| ![Ranking Benchmark](images/03_ranking_benchmark_comparison.png) | ![Alpha Sweep](images/04_alpha_sensitivity_sweep.png) | ![Case Study](images/06_case_study_signal_breakdown.png) |
| :---: | :---: | :---: |
| *`03_ranking_benchmark_comparison.png`* | *`04_alpha_sensitivity_sweep.png`* | *`06_case_study_signal_breakdown.png`* |

> **Speaker Notes (55s):** Explain the middle $\alpha$-sweep curve: pure graph ($\alpha=0$) hits `0.8823` MRR on citation prediction but locks into existing clusters, while balanced $\alpha=0.60$ doubles pure text MRR (`+100.2%`) while surfacing diverse conceptual neighbors like DiffPool, GraphSAGE, and Geom-GCN.

---

## SLIDE 11 — Conclusion, Limitations & Future Work

### Key Achievements
* Built a production-ready hybrid recommendation platform across **`94,471` papers** & **`92,081` citation nodes**.
* Achieved **`+100.2%` MRR gain** (`0.4672`), **`71.00%` Hits@20**, and **`73.79%` zero-leakage ROC-AUC**.
* Integrated **LangGraph + Gemini 3.5 Flash-Lite**, SQLite discussions, Ask-AI Q&A, citations, comparison modal, and verified **CUDA Docker deployment** (`RTX 2050`).

### Honest Limitations
* Static pre-collected catalog; `59.74%` (`56,433`) have abstracts while `38,036` nodes use title fallback features.
* Homogeneous paper–paper graph (`83,134` degree-1 leaf nodes); client library stored in browser `localStorage`.

### Future Scope
* Upgrade SciBERT → **SPECTER2** contrastive citation embeddings.
* Extend to **Heterogeneous GNNs (`HGT` / `RGCN`)** adding **Author** and **Venue** nodes.
* Add live **arXiv / Semantic Scholar PDF ingestion** + multi-user authenticated library sync.

> **Speaker Notes (40s):** Summarize contributions clearly and proactively mention heterogeneous graphs (`Author`/`Venue` nodes) and live arXiv ingestion—evaluators appreciate honest limitations paired with realistic extensions.

---

## SLIDE 12 — Thank You (End Slide)

* **Thank You!**
* **Questions & Live Demonstration**
  * **Dockerized Stack (`Nginx` + `CUDA FastAPI`):** `http://localhost:8080` (`docker compose up -d`)
  * **Swagger API Docs (`11` Endpoints):** `http://localhost:8080/docs`
  * **GitHub Repository:** `https://github.com/m4hbuhs/Personalized-Research-Paper-Recommendation`
* **Team:** `[Student 1]`, `[Student 2]`, `[Student 3]`, `[Student 4]` \| **Guide:** `[Faculty Name]`

> **Speaker Notes (10s):** Open the floor for questions and offer to demonstrate the live dashboard (`alpha` slider, Ask AI drawer, citation export, comparison modal, and Docker health logs) at `http://localhost:8080`.

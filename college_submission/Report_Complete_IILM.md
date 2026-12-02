# IILM University B.Tech Major Project Report — Complete Content Package

> **How to use this document:** Every section below follows the exact order and numbering of your **IILM University, Greater Noida (School of Computer Science & Engineering)** Major Project Report template. All metrics, formulas, schemas, API endpoints, software versions, and charts are taken directly from this repository (`ScholarGraph`).
>
> **Items in `[SQUARE BRACKETS]`** require your personal/academic administration details (Roll Numbers, Project ID from the allocation sheet, Supervisor Name/Designation, Plagiarism/AI reports, and UI screenshots).

---

## TITLE PAGE FIELDS (Copy into Template Cover Page)

* **Report Type:** A Major Project Report
* **Project Title:** **ScholarGraph: Personalized Academic Research Paper Recommendation Using Semantic Embeddings, Citation Networks, and Agentic AI**
* **Project ID:** `[Enter Project ID from Allocation Sheet]`
* **Degree:** Bachelor of Technology (`B.Tech`)
* **Session:** `2026-27`
* **Branch:** Computer Science and Engineering
* **Submitted By:**
  * `[Student 1 Full Name]` (`[Roll No]`)
  * `[Student 2 Full Name]` (`[Roll No]`)
  * `[Student 3 Full Name]` (`[Roll No]`)
  * `[Student 4 Full Name]` (`[Roll No]`)
* **Under the Guidance of:** `[Dr./Mr./Ms. Faculty Name]`, `[Designation]`, School of Computer Science and Engineering
* **Institution:** School of Computer Science and Engineering, IILM University, Greater Noida
* **Month, Year:** `[Month, Year — e.g., November 2026 / April 2027]`

---

## CANDIDATE'S DECLARATION (Ready-to-Fill Text)

> We hereby certify that the work presented in the Final End-Term Project Report of the project entitled **“ScholarGraph: Personalized Academic Research Paper Recommendation Using Semantic Embeddings, Citation Networks, and Agentic AI”**, in partial fulfillment of the requirements for the degree of Bachelor of Technology in the School of Computer Science and Engineering, IILM University, Greater Noida, is an original work carried out by us under the supervision of **`[Dr./Mr./Ms. Faculty Name]`**, School of Computer Science and Engineering, IILM University, Greater Noida.
>
> The work presented in this Final End-Term Project Report has not been submitted by us for the award of any other degree or qualification at this or any other institution.
>
> * `[Student 1 Full Name]` (`[Roll No]`)
> * `[Student 2 Full Name]` (`[Roll No]`)
> * `[Student 3 Full Name]` (`[Roll No]`)
> * `[Student 4 Full Name]` (`[Roll No]`)

---

## ABSTRACT

The exponential growth of scientific publications creates severe literature discovery bottlenecks for students and researchers. Traditional academic search tools rely primarily on lexical keyword matching or raw citation counts, causing vocabulary mismatch across domains, ignoring citation community structure, biasing results toward older highly cited papers, and offering opaque rankings without collaborative workflow support. To address these limitations, this project presents **ScholarGraph**, an end-to-end personalized academic paper recommendation and research workspace fusing dense textual semantics with inductive citation graph learning and agentic reasoning.

The offline pipeline curates a corpus of **94,471 unique academic papers** spanning **1829–2026** and constructs a **92,081-node citation network** containing **103,482 unique undirected citation pairs**. Scientific abstracts (`56,433` papers) are encoded into 768-dimensional normalized vectors using **SciBERT** (`allenai/scibert_scivocab_uncased`) and indexed in **FAISS** (`IndexFlatIP`) for sub-second dense semantic retrieval, while remaining graph nodes receive title-based SciBERT fallback embeddings for 100% feature coverage. A **two-layer residual GraphSAGE** neural network (`768 → 256 → 128`) is trained with **Margin Ranking Loss** under a strict zero-leakage **85% / 5% / 10%** edge split to produce 128-dimensional topological embeddings.

At runtime, a four-stage **LangGraph** workflow (`IntentAnalyzerNode` → `SemanticRetrieverNode` → `GraphSAGEFusionNode` → `ExplainabilityAgentNode`) dynamically combines semantic similarity, citation neighborhood proximity via a tunable $\alpha$-slider, and a logarithmic citation prior, enriched with **Google Gemini 3.5 Flash-Lite** literature synthesis and **LangSmith** tracing. Wrapped in a containerized **FastAPI + Nginx** two-service Docker stack with CUDA support, the platform integrates a D3 citation subgraph, SQLite peer discussions, an Ask-AI mentor drawer, reading-status tracking, 1-click BibTeX/APA/IEEE citations, and side-by-side paper comparison. Empirical evaluation over **1,000 held-out queries** demonstrates a **+100.2% relative Mean Reciprocal Rank (MRR) gain** (`0.2334` to `0.4672` at $\alpha = 0.60$, `Hits@20 = 71.00%`) alongside **73.79% Test ROC-AUC** in strict zero-leakage link prediction.

**Keywords:** Academic Paper Recommendation, SciBERT, FAISS, GraphSAGE, Graph Neural Networks, LangGraph, Google Gemini, Citation Network, FastAPI, Docker.

---

## ACKNOWLEDGEMENT

We express our sincere gratitude to **`[Dr./Mr./Ms. Faculty Name]`**, `[Designation]`, School of Computer Science and Engineering, IILM University, Greater Noida, for their continuous guidance, constructive technical feedback, and encouragement throughout the design and implementation of this major project.

We also extend our heartfelt thanks to **`[Dr./Prof. HOD Name]`**, Head of Department, School of Computer Science and Engineering, IILM University, Greater Noida, and all faculty members of the department for providing the academic environment, computing infrastructure, and timely reviews necessary for completing this work. Finally, we acknowledge the collaborative effort of every team member and the support of our families and peers during development and testing.

---

## LIST OF FIGURES

| Figure No. | Figure Title | Source / Placement |
| :--- | :--- | :--- |
| **Figure 4.1** | Six-Layer End-to-End Architecture of ScholarGraph | Section 4.1 (Mermaid / Draw.io Diagram) |
| **Figure 4.2** | Decoupled 2-Container Docker Deployment Topology | Section 4.1 (Mermaid Diagram) |
| **Figure 4.3** | Data Flow Diagram — Level 0 (Context) & Level 1 (Process Flow) | Section 4.2 (Mermaid Diagram) |
| **Figure 4.4** | UML Sequence Diagram for Hybrid Recommendation & Agentic Tracing | Section 4.2 (Mermaid Diagram) |
| **Figure 4.5** | Data Store & SQLite `paper_comments` Entity-Relationship Schema | Section 4.3 (Mermaid ER Diagram) |
| **Figure 6.1** | ScholarGraph Unified Dashboard, $\alpha$-Slider & Live Results View | Section 6.3 (`[Take UI Screenshot]`) |
| **Figure 6.2** | Interactive 1-Hop D3 Force-Directed Citation Subgraph Explorer | Section 6.3 (`[Take UI Screenshot]`) |
| **Figure 6.3** | "Ask AI About This Paper" Gemini Mentor Drawer & Peer Comments | Section 6.3 (`[Take UI Screenshot]`) |
| **Figure 6.4** | My Research Library Tracker, Private Notes & 1-Click Citation Modal | Section 6.3 (`[Take UI Screenshot]`) |
| **Figure 6.5** | Side-by-Side Paper Comparison Modal with AI Synthesis | Section 6.3 (`[Take UI Screenshot]`) |
| **Figure 7.1** | Corpus Temporal Growth, Citation Impact Skew & 85/5/10 Edge Split | Section 7.3 (`docs/figures/05_dataset_corpus_analytics.png`) |
| **Figure 7.2** | GraphSAGE Inductive Training Loss, ROC-AUC & AP Convergence | Section 7.3 (`docs/figures/01_graphsage_training_curves.png`) |
| **Figure 7.3** | Zero-Leakage Positive vs. Negative Citation Edge Discrimination | Section 7.3 (`docs/figures/02_positive_vs_negative_separation.png`) |
| **Figure 7.4** | Comparative Retrieval Ranking Benchmark (MRR & Hits@K) | Section 7.3 (`docs/figures/03_ranking_benchmark_comparison.png`) |
| **Figure 7.5** | Hyperparameter Sensitivity Sweep Across Fusion Weight $\alpha \in [0, 1]$ | Section 7.3 (`docs/figures/04_alpha_sensitivity_sweep.png`) |
| **Figure 7.6** | Qualitative Case Study Signal Breakdown (*"How Powerful are Graph Neural Networks?"*) | Section 7.3 (`docs/figures/06_case_study_signal_breakdown.png`) |

---

## LIST OF TABLES

| Table No. | Table Title | Section |
| :--- | :--- | :--- |
| **Table 2.1** | Comparative Analysis of Existing Academic Retrieval & GNN Approaches | Section 2.2 |
| **Table 3.1** | Functional Requirements Specification (FR-01 to FR-10) | Section 3.3 |
| **Table 3.2** | Non-Functional Requirements Specification (NFR-01 to NFR-06) | Section 3.4 |
| **Table 4.1** | Processed Corpus, FAISS Index & Graph Artifact Inventory | Section 4.3 |
| **Table 4.2** | SQLite `paper_comments` Table Schema Specification | Section 4.3 |
| **Table 4.3** | Client-Side Browser `localStorage` State Keys | Section 4.3 |
| **Table 5.1** | Offline Data Engineering & Training Hyperparameter Summary | Section 5.2 |
| **Table 5.2** | Software Stack, Verified Library Versions & Hardware Environment | Section 5.3 |
| **Table 6.1** | Backend FastAPI REST API Endpoint Reference (11 Endpoints) | Section 6.2 |
| **Table 7.1** | System Integration & Functional Verification Test Cases (TC-01 to TC-10) | Section 7.2 |
| **Table 7.2** | Curated Corpus & Citation Network Quantitative Statistics | Section 7.4 |
| **Table 7.3** | GraphSAGE Epoch-by-Epoch Training & Validation Metrics (Epochs 1–12) | Section 7.4 |
| **Table 7.4** | 1,000-Query Comparative Retrieval Benchmark (Semantic vs. Graph vs. Hybrid) | Section 7.4 |
| **Table 7.5** | Hybrid Weight Sensitivity Sweep Results ($\alpha = 0.00$ to $1.00$) | Section 7.4 |
| **Table 7.6** | Live Top-5 Recommendations for Seed Paper *"How Powerful are Graph Neural Networks?"* | Section 7.4 |

---

## LIST OF ABBREVIATIONS

| Abbreviation | Full Form |
| :--- | :--- |
| **AI** | Artificial Intelligence |
| **AP** | Average Precision |
| **APA** | American Psychological Association |
| **API** | Application Programming Interface |
| **BERT** | Bidirectional Encoder Representations from Transformers |
| **CRUD** | Create, Read, Update, Delete |
| **CUDA** | Compute Unified Device Architecture |
| **DFD** | Data Flow Diagram |
| **ER** | Entity-Relationship |
| **FAISS** | Facebook AI Similarity Search |
| **GAT** | Graph Attention Network |
| **GCN** | Graph Convolutional Network |
| **GIN** | Graph Isomorphism Network |
| **GNN** | Graph Neural Network |
| **GraphSAGE** | Graph Sample and Aggregate |
| **HTTP / HTTPS** | Hypertext Transfer Protocol / Secure |
| **IEEE** | Institute of Electrical and Electronics Engineers |
| **JSON** | JavaScript Object Notation |
| **LLM** | Large Language Model |
| **ML** | Machine Learning |
| **MRR** | Mean Reciprocal Rank |
| **NLP** | Natural Language Processing |
| **REST** | Representational State Transfer |
| **ROC-AUC** | Receiver Operating Characteristic – Area Under Curve |
| **SciBERT** | Scientific Bidirectional Encoder Representations from Transformers |
| **SPA** | Single-Page Application |
| **SQL** | Structured Query Language |
| **TF-IDF** | Term Frequency–Inverse Document Frequency |
| **UI / UX** | User Interface / User Experience |
| **UML** | Unified Modeling Language |
| **VRAM** | Video Random Access Memory |
| **WPR** | Weekly Progress Report |

---

## CHAPTER 1: INTRODUCTION

### 1.1 Background and Context
Modern academic research produces thousands of new preprints and peer-reviewed publications every week across machine learning, data mining, and computer science venues. Undergraduate students starting their major projects, graduate researchers conducting systematic literature surveys, and faculty reviewers must rapidly locate conceptually aligned papers, understand intellectual lineage (foundational versus recent papers), and synthesize takeaways across dense abstracts.

However, traditional scholarly portals primarily operate as lexical lookup tables or raw citation-sorted feeds. A publication's relevance in science is inherently **dual-natured**: it depends both on its **conceptual text content** (problem formulation, architecture, terminology in the title and abstract) and its **structural position within the academic citation graph** (which prior foundational works it extends and which newer papers co-cite it). Combining pre-trained scientific language transformers (**SciBERT**) with inductive Graph Neural Networks (**GraphSAGE**), vector indexing (**FAISS**), and **LangGraph + LLM agentic orchestration** enables an intelligent discovery platform that understands both text meaning and scholarly community structure.

### 1.2 Problem Statement
Conventional literature discovery tools exhibit five recurring limitations for students and researchers:
1. **Vocabulary Mismatch:** Keyword/BM25 engines fail to retrieve conceptually equivalent papers when authors use differing terminology (e.g., *"message passing neural networks"* vs. *"neighborhood aggregation over graphs"*).
2. **Topological Blindness:** Pure text embedding search misses citation lineage, frequently ranking superficial keyword matches higher than canonical foundational papers or closely coupled co-cited follow-ups.
3. **Popularity Echo Chambers:** Ranking purely by citation count buries recent innovative papers (`< 50` citations) beneath older seminal surveys (`> 100,000` citations).
4. **Rigid One-Size-Fits-All Ranking:** Users cannot dynamically tune the exploration–exploitation balance between semantic novelty ($\alpha \to 1$) and established citation neighborhoods ($\alpha \to 0$) or generate multi-paper profile recommendations from an active reading list.
5. **Explainability & Research Workflow Fragmentation:** Existing recommendation tools return unannotated titles without score attribution, interactive citation neighborhoods, paper-specific Q&A tutoring, peer discussions, citation exports, or side-by-side comparison utilities.

### 1.3 Aim and Objectives
The overarching aim of this project is to design, train, evaluate, and deploy **ScholarGraph**, a dual-signal hybrid academic paper recommendation system with agentic AI synthesis and collaborative research tools. Its measurable objectives are:
1. **Curate a Large-Scale Academic Corpus & Graph:** Ingest, deduplicate, and sanitize a multi-decade computer science corpus (`94,471` papers) with an aligned citation network (`92,081` nodes, `103,482` unique undirected pairs) and 100% node feature coverage.
2. **Build Dual Semantic & Inductive Graph Representations:** Generate 768-d SciBERT abstract vectors indexed in FAISS (`IndexFlatIP`) for `56,433` papers alongside 128-d residual GraphSAGE embeddings trained under a strict zero-leakage edge split (`85%` train / `5%` validation / `10%` test).
3. **Implement Dynamic Agentic Hybrid Fusion:** Build a 4-stage LangGraph `StateGraph` orchestrator fusing semantic similarity, GraphSAGE cosine proximity (controlled via an adjustable $\alpha \in [0, 1]$ weight), and a logarithmic citation prior, enhanced by Google Gemini literature synthesis and LangSmith observability.
4. **Deliver an All-in-One Researcher Workspace:** Engineer a web interface featuring free-text/seed search, D3 1-hop citation subgraphs, persistent SQLite peer discussions, an Ask-AI mentor drawer, reading status tracking with private notes, 1-click BibTeX/APA/IEEE export, and side-by-side comparison.
5. **Verify Performance & Containerized Deployment:** Empirically validate MRR, Hits@K, and zero-leakage ROC-AUC benchmarks and containerize the platform as a decoupled 2-container Docker stack (Nginx + CUDA FastAPI).

### 1.4 Scope and Significance
* **Intended Users:** B.Tech/M.Tech students conducting literature surveys, academic researchers exploring adjacent fields, and faculty mentors guiding reading sequences.
* **Domain Boundaries:** Built over a pre-processed offline catalog of `94,471` papers (`1829–2026`) sourced via the Semantic Scholar Graph API, served with real-time neural query encoding (SciBERT), exact inner-product FAISS vector retrieval, precomputed GraphSAGE structural embeddings, and live Gemini LLM inference (with non-blocking fallback if external LLM keys are absent).
* **Significance:** Demonstrates how combining domain NLP embeddings (`SciBERT`) with inductive GNNs (`GraphSAGE`) delivers a **+100.2% relative MRR improvement** over semantic-only search while transforming static recommendation lists into an interactive, reproducible academic workspace.

### 1.5 Organization of the Report
* **Chapter 2 (Literature Review):** Surveys transformers for scientific text, Graph Neural Networks for link prediction/recommendation, vector similarity indexing, and identifies existing gaps.
* **Chapter 3 (System Analysis and Requirements):** Contrasts existing tools against the proposed system, enumerates functional/non-functional requirements, and establishes feasibility.
* **Chapter 4 (System Design and Architecture):** Presents six-layer architecture diagrams, DFD Level 0/1, sequence diagrams, database schemas, and UI design.
* **Chapter 5 (Methodology and Proposed Approach):** Formalizes mathematical equations, training objectives, agentic routing, and verified tool versions.
* **Chapter 6 (Implementation):** Details module responsibilities, all 11 REST API endpoints, out-of-graph fallbacks, Dockerization, and UI screenshot references.
* **Chapter 7 (Testing, Results and Discussion):** Documents integration test cases, dataset distributions, training curves, comparative benchmarks, $\alpha$-sweep ablations, and live case study results.
* **Chapter 8 (Conclusion and Future Scope):** Summarizes contributions, states honest limitations, and outlines concrete future extensions.

---

## CHAPTER 2: LITERATURE REVIEW

### 2.1 Review of Existing Work
Research paper recommendation draws from four foundational research streams:

1. **Scientific Language Transformers (`Transformer`, `BERT`, `SciBERT`, `SPECTER`):**
   Vaswani et al. [1] introduced the self-attention Transformer architecture, enabling parallel contextual token modeling. Devlin et al. [2] built BERT using masked language modeling on general web/book corpora. Recognizing domain vocabulary divergence in scientific prose, Beltagy et al. [3] pre-trained **SciBERT** (`scibert_scivocab_uncased`) directly on `1.14M` full-text Semantic Scholar papers (`3.17B` tokens), achieving superior scientific NLP representation. To inject citation signals directly into document encoders, Cohan et al. [4] introduced **SPECTER**, fine-tuning SciBERT with triplet margin loss on citation pairs.
2. **Graph Neural Networks (`GCN`, `GraphSAGE`, `GAT`, `GIN`):**
   Kipf and Welling [5] formulated Graph Convolutional Networks (GCN) using localized first-order spectral approximations, though full-graph Laplacian normalization limits inductive generalization to unseen nodes. Hamilton et al. [6] solved transductive bottlenecks with **GraphSAGE**, introducing learnable neighborhood aggregation functions (`MEAN`, `LSTM`, `Pooling`) capable of generating inductive node embeddings from local node features and sampled neighborhoods. Velickovic et al. [8] introduced Graph Attention Networks (GAT) assigning learned importance weights across neighbors, while Xu et al. [7] proved mathematically in **GIN** (*"How Powerful are Graph Neural Networks?"*) that injective sum aggregators achieve maximal discriminative power bounded by the 1-Weisfeiler-Lehman test.
3. **Graph-Based & Vector Recommender Systems (`PinSage`, `LightGCN`, `FAISS`, `Semantic Scholar`):**
   Ying et al. [9] deployed **PinSage**, proving that GraphSAGE-style neighborhood convolutions scaled to billions of items outperform content-only recommenders when optimized with margin ranking loss. He et al. [10] showed in **LightGCN** that linear neighborhood propagation without heavy nonlinear transforms boosts collaborative recommendation accuracy. At serving time, Johnson et al. [11] developed **FAISS** (`IndexFlatIP`), enabling millisecond inner-product exact vector search across high-dimensional embeddings. Ammar et al. [12] described the heterogeneous **Semantic Scholar Literature Graph** organizing hundreds of millions of papers and citations via automated NLP extraction.
4. **Agentic Orchestration & Interactive Literature Tools:**
   Emerging LLM workflows replace single-prompt calls with stateful directed graphs such as **LangGraph** (`StateGraph`) paired with **LangSmith** telemetry, allowing deterministic vector/GNN retrieval nodes to precede grounded natural-language explanation and Q&A synthesis.

### 2.2 Comparative Analysis

| Approach / System | Core Signal Used | Inductive Unseen Handling | Latency Profile | Explainability & Academic Workflow | Key Limitation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Lexical Search (BM25 / TF-IDF)** | Exact token frequency overlap | Yes (instant indexing) | `< 10 ms` | Matched keywords only | Fails on paraphrasing & synonyms; blind to citation communities |
| **SciBERT + FAISS (`α = 1.0`)** [3], [11] | 768-d dense scientific abstract semantics | Yes (forward pass) | Sub-15 ms search | Cosine similarity score | Ignores citation lineage (`MRR = 0.2334` on held-out links) |
| **SPECTER** [4] | SciBERT fine-tuned on citation triplets | Yes | Fast vector lookup | Single fused embedding | Fixed internal weighting; user cannot adjust text vs. citation balance |
| **Standard GCN** [5] | Fixed spectral adjacency + features | No (transductive) | Retraining required | Latent scores | Cannot cleanly handle growing citation graphs without re-computing Laplacian |
| **PinSage / LightGCN** [9], [10] | Neighborhood graph propagation | Yes (PinSage) / No (LightGCN) | Precomputed lookup | Graph proximity only | Pure collaborative graphs suffer cold-start for newly indexed papers |
| **ScholarGraph (Proposed)** | **768-d SciBERT + 128-d Residual GraphSAGE + Log Citation Prior + LangGraph/Gemini** | **Yes (dual inductive + content fallback)** | **Sub-second interactive** | **Per-paper rationales, D3 graph, Ask AI, Discussions, Citations, Compare** | Pre-collected static catalog (live ingestion left as future work) |

*Table 2.1: Comparative Analysis of Existing Academic Retrieval & GNN Approaches.*

### 2.3 Research / Implementation Gap
From Table 2.1, three clear gaps motivate ScholarGraph:
1. **Static vs. Tunable Dual-Signal Control:** Pretrained contrastive models (e.g., SPECTER) fuse text and citation affinity inside opaque weights; researchers cannot interactively shift focus between conceptual similarity ($\alpha \to 1$) and tight citation clusters ($\alpha \to 0$) during a live session.
2. **Evaluation Transparency & Cold-Start Resilience:** Many academic GNN prototypes either leak test edges into message passing or crash on out-of-graph papers lacking abstracts. Production-grade student tools require strict zero-leakage validation alongside automatic title/content fallbacks.
3. **Disconnected Discovery & Study Workflows:** Even accurate academic recommenders leave researchers copying abstracts manually into external chatbots, formatting BibTeX by hand, and losing study notes across browser tabs. Integrating recommendation directly with citation generation, peer discussion threads, status tracking, and paper-grounded Gemini Q&A bridges this practical gap.

---

## CHAPTER 3: SYSTEM ANALYSIS AND REQUIREMENTS

### 3.1 Existing System
Students currently piece together fragmented workflows across keyword search engines (Google Scholar, Semantic Scholar web portals), reference managers (Zotero, Mendeley), and standalone general-purpose chatbots. These separate systems suffer from:
* Keyword-bound discovery that misses conceptual neighbors phrased differently;
* Zero interactive tuning between semantic topic similarity and citation-community coupling;
* No unified interface pairing a visual 1-hop citation graph, collaborative peer Q&A notes, instant BibTeX/APA/IEEE formatting, and paper-grounded LLM explanations.

### 3.2 Proposed System
**ScholarGraph** consolidates neural retrieval, graph machine learning, agentic LLM reasoning, and scholarly productivity utilities into a single cohesive platform:
* **Dual-Signal Recommendation Core:** Fuses SciBERT 768-d dense vector search (`FAISS IndexFlatIP` over `56,433` abstracts) with 128-d residual GraphSAGE embeddings (`92,081` nodes) controlled in real time via an interactive $\alpha$-slider (`default α = 0.60`).
* **3 Search Intents via LangGraph:** Automatically classifies requests into **Direct Seed Exploration**, **Free-Text Topic Search** (using top-10 candidate graph centroids), or **Personalized Reading-List Centroid Profiling**.
* **Integrated Student & Research Productivity:** Includes D3 force-directed subgraph visualization, SQLite-backed peer comment threads with upvotes, an "Ask AI About This Paper" Gemini drawer, Kanban-style reading status tracking (`To Read` / `Reading` / `Completed`) + private notes, 1-click BibTeX/APA/IEEE exports, and a Side-by-Side Comparison modal.
* **Resilient Engineering:** Features automatic out-of-graph semantic fallback (`fallback_applied`), deterministic rationale fallback if Gemini API quotas expire, and a containerized 2-service Docker Compose setup.

### 3.3 Functional Requirements

| ID | Requirement | Description |
| :--- | :--- | :--- |
| **FR-01** | Autocomplete Paper Search | Live title/ID search (`GET /api/search?q=...`) returning paper IDs, titles, years, citations, and graph presence indicators. |
| **FR-02** | Hybrid Dual-Signal Recommendation | Generate Top-K ranked recommendations (`POST /api/recommend`) from a free-text query, seed paper ID, or saved reading list using tunable $\alpha \in [0, 1]$. |
| **FR-03** | Reading List Personalization | Compute dual centroids (SciBERT mean vector + GraphSAGE mean vector) across saved papers (`POST /api/user/reading-list/recommend`), excluding already-saved papers. |
| **FR-04** | LangGraph Trace & Gemini Advisor | Expose a 4-stage execution trace (`IntentAnalyzer`, `SemanticRetriever`, `GraphSAGEFusion`, `ExplainabilityAgent`) plus synthesized reading guidance. |
| **FR-05** | Interactive D3 Citation Subgraph | Render an interactive 1-hop ego network (`GET /api/graph/subgraph/{paper_id}`) supporting zoom, node drag, and click-to-pivot search. |
| **FR-06** | Paper Discussion & Peer Comments | Persist and retrieve paper-specific comments (`GET/POST /api/paper/{paper_id}/comments`) with author roles and upvote counters (`POST /api/comments/{id}/upvote`). |
| **FR-07** | Ask AI Paper Mentor Drawer | Slide-out multi-turn Gemini chat (`POST /api/paper/ask-ai`) grounded in hydrated title, authors, venue, year, and abstract. |
| **FR-08** | Reading Status Tracker & Private Notes | Client-side library tracker filtering papers by `To Read`, `Reading`, `Completed` alongside private inline bullet notes in `localStorage`. |
| **FR-09** | 1-Click Citation Generator | Generate and copy **BibTeX**, **APA (7th)**, and **IEEE** formatted citations (plus `.bib` file download) using parsed catalog authors and venues. |
| **FR-10** | Side-by-Side Paper Comparison | Compare 2 selected papers across metrics, citations, and abstracts with optional Gemini comparison (`POST /api/papers/compare-ai`). |

*Table 3.1: Functional Requirements Specification.*

### 3.4 Non-Functional Requirements

| ID | Category | Specification |
| :--- | :--- | :--- |
| **NFR-01** | Retrieval Latency | Startup pre-loads FAISS, metadata, and graph arrays in ~6.3 seconds (`scholargraph-api` log verified); vector search retrieves Top-60 candidates in milliseconds. |
| **NFR-02** | Strict JSON Safety | NaN/Inf metadata values (e.g., missing years/venues/abstracts) and NumPy scalars are explicitly sanitized in `_clean_paper_dict` to prevent serialization crashes. |
| **NFR-03** | Graceful Fault Tolerance | Out-of-graph papers fall back to `graph_score = semantic_score`; missing/throttled Gemini keys fall back cleanly through `gemini-3.5-flash-lite` → `gemini-2.5-flash` → `gemini-3.8-flash` → catalog summary. |
| **NFR-04** | Data Persistence | SQLite comment threads survive container restarts via named Docker volume (`scholargraph_discussions:/app/db`); client notes/themes persist in browser `localStorage`. |
| **NFR-05** | Containerized Portability | Decoupled Nginx (`nginx:alpine`) + Python 3.11 CUDA FastAPI containers deploy uniformly via a single `docker compose up` command. |
| **NFR-06** | Security & Hygiene | Secret API keys reside solely in untracked `.env` (`.gitignore` + `.dockerignore`), while `.dockerignore` excludes ~900 MB of offline raw artifacts from container builds. |

*Table 3.2: Non-Functional Requirements Specification.*

### 3.5 Feasibility Study
* **Technical Feasibility:** Verified directly on consumer hardware (`NVIDIA GeForce RTX 2050`, `4096 MiB` VRAM, `12,064 MB` system RAM). SciBERT inference (`~440 MB` weights), FAISS CPU `IndexFlatIP` (`165.33 MB`), `graph_embeddings.npy` (`44.96 MB`), and `papers_clean.csv` (`154.37 MB`) operate comfortably within standard laptop memory constraints, both natively and inside Docker GPU containers (`torch 2.11.0+cu128`).
* **Operational Feasibility:** Requires zero complex database administration—SQLite runs embedded in-process (`backend/discussions_db.py`), pre-computed indices remove cold-start training delays during live use, and Nginx serves the static SPA directly over port `8080`.
* **Economic Feasibility:** Built entirely atop open-source libraries (`PyTorch`, `PyTorch Geometric`, `Hugging Face Transformers`, `FAISS`, `FastAPI`, `LangGraph`, `D3.js`, `Chart.js`, `Nginx`) with generous free/student API tiers for Google Gemini and LangSmith tracing.

---

## CHAPTER 4: SYSTEM DESIGN AND ARCHITECTURE

### 4.1 System Architecture
ScholarGraph is architected into **six decoupled logical layers** connecting offline representation learning with real-time agentic serving, packaged in production as a **two-container Docker stack**.

![Figure 4.1: Six-Layer End-to-End Architecture of ScholarGraph](images/Fig_4_1_System_Architecture.png)
*Figure 4.1: Six-Layer End-to-End Architecture of ScholarGraph.*

#### Containerized Deployment Architecture (2-Container Stack)
Rather than splitting FAISS and PyTorch across redundant network hops (which would duplicate large ML dependencies and add serialization overhead over 768-d/128-d arrays), Docker Compose (`docker-compose.yml`) separates **static web gateway routing** from the **co-located ML inference engine**:

![Figure 4.2: Decoupled 2-Container Docker Deployment Topology](images/Fig_4_2_Docker_Architecture.png)
*Figure 4.2: Decoupled 2-Container Docker Deployment Topology (`scholargraph-web` + `scholargraph-api`).*

### 4.2 Workflow / UML / DFD / ER Diagrams

#### Data Flow Diagram (DFD Level 0 & Level 1)
![Figure 4.3: Level 1 Data Flow Diagram](images/Fig_4_3_DFD_Level_1.png)
*Figure 4.3: Level 1 Data Flow Diagram illustrating search, fusion, AI synthesis, and persistence flows.*

#### Runtime Recommendation Sequence Diagram
![Figure 4.4: Sequence Diagram of Agentic Recommendation Execution](images/Fig_4_4_Sequence_Diagram.png)
*Figure 4.4: Sequence Diagram of Agentic Recommendation Execution.*

### 4.3 Database and Interface Design

#### File-Based Vector, Catalog, and Graph Store
| Artifact Path | Format | Runtime Dimensions / Size | Role in System |
| :--- | :--- | :--- | :--- |
| `data/processed/papers_clean.csv` | CSV | `94,471` rows (`154.37 MB`) | Canonical metadata (`paperId`, `title`, `abstract`, `authors`, `year`, `venue`, `citationCount`) |
| `data/processed/faiss/scibert.index` | FAISS Binary | `56,433 x 768` float32 (`165.33 MB`) | Exact cosine similarity index (`IndexFlatIP` on L2-normalized vectors) |
| `data/processed/faiss/paper_id_mapping.json` | JSON Array | `56,433` IDs (`2.37 MB`) | Positional map from FAISS integer index → `paperId` |
| `data/processed/graph/graph_embeddings.npy` | NumPy Binary | `92,081 x 128` float32 (`44.96 MB`) | Precomputed 2-layer residual GraphSAGE node embeddings |
| `data/processed/graph/node_mapping.csv` | CSV | `92,081` rows (`4.20 MB`) | Bijective mapping between `paperId` and integer `node_id` (`0..92080`) |
| `data/processed/graph/edges_index.csv` | CSV | `206,964` directed edges (`2.27 MB`) | Citation network edge list used during GNN training and D3 1-hop subgraph queries |

*Table 4.1: Processed Corpus, FAISS Index & Graph Artifact Inventory.*

#### Relational Database Schema (`SQLite` — `backend/discussions_db.py`)
Peer discussions persist in SQLite (`data/processed/discussions.db` locally, or `/app/db/discussions.db` via `DISCUSSIONS_DB_PATH` in Docker):

| Column Name | SQL Type | Constraints | Purpose |
| :--- | :--- | :--- | :--- |
| `id` | `INTEGER` | `PRIMARY KEY AUTOINCREMENT` | Unique comment identifier |
| `paper_id` | `TEXT` | `NOT NULL` (Indexed: `idx_comments_paper_id`) | Semantic Scholar paper ID |
| `author_name` | `TEXT` | `NOT NULL` (max 50 chars) | Student / researcher display name |
| `author_role` | `TEXT` | `NOT NULL DEFAULT 'Researcher'` (max 40 chars) | Academic role badge (e.g., `CS Undergraduate`, `Faculty Reviewer`) |
| `content` | `TEXT` | `NOT NULL` (max 1,200 chars) | Comment / insight / study note text |
| `upvotes` | `INTEGER` | `NOT NULL DEFAULT 0` | Helpfulness upvote counter |
| `created_at` | `TEXT` | `NOT NULL` | UTC ISO-8601 timestamp |

*Table 4.2: SQLite `paper_comments` Table Schema Specification.*

#### Entity-Relationship Diagram
![Figure 4.5: Logical Data & Relational Entity-Relationship Schema](images/Fig_4_5_ER_Diagram.png)
*Figure 4.5: Logical Data & Relational Entity-Relationship Schema.*

#### Client-Side Interface State (`frontend/index.html` via `localStorage`)
| Storage Key | Structure | Purpose |
| :--- | :--- | :--- |
| `scholar_reading_list` | JSON Array of `{ paperId, title, year, citationCount, venue, authors, abstract, status, note }` | Persists saved library items, status (`to_read` \| `reading` \| `completed`), and private notes |
| `scholar_theme` | `'light'` \| `'dark'` | Preserves user Light/Dark glassmorphic theme choice |
| `scholar_user_name` | String | Remembers last commenter display name for peer discussion threads |

*Table 4.3: Client-Side Browser `localStorage` State Keys.*

---

## CHAPTER 5: METHODOLOGY AND PROPOSED APPROACH

### 5.1 Overall Methodology
The engineering workflow spans two coordinated stages:

1. **Offline Data Preparation & Representation Learning (`pipeline/`):**
   * **Step 1 (`dataset_collector.py`, `expanddataset.py`):** Harvest multi-domain computer science papers via the Semantic Scholar API and sanitize `94,471` unique catalog records (`papers_clean.csv`).
   * **Step 2 (`embedding.py`):** Encode all `56,433` papers possessing non-empty abstracts using `allenai/scibert_scivocab_uncased` (`BATCH_SIZE = 4`, `MAX_LENGTH = 256`) and apply L2 normalization.
   * **Step 3 (`build_faiss.py`):** Construct exact inner-product FAISS index `IndexFlatIP` (`56,433 x 768`, `scibert.index`) paired with positional ID list (`paper_id_mapping.json`).
   * **Step 4 (`preparegraph.py`, `generate_graph_fallback_embeddings.py`, `build_graph.py`):** Align `92,081` graph nodes with SciBERT abstract embeddings (`54,045` nodes, `58.69%`), generate title fallback SciBERT embeddings (`MAX_LENGTH = 128`) for the remaining `38,036` nodes without abstracts, and merge into `node_features.npy` (`92,081 x 768`, `100.0%` coverage, `0` missing nodes).
   * **Step 5 (`train_graphsage.py`):** Split the `103,482` deduplicated undirected citation pairs strictly into **Train (85% = 87,960)**, **Validation (5% = 5,174)**, and **Test (10% = 10,348)** (`edge_splits.pt`), train a 2-layer residual GraphSAGE model on `train_edge_index` only (`175,920` directed edges), select the best validation checkpoint (Epoch 11), verify zero-leakage test metrics, and export final 128-d inference vectors (`graph_embeddings.npy`) across the full bidirectional graph (`206,964` directed edges).
   * **Step 6 (`evaluate_recommendation.py`, `generate_presentation_charts.py`):** Run 1,000-query ranking benchmarks (1 true held-out edge vs. 99 non-cited negatives), perform $\alpha \in [0, 1]$ sensitivity sweeps, and export high-DPI Matplotlib figures.

2. **Online Agentic Serving (`backend/` + `frontend/`):**
   * On server startup, FastAPI (`backend/app.py`) loads FAISS, catalog metadata, GraphSAGE embeddings, SciBERT (`cuda` if available), SQLite `DiscussionStore`, and compiles the 4-node LangGraph `StateGraph`. User requests pass through Nginx (`port 8080`) or directly to Uvicorn (`port 8000`) and return hydrated recommendations, rationales, and Gemini insights.

### 5.2 Algorithms / Models / Techniques

#### Algorithm 1: SciBERT Semantic Representation & Exact Inner-Product Retrieval
Given token sequence $\mathbf{w} = (w_1, \dots, w_L)$ ($L \le 256$) with binary attention mask $m_i \in \{0, 1\}$, token states $\mathbf{H} = \text{SciBERT}(\mathbf{w}) \in \mathbb{R}^{L \times 768}$ are aggregated via masked mean pooling and unit-normalized:
$$\vec{e} = \frac{\sum_{i=1}^{L} m_i \mathbf{H}_i}{\max(\sum_{i=1}^{L} m_i, \; 10^{-9})}, \qquad \hat{e} = \frac{\vec{e}}{\|\vec{e}\|_2} \in \mathbb{R}^{768}$$
Because vectors satisfy $\|\hat{e}\|_2 = 1$, exact inner product inside `faiss.IndexFlatIP` yields cosine similarity:
$$S_{\text{semantic}}(q, c) = \langle \hat{e}_q, \hat{e}_c \rangle \in [-1, 1]$$

#### Algorithm 2: Two-Layer Residual GraphSAGE Architecture (`pipeline/train_graphsage.py`)
Given L2-normalized initial node features $\mathbf{x}_v \in \mathbb{R}^{768}$ and neighborhood $\mathcal{N}(v)$:
1. **Layer 1 (Mean Neighborhood Aggregation + Normalization + Regularization):**
   $$\mathbf{h}_v^{(1)} = \text{Dropout}_{0.2}\Big(\text{ReLU}\big(\text{LayerNorm}(\text{SAGEConv}_{768 \to 256}(\mathbf{x}_v, \mathcal{N}(v)))\big)\Big)$$
2. **Layer 2 + Linear Residual Skip Projection:**
   $$\tilde{\mathbf{z}}_v = \mathbf{W}_{\text{proj}}\mathbf{x}_v + \text{SAGEConv}_{256 \to 128}(\mathbf{h}_v^{(1)}, \mathcal{N}(v)), \qquad \mathbf{z}_v = \frac{\tilde{\mathbf{z}}_v}{\|\tilde{\mathbf{z}}_v\|_2} \in \mathbb{R}^{128}$$
3. **Training Objective (Margin Ranking Loss, margin $\gamma = 0.15$):**
   $$\mathcal{L} = \frac{1}{|\mathcal{E}_{\text{train}}|} \sum_{(u, v) \in \mathcal{E}_{\text{train}}} \max\big(0, \; 0.15 - \mathbf{z}_u^\top \mathbf{z}_v + \mathbf{z}_u^\top \mathbf{z}_{v_{\text{neg}}}\big)$$

| Parameter / Setting | Configured Value | Source File |
| :--- | :--- | :--- |
| SciBERT Model Checkpoint | `allenai/scibert_scivocab_uncased` (`768-d`) | `pipeline/embedding.py`, `backend/hybrid_recommender.py` |
| Max Sequence Length | `256` (abstracts) / `128` (title fallback) | `pipeline/embedding.py`, `pipeline/generate_graph_fallback_embeddings.py` |
| GraphSAGE Hidden → Output Dim | `768 → 256 → 128` (`aggr="mean"`, residual `Linear`) | `pipeline/train_graphsage.py` |
| Dropout / Normalization | `Dropout(0.2)`, `LayerNorm(256)`, L2 output norm | `pipeline/train_graphsage.py` |
| Optimizer & Learning Rate | `AdamW` (`lr = 0.003`, `weight_decay = 1e-4`), `12 epochs` | `pipeline/train_graphsage.py` |
| Loss Function & Seed | `MarginRankingLoss(margin = 0.15)`, fixed seed `42` | `pipeline/train_graphsage.py` |
| Leakage-Safe Edge Split | `85%` Train (`87,960`), `5%` Val (`5,174`), `10%` Test (`10,348`) | `pipeline/train_graphsage.py` |
| Runtime Candidate Pool & Priors | `candidate_pool_size = 60`, `default alpha = 0.60`, `beta = 0.05` | `backend/app.py`, `backend/hybrid_recommender.py` |

*Table 5.1: Offline Data Engineering & Training Hyperparameter Summary.*

#### Algorithm 3: Dynamic Dual-Signal Fusion & Centroid Querying
For query/seed $q$ and candidate $c$:
* **Normalized Graph Affinity Score:** $S_{\text{graph}}(q, c) = \text{clip}\!\left(\frac{1 + \mathbf{z}_q^\top \mathbf{z}_c}{2}, 0, 1\right)$ if $c$ is present in the graph; otherwise graceful fallback $S_{\text{graph}}(q, c) = S_{\text{semantic}}(q, c)$ (`fallback_applied = True`).
* **Logarithmic Citation Impact Prior:** $P_{\text{citation}}(c) = \frac{\log(1 + \text{citationCount}_c)}{\log(1 + \text{max\_citations})}$ with $\beta = 0.05$.
* **Final Hybrid Score:**
  $$S_{\text{hybrid}}(q, c) = \alpha \cdot S_{\text{semantic}}(q, c) + (1 - \alpha) \cdot S_{\text{graph}}(q, c) + \beta \cdot P_{\text{citation}}(c)$$
* **Multi-Paper Reading-List Centroid:** When the user provides $M$ saved papers, normalized profile centroids are formed in both spaces: $\bar{\mathbf{e}} = \text{L2Norm}(\frac{1}{M}\sum_{m=1}^M \hat{e}_m)$ and $\bar{\mathbf{z}} = \text{L2Norm}(\frac{1}{|\mathcal{G}|}\sum_{g \in \mathcal{G}} \mathbf{z}_g)$. For free-text queries, $\mathbf{z}_q$ is synthesized as the normalized centroid of the top-10 graph-connected FAISS candidates.

#### Algorithm 4: 4-Node LangGraph Orchestration (`backend/agentic_workflow.py`)
`StateGraph(AgentRecommendationState)` connects four sequential state nodes (`intent_analyzer` → `semantic_retriever` → `graphsage_fusion` → `explainability_agent` → `END`), logging latency per node in `agent_trace` and delegating literature synthesis to **Google Gemini** (`gemini-3.5-flash-lite` primary via `ChatGoogleGenerativeAI`, with fallback chain `gemini-2.5-flash` → `gemini-3.8-flash` and automatic LangSmith tracing).

### 5.3 Tools, Technologies and Frameworks

| Layer | Technology / Library | Verified Version (Environment) | Role |
| :--- | :--- | :--- | :--- |
| **Runtime Language** | Python | `3.14.5` (local venv) / `3.11-slim` (Docker) | Core backend & ML pipelines |
| **Deep Learning / GPU** | PyTorch (`cu128` CUDA 12.8) | `2.11.0+cu128` | Tensor computation & SciBERT GPU inference |
| **Graph Neural Networks** | PyTorch Geometric | `2.8.0.post1` | `SAGEConv` message passing & GraphSAGE model |
| **NLP Transformers** | Hugging Face Transformers | `5.18.0` | `allenai/scibert_scivocab_uncased` encoder & tokenizer |
| **Vector Indexing** | FAISS (`faiss-cpu`) | `1.15.1` | `IndexFlatIP` inner-product vector index |
| **Data & Metrics** | NumPy / Pandas / Scikit-learn / Matplotlib | `2.5.3` / `3.0.6` / `1.9.1` / `3.11.2` | Matrix alignment, ROC-AUC/AP computation & high-DPI charts |
| **Agentic Orchestration** | LangGraph / LangChain / LangSmith | `1.2.18` / `1.4.7` / `0.14.16` | 4-stage `StateGraph` pipeline & trace observability |
| **LLM Integration** | Google GenAI (`google-genai`, `langchain-google-genai`) | `2.34.0` / `4.4.2` | Gemini literature synthesis, Ask-AI QA & pairwise compare |
| **API Server & Persistence** | FastAPI / Uvicorn / SQLite3 | `0.162.0` / `0.54.0` / Stdlib | REST endpoints, static mount & `discussions.db` |
| **Frontend Visualization** | HTML5, Tailwind CSS CDN, D3.js v7, Chart.js | `D3 v7` / `Chart.js` (CDN) | Glassmorphic SPA, 1-hop graph, benchmark bar chart |
| **Containerization** | Docker Desktop + Nginx Gateway | `nginx:alpine` + NVIDIA GPU runtime | Decoupled 2-container production deployment (`port 8080`) |
| **Host Hardware** | CPU / System RAM / GPU | `12,064 MB RAM` / `NVIDIA GeForce RTX 2050 (4096 MiB VRAM)` | Local & CUDA-Docker verification platform |

*Table 5.2: Software Stack, Verified Library Versions & Hardware Environment.*

---

## CHAPTER 6: IMPLEMENTATION

### 6.1 Module-wise Implementation
1. **`pipeline/` (Offline Ingestion, Embedding & Training):**
   * `dataset_collector.py` & `expanddataset.py`: Collects papers and citation references via Semantic Scholar Graph API across 10 core CS/AI queries and cleans raw files into `data/processed/papers_clean.csv`.
   * `embedding.py` & `build_faiss.py`: Computes 768-d SciBERT abstract embeddings (`56,433` vectors) and builds `scibert.index`.
   * `preparegraph.py`, `generate_graph_fallback_embeddings.py`, `build_graph.py`: Aligns graph nodes (`92,081`), fills `38,036` missing-abstract nodes via SciBERT title encoding (`100%` coverage), and writes `node_features.npy`.
   * `train_graphsage.py`: Performs leakage-safe edge splitting (`edge_splits.pt`), trains the 2-layer residual GraphSAGE checkpoint (`graphsage_model.pt`), logs metrics (`graphsage_metrics.json`), and saves `graph_embeddings.npy`.
   * `evaluate_recommendation.py`: Evaluates `Semantic-Only`, `Graph-Only`, and `Hybrid (α = 0.60)` MRR and Hits@K (`evaluation_comparison.json`).
2. **`backend/` (Production Serving Layer):**
   * `hybrid_recommender.py`: Loads FAISS, metadata, GraphSAGE embeddings, and SciBERT; implements `parse_authors_list`, `_clean_paper_dict` (NaN scrubbing + author/venue hydration), `get_paper_by_title_or_id`, `recommend`, and `recommend_for_reading_list`.
   * `agentic_workflow.py`: Implements `LangGraphRecommenderAgent` with 4 graph nodes (`IntentAnalyzerNode`, `SemanticRetrieverNode`, `GraphSAGEFusionNode`, `ExplainabilityAgentNode`), Gemini fallback chain, `ask_paper_question`, and `compare_papers_ai`.
   * `discussions_db.py`: Implements SQLite `DiscussionStore`, schema/index initialization, pre-seeded academic discussion threads on canonical GNN papers (`seed_starter_discussions`), comment creation, batch counts, and upvotes.
   * `app.py`: Exposes 11 REST endpoints via FastAPI with CORS middleware and static SPA mount.
3. **`frontend/index.html` (All-in-One Workspace):**
   Implements a single-page application featuring Light/Dark theming, live autocomplete, $\alpha$-slider control, AI Research Advisor banner, expandable LangGraph execution trace, D3.js force-directed subgraph, SQLite discussion panels, Ask-AI slide-out drawer, My Library Kanban status pills & private notes, BibTeX/APA/IEEE modal with `.bib` export, and a 2-paper comparison modal.
4. **`docker/` & Container Files:**
   * `Dockerfile`: `python:3.11-slim` image installing `torch>=2.2.0` from PyTorch `cu128` CUDA wheel index, `requirements.txt`, pre-caching `allenai/scibert_scivocab_uncased` for offline startup, copying `backend/` and `data/`, and starting Uvicorn on port `8000`.
   * `docker/Dockerfile.web` & `docker/nginx.conf`: Lightweight `nginx:alpine` image serving static UI with gzip compression and reverse-proxying `/api/*` (`120s` read timeout for LLM requests) and `/docs` to `http://api:8000`.
   * `docker-compose.yml` & `.dockerignore`: Orchestrates `web` (`8080:80`) waiting on `api` healthcheck, attaches NVIDIA GPU resources, mounts `scholargraph_discussions:/app/db`, and trims Docker build context from `1.27 GB` down to `~377 MB` runtime artifacts.
5. **`experiments/` (`generate_presentation_charts.py`, diagnostics):**
   Generates all 6 publication-grade 300-DPI charts in `docs/figures/` plus `alpha_sweep_and_case_study.json`.

### 6.2 Key Implementation Details

#### Complete FastAPI REST Endpoint Reference (`backend/app.py`)
| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Returns service status, `faiss_total_vectors`, `graph_nodes`, and `metadata_count` |
| `GET` | `/api/search?q=...&limit=8` | Substring + token-overlap paper autocomplete with graph-membership flags |
| `POST` | `/api/recommend` | Routes free-text, seed ID, or reading-list payloads through LangGraph or fast path |
| `POST` | `/api/user/reading-list/recommend` | Generates personalized recommendations from saved paper centroids |
| `GET` | `/api/paper/{paper_id}` | Retrieves sanitized metadata, parsed authors, venue, and graph node index |
| `GET` | `/api/evaluation` | Serves held-out `ranking_benchmark` and `graphsage_link_prediction` JSON reports |
| `GET` | `/api/graph/subgraph/{paper_id}` | Queries up to `max_neighbors=15` edges from `edges_index.csv` for D3 rendering |
| `POST` | `/api/discussions/counts` | Batch retrieves SQLite comment counts for visible recommendation cards |
| `GET/POST` | `/api/paper/{paper_id}/comments` | Reads or posts peer questions/study notes stored in `paper_comments` |
| `POST` | `/api/comments/{comment_id}/upvote` | Atomically increments helpfulness upvote counter |
| `POST` | `/api/paper/ask-ai` & `/api/papers/compare-ai` | Grounded Gemini paper Q&A drawer and 2-paper comparative analysis |

*Table 6.1: Backend FastAPI REST API Endpoint Reference (`backend/app.py`).*

### 6.3 Screenshots / Prototype / Demonstration
To complete Section 6.3 of the Word template, run `docker compose up -d` (open `http://localhost:8080`) or Uvicorn (`http://127.0.0.1:8000`) and capture these five clear screenshots:
1. **Figure 6.1 — Main Discovery Workspace:** Search *"How Powerful are Graph Neural Networks?"* with $\alpha = 0.60$ showing the Gemini AI Research Advisor card, ranked recommendations with SciBERT/GraphSAGE percentages, and expanded LangGraph 4-Stage Trace (`Capture full top-to-middle dashboard`).
2. **Figure 6.2 — D3 1-Hop Citation Subgraph & Benchmarks:** Capture the right-hand panel showing the interactive force-directed citation graph and the expanded Model Benchmarks Chart.js view.
3. **Figure 6.3 — Ask AI Paper Mentor Drawer & Peer Discussion Panel:** Open **Ask AI** on a recommendation card and expand the **Discuss** thread below the card showing pre-seeded/live comments and upvotes.
4. **Figure 6.4 — My Research Library & 1-Click Citation Modal:** Bookmark 2 papers, set statuses (`Reading` / `Completed`), attach a private note, and open the **Cite** modal showing formatted BibTeX/APA/IEEE output.
5. **Figure 6.5 — Side-by-Side Comparison Modal:** Select `+ Compare` on two top papers and trigger **Generate AI Comparison** to display both columns plus Gemini's synthesis.

---

## CHAPTER 7: TESTING, RESULTS AND DISCUSSION

### 7.1 Testing Strategy
Validation spanned four complementary tiers across both native Python (`myenv` with Python `3.14.5`, `torch 2.11.0+cu128`) and the containerized 2-service Docker stack (`majorproject-api` + `majorproject-web`):
1. **Structural & Leakage-Safe GNN Validation:** Verified strict separation of validation (`5%`) and held-out test pairs (`10%`) from `train_edge_index` (`pipeline/train_graphsage.py`, `experiments/test_paired_eval.py`).
2. **Quantitative Comparative Ranking:** Benchmarked 1,000 test citation queries (`1` positive target vs. `99` non-cited candidates per query) comparing `Semantic-Only`, `Graph-Only`, and `Hybrid` across `alpha = 0.0..1.0`.
3. **Qualitative Supervisor Sanity Checks:** Executed `experiments/test_supervisor_queries.py` on canonical foundation works (*Attention Is All You Need*, *BERT*, *Matrix Factorization*, *SimCLR*) and live GNN queries.
4. **End-to-End Dockerized GPU Integration Verification:** Booted both containers (`docker compose up -d --wait`), confirmed CUDA GPU allocation (`NVIDIA GeForce RTX 2050`), verified Nginx reverse-proxy routing on `http://127.0.0.1:8080`, SQLite persistence, and Gemini inference.

### 7.2 Test Cases and Validation

| Test ID | Test Component / Endpoint | Input / Condition | Expected Output | Observed Actual Output | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TC-01** | Docker CUDA GPU Container | `docker run --rm --gpus all majorproject-api python -c "import torch; ..."` | `torch` CUDA wheel active & RTX 2050 detected | `torch: 2.11.0+cu128`, `cuda_available: True`, `device: NVIDIA GeForce RTX 2050` | **PASS** |
| **TC-02** | Nginx Static Gateway (`/`) | `GET http://127.0.0.1:8080/` | HTTP 200 HTML containing `ScholarGraph` | Returned `111,214` bytes cleanly via Nginx | **PASS** |
| **TC-03** | API Health Proxy (`/api/health`) | `GET http://127.0.0.1:8080/api/health` | Status healthy with vector/node/catalog counts | `{'status': 'healthy', 'faiss_total_vectors': 56433, 'graph_nodes': 92081, 'metadata_count': 94471}` | **PASS** |
| **TC-04** | Hybrid Recommend + Agent (`/api/recommend`) | `POST` seed query `"How Powerful are Graph Neural Networks?"`, `alpha=0.60` | Top-K ranked list + Gemini literature synthesis | Top-1 matched *Hierarchical Graph Representation Learning with Differentiable Pooling* (`0.9958`); `Gemini OK: True` | **PASS** |
| **TC-05** | SQLite Peer Discussions (`/api/paper/{pid}/comments`) | `GET` comments on canonical GNN paper via Nginx proxy | Pre-seeded SQLite rows returned ordered by upvotes | Returned `2` starter comments cleanly from `/app/db/discussions.db` | **PASS** |
| **TC-06** | Ask-AI Paper Mentor (`/api/paper/ask-ai`) | `POST` paper metadata + custom question about expressive power | Grounded 2–4 sentence answer from `gemini-3.5-flash-lite` | Returned accurate explanation grounded in GIN/GNN expressive power (`gemini-3.5-flash-lite`) | **PASS** |
| **TC-07** | Startup Subgraph Index Load | FastAPI `@app.on_event("startup")` | Preload edge list & initialize singletons `< 15s` | `Hybrid Recommender initialized successfully in 6.27s`, loaded `206,964` edges | **PASS** |
| **TC-08** | Zero-Leakage GNN Link Prediction | Checkpoint Epoch 11 evaluated solely on `train_edge_index` against `10,348` held-out pairs | `ROC-AUC > 0.70`, positive cosine > negative cosine | `Test ROC-AUC: 73.79%`, `AP: 67.63%`, `Pos Mean: 0.5649` vs `Neg Mean: 0.3178` | **PASS** |
| **TC-09** | 1,000-Query Ranking Evaluation | `pipeline/evaluate_recommendation.py` (`K=100`, `alpha=0.60`) | Hybrid beats SciBERT-only MRR & Hits@K | Hybrid MRR `0.4672` (+100.2% vs SciBERT `0.2334`), `Hits@10: 58.40%`, `Hits@20: 71.00%` | **PASS** |
| **TC-10** | Out-of-Graph Feature Coverage | `pipeline/build_graph.py` (`final_feature_statistics.json`) | Zero missing node feature vectors across graph | `92,081` nodes covered (`54,045` abstracts + `38,036` title fallback = `100.0%`) | **PASS** |

*Table 7.1: System Integration & Functional Verification Test Cases.*

### 7.3 Results and Output

![Corpus & Citation Graph Analytics](images/05_dataset_corpus_analytics.png)
*Figure 7.1: Curated Corpus Temporal Growth (2000–2025), Log-Scale Citation Impact Distribution, and Leakage-Safe 85/5/10 Edge Split (`docs/figures/05_dataset_corpus_analytics.png`).*

![GraphSAGE Training Curves](images/01_graphsage_training_curves.png)
*Figure 7.2: Two-Layer Residual GraphSAGE Margin Ranking Loss Convergence and Validation/Test Link Prediction ROC-AUC & AP (`docs/figures/01_graphsage_training_curves.png`).*

![Zero-Leakage Edge Discrimination](images/02_positive_vs_negative_separation.png)
*Figure 7.3: Epoch-Wise Cosine Similarity Divergence and Held-Out Positive vs. Negative Edge Separation under Zero Test-Edge Message Passing (`docs/figures/02_positive_vs_negative_separation.png`).*

![Comparative Ranking Benchmark](images/03_ranking_benchmark_comparison.png)
*Figure 7.4: 1,000-Query Comparative Retrieval Benchmark Comparing SciBERT-Only, GraphSAGE-Only, and Balanced Hybrid (`α = 0.60`) (`docs/figures/03_ranking_benchmark_comparison.png`).*

![Alpha Sensitivity Sweep](images/04_alpha_sensitivity_sweep.png)
*Figure 7.5: Empirical Trade-Off Sweep Across Semantic Weight $\alpha = 0.00 \to 1.00$ (`docs/figures/04_alpha_sensitivity_sweep.png`).*

![Qualitative Case Study Breakdown](images/06_case_study_signal_breakdown.png)
*Figure 7.6: Signal Decomposition of Top-5 Recommendations for Seed Paper "How Powerful are Graph Neural Networks?" at $\alpha = 0.60$ (`docs/figures/06_case_study_signal_breakdown.png`).*

### 7.4 Performance Evaluation

| Corpus / Graph Metric | Measured Value |
| :--- | :--- |
| Total Deduplicated Papers (`papers_clean.csv`) | `94,471` |
| Papers with Non-Empty Abstracts / FAISS Vectors | `56,433` (`59.74%`) |
| Publication Year Span / Peak Year Count | `1829 – 2026` (Peak: `8,833` papers in `2020`) |
| Citation Impact (Median / Mean / Max) | `77.0` / `616.7` / `350,584` citations |
| Citation Graph Nodes (`node_mapping.csv`) | `92,081` (`54,045` abstract + `38,036` title fallback = `100%` features) |
| Unique Undirected Pairs / Bidirectional Edges | `103,482` pairs / `206,964` directed edges |
| Node Degree Stats (Mean / Median / Max) | `2.25` / `1.0` / `383` (`83,134` degree-1 nodes; `2,497` with degree $\ge 10$) |

*Table 7.2: Curated Corpus & Citation Network Quantitative Statistics (verified from `papers_clean.csv`, `graph_statistics.json`, `final_feature_statistics.json`).*

| Epoch | Margin Loss | Val ROC-AUC | Val Avg Precision | Val Pos Cosine | Val Neg Cosine | Train Time (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `0.1099` | `19.46%` | `36.90%` | `0.5493` | `0.7177` | `1.38` |
| 2 | `0.0996` | `19.78%` | `37.68%` | `0.6483` | `0.8085` | `0.02` |
| 3 | `0.0363` | `34.43%` | `43.26%` | `0.4515` | `0.5288` | `0.02` |
| 4 | `0.0334` | `34.32%` | `42.62%` | `0.5058` | `0.5988` | `0.01` |
| 5 | `0.0162` | `37.35%` | `44.42%` | `0.3376` | `0.4268` | `0.02` |
| 6 | `0.0131` | `46.52%` | `48.20%` | `0.3448` | `0.3661` | `0.02` |
| 7 | `0.0105` | `58.69%` | `55.19%` | `0.4173` | `0.3334` | `0.01` |
| 8 | `0.0089` | `66.83%` | `61.45%` | `0.4974` | `0.3449` | `0.01` |
| 9 | `0.0081` | `70.48%` | `64.88%` | `0.5404` | `0.3595` | `0.01` |
| 10 | `0.0074` | `73.06%` | `67.37%` | `0.5458` | `0.3405` | `0.01` |
| **11 (Best)** | **`0.0071`** | **`73.61%`** | **`68.13%`** | **`0.5246`** | **`0.3067`** | `0.01` |
| 12 | `0.0061` | `73.23%` | `68.00%` | `0.4955` | `0.2785` | `0.03` |
| **Held-Out Test** | — | **`73.79%`** | **`67.63%`** | **`0.5649`** | **`0.3178`** | — |

*Table 7.3: GraphSAGE Epoch-by-Epoch Training & Validation Metrics (`backend/models/graphsage_metrics.json`).*

| Retrieval Method | MRR | Hits@5 | Hits@10 | Hits@20 | Relative MRR vs. Semantic |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Semantic-Only (SciBERT, $\alpha = 1.00$)** | `0.2334` | `29.40%` | `37.10%` | `44.80%` | Baseline |
| **Graph-Only (GraphSAGE, $\alpha = 0.00$)** | `0.8823` | `95.00%` | `96.90%` | `98.80%` | `+278.0%` |
| **Hybrid Recommender ($\alpha = 0.60$, Default)** | **`0.4672`** | **`53.30%`** | **`58.40%`** | **`71.00%`** | **`+100.2%`** |

*Table 7.4: 1,000-Query Comparative Retrieval Benchmark (`backend/models/evaluation_comparison.json`).*

| $\alpha$ | Graph Weight ($1-\alpha$) | MRR | Hits@5 | Hits@10 | Hits@20 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `0.00` | `1.00` | `0.8823` | `95.00%` | `96.90%` | `98.80%` |
| `0.10` | `0.90` | `0.8161` | `93.50%` | `96.80%` | `98.20%` |
| `0.20` | `0.80` | `0.7264` | `88.40%` | `94.80%` | `98.10%` |
| `0.30` | `0.70` | `0.6318` | `78.80%` | `90.00%` | `96.90%` |
| `0.40` | `0.60` | `0.5587` | `65.30%` | `80.20%` | `93.50%` |
| `0.50` | `0.50` | `0.5078` | `57.40%` | `66.70%` | `85.00%` |
| **`0.60` (Default)** | **`0.40`** | **`0.4672`** | **`53.30%`** | **`58.40%`** | **`71.00%`** |
| `0.70` | `0.30` | `0.4284` | `50.50%` | `53.50%` | `59.10%` |
| `0.80` | `0.20` | `0.3863` | `47.50%` | `51.00%` | `54.40%` |
| `0.90` | `0.10` | `0.3261` | `41.70%` | `47.60%` | `51.70%` |
| `1.00` | `0.00` | `0.2334` | `29.40%` | `37.10%` | `44.80%` |

*Table 7.5: Hybrid Weight Sensitivity Sweep (`backend/models/alpha_sweep_and_case_study.json`).*

| Rank | Recommended Paper Title | Venue (Year) | Citations | Hybrid | SciBERT | GraphSAGE |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **#1** | *Hierarchical Graph Representation Learning with Differentiable Pooling* | NeurIPS (`2018`) | `2,612` | `0.9958` | `94.95%` | `98.82%` |
| **#2** | *Inductive Representation Learning on Large Graphs* (GraphSAGE) | NeurIPS (`2017`) | `21,376` | `0.9942` | `94.32%` | `97.30%` |
| **#3** | *Graph Convolutional Neural Networks for Web-Scale Recommender Systems* | KDD (`2018`) | `4,315` | `0.9925` | `94.89%` | `97.58%` |
| **#4** | *Geom-GCN: Geometric Graph Convolutional Networks* | ICLR (`2020`) | `1,568` | `0.9899` | `95.25%` | `97.40%` |
| **#5** | *Representation Learning on Graphs with Jumping Knowledge Networks* | ICML (`2018`) | `2,473` | `0.9880` | `94.48%` | `97.63%` |

*Table 7.6: Live Top-5 Recommendations for *"How Powerful are Graph Neural Networks?"* (`α = 0.60`).*

### 7.5 Discussion
1. **Why Fusing Dual Signals Matters:** SciBERT alone relies strictly on textual similarity inside abstracts, achieving `MRR = 0.2334` when predicting historical citations (`Table 7.4`), because many conceptually related works use differing nomenclature. Conversely, setting $\alpha = 0.00$ yields `0.8823` MRR on citation prediction but traps exploratory free-text queries inside existing citation clusters. Choosing default **$\alpha = 0.60$** doubles text-only MRR (**`0.2334` → `0.4672`, `+100.2%`**) and raises `Hits@20` from **`44.80%` to `71.00%`**, while preserving cross-domain discovery and letting the user drag $\alpha$ interactively in real time.
2. **Training Convergence & Margin Separation:** As shown in `Table 7.3`, raw pretrained SciBERT inputs initially inverted positive vs. negative validation similarity (`Epoch 1 Val AUC = 19.46%`, `val_pos_sim = 0.5493 < val_neg_sim = 0.7177`). Optimizing the residual GraphSAGE network with `MarginRankingLoss(0.15)` steadily drove margin loss from `0.1099` down to `0.0061` and widened the positive–negative separation gap to **`+0.2471`** (`0.5649` vs. `0.3178`) under strict zero-leakage testing (`73.79% Test ROC-AUC`).
3. **Evaluation Protocol Transparency:** The link prediction ROC-AUC (`73.79%`) restricts GraphSAGE to `train_edge_index` only (zero test-edge leakage) to prove generalization, whereas production retrieval (`graph_embeddings.npy` / `Table 7.4`) propagates over the complete observed citation graph (`206,964` directed edges) to maximize neighborhood signal quality during user discovery.

---

## CHAPTER 8: CONCLUSION AND FUTURE SCOPE

### 8.1 Conclusion
ScholarGraph successfully achieves all five project objectives:
1. Built and sanitized a `94,471`-paper catalog coupled with a `92,081`-node, `103,482`-pair citation network with `100%` initial node feature coverage (`node_features.npy`).
2. Combined FAISS exact cosine search (`56,433` SciBERT abstract embeddings) with a zero-leakage-validated two-layer residual GraphSAGE model (`73.79% Test ROC-AUC`), achieving a **+100.2% relative MRR improvement** (`0.2334` → `0.4672`) and `71.00% Hits@20` at $\alpha = 0.60$.
3. Engineered a 4-stage LangGraph agentic orchestrator integrated with Google Gemini (`gemini-3.5-flash-lite`) and LangSmith cloud tracing.
4. Delivered an end-to-end collaborative workspace featuring an interactive D3 citation subgraph, SQLite peer discussion threads, an Ask-AI mentor drawer, reading status tracking with private notes, 1-click BibTeX/APA/IEEE export, and side-by-side paper comparison.
5. Containerized and live-verified the entire stack as a GPU-enabled 2-container Docker deployment (`scholargraph-web` Nginx + `scholargraph-api` FastAPI CUDA `cu128`).

### 8.2 Limitations
* **Partial Abstract Coverage:** In the ingested corpus, `56,433` of `94,471` papers (`59.74%`) contain full abstracts indexed in FAISS; the remaining papers rely on SciBERT title fallback vectors during graph construction or `graph_score = semantic_score` fallback if outside the graph.
* **Single-Relation Graph Topology:** Citation edges link paper nodes uniformly (`source_id`, `target_id`) without modeling explicit co-authorship, shared institutional affiliations, or venue-tier edges.
* **Static Pre-Indexed Catalog:** Queries search the pre-built catalog; newly published papers outside `94,471` entries are not automatically fetched from live APIs at query time.
* **Candidate Pool Cap & Client Storage:** Fast candidate reranking draws from the Top-60 FAISS semantic pool (`candidate_pool_size = 60`), and private notes/reading lists reside in single-browser `localStorage` rather than user accounts.

### 8.3 Future Scope
1. **Citation-Contrastive Document Encoders (SPECTER2):** Replace base SciBERT with SPECTER2 document embeddings to boost initial semantic retrieval (`MRR`) before graph fusion.
2. **Heterogeneous Graph Neural Networks (HGT / RGCN):** Extend GraphSAGE into a multi-relational graph connecting **Paper**, **Author**, and **Venue** nodes to mitigate single-citation cold start (`degree = 1` represents `83,134` nodes in the current graph).
3. **Live arXiv / Semantic Scholar Ingestion Pipeline:** Vectorize unseen user-uploaded PDFs or recent arXiv preprints on demand and dynamically project them into the 128-d neighborhood via GraphSAGE's inductive forward pass.
4. **Multi-User Authentication & Cloud Sync:** Migrate browser `localStorage` reading lists and private highlights into an authenticated database alongside `paper_comments` for cross-device classroom and lab collaboration.

---

## REFERENCES (IEEE Format)

1. A. Vaswani *et al.*, "Attention is All you Need," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.
2. J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proc. Conf. North American Chapter of the Association for Computational Linguistics (NAACL-HLT)*, 2019.
3. I. Beltagy, K. Lo, and A. Cohan, "SciBERT: A Pretrained Language Model for Scientific Text," in *Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP)*, 2019.
4. A. Cohan, S. Feldman, I. Beltagy, D. Downey, and D. S. Weld, "SPECTER: Document-level Representation Learning using Citation-informed Transformers," in *Proc. 58th Annu. Meeting of the Association for Computational Linguistics (ACL)*, 2020.
5. T. N. Kipf and M. Welling, "Semi-Supervised Classification with Graph Convolutional Networks," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2017.
6. W. L. Hamilton, R. Ying, and J. Leskovec, "Inductive Representation Learning on Large Graphs," in *Advances in Neural Information Processing Systems (NeurIPS)*, vol. 30, 2017.
7. K. Xu, W. Hu, J. Leskovec, and S. Jegelka, "How Powerful are Graph Neural Networks?," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2019.
8. P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, "Graph Attention Networks," in *Proc. Int. Conf. Learning Representations (ICLR)*, 2018.
9. R. Ying, R. He, K. Chen, P. Eksombatchai, W. L. Hamilton, and J. Leskovec, "Graph Convolutional Neural Networks for Web-Scale Recommender Systems," in *Proc. 24th ACM SIGKDD Int. Conf. Knowledge Discovery & Data Mining (KDD)*, 2018.
10. X. He, K. Deng, X. Wang, Y. Li, Y. Zhang, and M. Wang, "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation," in *Proc. 43rd Int. ACM SIGIR Conf. Research and Development in Information Retrieval (SIGIR)*, 2020.
11. J. Johnson, M. Douze, and H. Jégou, "Billion-Scale Similarity Search with GPUs," *IEEE Trans. Big Data*, vol. 7, no. 3, pp. 535–547, Jul.–Sep. 2021, doi: 10.1109/TBDATA.2019.2921572.
12. W. Ammar *et al.*, "Construction of the Literature Graph in Semantic Scholar," in *Proc. NAACL-HLT (Industry Papers)*, vol. 3, Jun. 2018, pp. 84–91.
13. M. Fey and J. E. Lenssen, "Fast Graph Representation Learning with PyTorch Geometric," *ICLR Workshop on Representation Learning on Graphs and Manifolds*, 2019.
14. LangChain AI, "LangGraph: Stateful, Multi-Actor Applications with LLMs," Documentation & Framework Reference, 2024–2026.

---

## APPENDIX A: PLAGIARISM REPORT
`[Attach the complete institutional Turnitin / DrillBit / Approved Plagiarism Check PDF report here as required by IILM University guidelines.]`

---

## APPENDIX B: AI SIMILARITY REPORT
`[Attach the official AI-writing / AI-similarity report generated via the university-approved tool here.]`

---

## APPENDIX C: WEEKLY PROGRESS REPORTS (WPR 1–10)

> Below are ready-to-paste summaries for **WPR 1 through WPR 10**, aligned chronologically with actual workspace milestones and Git history (`Oct 2, 2026 – Nov 28, 2026`). Adjust calendar week labels to match your exact semester dates before printing/signing.

| WPR No. | Suggested Dates | Work Planned & Executed | Key Outputs / Deliverables Verified | Status / Remarks |
| :--- | :--- | :--- | :--- | :--- |
| **C.1 WPR 1** | Week 1 (`[Date]`) | Problem formulation, literature survey (SciBERT, SPECTER, GraphSAGE, FAISS), Semantic Scholar API schema exploration & architecture planning. | Defined dual-signal problem statement, objectives, and Semantic Scholar query set (`10` CS/ML topics). | Completed |
| **C.2 WPR 2** | Week 2 (`Oct 2–4, 2026`) | Data collection, expansion, and cleaning (`pipeline/dataset_collector.py`, `expanddataset.py`). | Curated `94,471` unique deduplicated papers (`papers_clean.csv`, spanning `1829–2026`). | Completed |
| **C.3 WPR 3** | Week 3 (`Oct 3, 2026`) | Dense SciBERT abstract embedding generation & FAISS indexing (`embedding.py`, `build_faiss.py`). | Encoded `56,433` normalized 768-d vectors (`scibert.index`, `IndexFlatIP`). | Completed |
| **C.4 WPR 4** | Week 4 (`Oct 3–4, 2026`) | Citation network construction (`92,081` nodes, `103,482` pairs) & SciBERT title fallback generation (`preparegraph.py`, `generate_graph_fallback_embeddings.py`, `build_graph.py`). | `node_features.npy` (`92,081 x 768`) achieving `100.0%` coverage (`54,045` abstract + `38,036` title). | Completed |
| **C.5 WPR 5** | Week 5 (`Oct 29, 2026`) | Leakage-safe 2-layer residual GraphSAGE training & zero-leakage link evaluation (`train_graphsage.py`, `evaluate_recommendation.py`). | `73.79% Test ROC-AUC`, `67.63% AP`; `0.4672` Hybrid MRR (`+100.2%` vs. SciBERT `0.2334`). | Completed |
| **C.6 WPR 6** | Week 6 (`Oct 29–30, 2026`) | FastAPI REST service, `HybridRecommender` inference class, NaN sanitization, and Reading-List personalization (`backend/hybrid_recommender.py`, `backend/app.py`). | Working `/api/search`, `/api/recommend`, `/api/user/reading-list/recommend`, `/api/graph/subgraph`. | Completed |
| **C.7 WPR 7** | Week 7 (`Oct 30–31, 2026`) | 4-stage LangGraph `StateGraph` integration with Google Gemini & LangSmith tracing (`backend/agentic_workflow.py`). | End-to-end 4-node agent trace + `gemini-3.5-flash-lite` advisor synthesis + LangSmith telemetry. | Completed |
| **C.8 WPR 8** | Week 8 (`Oct 31, 2026`) | Unified All-in-One glassmorphic SPA dashboard, Light/Dark themes, interactive D3 subgraph & Chart.js evaluation view (`frontend/index.html`). | Responsive web interface on FastAPI with D3 zoom/drag/pivot & benchmark chart. | Completed |
| **C.9 WPR 9** | Week 9 (`Nov 28, 2026`) | Collaborative & scholarly suite: SQLite Peer Discussions (`discussions_db.py`), Ask-AI Mentor Drawer, Status Tracker, Private Notes, 1-Click Citations & Side-by-Side Comparison. | Added `paper_comments` SQLite store + 5 new endpoints + 6 researcher workflow features. | Completed |
| **C.10 WPR 10** | Week 10 (`Nov 28, 2026`) | High-DPI Matplotlib chart suite (`docs/figures/01–06`), 2-Container Docker Compose (`nginx:alpine` + CUDA `cu128` FastAPI), live end-to-end verification & final documentation. | All 6 report figures generated; live Docker GPU test passed (`10/10` test cases verified). | Completed |

---

## APPENDIX D: PROOF OF PROJECT OUTCOME

Verifiable outcomes achieved in this project repository (include screenshots / printouts in final binding):

1. **Working Full-Stack Prototype & REST API:**
   * Interactive Single-Page Research Workspace (`frontend/index.html`) backed by FastAPI (`backend/app.py`, `11` documented endpoints at `/docs`).
   * Demonstrated live startup (`6.27s` model load) across `94,471` papers, `56,433` FAISS vectors, and `92,081` graph nodes.
2. **Containerized CUDA GPU Deployment Evidence:**
   * `majorproject-api:latest` (`torch 2.11.0+cu128`, verified `NVIDIA GeForce RTX 2050` inside container) + `majorproject-web:latest` (`nginx:alpine` reverse proxy on `http://localhost:8080`).
   * Live end-to-end verification passed across UI serving (`111,214` bytes), `/api/health`, `/api/recommend` with live Gemini synthesis, SQLite `/api/paper/{pid}/comments`, and `/api/paper/ask-ai`.
3. **Empirical Evaluation & Presentation Artifacts:**
   * Six 300-DPI analytical figures stored under `docs/figures/` generated reproducibly via `experiments/generate_presentation_charts.py`, matching JSON logs in `backend/models/` (`graphsage_metrics.json`, `evaluation_comparison.json`, `alpha_sweep_and_case_study.json`).
4. **Version-Controlled Public Source Repository:**
   * Full project history, code, Dockerfiles, and documentation hosted at: `https://github.com/m4hbuhs/Personalized-Research-Paper-Recommendation`.

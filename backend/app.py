import os
import re
import json
from contextlib import asynccontextmanager
import numpy as np
import pandas as pd
from typing import Optional, List
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

load_dotenv()

from backend.auth import (
    SESSION_COOKIE_NAME,
    SESSION_TTL_SECONDS,
    create_session_token,
    fetch_clerk_user_profile,
    get_clerk_frontend_api,
    get_clerk_publishable_key,
    get_clerk_secret_key,
    verify_clerk_session_token,
    verify_session_token,
)
from backend.hybrid_recommender import HybridRecommender
from backend.agentic_workflow import LangGraphRecommenderAgent
from backend.discussions_db import DiscussionStore

# Global Recommender Instances (singletons)
recommender: Optional[HybridRecommender] = None
agent_recommender: Optional[LangGraphRecommenderAgent] = None
discussion_store: Optional[DiscussionStore] = None

EVAL_METRICS_PATH = "backend/models/evaluation_comparison.json"
GRAPHSAGE_METRICS_PATH = "backend/models/graphsage_metrics.json"
ALPHA_SWEEP_PATH = "backend/models/alpha_sweep_and_case_study.json"
GRAPH_STATS_PATH = "data/processed/graph/graph_statistics.json"
FEATURE_STATS_PATH = "data/processed/graph/final_feature_statistics.json"
FAISS_STATS_PATH = "data/processed/faiss/metadata.json"
EDGES_FILE = "data/processed/graph/edges_index.csv"

# Pre-load edge list for fast subgraph queries and cached corpus statistics
edges_df = None
_corpus_stats_cache = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global recommender, agent_recommender, discussion_store, edges_df
    print("FastAPI server starting up...")
    recommender = HybridRecommender()
    agent_recommender = LangGraphRecommenderAgent(recommender)
    print("LangGraph Agentic Orchestrator initialized successfully!")
    discussion_store = DiscussionStore()
    discussion_store.seed_starter_discussions(recommender.titles_lookup)
    print(f"Discussion Store initialized ({discussion_store.backend_name})!")
    if os.path.exists(EDGES_FILE):
        edges_df = pd.read_csv(EDGES_FILE)
        print(f"Loaded edge list for subgraph queries ({len(edges_df):,} edges).")
    try:
        yield
    finally:
        if discussion_store:
            discussion_store.close()


app = FastAPI(
    title="Personalized Research Paper Recommendation System",
    description="Dual-Signal Academic Paper Recommendation Engine fusing SciBERT Semantic Similarity and GraphSAGE Citation Topology with LangGraph Agentic Orchestration.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RecommendRequest(BaseModel):
    query: Optional[str] = None
    paper_id: Optional[str] = None
    reading_list_ids: Optional[List[str]] = None
    top_k: int = 10
    alpha: float = 0.60
    candidate_pool_size: int = 60
    use_agent: bool = True


class ReadingListRequest(BaseModel):
    paper_ids: List[str]
    top_k: int = 10
    alpha: float = 0.60
    candidate_pool_size: int = 60


class CommentCreateRequest(BaseModel):
    author_name: str = "Student Researcher"
    author_role: str = "CS Undergraduate"
    content: str


class DiscussionCountsRequest(BaseModel):
    paper_ids: List[str]


class AskPaperAIRequest(BaseModel):
    paper_id: Optional[str] = None
    title: Optional[str] = None
    abstract: Optional[str] = None
    year: Optional[int] = None
    venue: Optional[str] = None
    authors: Optional[List[str]] = None
    question: str
    history: Optional[List[dict]] = None


class ComparePapersAIRequest(BaseModel):
    paper_a_id: Optional[str] = None
    paper_b_id: Optional[str] = None
    paper_a: Optional[dict] = None
    paper_b: Optional[dict] = None


class RegisterRequest(BaseModel):
    full_name: str
    email: str
    password: str
    role: str = "CS Undergraduate"
    guest_library: Optional[List[dict]] = None


class LoginRequest(BaseModel):
    email: str
    password: str
    guest_library: Optional[List[dict]] = None


class ClerkAuthRequest(BaseModel):
    token: str
    guest_library: Optional[List[dict]] = None


class LibraryItemRequest(BaseModel):
    paperId: Optional[str] = None
    title: str = "Untitled"
    year: Optional[int] = None
    citationCount: int = 0
    authors: Optional[List[str]] = None
    venue: str = ""
    abstract: str = ""
    status: str = "to_read"
    note: str = ""


def _get_current_user(request: Request) -> Optional[dict]:
    if not discussion_store:
        return None
    token = request.cookies.get(SESSION_COOKIE_NAME)
    claims = verify_session_token(token)
    if not claims or not claims.get("uid"):
        return None
    return discussion_store.get_user_by_id(int(claims["uid"]))


def _require_user(request: Request) -> dict:
    user = _get_current_user(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def _set_session_cookie(response: Response, user: dict) -> None:
    token = create_session_token(user["id"], user["email"])
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        path="/",
    )


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "faiss_total_vectors": recommender.faiss_index.ntotal if recommender else 0,
        "graph_nodes": recommender.graph_embeddings.shape[0] if recommender else 0,
        "metadata_count": len(recommender.metadata) if recommender else 0,
        "database_backend": discussion_store.backend_name if discussion_store else "uninitialized",
    }


@app.get("/api/db/health")
def database_health_check():
    """Executes a live SELECT check against Neon Postgres (or fallback SQLite)."""
    if not discussion_store:
        raise HTTPException(status_code=503, detail="Discussion store not initialized")
    try:
        return discussion_store.ping()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database check failed: {e}")


@app.get("/api/search")
def search_papers(q: str = Query(..., min_length=2), limit: int = 8):
    """Smart fast autocomplete / paper selection endpoint with early stopping."""
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    q_lower = q.lower().strip()
    q_tokens = [w for w in re.findall(r"\b[a-z0-9]{3,}\b", q_lower) if w not in {"the", "and", "for", "with", "that"}]
    
    scored_matches = []
    
    for title, pid in recommender.titles_lookup.items():
        # Exact contiguous substring gets top priority
        if q_lower in title:
            meta = recommender.metadata.get(pid, {})
            score = 100.0 - (len(title) - len(q_lower)) * 0.05
            scored_matches.append((score, pid, meta))
            if len(scored_matches) >= 30:
                break
        elif q_tokens and len(scored_matches) < 20:
            # Token overlap score fallback
            hits = sum(1 for tok in q_tokens if tok in title)
            if hits >= min(2, len(q_tokens)):
                meta = recommender.metadata.get(pid, {})
                score = (hits / len(q_tokens)) * 50.0
                scored_matches.append((score, pid, meta))

    # Sort descending by relevance score
    scored_matches.sort(key=lambda x: x[0], reverse=True)
    
    results = []
    seen_ids = set()
    for _, pid, meta in scored_matches:
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        results.append({
            "paperId": pid,
            "title": meta.get("title", "Untitled"),
            "year": meta.get("year"),
            "citationCount": meta.get("citationCount", 0),
            "in_graph": pid in recommender.paper_id_to_node_idx
        })
        if len(results) >= limit:
            break
                
    return {"query": q, "results": results}


@app.post("/api/recommend")
def recommend_endpoint(req: RecommendRequest):
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    try:
        # 1. Reading list personalization
        if req.reading_list_ids and len(req.reading_list_ids) > 0:
            if req.use_agent and agent_recommender:
                return agent_recommender.invoke(
                    reading_list_ids=req.reading_list_ids,
                    alpha=req.alpha,
                    top_k=req.top_k,
                    candidate_pool_size=req.candidate_pool_size
                )
            return recommender.recommend_for_reading_list(
                paper_ids=req.reading_list_ids,
                top_k=req.top_k,
                alpha=req.alpha,
                candidate_pool_size=req.candidate_pool_size
            )

        # 2. Agentic LangGraph pipeline execution
        if req.use_agent and agent_recommender:
            return agent_recommender.invoke(
                query=req.query,
                seed_paper_id=req.paper_id,
                alpha=req.alpha,
                top_k=req.top_k,
                candidate_pool_size=req.candidate_pool_size
            )

        # 3. Direct Fast Path
        target_pid = req.paper_id
        if req.query and not target_pid:
            found_pid, _ = recommender.get_paper_by_title_or_id(req.query)
            if found_pid:
                target_pid = found_pid

        results = recommender.recommend(
            query=req.query,
            seed_paper_id=target_pid,
            top_k=req.top_k,
            alpha=req.alpha,
            candidate_pool_size=req.candidate_pool_size
        )
        return results
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/user/reading-list/recommend")
def reading_list_recommend_endpoint(req: ReadingListRequest):
    """Personalized recommendations generated from user's reading list profile."""
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    try:
        if agent_recommender:
            return agent_recommender.invoke(
                reading_list_ids=req.paper_ids,
                alpha=req.alpha,
                top_k=req.top_k,
                candidate_pool_size=req.candidate_pool_size
            )
        return recommender.recommend_for_reading_list(
            paper_ids=req.paper_ids,
            top_k=req.top_k,
            alpha=req.alpha,
            candidate_pool_size=req.candidate_pool_size
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/paper/{paper_id}")
def get_paper_details(paper_id: str):
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")
    
    meta = recommender.metadata.get(paper_id)
    if not meta:
        raise HTTPException(status_code=404, detail="Paper ID not found in catalog")
    
    clean_meta = recommender._clean_paper_dict(meta)
    in_graph = paper_id in recommender.paper_id_to_node_idx
    node_idx = recommender.paper_id_to_node_idx.get(paper_id)
    
    clean_meta["in_graph"] = in_graph
    clean_meta["node_idx"] = node_idx
    return clean_meta


def _read_json_safe(path: str) -> dict:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _compute_corpus_stats() -> dict:
    global _corpus_stats_cache
    if _corpus_stats_cache is not None:
        return _corpus_stats_cache
    if not recommender:
        raise HTTPException(status_code=503, detail="Recommender not initialized")

    graph_stats = _read_json_safe(GRAPH_STATS_PATH)
    feature_stats = _read_json_safe(FEATURE_STATS_PATH)
    faiss_stats = _read_json_safe(FAISS_STATS_PATH)

    degree_counts = {}
    if edges_df is not None and not edges_df.empty:
        out_counts = edges_df["source_id"].value_counts().to_dict()
        in_counts = edges_df["target_id"].value_counts().to_dict()
        for k, v in out_counts.items():
            degree_counts[int(k)] = degree_counts.get(int(k), 0) + int(v)
        for k, v in in_counts.items():
            degree_counts[int(k)] = degree_counts.get(int(k), 0) + int(v)

    year_counts = {}
    venue_counts = {}
    hub_candidates = []

    for pid, meta in recommender.metadata.items():
        y = meta.get("year")
        if y is not None and not pd.isna(y):
            try:
                yi = int(float(y))
                if 1980 <= yi <= 2030:
                    year_counts[yi] = year_counts.get(yi, 0) + 1
            except (TypeError, ValueError):
                pass

        venue = str(meta.get("venue") or "").strip()
        if venue and venue.lower() not in ("nan", "none", "arxiv", ""):
            venue_counts[venue] = venue_counts.get(venue, 0) + 1

        node_idx = recommender.paper_id_to_node_idx.get(pid)
        if node_idx is not None:
            deg = degree_counts.get(int(node_idx), 0)
            cites = int(meta.get("citationCount") or 0)
            if deg > 0 or cites >= 500:
                hub_candidates.append((cites, deg, pid, meta))

    hub_candidates.sort(key=lambda x: (x[1] >= 8, x[0], x[1]), reverse=True)
    top_hubs = []
    for cites, deg, pid, meta in hub_candidates[:12]:
        clean = recommender._clean_paper_dict(meta)
        top_hubs.append({
            "paperId": pid,
            "title": clean.get("title", "Untitled"),
            "year": clean.get("year"),
            "venue": clean.get("venue", ""),
            "citationCount": cites,
            "graph_degree": deg,
            "authors": (clean.get("authors") or [])[:3],
            "abstract": (clean.get("abstract") or "")[:240],
        })

    year_distribution = [
        {"year": y, "count": c}
        for y, c in sorted(year_counts.items())
    ]
    top_venues = [
        {"venue": v, "count": c}
        for v, c in sorted(venue_counts.items(), key=lambda x: x[1], reverse=True)[:10]
    ]

    _corpus_stats_cache = {
        "summary": {
            "total_papers": len(recommender.metadata),
            "faiss_vectors": recommender.faiss_index.ntotal,
            "embedding_dimension": faiss_stats.get("dimension", 768),
            "embedding_model": faiss_stats.get("embedding_model", "allenai/scibert_scivocab_uncased"),
            "graph_nodes": graph_stats.get("num_nodes", recommender.graph_embeddings.shape[0]),
            "directed_edges": graph_stats.get("original_citation_edges", len(edges_df) if edges_df is not None else 0),
            "message_passing_edges": graph_stats.get("message_passing_edges", (len(edges_df) * 2) if edges_df is not None else 0),
            "average_degree": round(float(graph_stats.get("average_degree", 0.0)), 2),
            "median_degree": float(graph_stats.get("median_degree", 1.0)),
            "maximum_degree": int(graph_stats.get("maximum_degree", 0)),
            "abstract_features": int(feature_stats.get("abstract_features", 0)),
            "title_fallback_features": int(feature_stats.get("title_fallback_features", 0)),
            "coverage_percent": float(feature_stats.get("coverage_percent", 100.0)),
        },
        "year_distribution": year_distribution,
        "top_venues": top_venues,
        "top_hubs": top_hubs,
    }
    return _corpus_stats_cache


@app.get("/api/evaluation")
def get_evaluation_metrics():
    """Returns held-out test evaluation benchmarks, training curve, and alpha ablation."""
    return {
        "ranking_benchmark": _read_json_safe(EVAL_METRICS_PATH),
        "graphsage_link_prediction": _read_json_safe(GRAPHSAGE_METRICS_PATH),
        "alpha_ablation": _read_json_safe(ALPHA_SWEEP_PATH),
    }


@app.get("/api/corpus/stats")
def get_corpus_stats():
    """Returns aggregated dataset, FAISS index, and citation graph topology analytics."""
    return _compute_corpus_stats()


@app.get("/api/graph/subgraph/{paper_id}")
def get_citation_subgraph(paper_id: str, max_neighbors: int = Query(15, ge=1, le=50)):
    """Returns 1-hop bidirectional ego network for citation visualization."""
    if not recommender or edges_df is None:
        raise HTTPException(status_code=503, detail="Graph or recommender not available")

    if paper_id not in recommender.paper_id_to_node_idx:
        return {"nodes": [], "links": [], "center_id": paper_id}

    center_node_idx = recommender.paper_id_to_node_idx[paper_id]
    center_meta = recommender._clean_paper_dict(recommender.metadata.get(paper_id, {}))

    nodes = [{
        "id": paper_id,
        "label": (center_meta.get("title", "Seed Paper")[:45] + ("..." if len(center_meta.get("title", "")) > 45 else "")),
        "full_title": center_meta.get("title", "Seed Paper"),
        "group": "seed",
        "direction": "seed",
        "year": center_meta.get("year"),
        "venue": center_meta.get("venue", ""),
        "abstract": (center_meta.get("abstract") or "")[:280],
        "citationCount": center_meta.get("citationCount", 0),
    }]

    neighbor_entries = []
    seen_node_indices = {center_node_idx}

    out_df = edges_df[edges_df["source_id"] == center_node_idx]
    for n_idx in out_df["target_id"].tolist():
        if len(neighbor_entries) >= max_neighbors:
            break
        if n_idx not in seen_node_indices:
            seen_node_indices.add(n_idx)
            neighbor_entries.append((n_idx, "cites"))

    if len(neighbor_entries) < max_neighbors:
        in_df = edges_df[edges_df["target_id"] == center_node_idx]
        for n_idx in in_df["source_id"].tolist():
            if len(neighbor_entries) >= max_neighbors:
                break
            if n_idx not in seen_node_indices:
                seen_node_indices.add(n_idx)
                neighbor_entries.append((n_idx, "cited_by"))

    links = []
    for n_idx, direction in neighbor_entries:
        n_pid = recommender.node_idx_to_paper_id.get(n_idx)
        if not n_pid:
            continue
        n_meta = recommender._clean_paper_dict(recommender.metadata.get(n_pid, {}))
        full_title = n_meta.get("title", "Paper")
        nodes.append({
            "id": n_pid,
            "label": full_title[:40] + ("..." if len(full_title) > 40 else ""),
            "full_title": full_title,
            "group": "citation",
            "direction": direction,
            "year": n_meta.get("year"),
            "venue": n_meta.get("venue", ""),
            "abstract": (n_meta.get("abstract") or "")[:260],
            "citationCount": n_meta.get("citationCount", 0),
        })
        if direction == "cites":
            links.append({"source": paper_id, "target": n_pid, "direction": "cites"})
        else:
            links.append({"source": n_pid, "target": paper_id, "direction": "cited_by"})

    return {"nodes": nodes, "links": links, "center_id": paper_id}


# ==========================================
# AUTHENTICATION & SYNCED RESEARCH LIBRARY
# ==========================================

@app.post("/api/auth/register")
def register_user(req: RegisterRequest, response: Response):
    if not discussion_store:
        raise HTTPException(status_code=503, detail="Database store not initialized")
    try:
        user = discussion_store.create_user(
            full_name=req.full_name,
            email=req.email,
            password=req.password,
            role=req.role,
        )
    except ValueError as e:
        msg = str(e)
        status_code = 409 if "already exists" in msg.lower() else 400
        raise HTTPException(status_code=status_code, detail=msg)
    library = discussion_store.sync_guest_library(user["id"], req.guest_library)
    _set_session_cookie(response, user)
    return {"user": user, "library": library}


@app.post("/api/auth/login")
def login_user(req: LoginRequest, response: Response):
    if not discussion_store:
        raise HTTPException(status_code=503, detail="Database store not initialized")
    user = discussion_store.authenticate_user(req.email, req.password)
    if not user:
        if not discussion_store.get_user_by_email(req.email):
            raise HTTPException(
                status_code=404,
                detail="No account found for this email yet. Switch to Create Account to sign up first.",
            )
        raise HTTPException(status_code=401, detail="Incorrect password. Please try again.")
    library = discussion_store.sync_guest_library(user["id"], req.guest_library)
    _set_session_cookie(response, user)
    return {"user": user, "library": library}


@app.get("/api/auth/config")
def get_auth_config():
    """Returns safe public Clerk configuration for client-side Google/OAuth initialization."""
    pk = get_clerk_publishable_key()
    sk = get_clerk_secret_key()
    fapi = get_clerk_frontend_api(pk) if pk else None
    return {
        "clerk_enabled": bool(pk and sk and fapi),
        "publishable_key": pk or None,
        "clerk_fapi": fapi,
    }


@app.post("/api/auth/clerk")
def clerk_session_exchange(req: ClerkAuthRequest, response: Response):
    """Verifies a Clerk session JWT and links/signs in that user inside Neon Postgres."""
    if not discussion_store:
        raise HTTPException(status_code=503, detail="Database store not initialized")
    try:
        claims = verify_clerk_session_token(req.token)
        profile = fetch_clerk_user_profile(claims["sub"])
    except ValueError as e:
        raise HTTPException(status_code=401, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Unable to verify Clerk session: {e}")

    user = discussion_store.get_or_create_oauth_user(
        full_name=profile["full_name"],
        email=profile["email"],
        role=profile["auth_provider"],
    )
    library = discussion_store.sync_guest_library(user["id"], req.guest_library)
    _set_session_cookie(response, user)
    return {"user": user, "library": library, "avatar_url": profile.get("image_url", "")}


@app.post("/api/auth/logout")
def logout_user(response: Response):
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/auth/me")
def get_current_session(request: Request):
    user = _get_current_user(request)
    if not user:
        return {"authenticated": False, "user": None, "library": []}
    library = discussion_store.get_user_library(user["id"]) if discussion_store else []
    return {"authenticated": True, "user": user, "library": library}


@app.get("/api/user/library")
def list_user_library(request: Request):
    user = _require_user(request)
    return {"library": discussion_store.get_user_library(user["id"])}


@app.put("/api/user/library/{paper_id}")
def upsert_user_library_item(paper_id: str, req: LibraryItemRequest, request: Request):
    user = _require_user(request)
    payload = req.model_dump()
    payload["paperId"] = paper_id
    try:
        item = discussion_store.upsert_library_item(user["id"], payload)
        return {"item": item}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/user/library/{paper_id}")
def delete_user_library_item(paper_id: str, request: Request):
    user = _require_user(request)
    removed = discussion_store.delete_library_item(user["id"], paper_id)
    return {"deleted": removed, "paper_id": paper_id}


@app.delete("/api/user/library")
def clear_user_library_endpoint(request: Request):
    user = _require_user(request)
    deleted_count = discussion_store.clear_user_library(user["id"])
    return {"deleted_count": deleted_count}


# ==========================================
# COLLABORATIVE DISCUSSIONS & AI MENTOR APIS
# ==========================================

def _hydrate_paper_meta(paper_id: Optional[str], fallback_dict: Optional[dict] = None) -> dict:
    """Resolves full sanitized paper metadata from catalog, falling back to request payload."""
    if paper_id and recommender and paper_id in recommender.metadata:
        return recommender._clean_paper_dict(recommender.metadata[paper_id]) or {}
    return fallback_dict or {}


@app.post("/api/discussions/counts")
def get_discussion_counts(req: DiscussionCountsRequest):
    """Batch fetch comment counts for a list of paper IDs."""
    if not discussion_store:
        return {"counts": {}}
    return {"counts": discussion_store.get_counts(req.paper_ids)}


@app.get("/api/paper/{paper_id}/comments")
def list_paper_comments(paper_id: str):
    """Returns peer discussion comments for a given paper."""
    if not discussion_store:
        raise HTTPException(status_code=503, detail="Discussion store not initialized")
    return {"paper_id": paper_id, "comments": discussion_store.get_comments(paper_id)}


@app.post("/api/paper/{paper_id}/comments")
def post_paper_comment(paper_id: str, req: CommentCreateRequest, request: Request):
    """Posts a new peer question, insight, or study note onto a paper."""
    if not discussion_store:
        raise HTTPException(status_code=503, detail="Discussion store not initialized")
    current_user = _get_current_user(request)
    author_name = current_user["full_name"] if current_user else req.author_name
    author_role = current_user["role"] if current_user else req.author_role
    try:
        comment = discussion_store.add_comment(
            paper_id=paper_id,
            author_name=author_name,
            author_role=author_role,
            content=req.content,
        )
        return {"comment": comment}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/comments/{comment_id}/upvote")
def upvote_paper_comment(comment_id: int):
    """Increments the helpfulness upvote count for a comment."""
    if not discussion_store:
        raise HTTPException(status_code=503, detail="Discussion store not initialized")
    try:
        updated = discussion_store.upvote_comment(comment_id)
        return {"comment": updated}
    except KeyError:
        raise HTTPException(status_code=404, detail="Comment not found")


@app.post("/api/paper/ask-ai")
def ask_paper_ai(req: AskPaperAIRequest):
    """Interactive Gemini Q&A grounded in a specific paper's title, authors, and abstract."""
    if not agent_recommender:
        raise HTTPException(status_code=503, detail="AI Mentor agent not initialized")
    question = (req.question or "").strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    meta = _hydrate_paper_meta(
        req.paper_id,
        {
            "title": req.title or "Untitled Paper",
            "abstract": req.abstract or "",
            "year": req.year,
            "venue": req.venue,
            "authors": req.authors or [],
        },
    )
    answer = agent_recommender.ask_paper_question(meta, question, req.history)
    return {"answer": answer, "model": agent_recommender.gemini_model_name}


@app.post("/api/papers/compare-ai")
def compare_papers_ai_endpoint(req: ComparePapersAIRequest):
    """Generates a Gemini-powered side-by-side comparison between two papers."""
    if not agent_recommender:
        raise HTTPException(status_code=503, detail="AI Mentor agent not initialized")

    meta_a = _hydrate_paper_meta(req.paper_a_id, req.paper_a)
    meta_b = _hydrate_paper_meta(req.paper_b_id, req.paper_b)
    if not meta_a or not meta_b:
        raise HTTPException(status_code=400, detail="Two valid papers are required for comparison.")

    comparison = agent_recommender.compare_papers_ai(meta_a, meta_b)
    return {"comparison": comparison, "model": agent_recommender.gemini_model_name}


# Mount static files directories for frontend and architecture diagrams
STATIC_DIR = os.path.join(os.path.dirname(__file__), "..", "frontend")
if os.path.exists(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

DIAGRAMS_DIR = os.path.join(os.path.dirname(__file__), "..", "college_submission", "images")
if os.path.exists(DIAGRAMS_DIR):
    app.mount("/diagrams", StaticFiles(directory=DIAGRAMS_DIR), name="diagrams")

@app.get("/")
@app.get("/sso-callback")
def serve_frontend():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"message": "FastAPI Recommendation API is running. Navigate to /docs for Swagger UI."}


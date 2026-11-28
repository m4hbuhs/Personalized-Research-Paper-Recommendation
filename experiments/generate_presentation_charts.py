"""
Generates publication-grade Matplotlib presentation charts from real project metrics,
training logs, held-out splits, and processed corpus data.
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from backend.hybrid_recommender import HybridRecommender

OUT_DIR = os.path.join("docs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)

# Clean academic presentation styling (Seaborn-inspired crisp aesthetic)
plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#f8fafc",
    "axes.edgecolor": "#cbd5e1",
    "axes.linewidth": 0.9,
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.labelweight": "bold",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#0f172a",
    "legend.frameon": True,
    "legend.facecolor": "#ffffff",
    "legend.edgecolor": "#cbd5e1",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

NAVY = "#0c1e36"
SKY = "#0284c7"
CYAN = "#06b6d4"
INDIGO = "#4f46e5"
AMBER = "#d97706"
EMERALD = "#059669"
ROSE = "#e11d48"
SLATE = "#64748b"


class GraphSAGE(nn.Module):
    """Exact architecture matching pipeline/train_graphsage.py for leakage-safe checkpoint evaluation."""
    def __init__(self, in_channels=768, hidden_channels=256, out_channels=128, dropout=0.2):
        super().__init__()
        self.conv1 = SAGEConv(in_channels, hidden_channels, aggr="mean")
        self.ln1 = nn.LayerNorm(hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, out_channels, aggr="mean")
        self.proj = nn.Linear(in_channels, out_channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, edge_index):
        res = self.proj(x)
        h = self.conv1(x, edge_index)
        h = self.ln1(h)
        h = F.relu(h)
        h = self.dropout(h)
        h = self.conv2(h, edge_index)
        return F.normalize(res + h, p=2, dim=-1)


def style_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def chart_1_training_curves(gs_metrics):
    history = gs_metrics["history"]
    epochs = [h["epoch"] for h in history]
    loss = [h["loss"] for h in history]
    val_auc = [h["val_auc"] * 100 for h in history]
    val_ap = [h["val_ap"] * 100 for h in history]

    best_idx = int(np.argmax(val_auc))
    best_ep = epochs[best_idx]
    best_auc = val_auc[best_idx]
    test_auc = gs_metrics["test_auc"] * 100
    test_ap = gs_metrics["test_ap"] * 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.suptitle("GraphSAGE Inductive Training Convergence (Leakage-Safe 85/5/10 Split)", fontsize=13.5, fontweight="bold", y=1.02)

    # Panel 1: Loss Curve
    ax1.plot(epochs, loss, color=SKY, marker="o", linewidth=2.4, markersize=6, label="Margin Ranking Loss (margin=0.15)")
    ax1.fill_between(epochs, loss, color=SKY, alpha=0.12)
    ax1.set_title("Training Objective Convergence")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Margin Ranking Loss")
    ax1.set_xticks(epochs)
    ax1.annotate(f"Start: {loss[0]:.4f}", xy=(epochs[0], loss[0]), xytext=(2.4, loss[0] * 0.92),
                 arrowprops=dict(arrowstyle="->", color=SLATE, lw=1), fontsize=8.5, fontweight="bold")
    ax1.annotate(f"Final: {loss[-1]:.4f}", xy=(epochs[-1], loss[-1]), xytext=(8.6, loss[-1] + 0.020),
                 arrowprops=dict(arrowstyle="->", color=SKY, lw=1), fontsize=8.5, fontweight="bold", color=SKY)
    ax1.legend(loc="upper right", fontsize=8.5)
    style_axes(ax1)

    # Panel 2: Validation ROC-AUC & AP
    ax2.plot(epochs, val_auc, color=EMERALD, marker="s", linewidth=2.4, markersize=5.5, label="Validation ROC-AUC (%)")
    ax2.plot(epochs, val_ap, color=CYAN, marker="^", linewidth=2.2, markersize=5.5, label="Validation Avg Precision (%)")
    ax2.axhline(test_auc, color=EMERALD, linestyle=":", linewidth=1.6, label=f"Held-Out Test ROC-AUC ({test_auc:.2f}%)")
    ax2.axhline(test_ap, color=CYAN, linestyle=":", linewidth=1.6, label=f"Held-Out Test AP ({test_ap:.2f}%)")
    ax2.scatter([best_ep], [best_auc], color=ROSE, s=90, zorder=5)
    ax2.annotate(f"Best Checkpoint (Epoch {best_ep})\nVal AUC: {best_auc:.2f}% | Test: {test_auc:.2f}%",
                 xy=(best_ep, best_auc),
                 xytext=(1.8, 74.5),
                 arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.2, connectionstyle="arc3,rad=-0.12"),
                 fontsize=8.2, fontweight="bold", color=ROSE,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fff1f2", ec="#fda4af"))
    ax2.set_title("Link Prediction Validation & Test Performance")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Score (%)")
    ax2.set_xticks(epochs)
    ax2.set_ylim(12, 86)
    ax2.legend(loc="lower right", fontsize=8)
    style_axes(ax2)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "01_graphsage_training_curves.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def chart_2_pos_neg_separation(gs_metrics, x_feat, splits):
    history = gs_metrics["history"]
    epochs = [h["epoch"] for h in history]
    pos_sim_hist = [h["val_pos_sim"] for h in history]
    neg_sim_hist = [h["val_neg_sim"] for h in history]

    # Evaluate saved checkpoint strictly on train_edge_index (zero test-edge leakage!)
    train_pairs = splits["train_pairs"]
    test_pairs = splits["test_pairs"]
    test_neg_v = splits["test_neg_v"]
    train_edge_index = torch.cat([
        torch.stack([train_pairs[:, 0], train_pairs[:, 1]]),
        torch.stack([train_pairs[:, 1], train_pairs[:, 0]])
    ], dim=1)

    model = GraphSAGE()
    model.load_state_dict(torch.load("backend/models/graphsage_model.pt", map_location="cpu"))
    model.eval()
    with torch.no_grad():
        z_leak_safe = model(x_feat, train_edge_index)
        pos_scores = (z_leak_safe[test_pairs[:, 0]] * z_leak_safe[test_pairs[:, 1]]).sum(dim=-1).numpy()
        neg_scores = (z_leak_safe[test_pairs[:, 0]] * z_leak_safe[test_neg_v]).sum(dim=-1).numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.suptitle("Zero-Leakage Citation Edge Discrimination: Positive Links vs. Negative Non-Links", fontsize=13.2, fontweight="bold", y=1.02)

    ax1.plot(epochs, pos_sim_hist, color=EMERALD, marker="o", linewidth=2.4, label="Mean Cited Similarity (Val)")
    ax1.plot(epochs, neg_sim_hist, color=ROSE, marker="x", linewidth=2.2, label="Mean Non-Cited Similarity (Val)")
    ax1.fill_between(epochs, neg_sim_hist, pos_sim_hist,
                     where=(np.array(pos_sim_hist) >= np.array(neg_sim_hist)),
                     color=EMERALD, alpha=0.14, interpolate=True, label="Positive Separation Margin")
    ax1.set_title("Mean Similarity Divergence Across Epochs")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Mean Cosine Similarity")
    ax1.set_xticks(epochs)
    ax1.set_ylim(0.2, 0.88)
    ax1.annotate(f"Held-Out Test Gap: +{pos_scores.mean() - neg_scores.mean():.4f}",
                 xy=(11, 0.525), xytext=(5.5, 0.74),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.1),
                 fontsize=8.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#f0f9ff", ec="#bae6fd"))
    ax1.legend(loc="lower left", fontsize=8)
    style_axes(ax1)

    bins = np.linspace(-0.4, 1.0, 42)
    ax2.hist(neg_scores, bins=bins, density=True, alpha=0.55, color=ROSE, edgecolor="white", linewidth=0.5,
             label=f"Non-Cited Negative Pairs (n={len(neg_scores):,}, mean={neg_scores.mean():.4f})")
    ax2.hist(pos_scores, bins=bins, density=True, alpha=0.60, color=SKY, edgecolor="white", linewidth=0.5,
             label=f"Held-Out Cited Pairs (n={len(pos_scores):,}, mean={pos_scores.mean():.4f})")
    ax2.axvline(neg_scores.mean(), color=ROSE, linestyle="--", linewidth=1.8)
    ax2.axvline(pos_scores.mean(), color=SKY, linestyle="--", linewidth=1.8)
    ax2.set_title("Held-Out Test Cosine Similarity (Leakage-Safe)")
    ax2.set_xlabel("GraphSAGE Cosine Similarity (128-d)")
    ax2.set_ylabel("Probability Density")
    ax2.set_ylim(0, 2.35)
    ax2.legend(loc="upper left", fontsize=8)
    style_axes(ax2)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "02_positive_vs_negative_separation.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path} | Leakage-safe test pos mean={pos_scores.mean():.4f}, neg mean={neg_scores.mean():.4f}")


def chart_3_ranking_comparison(eval_comp):
    res = eval_comp["results"]
    methods = list(res.keys())
    short_names = ["Semantic-Only\n(SciBERT)", "Graph-Only\n(GraphSAGE)", "Hybrid System\n(α = 0.60)"]
    mrrs = [res[m]["MRR"] for m in methods]
    hits5 = [res[m]["Hits@5"] for m in methods]
    hits10 = [res[m]["Hits@10"] for m in methods]
    hits20 = [res[m]["Hits@20"] for m in methods]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1, 1.55]})
    fig.suptitle(f"Comparative Retrieval Benchmark ({eval_comp['num_test_queries']:,} Held-Out Queries, {eval_comp['candidates_per_query']} Candidates/Query)",
                 fontsize=13, fontweight="bold", y=1.02)

    bar_colors = [SLATE, CYAN, SKY]
    bars1 = ax1.bar(short_names, mrrs, color=bar_colors, width=0.52, edgecolor="#0f172a", linewidth=0.6)
    ax1.set_title("Mean Reciprocal Rank (MRR)")
    ax1.set_ylabel("MRR Score (0 to 1)")
    ax1.set_ylim(0, 1.05)
    for bar, val in zip(bars1, mrrs):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.4f}",
                 ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    rel_gain = ((res["Hybrid Recommender (alpha=0.60)"]["MRR"] - res["Semantic-Only (SciBERT)"]["MRR"])
                / res["Semantic-Only (SciBERT)"]["MRR"]) * 100
    ax1.annotate(f"+{rel_gain:.1f}% MRR vs\nSemantic-Only",
                 xy=(2, mrrs[2]), xytext=(1.35, 0.70),
                 arrowprops=dict(arrowstyle="->", color=SKY, lw=1.4),
                 fontsize=8.5, fontweight="bold", color=SKY,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#f0f9ff", ec="#7dd3fc"))
    style_axes(ax1)

    x = np.arange(len(short_names))
    w = 0.27
    b1 = ax2.bar(x - w, hits5, width=w, color="#38bdf8", label="Hits@5", edgecolor="#0f172a", linewidth=0.5)
    b2 = ax2.bar(x, hits10, width=w, color=SKY, label="Hits@10", edgecolor="#0f172a", linewidth=0.5)
    b3 = ax2.bar(x + w, hits20, width=w, color=INDIGO, label="Hits@20", edgecolor="#0f172a", linewidth=0.5)

    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax2.set_title("Top-K Retrieval Recall (Hits@5, Hits@10, Hits@20)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names)
    ax2.set_ylabel("Hit Rate (%)")
    ax2.set_ylim(0, 114)
    ax2.legend(loc="upper left", ncol=3, fontsize=8.5)
    style_axes(ax2)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "03_ranking_benchmark_comparison.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def chart_4_alpha_sensitivity(x_feat, z_graph, test_pairs):
    np.random.seed(42)
    torch.manual_seed(42)
    NUM_EVAL_SAMPLES = 1000
    K_CANDIDATES = 100
    perm = torch.randperm(len(test_pairs))[:NUM_EVAL_SAMPLES]
    eval_pairs = test_pairs[perm]
    num_nodes = x_feat.size(0)

    all_sem = []
    all_graph = []
    for idx in range(len(eval_pairs)):
        u = int(eval_pairs[idx, 0])
        v_pos = int(eval_pairs[idx, 1])
        neg_pool = np.random.randint(0, num_nodes, size=K_CANDIDATES * 2)
        neg_pool = [n for n in neg_pool if n != u and n != v_pos][:K_CANDIDATES - 1]
        cand_tensor = torch.tensor([v_pos] + neg_pool, dtype=torch.long)

        sem_scores = (x_feat[cand_tensor] * x_feat[u]).sum(dim=-1).numpy()
        graph_cos = (z_graph[cand_tensor] * z_graph[u]).sum(dim=-1).numpy()
        graph_scores = (1.0 + graph_cos) / 2.0
        all_sem.append(sem_scores)
        all_graph.append(graph_scores)

    all_sem = np.array(all_sem)
    all_graph = np.array(all_graph)

    alphas = np.round(np.linspace(0.0, 1.0, 11), 2)
    sweep_rows = []
    for a in alphas:
        comb = a * all_sem + (1.0 - a) * all_graph
        ranks = np.argsort(-comb, axis=1)
        pos_ranks = np.where(ranks == 0)[1] + 1
        sweep_rows.append({
            "alpha": float(a),
            "MRR": round(float(np.mean(1.0 / pos_ranks)), 4),
            "Hits@5": round(float(np.mean(pos_ranks <= 5)) * 100, 2),
            "Hits@10": round(float(np.mean(pos_ranks <= 10)) * 100, 2),
            "Hits@20": round(float(np.mean(pos_ranks <= 20)) * 100, 2),
        })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7))
    fig.suptitle("Hyperparameter Sensitivity: Semantic Weight α Sweep (α=0 Graph-Only → α=1 Semantic-Only)",
                 fontsize=12.8, fontweight="bold", y=1.02)

    a_vals = [r["alpha"] for r in sweep_rows]
    mrr_vals = [r["MRR"] for r in sweep_rows]
    h5_vals = [r["Hits@5"] for r in sweep_rows]
    h10_vals = [r["Hits@10"] for r in sweep_rows]
    h20_vals = [r["Hits@20"] for r in sweep_rows]

    ax1.plot(a_vals, mrr_vals, color=SKY, marker="o", linewidth=2.5, label="Mean Reciprocal Rank (MRR)")
    ax1.axvline(0.60, color=AMBER, linestyle="--", linewidth=1.8, label="Default Balanced Setting (α = 0.60)")
    idx_06 = a_vals.index(0.6)
    ax1.scatter([0.60], [mrr_vals[idx_06]], color=AMBER, s=95, zorder=5)
    ax1.annotate(f"Operating Point (α=0.60)\nMRR = {mrr_vals[idx_06]:.4f}",
                 xy=(0.60, mrr_vals[idx_06]), xytext=(0.62, mrr_vals[idx_06] + 0.16),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
                 fontsize=8.5, fontweight="bold", color=AMBER,
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fffbeb", ec="#fcd34d"))
    ax1.set_title("MRR Trade-off Across α Values")
    ax1.set_xlabel("Semantic Weight α  (0 = Citation Graph Only, 1 = Text Semantics Only)")
    ax1.set_ylabel("MRR")
    ax1.set_xticks(a_vals)
    ax1.set_ylim(0.15, 0.96)
    ax1.legend(loc="lower left", fontsize=8.5)
    style_axes(ax1)

    ax2.plot(a_vals, h20_vals, color=INDIGO, marker="^", linewidth=2.2, label="Hits@20 (%)")
    ax2.plot(a_vals, h10_vals, color=SKY, marker="s", linewidth=2.2, label="Hits@10 (%)")
    ax2.plot(a_vals, h5_vals, color=CYAN, marker="o", linewidth=2.2, label="Hits@5 (%)")
    ax2.axvline(0.60, color=AMBER, linestyle="--", linewidth=1.8)
    ax2.set_title("Top-K Recall Sensitivity Across α Values")
    ax2.set_xlabel("Semantic Weight α")
    ax2.set_ylabel("Hit Rate (%)")
    ax2.set_xticks(a_vals)
    ax2.set_ylim(20, 104)
    ax2.legend(loc="lower left", fontsize=8.5)
    style_axes(ax2)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "04_alpha_sensitivity_sweep.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")
    return sweep_rows


def chart_5_dataset_overview(gs_metrics):
    df = pd.read_csv(
        "data/processed/papers_clean.csv",
        usecols=["paperId", "year", "citationCount"]
    ).drop_duplicates(subset=["paperId"])

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 4.5))
    fig.suptitle(f"Corpus & Citation Graph Analytics ({len(df):,} Unique Papers | {gs_metrics['num_nodes']:,} Graph Nodes | {gs_metrics['num_edges']:,} Unique Citation Pairs)",
                 fontsize=12.5, fontweight="bold", y=1.02)

    years = df["year"].dropna().astype(int)
    years_recent = years[(years >= 2000) & (years <= 2025)]
    yc = years_recent.value_counts().sort_index()
    ax1.bar(yc.index, yc.values, color=SKY, width=0.78, alpha=0.88)
    ax1.set_title("Publication Growth (2000–2025)")
    ax1.set_xlabel("Publication Year")
    ax1.set_ylabel("Number of Papers")
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v >= 1000 else str(int(v))))
    style_axes(ax1)

    cites = df["citationCount"].fillna(0).astype(float)
    log_cites = np.log10(1.0 + cites)
    ax2.hist(log_cites, bins=30, color=CYAN, edgecolor="white", linewidth=0.5, alpha=0.88)
    med_log = np.log10(1.0 + np.median(cites))
    ax2.axvline(med_log, color=ROSE, linestyle="--", linewidth=1.6, label=f"Median: {int(np.median(cites))} cites")
    ax2.set_title("Citation Impact Distribution (Log Scale)")
    ax2.set_xlabel("log10(1 + Citation Count)")
    ax2.set_ylabel("Paper Count")
    ax2.yaxis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v/1000)}k" if v >= 1000 else str(int(v))))
    ax2.legend(loc="upper right", fontsize=8.5)
    style_axes(ax2)

    split_sizes = [gs_metrics["train_pairs"], gs_metrics["val_pairs"], gs_metrics["test_pairs"]]
    split_legend = [
        f"Train Edges — 85% ({gs_metrics['train_pairs']:,})",
        f"Validation — 5% ({gs_metrics['val_pairs']:,})",
        f"Held-Out Test — 10% ({gs_metrics['test_pairs']:,})"
    ]
    wedges, _ = ax3.pie(
        split_sizes,
        colors=[SKY, AMBER, EMERALD],
        startangle=140,
        wedgeprops=dict(width=0.40, edgecolor="white", linewidth=2)
    )
    ax3.text(0, 0, f"{gs_metrics['num_edges']:,}\nCitation Pairs", ha="center", va="center", fontsize=9.5, fontweight="bold", color=NAVY)
    ax3.legend(wedges, split_legend, loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8.5, frameon=True)
    ax3.set_title("Leakage-Safe Citation Split")

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "05_dataset_corpus_analytics.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


def chart_6_case_study_breakdown():
    rec = HybridRecommender()
    seed_title = "How Powerful are Graph Neural Networks?"
    pid, meta = rec.get_paper_by_title_or_id(seed_title)
    res = rec.recommend(seed_paper_id=pid, top_k=5, alpha=0.60)
    recs = res["recommendations"]

    labels = []
    for r in recs:
        t = r["title"]
        if len(t) > 38:
            t = t[:35] + "..."
        yr = int(r["year"]) if r.get("year") else "N/A"
        labels.append(f"#{r['rank']} {t}\n({yr} • {r.get('citationCount', 0):,} cites)")

    y = np.arange(len(recs))[::-1]
    sem_pct = [r["semantic_score"] * 100 for r in recs]
    graph_pct = [r["graph_score"] * 100 for r in recs]
    hyb_pct = [r["hybrid_score"] * 100 for r in recs]

    fig, ax = plt.subplots(figsize=(11.8, 5.1))
    fig.suptitle(f"Qualitative Case Study Breakdown — Seed: '{meta['title']}' (α = 0.60)",
                 fontsize=12.8, fontweight="bold", y=1.04)

    h = 0.25
    b_hyb = ax.barh(y + h, hyb_pct, height=h, color=INDIGO, label="Final Hybrid Score (%)", edgecolor="#0f172a", linewidth=0.5)
    b_sem = ax.barh(y, sem_pct, height=h, color=SKY, label="SciBERT Semantic Similarity (%)", edgecolor="#0f172a", linewidth=0.5)
    b_gph = ax.barh(y - h, graph_pct, height=h, color=CYAN, label="GraphSAGE Citation Proximity (%)", edgecolor="#0f172a", linewidth=0.5)

    for grp in (b_hyb, b_sem, b_gph):
        for bar in grp:
            w = bar.get_width()
            ax.text(w + 0.6, bar.get_y() + bar.get_height() / 2, f"{w:.1f}%",
                    va="center", ha="left", fontsize=8, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.set_xlabel("Alignment / Score (%)")
    ax.set_xlim(0, 108)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=8.8)
    style_axes(ax)

    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, "06_case_study_signal_breakdown.png")
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")
    return meta, recs


def main():
    with open("backend/models/graphsage_metrics.json", "r") as f:
        gs_metrics = json.load(f)
    with open("backend/models/evaluation_comparison.json", "r") as f:
        eval_comp = json.load(f)

    splits = torch.load("backend/models/edge_splits.pt")
    test_pairs = splits["test_pairs"]

    x_feat = F.normalize(torch.from_numpy(np.load("data/processed/graph/node_features.npy")), p=2, dim=-1)
    z_graph = torch.from_numpy(np.load("data/processed/graph/graph_embeddings.npy"))

    chart_1_training_curves(gs_metrics)
    chart_2_pos_neg_separation(gs_metrics, x_feat, splits)
    chart_3_ranking_comparison(eval_comp)
    sweep_rows = chart_4_alpha_sensitivity(x_feat, z_graph, test_pairs)
    chart_5_dataset_overview(gs_metrics)
    meta, top5_recs = chart_6_case_study_breakdown()

    summary_out = {
        "alpha_sweep": sweep_rows,
        "case_study_seed": {
            "title": meta.get("title"),
            "year": int(meta["year"]) if meta.get("year") else None,
            "citations": meta.get("citationCount"),
            "paperId": meta.get("paperId"),
        },
        "case_study_top5": [
            {
                "rank": r["rank"],
                "title": r["title"],
                "year": int(r["year"]) if r.get("year") else None,
                "venue": r.get("venue"),
                "citationCount": r.get("citationCount"),
                "hybrid_score": r["hybrid_score"],
                "semantic_score": r["semantic_score"],
                "graph_score": r["graph_score"],
                "explanation": r["explanation"],
            }
            for r in top5_recs
        ],
    }
    with open("backend/models/alpha_sweep_and_case_study.json", "w") as f:
        json.dump(summary_out, f, indent=2)
    print("All 6 presentation charts generated cleanly in docs/figures/!")


if __name__ == "__main__":
    main()

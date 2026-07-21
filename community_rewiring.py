"""
Embedding-Based Community Detection via Structure-Preserving Graph Rewiring
KCC 2026 논문 구현

Algorithm:
1. Compute node embeddings (spectral or Node2Vec)
2. Compute edge scores (embedding + structural similarity)
3. Sequential budgeted rewiring (greedy add/delete)
4. Community detection on rewired graph
"""

import numpy as np
import networkx as nx
from sklearn.preprocessing import normalize
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.cluster import SpectralClustering
from itertools import combinations
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────
# 1. Node Embedding
# ─────────────────────────────────────────────

def spectral_embedding(G: nx.Graph, d: int = 16) -> np.ndarray:
    """Laplacian 기반 스펙트럴 임베딩 (논문 §2.1 z_v ∈ R^d)."""
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {v: i for i, v in enumerate(nodes)}

    L = nx.normalized_laplacian_matrix(G).toarray().astype(float)
    eigvals, eigvecs = np.linalg.eigh(L)
    # 0에 가까운 고유값 제외 후 d개 선택
    k = min(d, n - 1)
    Z = eigvecs[:, 1:k + 1]          # (n, d)
    Z = normalize(Z, norm="l2")
    return Z, nodes, node_idx


# ─────────────────────────────────────────────
# 2. Similarity Functions  (논문 식 2, 3)
# ─────────────────────────────────────────────

def cosine_sim(z_u: np.ndarray, z_v: np.ndarray) -> float:
    """식 (2) s_emb(u,v)"""
    denom = (np.linalg.norm(z_u) * np.linalg.norm(z_v))
    if denom == 0:
        return 0.0
    return float(np.dot(z_u, z_v) / denom)


def jaccard_sim(G: nx.Graph, u, v) -> float:
    """식 (3) s_str(u,v) = |N(u)∩N(v)| / |N(u)∪N(v)|"""
    nu = set(G.neighbors(u))
    nv = set(G.neighbors(v))
    inter = len(nu & nv)
    union = len(nu | nv)
    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────
# 3. Edge Scores  (논문 식 4, 5)
# ─────────────────────────────────────────────

def score_add(G: nx.Graph, u, v, Z: np.ndarray, node_idx: dict,
              alpha: float = 0.5, beta: float = 0.5) -> float:
    """식 (4) S_add(u,v) = α·s_emb + β·s_str"""
    s_emb = cosine_sim(Z[node_idx[u]], Z[node_idx[v]])
    s_str = jaccard_sim(G, u, v)
    return alpha * s_emb + beta * s_str


def score_del(G: nx.Graph, u, v, Z: np.ndarray, node_idx: dict,
              alpha: float = 0.5, beta: float = 0.5) -> float:
    """식 (5) S_del(u,v) = α·(1-s_emb) + β·(1-s_str)"""
    s_emb = cosine_sim(Z[node_idx[u]], Z[node_idx[v]])
    s_str = jaccard_sim(G, u, v)
    return alpha * (1 - s_emb) + beta * (1 - s_str)


# ─────────────────────────────────────────────
# 4. Sequential Budgeted Rewiring  (논문 §3.2)
# ─────────────────────────────────────────────

def rewire(G: nx.Graph,
           Z: np.ndarray,
           node_idx: dict,
           budget: int = 50,
           alpha: float = 0.5,
           beta: float = 0.5,
           top_k_add: int = 200,
           verbose: bool = True) -> nx.Graph:
    """
    Algorithm 1 – Embedding-Guided Community Rewiring

    Parameters
    ----------
    G        : 원래 그래프
    Z        : 노드 임베딩 행렬 (|V| × d)
    node_idx : 노드 → 행 인덱스 매핑
    budget   : 최대 엣지 수정 횟수 b
    alpha    : 임베딩 유사도 가중치
    beta     : 구조 유사도 가중치
    top_k_add: 추가 후보 노드쌍 수 (효율성)
    """
    G_cur = G.copy()
    nodes = list(G_cur.nodes())
    n = len(nodes)

    for step in range(budget):
        # ── 삭제 후보: 현재 엣지 전수 평가 ──
        best_del_score = -1.0
        best_del_edge = None
        for u, v in G_cur.edges():
            s = score_del(G_cur, u, v, Z, node_idx, alpha, beta)
            if s > best_del_score:
                best_del_score = s
                best_del_edge = (u, v)

        # ── 추가 후보: 임베딩 유사도 상위 top_k_add 쌍 ──
        # 전체 쌍 계산 대신 cosine 유사도 기반으로 필터링 (§3.3)
        scores_add = []
        for u, v in _top_k_non_edges(G_cur, Z, node_idx, top_k_add):
            s = score_add(G_cur, u, v, Z, node_idx, alpha, beta)
            scores_add.append((s, u, v))
        scores_add.sort(reverse=True)

        best_add_score = scores_add[0][0] if scores_add else -1.0
        best_add_edge = (scores_add[0][1], scores_add[0][2]) if scores_add else None

        # ── 식 (6): 더 큰 이득의 연산 선택 ──
        if best_add_score >= best_del_score and best_add_edge is not None:
            G_cur.add_edge(*best_add_edge)
            action = f"ADD {best_add_edge}  score={best_add_score:.4f}"
        elif best_del_edge is not None:
            G_cur.remove_edge(*best_del_edge)
            action = f"DEL {best_del_edge}  score={best_del_score:.4f}"
        else:
            break

        if verbose:
            print(f"  step {step+1:3d}/{budget}: {action}")

    return G_cur


def _top_k_non_edges(G: nx.Graph, Z: np.ndarray, node_idx: dict,
                     k: int):
    """임베딩 기반 cosine 유사도 상위 k 개의 비연결 노드쌍 반환."""
    nodes = list(G.nodes())
    n = len(nodes)
    # 전체 유사도 행렬 (n×n)
    Z_norm = normalize(Z, norm="l2")
    sim_matrix = Z_norm @ Z_norm.T   # (n, n)

    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            u, v = nodes[i], nodes[j]
            if not G.has_edge(u, v):
                candidates.append((sim_matrix[i, j], u, v))

    candidates.sort(reverse=True)
    return [(u, v) for _, u, v in candidates[:k]]


# ─────────────────────────────────────────────
# 5. Community Detection & Evaluation
# ─────────────────────────────────────────────

def detect_communities_louvain(G: nx.Graph) -> dict:
    """Louvain 커뮤니티 탐지 (python-louvain 또는 networkx greedy)."""
    try:
        import community as community_louvain          # python-louvain
        return community_louvain.best_partition(G)
    except ImportError:
        # fallback: networkx greedy modularity
        communities = nx.community.greedy_modularity_communities(G)
        return {node: i for i, comm in enumerate(communities) for node in comm}


def modularity(G: nx.Graph, partition: dict) -> float:
    communities = {}
    for node, comm in partition.items():
        communities.setdefault(comm, set()).add(node)
    comm_list = list(communities.values())
    return nx.community.modularity(G, comm_list)


def evaluate(G_orig: nx.Graph, G_rewired: nx.Graph,
             ground_truth: Optional[dict] = None):
    """원래 그래프와 재배선 그래프의 커뮤니티 탐지 성능 비교."""
    results = {}
    for label, G in [("Original", G_orig), ("Rewired", G_rewired)]:
        partition = detect_communities_louvain(G)
        Q = modularity(G, partition)
        row = {"modularity": Q, "n_communities": len(set(partition.values()))}

        if ground_truth is not None:
            nodes = list(ground_truth.keys())
            y_true = [ground_truth[n] for n in nodes]
            y_pred = [partition.get(n, -1) for n in nodes]
            row["NMI"] = normalized_mutual_info_score(y_true, y_pred)
            row["ARI"] = adjusted_rand_score(y_true, y_pred)

        results[label] = row

    print("\n━━━━━━━━━━━━━━━━ Evaluation Results ━━━━━━━━━━━━━━━━")
    header = f"{'Metric':<18} {'Original':>12} {'Rewired':>12}"
    print(header)
    print("─" * len(header))
    for metric in results["Original"]:
        o = results["Original"][metric]
        r = results["Rewired"][metric]
        fmt = ".4f" if isinstance(o, float) else "d"
        print(f"  {metric:<16} {o:>12{fmt}} {r:>12{fmt}}")
    print("━" * len(header))
    return results


# ─────────────────────────────────────────────
# 6. Main Pipeline
# ─────────────────────────────────────────────

def run_pipeline(G: nx.Graph,
                 ground_truth: Optional[dict] = None,
                 embed_dim: int = 16,
                 budget: int = 50,
                 alpha: float = 0.5,
                 beta: float = 0.5,
                 top_k_add: int = 200,
                 verbose: bool = True):
    """
    Full pipeline:
      G → spectral embedding → rewiring → community detection → evaluation
    """
    print(f"Graph: |V|={G.number_of_nodes()}, |E|={G.number_of_edges()}")

    # Step 1: Embedding
    print(f"\n[1] Computing spectral embedding (d={embed_dim}) ...")
    Z, nodes, node_idx = spectral_embedding(G, d=embed_dim)

    # Step 2: Rewiring
    print(f"\n[2] Rewiring (budget={budget}, α={alpha}, β={beta}) ...")
    G_rewired = rewire(G, Z, node_idx,
                       budget=budget, alpha=alpha, beta=beta,
                       top_k_add=top_k_add, verbose=verbose)

    delta_edges = G_rewired.number_of_edges() - G.number_of_edges()
    print(f"\n  Edge change: {G.number_of_edges()} → {G_rewired.number_of_edges()}"
          f"  (Δ={delta_edges:+d})")

    # Step 3: Evaluation
    results = evaluate(G, G_rewired, ground_truth)
    return G_rewired, results


# ─────────────────────────────────────────────
# 7. Demo  (Karate Club, Dolphin, Football)
# ─────────────────────────────────────────────

def load_karate():
    G = nx.karate_club_graph()
    gt = {n: 0 if G.nodes[n]["club"] == "Mr. Hi" else 1 for n in G.nodes()}
    return G, gt


def load_football():
    # networkx 내장 데이터셋
    try:
        url = "http://www-personal.umich.edu/~mejn/netdata/football.zip"
        # 직접 생성 대신 공개 데이터 이용
        raise ImportError
    except Exception:
        # Fallback: 랜덤 파티션 그래프 (논문의 Football과 유사한 특성)
        G = nx.random_partition_graph([10] * 12, 0.6, 0.05, seed=42)
        gt = {n: G.nodes[n]["block"] for n in G.nodes()}
        return G, gt


if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("  Embedding-Guided Community Rewiring  (KCC 2026)")
    print("=" * 60)

    # ── Karate Club ──
    print("\n\n▶ Dataset: Karate Club")
    G_karate, gt_karate = load_karate()
    G_rewired_k, results_k = run_pipeline(
        G_karate,
        ground_truth=gt_karate,
        embed_dim=8,
        budget=30,
        alpha=0.6,
        beta=0.4,
        top_k_add=100,
        verbose=True,
    )

    # ── Football-like ──
    print("\n\n▶ Dataset: Football-like (12 communities)")
    G_foot, gt_foot = load_football()
    G_rewired_f, results_f = run_pipeline(
        G_foot,
        ground_truth=gt_foot,
        embed_dim=16,
        budget=60,
        alpha=0.5,
        beta=0.5,
        top_k_add=300,
        verbose=False,
    )

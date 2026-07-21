"""
Embedding-Based Community Detection via Structure-Preserving Graph Rewiring
KCC 2026 – Main entry point

Usage examples:
  python main.py --dataset karate --embed spectral
  python main.py --dataset karate --embed node2vec --budget 30
  python main.py --dataset dolphins --embed gcn --epochs 200 --embed_dim 32
  python main.py --dataset karate --embed dgi --budget 40 --alpha 0.6 --beta 0.4
  python main.py --dataset karate --embed graphmae --epochs 300 --verbose
  python main.py --dataset karate --embed all   # compare all methods
"""

import argparse
import time
import numpy as np
import networkx as nx
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import normalize

# ─────────────────────────────────────────────────────────────────
# Embedding dispatcher
# ─────────────────────────────────────────────────────────────────
EMBED_METHODS = ["spectral", "node2vec", "gcn", "graphsage", "gat"]

def get_embedding(method: str, G: nx.Graph, args) -> np.ndarray:
    """각 임베딩 모듈을 로드하여 (|V|, d) 임베딩 행렬 반환."""
    kwargs = dict(
        d=args.embed_dim,
        hidden=args.hidden,
        epochs=args.epochs,
        lr=args.lr,
        # node2vec specific
        walk_length=args.walk_length,
        num_walks=args.num_walks,
        p=args.p,
        q=args.q,
        window=args.window,
    )
    if method == "spectral":
        from embeddings.spectral import get_embedding as fn
    elif method == "node2vec":
        from embeddings.node2vec_emb import get_embedding as fn
    elif method == "gcn":
        from embeddings.gcn_emb import get_embedding as fn
    elif method == "graphsage":
        from embeddings.graphsage_emb import get_embedding as fn
    elif method == "gat":
        from embeddings.gat_emb import get_embedding as fn
    else:
        raise ValueError(f"Unknown embedding method: {method}")
    return fn(G, **kwargs)


# ─────────────────────────────────────────────────────────────────
# Similarity functions  (논문 식 2, 3)
# ─────────────────────────────────────────────────────────────────

def cosine_sim_matrix(Z: np.ndarray) -> np.ndarray:
    """전체 (n×n) 코사인 유사도 행렬."""
    Zn = normalize(Z, norm="l2")
    return Zn @ Zn.T


def jaccard_sim(G: nx.Graph, u, v) -> float:
    nu = set(G.neighbors(u)); nv = set(G.neighbors(v))
    inter = len(nu & nv); union = len(nu | nv)
    return inter / union if union > 0 else 0.0


# ─────────────────────────────────────────────────────────────────
# Edge scoring  (논문 식 4, 5)
# ─────────────────────────────────────────────────────────────────

def score_add(sim_mat, node_idx, G, u, v, alpha, beta):
    s_emb = float(sim_mat[node_idx[u], node_idx[v]])
    s_str = jaccard_sim(G, u, v)
    return alpha * s_emb + beta * s_str


def score_del(sim_mat, node_idx, G, u, v, alpha, beta):
    s_emb = float(sim_mat[node_idx[u], node_idx[v]])
    s_str = jaccard_sim(G, u, v)
    return alpha * (1 - s_emb) + beta * (1 - s_str)


# ─────────────────────────────────────────────────────────────────
# Top-K non-edge candidates (효율적 탐색)
# ─────────────────────────────────────────────────────────────────

def top_k_non_edges(G: nx.Graph, sim_mat: np.ndarray,
                    nodes: list, k: int):
    n = len(nodes)
    candidates = []
    for i in range(n):
        for j in range(i + 1, n):
            u, v = nodes[i], nodes[j]
            if not G.has_edge(u, v):
                candidates.append((sim_mat[i, j], u, v))
    candidates.sort(reverse=True)
    return [(u, v) for _, u, v in candidates[:k]]


# ─────────────────────────────────────────────────────────────────
# Sequential Budgeted Rewiring  (논문 §3.2, 식 6-8)
# ─────────────────────────────────────────────────────────────────

def rewire(G: nx.Graph, Z: np.ndarray, nodes: list,
           budget: int, alpha: float, beta: float,
           top_k_add: int, verbose: bool) -> nx.Graph:

    node_idx = {v: i for i, v in enumerate(nodes)}
    sim_mat = cosine_sim_matrix(Z)
    G_cur = G.copy()

    added, deleted = 0, 0
    for step in range(budget):
        # ── 삭제 후보 (모든 현재 엣지) ──
        best_del, best_del_e = -1.0, None
        for u, v in G_cur.edges():
            s = score_del(sim_mat, node_idx, G_cur, u, v, alpha, beta)
            if s > best_del:
                best_del, best_del_e = s, (u, v)

        # ── 추가 후보 (임베딩 상위 K 비연결 쌍) ──
        add_cands = top_k_non_edges(G_cur, sim_mat, nodes, top_k_add)
        best_add, best_add_e = -1.0, None
        for u, v in add_cands:
            s = score_add(sim_mat, node_idx, G_cur, u, v, alpha, beta)
            if s > best_add:
                best_add, best_add_e = s, (u, v)

        # ── 식 (6): argmax 선택 ──
        if best_add >= best_del and best_add_e is not None:
            G_cur.add_edge(*best_add_e)
            added += 1
            if verbose:
                print(f"  step {step+1:3d}/{budget}: ADD {best_add_e}  score={best_add:.4f}")
        elif best_del_e is not None:
            G_cur.remove_edge(*best_del_e)
            deleted += 1
            if verbose:
                print(f"  step {step+1:3d}/{budget}: DEL {best_del_e}  score={best_del:.4f}")
        else:
            print(f"  [Early stop at step {step+1}]")
            break

    if not verbose:
        print(f"  Rewiring done: +{added} added, -{deleted} deleted")
    return G_cur


# ─────────────────────────────────────────────────────────────────
# Community Detection & Evaluation
# ─────────────────────────────────────────────────────────────────

CD_METHODS = ["louvain", "leiden", "infomap", "label_propagation", "girvan_newman", "greedy_modularity"]


def detect_communities(G: nx.Graph, method: str = "louvain") -> dict:
    """
    Community detection dispatcher.

    method:
      louvain           – python-louvain (greedy modularity 폴백)
      leiden            – leidenalg (Traag et al. 2019)
      infomap           – infomap 패키지 (map equation)
      label_propagation – networkx LPA (빠르나 비결정론적)
      girvan_newman     – edge-betweenness 제거 (느림, 소규모 권장)
    """
    method = method.lower()

    # ── Louvain ──────────────────────────────────────────────────
    if method == "louvain":
        import community as community_louvain
        return community_louvain.best_partition(G)

    # ── Leiden ───────────────────────────────────────────────────
    elif method == "leiden":
        import leidenalg
        import igraph as ig
        # networkx → igraph 변환
        nodes = list(G.nodes())
        node_idx = {v: i for i, v in enumerate(nodes)}
        ig_G = ig.Graph(n=len(nodes),
                        edges=[(node_idx[u], node_idx[v]) for u, v in G.edges()])
        partition = leidenalg.find_partition(ig_G,
                                             leidenalg.ModularityVertexPartition)
        return {nodes[i]: cid
                for cid, members in enumerate(partition)
                for i in members}

    # ── Infomap ──────────────────────────────────────────────────
    elif method == "infomap":
        from infomap import Infomap
        im = Infomap(silent=True)
        nodes = list(G.nodes())
        node_idx = {v: i for i, v in enumerate(nodes)}
        for u, v in G.edges():
            im.add_link(node_idx[u], node_idx[v])
        im.run()
        # node_id → module_id (0-based)
        id_to_module = {node_id: m - 1
                        for node_id, m in im.modules}
        return {nodes[i]: id_to_module.get(i, 0) for i in range(len(nodes))}

    # ── Label Propagation ────────────────────────────────────────
    elif method == "label_propagation":
        comms = nx.community.label_propagation_communities(G)
        return {node: i for i, c in enumerate(comms) for node in c}

    # ── Girvan-Newman ────────────────────────────────────────────
    elif method == "girvan_newman":
        # 최적 커뮤니티 수: Q가 최대가 되는 단계까지 분리
        comp = nx.community.girvan_newman(G)
        best_part, best_Q = None, -1.0
        for communities in comp:
            part = {node: i for i, c in enumerate(communities) for node in c}
            Q = compute_modularity(G, part)
            if Q > best_Q:
                best_Q, best_part = Q, part
            else:
                break  # Q가 떨어지면 조기 종료
        return best_part

    # ── Greedy Modularity (CNM) ──────────────────────────────────
    elif method == "greedy_modularity":
        comms = nx.community.greedy_modularity_communities(G)
        return {node: i for i, c in enumerate(comms) for node in c}

    else:
        raise ValueError(f"Unknown CD method: {method}. "
                         f"Choose from {CD_METHODS}")


def compute_modularity(G: nx.Graph, partition: dict) -> float:
    communities = {}
    for node, c in partition.items():
        communities.setdefault(c, set()).add(node)
    return nx.community.modularity(G, list(communities.values()))


def _build_label_vectors(true_labels: dict, detected_labels: dict) -> tuple:
    """
    두 레이블 딕셔너리의 합집합 노드 기준으로 벡터를 생성합니다.
    한쪽에만 있는 노드는 -1로 처리합니다.
    """
    nodes = sorted(set(true_labels) | set(detected_labels))
    y_true = [true_labels.get(node, -1) for node in nodes]
    y_pred = [detected_labels.get(node, -1) for node in nodes]
    return y_true, y_pred


def community_summary(partition: dict) -> dict:
    """커뮤니티별 노드 목록과 크기를 반환."""
    comms = {}
    for node, cid in partition.items():
        comms.setdefault(cid, []).append(node)
    return {cid: sorted(members) for cid, members in sorted(comms.items())}


def evaluate(G_orig, G_rewired, ground_truth=None, cd_method="louvain") -> dict:
    results = {}
    for label, G in [("Original", G_orig), ("Rewired", G_rewired)]:
        part = detect_communities(G, method=cd_method)
        Q = compute_modularity(G, part)
        row = {
            "modularity": Q,
            "n_comm": len(set(part.values())),
            "partition": part,
            "community_detail": community_summary(part),
        }
        if ground_truth is not None:
            y_true, y_pred = _build_label_vectors(ground_truth, part)
            row["NMI"] = normalized_mutual_info_score(y_true, y_pred)
            row["ARI"] = adjusted_rand_score(y_true, y_pred)
        results[label] = row
    return results


_SKIP_PRINT = {"partition", "community_detail"}

def print_results(results: dict, embed_method: str):
    metrics = [m for m in results["Original"] if m not in _SKIP_PRINT]
    w = max(len(m) for m in metrics) + 2
    print(f"\n  {'Metric':<{w}} {'Original':>12} {'Rewired':>12}  {'Δ':>8}")
    print("  " + "─" * (w + 36))
    for m in metrics:
        o = results["Original"][m]
        r = results["Rewired"][m]
        if isinstance(o, float):
            delta = r - o
            arrow = "↑" if delta > 0 else ("↓" if delta < 0 else "─")
            print(f"  {m:<{w}} {o:>12.4f} {r:>12.4f}  {arrow} {abs(delta):.4f}")
        else:
            print(f"  {m:<{w}} {o:>12d} {r:>12d}")


# ─────────────────────────────────────────────────────────────────
# Result Saving
# ─────────────────────────────────────────────────────────────────

def build_filename(args, embed_method: str) -> str:
    """
    파일명 규칙:
    {embed}_{dataset}_b{budget}_a{alpha}_b{beta}_d{dim}_ep{epochs}.txt
    Node2Vec: +_p{p}_q{q}  /  GraphMAE: +_mr{mask_ratio}  /  BGRL: +_tau{tau}
    """
    name = f"{embed_method}_{args.dataset}_cd{args.cd}_b{args.budget}"
    name += f"_alpha{args.alpha}_beta{args.beta}_dim{args.embed_dim}"
    if embed_method in ("gcn", "graphsage", "gat"):
        name += f"_ep{args.epochs}_lr{args.lr}"
    if embed_method == "node2vec":
        name += f"_p{args.p}_q{args.q}_walks{args.num_walks}"
    return name + ".dat"


def fmt(val, na=False) -> str:
    if na or val is None:
        return "NA"
    if isinstance(val, float):
        return f"{val:.6f}"
    return str(val)


def save_results(G_orig: nx.Graph, G_rewired: nx.Graph,
                 results: dict, args, embed_method: str,
                 timing: dict, ground_truth=None):
    """
    ./dataset/{dataset}/ 에 결과 텍스트 파일 저장.
    ground_truth 없는 데이터셋은 NMI/ARI → NA.
    """
    import os
    from datetime import datetime

    out_dir = os.path.join("dataset", args.dataset)
    os.makedirs(out_dir, exist_ok=True)

    filename = build_filename(args, embed_method)
    filepath = os.path.join(out_dir, filename)

    has_gt = ground_truth is not None and "NMI" in results["Original"]
    orig = results["Original"]
    rew  = results["Rewired"]

    lines = []
    sep  = "=" * 65
    sep2 = "-" * 65

    lines += [
        sep,
        "  Embedding-Guided Community Rewiring  (KCC 2026)",
        "  Result Report",
        sep,
        f"  Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "[ Experiment Settings ]",
        sep2,
        f"  Dataset          : {args.dataset}",
        f"  Embedding method : {embed_method}",
        f"  CD method        : {args.cd}",
        f"  Embed dim (d)    : {args.embed_dim}",
        f"  Budget (b)       : {args.budget}",
        f"  Alpha (α)        : {args.alpha}",
        f"  Beta  (β)        : {args.beta}",
        f"  Top-K add cands  : {args.top_k_add}",
        f"  Seed             : {args.seed}",
    ]
    if embed_method in ("gcn", "graphsage", "gat"):
        lines += [
            f"  Hidden dim       : {args.hidden}",
            f"  Epochs           : {args.epochs}",
            f"  Learning rate    : {args.lr}",
        ]
    if embed_method == "node2vec":
        lines += [
            f"  Walk length      : {args.walk_length}",
            f"  Num walks        : {args.num_walks}",
            f"  p / q            : {args.p} / {args.q}",
            f"  Window           : {args.window}",
        ]

    lines += [
        "",
        "[ Graph Statistics ]",
        sep2,
        f"  {'':20} {'Original':>12} {'Rewired':>12}",
        f"  {'Nodes |V|':20} {G_orig.number_of_nodes():>12} {G_rewired.number_of_nodes():>12}",
        f"  {'Edges |E|':20} {G_orig.number_of_edges():>12} {G_rewired.number_of_edges():>12}",
        f"  {'Edge Δ':20} {'':>12} {G_rewired.number_of_edges()-G_orig.number_of_edges():>+12}",
        f"  {'Communities':20} {orig['n_comm']:>12} {rew['n_comm']:>12}",
        "",
        "[ Evaluation Metrics ]",
        sep2,
        f"  {'Metric':20} {'Original':>12} {'Rewired':>12} {'Delta':>10}",
        sep2,
    ]

    def metric_line(name, key):
        o = fmt(orig.get(key), na=not has_gt and key != "modularity")
        r = fmt(rew.get(key),  na=not has_gt and key != "modularity")
        if o != "NA" and r != "NA":
            delta = fmt(rew.get(key) - orig.get(key))
        else:
            delta = "NA"
        return f"  {name:20} {o:>12} {r:>12} {delta:>10}"

    lines += [
        metric_line("Modularity (Q)",  "modularity"),
        metric_line("NMI",             "NMI"),
        metric_line("ARI",             "ARI"),
        "",
        "[ Timing ]",
        sep2,
        f"  Embedding time   : {timing.get('embed', 0):.4f} s",
        f"  Rewiring time    : {timing.get('rewire', 0):.4f} s",
        f"  Evaluation time  : {timing.get('eval', 0):.4f} s",
        f"  Total time       : {sum(timing.values()):.4f} s",
        "",
        "[ Community Detail – Original ]",
        sep2,
    ]
    for cid, members in orig["community_detail"].items():
        lines.append(f"  Community {cid:>3} (size={len(members):>4}): {members}")

    lines += [
        "",
        "[ Community Detail – Rewired ]",
        sep2,
    ]
    for cid, members in rew["community_detail"].items():
        lines.append(f"  Community {cid:>3} (size={len(members):>4}): {members}")

    if has_gt and ground_truth:
        gt_comms = {}
        for node, cid in ground_truth.items():
            gt_comms.setdefault(cid, []).append(node)
        lines += [
            "",
            "[ Ground Truth Communities ]",
            sep2,
        ]
        for cid, members in sorted(gt_comms.items()):
            lines.append(f"  Community {cid:>3} (size={len(members):>4}): {sorted(members)}")

    lines += ["", sep]

    content = "\n".join(lines)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"\n  [Saved] {filepath}")
    return filepath


# ─────────────────────────────────────────────────────────────────
# Budget Search Experiment
# ─────────────────────────────────────────────────────────────────

def rewire_incremental(G: nx.Graph, Z: np.ndarray, nodes: list,
                       budget_max: int, alpha: float, beta: float,
                       top_k_add: int):
    """
    b=1 ~ budget_max 까지 한 스텝씩 rewiring을 수행하며
    각 단계의 그래프 스냅샷과 edge score를 기록합니다.
    Returns: list of (b, G_snapshot, marginal_score, action)
    """
    node_idx = {v: i for i, v in enumerate(nodes)}
    sim_mat = cosine_sim_matrix(Z)
    G_cur = G.copy()
    history = []  # (b, G_copy, score, action_str)

    for step in range(1, budget_max + 1):
        best_del, best_del_e = -1.0, None
        for u, v in G_cur.edges():
            s = score_del(sim_mat, node_idx, G_cur, u, v, alpha, beta)
            if s > best_del:
                best_del, best_del_e = s, (u, v)

        add_cands = top_k_non_edges(G_cur, sim_mat, nodes, top_k_add)
        best_add, best_add_e = -1.0, None
        for u, v in add_cands:
            s = score_add(sim_mat, node_idx, G_cur, u, v, alpha, beta)
            if s > best_add:
                best_add, best_add_e = s, (u, v)

        if best_add >= best_del and best_add_e is not None:
            G_cur.add_edge(*best_add_e)
            history.append((step, G_cur.copy(), best_add, "ADD"))
        elif best_del_e is not None:
            G_cur.remove_edge(*best_del_e)
            history.append((step, G_cur.copy(), best_del, "DEL"))
        else:
            break  # 더 이상 개선 없음

    return history


def run_budget_search(G: nx.Graph, ground_truth, embed_method: str, args):
    """
    Budget Sensitivity Analysis:
    b = 1 ~ budget_max 구간을 sweep하며 Q / NMI / ARI 변화를 추적.

    두 가지 추천 기준:
    1. Elbow (한계이득 급감점): marginal ΔQ가 최초 ΔQ의 threshold% 아래로 떨어지는 지점
    2. Relative budget: b* / |E| 비율 출력
    """
    budget_max  = args.budget_max
    threshold   = args.elbow_threshold   # marginal gain drop ratio
    nodes       = list(G.nodes())
    E0          = G.number_of_edges()

    # budget_max 자동 설정: 지정 안 하면 |E|의 50%
    if budget_max <= 0:
        budget_max = max(10, int(E0 * 0.5))

    print(f"\n  [Budget Search]  embed={embed_method.upper()}, "
          f"b_max={budget_max}, |E|={E0}")

    # 임베딩 (1회만)
    import time
    t0 = time.time()
    Z = get_embedding(embed_method, G, args)
    print(f"  Embedding time : {time.time()-t0:.2f}s")

    cd = args.cd

    # baseline (b=0)
    part0  = detect_communities(G, method=cd)
    Q0     = compute_modularity(G, part0)
    has_gt = ground_truth is not None
    if has_gt:
        y_true0, y_pred0 = _build_label_vectors(ground_truth, part0)
        NMI0 = normalized_mutual_info_score(y_true0, y_pred0)
        ARI0 = adjusted_rand_score(y_true0, y_pred0)
    else:
        NMI0 = ARI0 = None

    # incremental rewiring
    history = rewire_incremental(G, Z, nodes, budget_max,
                                 args.alpha, args.beta, args.top_k_add)

    # 각 b에서 평가
    records = []   # (b, Q, NMI, ARI, score, action)
    for b, G_b, score, action in history:
        part = detect_communities(G_b, method=cd)
        Q    = compute_modularity(G_b, part)
        if has_gt:
            y_true_b, y_pred_b = _build_label_vectors(ground_truth, part)
            NMI = normalized_mutual_info_score(y_true_b, y_pred_b)
            ARI = adjusted_rand_score(y_true_b, y_pred_b)
        else:
            NMI = ARI = None
        records.append((b, Q, NMI, ARI, score, action))

    # ── 출력 테이블 ──
    print(f"\n  b=0 (baseline)  Q={Q0:.4f}"
          + (f"  NMI={NMI0:.4f}  ARI={ARI0:.4f}" if has_gt else ""))
    print()

    col = "  {:>4}  {:>7}  {:>7}  {:>7}  {:>7}  {:>7}  {:>5}  {}"
    print(col.format("b", "Q", "ΔQ", "NMI", "ΔNMI", "ARI", "ΔARI", "action")
          if has_gt else
          "  {:>4}  {:>7}  {:>7}  {:>5}  {}".format("b", "Q", "ΔQ", "score", "action"))
    print("  " + "─" * 68)

    prev_dQ = None
    elbow_b = None
    for b, Q, NMI, ARI, score, action in records:
        dQ   = Q - Q0
        dNMI = (NMI - NMI0) if has_gt else None
        dARI = (ARI - ARI0) if has_gt else None

        # elbow 감지
        if prev_dQ is not None and prev_dQ > 1e-6:
            marginal = (dQ - prev_dQ) / prev_dQ  # relative change
            if elbow_b is None and abs(marginal) < threshold:
                elbow_b = b - 1

        bar = "#" * min(int(dQ * 100), 20) if dQ > 0 else ""
        if has_gt:
            print(f"  {b:>4}  {Q:>7.4f}  {dQ:>+7.4f}  "
                  f"{NMI:>7.4f}  {dNMI:>+7.4f}  "
                  f"{ARI:>7.4f}  {dARI:>+7.4f}  {action:<3}  {bar}")
        else:
            print(f"  {b:>4}  {Q:>7.4f}  {dQ:>+7.4f}  {score:>7.4f}  {action}  {bar}")
        prev_dQ = dQ

    # ── 추천 요약 ──
    if not records:
        print("  (no improvement steps found)")
        return

    best_b_Q   = max(records, key=lambda x: x[1])[0]
    best_b_NMI = max(records, key=lambda x: x[2] if x[2] is not None else -1)[0]

    print(f"\n  {'─'*50}")
    print(f"  Recommended budget (b*):")
    print(f"    Best Q      : b={best_b_Q:>3}  ({best_b_Q/E0*100:.1f}% of |E|={E0})")
    if has_gt:
        print(f"    Best NMI    : b={best_b_NMI:>3}  ({best_b_NMI/E0*100:.1f}% of |E|={E0})")
    if elbow_b:
        print(f"    Elbow point : b={elbow_b:>3}  ({elbow_b/E0*100:.1f}% of |E|={E0})"
              f"  [marginal gain < {threshold*100:.0f}% of prev]")
    else:
        print(f"    Elbow point : not detected (gains remain significant up to b={budget_max})")

    # 경험적 가이드라인
    ratio = best_b_Q / E0
    print(f"\n  Rule-of-thumb: b ≈ {ratio*100:.0f}% × |E|")
    print(f"  For this graph size (|V|={G.number_of_nodes()}, |E|={E0}):")
    print(f"    Conservative : b = {max(1, int(E0*0.05)):>3}  (~5%  of |E|)")
    print(f"    Moderate     : b = {max(1, int(E0*0.10)):>3}  (~10% of |E|)")
    print(f"    Aggressive   : b = {max(1, int(E0*0.20)):>3}  (~20% of |E|)")


# ─────────────────────────────────────────────────────────────────
# Full Pipeline
# ─────────────────────────────────────────────────────────────────

def run_single(G, ground_truth, embed_method, args, save=True):
    nodes = list(G.nodes())
    timing = {}

    print(f"\n  Embedding method : {embed_method.upper()}")
    print(f"  CD method        : {args.cd.upper()}")
    t0 = time.time()
    Z = get_embedding(embed_method, G, args)
    timing["embed"] = time.time() - t0
    print(f"  Embedding time   : {timing['embed']:.2f}s  shape={Z.shape}")

    t1 = time.time()
    G_rewired = rewire(
        G, Z, nodes,
        budget=args.budget,
        alpha=args.alpha,
        beta=args.beta,
        top_k_add=args.top_k_add,
        verbose=args.verbose,
    )
    timing["rewire"] = time.time() - t1
    print(f"  Rewiring time    : {timing['rewire']:.2f}s")
    print(f"  Edges: {G.number_of_edges()} → {G_rewired.number_of_edges()}"
          f"  (Δ={G_rewired.number_of_edges()-G.number_of_edges():+d})")

    t2 = time.time()
    results = evaluate(G, G_rewired, ground_truth, cd_method=args.cd)
    timing["eval"] = time.time() - t2

    print_results(results, embed_method)

    if save and not getattr(args, "no_save", False):
        save_results(G, G_rewired, results, args, embed_method,
                     timing, ground_truth)

    return results


# ─────────────────────────────────────────────────────────────────
# Argument Parser
# ─────────────────────────────────────────────────────────────────

def build_parser():
    p = argparse.ArgumentParser(
        description="Embedding-Guided Community Rewiring (KCC 2026)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ── Dataset ──
    p.add_argument("--dataset", "-d", type=str, default="karate",
                   help="데이터셋 이름 (dataset/{name}/ 폴더가 존재해야 함)")

    # ── Community Detection ──
    p.add_argument("--cd", type=str, default="louvain",
                   choices=CD_METHODS,
                   help="커뮤니티 탐지 방법: louvain / leiden / infomap / "
                        "label_propagation / girvan_newman / greedy_modularity")

    # ── Embedding ──
    p.add_argument("--embed", "-e", type=str, default="spectral",
                   choices=EMBED_METHODS + ["all"],
                   help="노드 임베딩 방법 (all: 모든 방법 비교)")
    p.add_argument("--embed_dim", type=int, default=128,
                   help="임베딩 차원 d")
    p.add_argument("--hidden", type=int, default=256,
                   help="GNN hidden layer 차원")
    p.add_argument("--epochs", type=int, default=100,
                   help="GNN 학습 epoch 수")
    p.add_argument("--lr", type=float, default=0.01,
                   help="GNN 학습률")

    # ── Node2Vec ──
    p.add_argument("--walk_length", type=int, default=80)
    p.add_argument("--num_walks", type=int, default=10)
    p.add_argument("--p", type=float, default=1.0, help="Node2Vec return param")
    p.add_argument("--q", type=float, default=1.0, help="Node2Vec in-out param")
    p.add_argument("--window", type=int, default=5, help="Word2Vec window size")

    # ── Rewiring ──
    p.add_argument("--budget", "-b", type=int, default=30,
                   help="최대 엣지 수정 횟수 b")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="임베딩 유사도 가중치 α")
    p.add_argument("--beta", type=float, default=0.5,
                   help="구조 유사도 가중치 β")
    p.add_argument("--top_k_add", type=int, default=200,
                   help="엣지 추가 후보 수 (효율성)")

    # ── Budget Search ──
    p.add_argument("--budget_search", action="store_true",
                   help="budget sensitivity 실험 (b=1~budget_max 스윕)")
    p.add_argument("--budget_max", type=int, default=0,
                   help="budget search 최대값 (0이면 |E|의 50%% 자동 설정)")
    p.add_argument("--elbow_threshold", type=float, default=0.05,
                   help="elbow 감지 기준: 이전 대비 marginal ΔQ 변화율 임계값")

    # ── Misc ──
    p.add_argument("--verbose", "-v", action="store_true",
                   help="각 rewiring 스텝 출력")
    p.add_argument("--no_save", action="store_true",
                   help="결과 파일 저장 안 함")
    p.add_argument("--seed", type=int, default=42)

    return p


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = build_parser()
    args = parser.parse_args()

    # reproducibility
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        import torch; torch.manual_seed(args.seed)
    except ImportError:
        pass

    print("=" * 62)
    print("  Embedding-Guided Community Rewiring  (KCC 2026)")
    print("=" * 62)
    print(f"\n  Dataset: {args.dataset.upper()}")

    from datasets import load_dataset
    G, ground_truth = load_dataset(args.dataset)
    # 노드를 sorted 순서로 일관되게 0..n-1 로 재매핑
    node_list = sorted(G.nodes())
    mapping   = {old: new for new, old in enumerate(node_list)}
    G = nx.relabel_nodes(G, mapping)
    if ground_truth is not None:
        ground_truth = {mapping[v]: ground_truth[v]
                        for v in ground_truth if v in mapping}

    print(f"  |V|={G.number_of_nodes()}, |E|={G.number_of_edges()}"
          + (f", |C|={len(set(ground_truth.values()))}" if ground_truth else ""))

    if args.budget_search:
        embed = args.embed if args.embed != "all" else "spectral"
        run_budget_search(G, ground_truth, embed, args)
        return

    if args.embed == "all":
        print("\n  Comparing ALL embedding methods ...\n")
        summary = {}
        for method in EMBED_METHODS:
            print(f"{'─'*62}")
            try:
                results = run_single(G, ground_truth, method, args)
                summary[method] = results
            except Exception as ex:
                print(f"  [SKIP] {method}: {ex}")

        # Summary table
        has_gt = ground_truth is not None and any(
            "NMI" in r["Original"] for r in summary.values()
        )
        print(f"\n{'═'*78}")
        print("  SUMMARY")
        print(f"{'─'*78}")
        header = f"  {'Method':<14} {'Q_orig':>7} {'Q_rew':>7} {'ΔQ':>7}"
        if has_gt:
            header += f"  {'NMI_o':>7} {'NMI_r':>7} {'ΔNMI':>7}  {'ARI_o':>7} {'ARI_r':>7} {'ΔARI':>7}"
        print(header)
        print(f"{'─'*78}")
        for m, r in summary.items():
            o_q = r["Original"]["modularity"]
            r_q = r["Rewired"]["modularity"]
            line = f"  {m:<14} {o_q:>7.4f} {r_q:>7.4f} {r_q-o_q:>+7.4f}"
            if has_gt and "NMI" in r["Original"]:
                o_nmi = r["Original"]["NMI"]; r_nmi = r["Rewired"]["NMI"]
                o_ari = r["Original"]["ARI"]; r_ari = r["Rewired"]["ARI"]
                line += (f"  {o_nmi:>7.4f} {r_nmi:>7.4f} {r_nmi-o_nmi:>+7.4f}"
                         f"  {o_ari:>7.4f} {r_ari:>7.4f} {r_ari-o_ari:>+7.4f}")
            print(line)
        print(f"{'═'*78}")

    else:
        print()
        run_single(G, ground_truth, args.embed, args)


if __name__ == "__main__":
    main()

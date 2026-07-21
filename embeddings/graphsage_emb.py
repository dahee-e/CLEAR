"""
GraphSAGE Embedding  (Hamilton et al., NeurIPS 2017)
Uses torch_geometric.nn.models.GraphSAGE (PyG official implementation).

Unsupervised training via link-prediction loss (논문 Section 3):
  L = -log σ(z_u · z_v) - Q · E_{v_n ~ P_n} [log σ(-z_u · z_{v_n})]

Paper default settings (Hamilton et al., NeurIPS 2017 — unsupervised):
  - aggr        : 'mean'   (mean aggregator, GraphSAGE-mean)
  - num_layers  : 2
  - hidden      : 256      (embedding size per layer)
  - lr          : 0.0001   (Adam)
  - num_neg (Q) : 20       (negative samples per edge, Table S1)
  - dropout     : 0.0      (unsupervised setting)
  - neighbor sampling: K1=25 (layer 1), K2=10 (layer 2) — full graph used here

PyG GraphSAGE additional defaults:
  - act         : 'relu'
  - norm        : None
  - jk          : None     (no jumping knowledge)
  - bias        : True
"""

import numpy as np
import networkx as nx
from sklearn.preprocessing import normalize


def get_embedding(G: nx.Graph, d: int = 16,
                  hidden: int = 256,
                  num_layers: int = 2,
                  epochs: int = 100,
                  lr: float = 0.0001,
                  num_neg: int = 20,
                  aggr: str = "mean",
                  dropout: float = 0.0,
                  **kwargs) -> np.ndarray:
    """
    GraphSAGE unsupervised embedding via PyG.

    Parameters
    ----------
    d          : output embedding dimension
    hidden     : hidden layer dimension       (paper default: 256)
    num_layers : number of SAGE layers        (paper default: 2)
    epochs     : training epochs
    lr         : learning rate                (paper default: 0.0001, Adam)
    num_neg    : negative samples Q per edge  (paper default: 20)
    aggr       : neighbor aggregator          ('mean' | 'max' | 'lstm')
    dropout    : dropout rate                 (paper default: 0.0)
    """
    try:
        import torch
        import torch.nn.functional as F
        from torch_geometric.nn.models import GraphSAGE
        from torch_geometric.utils import from_networkx
    except ImportError:
        raise ImportError("pip install torch_geometric")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── node features ──────────────────────────────────────────────
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {v: i for i, v in enumerate(nodes)}

    if n <= 512:
        # identity matrix: each node gets a unique one-hot feature
        x = torch.eye(n, dtype=torch.float)
        in_dim = n
    else:
        # degree as scalar feature (normalized)
        deg = np.array([[G.degree(v)] for v in nodes], dtype=np.float32)
        deg = deg / (deg.max() + 1e-8)
        x = torch.FloatTensor(deg)
        in_dim = 1

    # ── edge_index ─────────────────────────────────────────────────
    src = [idx[u] for u, v in G.edges()]
    dst = [idx[v] for u, v in G.edges()]
    # undirected: add both directions
    edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)

    x = x.to(device)
    edge_index = edge_index.to(device)

    # ── model ──────────────────────────────────────────────────────
    model = GraphSAGE(
        in_channels=in_dim,
        hidden_channels=hidden,
        num_layers=num_layers,
        out_channels=d,
        dropout=dropout,
        act="relu",
        aggr=aggr,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    edges_list = list(G.edges())

    # ── unsupervised training ───────────────────────────────────────
    model.train()
    for ep in range(epochs):
        optimizer.zero_grad()
        Z = model(x, edge_index)           # (n, d)
        Z_norm = F.normalize(Z, dim=1)

        # positive pairs (edges)
        pos_u = torch.tensor([idx[u] for u, v in edges_list], device=device)
        pos_v = torch.tensor([idx[v] for u, v in edges_list], device=device)
        pos_score = (Z_norm[pos_u] * Z_norm[pos_v]).sum(1)

        # negative pairs (random)
        neg_v = torch.randint(0, n, (len(edges_list) * num_neg,), device=device)
        neg_u = pos_u.repeat(num_neg)
        neg_score = (Z_norm[neg_u] * Z_norm[neg_v]).sum(1)

        loss = (-torch.log(torch.sigmoid(pos_score) + 1e-8).mean()
                - torch.log(torch.sigmoid(-neg_score) + 1e-8).mean())
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        Z = model(x, edge_index).cpu().numpy()

    return normalize(Z, norm="l2")

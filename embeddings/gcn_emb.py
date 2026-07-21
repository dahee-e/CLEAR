"""
GCN Graph Autoencoder Embedding

Papers:
  - GCN layer : Kipf & Welling, "Semi-Supervised Classification with GCNs", ICLR 2017
  - GAE/VGAE  : Kipf & Welling, "Variational Graph Auto-Encoders", 2016

Uses torch_geometric.nn.models.GCN (PyG official implementation).

GCN propagation rule (논문 그대로, GCNConv 내부):
  H^(l+1) = σ( D̃^{-1/2} Ã D̃^{-1/2} H^(l) W^(l) ),  Ã = A + I

GAE architecture:
  Encoder : Z = GCN(X, A)   — 2-layer GCN (PyG models.GCN)
  Decoder : Â = sigmoid(ZZ^T)
  Loss    : BCE(A, Â)  with positive/negative edge sampling

Paper default settings (GAE paper, Table 2):
  hidden_channels : 32
  out_channels (d): 16
  num_layers      : 2
  lr              : 0.01   (Adam)
  epochs          : 200
  dropout         : 0.0
  weight_decay    : 0.0
  normalize       : True   (D̃^{-1/2} Ã D̃^{-1/2}, built into GCNConv)
  add_self_loops  : True   (Ã = A + I, built into GCNConv)
"""

import numpy as np
import networkx as nx
from sklearn.preprocessing import normalize as sk_normalize


def get_embedding(G: nx.Graph, d: int = 128,
                  hidden: int = 256,
                  epochs: int = 100,
                  lr: float = 0.01,
                  dropout: float = 0.0,
                  weight_decay: float = 0.0,
                  num_neg: int = 1,
                  **kwargs) -> np.ndarray:
    """
    Parameters
    ----------
    d            : output embedding dimension       (default: 128)
    hidden       : hidden GCN layer dimension       (default: 256)
    epochs       : training epochs                  (default: 100)
    lr           : Adam learning rate               (default: 0.01)
    dropout      : dropout rate                     (GAE default: 0.0)
    weight_decay : L2 regularization                (GAE default: 0.0)
    num_neg      : negative samples per positive edge
    """
    try:
        import torch
        import torch.nn.functional as F
        from torch_geometric.nn.models import GCN
    except ImportError:
        raise ImportError("pip install torch_geometric")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── node features ──────────────────────────────────────────────
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {v: i for i, v in enumerate(nodes)}

    if n <= 512:
        x = torch.eye(n, dtype=torch.float)
        in_dim = n
    else:
        deg = np.array([[G.degree(v)] for v in nodes], dtype=np.float32)
        deg = deg / (deg.max() + 1e-8)
        x = torch.FloatTensor(deg)
        in_dim = 1

    # ── edge_index (undirected → 양방향) ───────────────────────────
    src = [idx[u] for u, v in G.edges()]
    dst = [idx[v] for u, v in G.edges()]
    edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)

    x = x.to(device)
    edge_index = edge_index.to(device)

    # ── PyG GCN model (GAE encoder) ────────────────────────────────
    # models.GCN internally uses GCNConv which applies:
    #   D̃^{-1/2} Ã D̃^{-1/2} X W  (normalize=True, add_self_loops=True by default)
    model = GCN(
        in_channels=in_dim,
        hidden_channels=hidden,
        num_layers=2,
        out_channels=d,
        dropout=dropout,
        act='relu',         # ReLU on hidden, no act on last layer
        norm=None,
        jk=None,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(),
                                  lr=lr,
                                  weight_decay=weight_decay)

    edges_list = list(G.edges())
    pos_u = torch.tensor([idx[u] for u, v in edges_list], device=device)
    pos_v = torch.tensor([idx[v] for u, v in edges_list], device=device)

    # ── GAE training ───────────────────────────────────────────────
    model.train()
    for ep in range(epochs):
        optimizer.zero_grad()
        Z = model(x, edge_index)              # (n, d)

        # Decoder: Â = sigmoid(Z Z^T)
        logits = Z @ Z.t()

        pos_score = logits[pos_u, pos_v]
        pos_loss = F.binary_cross_entropy_with_logits(
            pos_score, torch.ones_like(pos_score))

        num_neg_samples = len(edges_list) * num_neg
        neg_u = torch.randint(0, n, (num_neg_samples,), device=device)
        neg_v = torch.randint(0, n, (num_neg_samples,), device=device)
        neg_score = logits[neg_u, neg_v]
        neg_loss = F.binary_cross_entropy_with_logits(
            neg_score, torch.zeros_like(neg_score))

        loss = pos_loss + neg_loss
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        Z = model(x, edge_index).cpu().numpy()

    return sk_normalize(Z, norm='l2')

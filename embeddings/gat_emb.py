"""
GAT Embedding  (Veličković et al., ICLR 2018)
Uses torch_geometric.nn.models.GAT (PyG official implementation).

Unsupervised training via link-prediction loss.

Paper default settings (Veličković et al., ICLR 2018 — transductive, Cora):
  heads           : 8        (hidden layer attention heads)
  hidden_channels : 8        (features per head → 8 × 8 = 64 total hidden)
  num_layers      : 2
  lr              : 0.005    (Adam)
  weight_decay    : 5e-4
  dropout         : 0.6      (supervised) → 0.0 for unsupervised
  epochs          : 1000 w/ early stopping → 200 for unsupervised
  negative_slope  : 0.2      (LeakyReLU, built into GATConv)
  activation      : ELU      (built into GATConv)

PyG GAT model notes:
  - hidden_channels = features per head (not total)
  - hidden layers  : concat=True  → effective hidden = hidden_channels × heads
  - output layer   : concat=False → output dim = out_channels
  - heads kwarg is passed to GATConv internally
"""

import numpy as np
import networkx as nx
from sklearn.preprocessing import normalize


def get_embedding(G: nx.Graph, d: int = 16,
                  hidden: int = 64,
                  num_heads: int = 8,
                  epochs: int = 200,
                  lr: float = 0.005,
                  dropout: float = 0.0,
                  weight_decay: float = 5e-4,
                  **kwargs) -> np.ndarray:
    """
    Parameters
    ----------
    d            : output embedding dimension
    hidden       : total hidden features (PyG: hidden_channels = total, per head = hidden/num_heads)
                   paper: 8 heads × 8 per head = 64 total   → default: 64
    num_heads    : attention heads in hidden layer            → default: 8
    epochs       : training epochs (paper: 1000 w/ early stop → 200)
    lr           : Adam learning rate                         (paper: 0.005)
    dropout      : dropout rate (paper: 0.6 supervised → 0.0 unsupervised)
    weight_decay : L2 regularization                          (paper: 5e-4)
    """
    try:
        import torch
        import torch.nn.functional as F
        from torch_geometric.nn.models import GAT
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
        x = torch.FloatTensor(
            normalize(np.array([[G.degree(v)] for v in nodes], dtype=np.float32))
        )
        in_dim = 1

    # ── edge_index (undirected → 양방향) ───────────────────────────
    src = [idx[u] for u, v in G.edges()]
    dst = [idx[v] for u, v in G.edges()]
    edge_index = torch.tensor([src + dst, dst + src], dtype=torch.long)

    x = x.to(device)
    edge_index = edge_index.to(device)

    # ── PyG GAT model ──────────────────────────────────────────────
    # hidden_channels = total hidden features (PyG 기준)
    # per-head = hidden_channels / heads = 64 / 8 = 8  (논문 설정)
    # 중간층: concat=True  → output = per_head × heads = hidden_channels
    # 출력층: concat=False → output = out_channels = d
    # GATConv defaults: negative_slope=0.2, add_self_loops=True
    model = GAT(
        in_channels=in_dim,
        hidden_channels=hidden,       # total hidden (paper: 64 = 8 heads × 8 per head)
        num_layers=2,
        out_channels=d,
        dropout=dropout,
        act='elu',                    # ELU activation (논문 설정)
        norm=None,
        jk=None,
        heads=num_heads,              # passed to GATConv as kwarg
        v2=False,                     # original GAT (not GATv2)
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(),
                                  lr=lr,
                                  weight_decay=weight_decay)

    edges_list = list(G.edges())
    e_src = torch.tensor([idx[u] for u, v in edges_list], device=device)
    e_dst = torch.tensor([idx[v] for u, v in edges_list], device=device)

    # ── unsupervised link-prediction loss ──────────────────────────
    for ep in range(epochs):
        model.train()
        optimizer.zero_grad()
        Z = model(x, edge_index)
        Zn = F.normalize(Z, dim=1)

        pos = (Zn[e_src] * Zn[e_dst]).sum(1)
        neg_d = torch.randint(0, n, (len(edges_list),), device=device)
        neg = (Zn[e_src] * Zn[neg_d]).sum(1)

        loss = (-torch.log(torch.sigmoid(pos) + 1e-8)
                - torch.log(torch.sigmoid(-neg) + 1e-8)).mean()
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        Z = model(x, edge_index).cpu().numpy()

    return normalize(Z, norm='l2')

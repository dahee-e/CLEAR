"""
Node2Vec Embedding  (Grover & Leskovec, KDD 2016)
"""

import numpy as np
import networkx as nx
from sklearn.preprocessing import normalize
from node2vec import Node2Vec


def get_embedding(G: nx.Graph, d: int = 16,
                  walk_length: int = 80, num_walks: int = 10,
                  p: float = 1.0, q: float = 1.0,
                  window: int = 5, epochs: int = 5,
                  **kwargs) -> np.ndarray:
    """
    Node2Vec: biased random walks → Word2Vec skip-gram.
    """
    node2vec = Node2Vec(
        G,
        dimensions=d,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        workers=4,
        seed=42,
        quiet=True,
    )

    model = node2vec.fit(
        window=window,
        min_count=0,
        sg=1,
        epochs=epochs,
        seed=42,
    )

    nodes = list(G.nodes())
    Z = np.array([model.wv[str(n)] for n in nodes])
    return normalize(Z, norm="l2")

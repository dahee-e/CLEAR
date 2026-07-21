"""
Spectral Embedding (baseline)
Uses sklearn.manifold.SpectralEmbedding with precomputed affinity (adjacency matrix).

sklearn SpectralEmbedding internals:
  - affinity='precomputed' : adjacency matrix를 affinity로 직접 사용
  - normalized Laplacian   : L = D^{-1/2}(D - A)D^{-1/2}
  - eigen_solver           : 'auto' (arpack for sparse, dense otherwise)
"""

import numpy as np
import networkx as nx
from sklearn.manifold import SpectralEmbedding
from sklearn.preprocessing import normalize


def get_embedding(G: nx.Graph, d: int = 16, **kwargs) -> np.ndarray:
    """
    Parameters
    ----------
    d : embedding dimension (number of eigenvectors)
    """
    A = nx.to_numpy_array(G, nodelist=list(G.nodes()))

    se = SpectralEmbedding(
        n_components=d,
        affinity='precomputed',   # adjacency matrix를 affinity로 사용
        random_state=42,
    )
    Z = se.fit_transform(A)       # (n, d)

    return normalize(Z, norm='l2')

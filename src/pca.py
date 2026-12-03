"""
PCA computed directly from the SVD, using the same notation as Lecture 5.

    B = U Σ Vᵀ        (B = centered data, one row per customer)

* The principal component directions are the columns of V (right singular vectors).
* The scores (each customer's coordinates along those directions) are B V = U Σ.
* The variance along direction k is λ_k = σ_k² / (m - 1), where m = number of rows.
"""

import numpy as np
import pandas as pd


def pca_svd(X):
    """
    Run PCA on a table X (rows = customers, columns = features).

    Returns a dictionary with:
      scores     - each customer's coordinates on PC1, PC2, ... (DataFrame)
      loadings   - how much each original feature contributes to each PC (DataFrame)
      variances  - λ_k, the variance captured by each PC
      explained  - fraction of the total variance each PC captures
      singular_values - σ_k from the SVD
    """
    X = pd.DataFrame(X)
    m = X.shape[0]

    # Step 1: center the data (subtract each column's mean).
    # Our prepared data is already centered, but doing it again is harmless and safe.
    B = X - X.mean()

    # Step 2: thin SVD. full_matrices=False keeps only what we need.
    U, s, Vt = np.linalg.svd(B.to_numpy(), full_matrices=False)
    V = Vt.T

    # Step 3: fix the signs. A singular vector and its negative are equally valid,
    # so different computers can return either one. We make the largest entry of
    # each PC direction positive, so the plots always come out the same way.
    for k in range(V.shape[1]):
        if V[np.argmax(np.abs(V[:, k])), k] < 0:
            V[:, k] *= -1
            U[:, k] *= -1

    pc_names = [f"PC{k + 1}" for k in range(V.shape[1])]

    variances = s**2 / (m - 1)              # λ_k = σ_k² / (m - 1)
    explained = variances / variances.sum()  # share of the total variance

    return {
        "scores": pd.DataFrame(B.to_numpy() @ V, index=X.index, columns=pc_names),
        "loadings": pd.DataFrame(V, index=X.columns, columns=pc_names),
        "variances": pd.Series(variances, index=pc_names),
        "explained": pd.Series(explained, index=pc_names),
        "singular_values": pd.Series(s, index=pc_names),
    }

"""
k-means clustering written out by hand (Lloyd's algorithm), plus two small helpers
for comparing clusterings.

The k-means objective is the within-cluster sum of squares:

    J = sum over customers i of || x_i - mu_{c(i)} ||^2

where c(i) is the cluster customer i belongs to and mu_j is the centroid (average)
of cluster j. Lloyd's algorithm lowers J by repeating two steps:

    1. Assign step: put every customer in the cluster with the nearest centroid.
    2. Update step: move every centroid to the average of its customers.

Neither step can make J bigger, so J keeps going down until nothing changes.
It can stop at a local minimum that depends on the starting centroids, so we run
it from many random starts and keep the run with the smallest J.
"""

from itertools import permutations

import numpy as np


def kmeans_objective(X, labels, centroids):
    """J = total squared distance from each customer to its own cluster's centroid."""
    return float(((X - centroids[labels]) ** 2).sum())


def lloyd(X, k, rng, max_iter=300):
    """
    One run of Lloyd's algorithm from one random start.

    X   : array, one row per customer
    k   : number of clusters
    rng : NumPy random generator (so results can be reproduced)
    """
    X = np.asarray(X, dtype=float)

    # Start: pick k different customers at random and use them as the first centroids.
    centroids = X[rng.choice(len(X), size=k, replace=False)].copy()
    labels = None

    for _ in range(max_iter):
        # Assign step: squared distance from every customer to every centroid,
        # then pick the closest centroid for each customer.
        dist2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist2.argmin(axis=1)

        # If no customer changed cluster, the algorithm has converged.
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels

        # Update step: each centroid becomes the average of its customers.
        for j in range(k):
            members = X[labels == j]
            if len(members) > 0:
                centroids[j] = members.mean(axis=0)
            else:
                # Rare case: a cluster lost all its customers. Restart it at a random customer.
                centroids[j] = X[rng.integers(len(X))]

    return labels, centroids, kmeans_objective(X, labels, centroids)


def kmeans(X, k, n_starts=50, seed=0):
    """
    Run Lloyd's algorithm from `n_starts` random starts and keep the best one
    (the run with the smallest objective J).

    Returns labels, centroids, J. Clusters are renumbered from the lowest to the
    highest overall spending level (the sum of the centroid's coordinates), so the
    numbering comes out the same every time.
    """
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_starts):
        labels, centroids, J = lloyd(X, k, rng)
        if best is None or J < best[2]:
            best = (labels, centroids, J)

    labels, centroids, J = best

    # Cluster numbers from a single run are arbitrary. Renumber them in a fixed order.
    order = np.argsort(centroids.sum(axis=1))
    relabel = np.empty(k, dtype=int)
    relabel[order] = np.arange(k)
    return relabel[labels], centroids[order], J


def agreement(labels_a, labels_b):
    """
    Fraction of customers placed in the "same" group by two clusterings.

    Cluster numbers are arbitrary (cluster 0 in one run may be cluster 2 in another),
    so we try every way of matching the clusters up and keep the best match.
    This is quick for the small k we use (at most 4! = 24 matchings).
    """
    a = np.asarray(labels_a)
    b = np.asarray(labels_b)
    ka, kb = a.max() + 1, b.max() + 1
    k = max(ka, kb)
    best = 0.0
    for perm in permutations(range(k)):
        mapped = np.array(perm)[a]
        best = max(best, (mapped == b).mean())
    return best

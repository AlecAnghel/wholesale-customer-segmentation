"""
Shared helpers for loading and preparing the Wholesale Customers data.

Every notebook imports from this file, so the data is always loaded and
prepared the same way. If we change a step here, it changes everywhere.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# The six columns that hold money spent per year in each product category.
# These are the only columns we cluster on.
SPENDING_COLS = ["Fresh", "Milk", "Grocery", "Frozen", "Detergents_Paper", "Delicassen"]

# Channel and Region are labels stored as numbers (1, 2, 3).
# We turn them into words so nobody, including us, treats them as amounts.
CHANNEL_NAMES = {1: "HoReCa", 2: "Retail"}  # HoReCa = hotels, restaurants, cafés
REGION_NAMES = {1: "Lisbon", 2: "Oporto", 3: "Other"}

# Where the CSV lives: <repo>/data/wholesale_customers.csv
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "wholesale_customers.csv"


def load_data(path=DATA_PATH):
    """Read the CSV and swap the Channel/Region codes for readable names."""
    df = pd.read_csv(path)
    df["Channel"] = df["Channel"].map(CHANNEL_NAMES)
    df["Region"] = df["Region"].map(REGION_NAMES)
    return df


def standardize(X):
    """
    Give every column mean 0 and standard deviation 1.

    Without this, a column measured in bigger numbers (Fresh) would count
    for more than a column in smaller numbers (Delicassen) just because of
    its units, both in PCA and in k-means distances.
    """
    return (X - X.mean()) / X.std(ddof=0)


def prepare(df, method="log"):
    """
    Turn the raw spending columns into the matrix we analyze.

    method="raw"  -> standardize the dollar amounts as they are.
    method="log"  -> take the log first, then standardize. (Main version.)
                     The log stops a few huge customers from dominating and
                     turns "twice as much" into the same step size everywhere.
    method="mix"  -> keep only each customer's spending MIX, not their size.
                     We take logs, then subtract each customer's own average
                     log spending. A small café and a big hotel that split
                     their budget the same way end up looking identical.
                     (This is called the centered log-ratio transform.)
    """
    X = df[SPENDING_COLS].astype(float)

    if method == "raw":
        return standardize(X)

    # Every value is at least 3, so log() is safe here (no zeros).
    logX = np.log(X)

    if method == "log":
        return standardize(logX)

    if method == "mix":
        # Subtract each row's average, so only the relative pattern is left.
        mix = logX.sub(logX.mean(axis=1), axis=0)
        return standardize(mix)

    raise ValueError(f"Unknown method: {method!r}. Use 'raw', 'log', or 'mix'.")

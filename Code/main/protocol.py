"""Run settings and full-catalog metrics shared by fitting and evaluation."""

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

CODE = Path(__file__).resolve().parents[1]
REFERENCE = {d["dataset"]: d for d in json.loads(
    (CODE / "splits" / "reference.json").read_text(encoding="utf-8")
)}
SEEDS = tuple(range(2024, 2029))
EPOCHS = (4, 10, 20, 35, 55)
MATCHES = ("t_direct", "t_specific", "t_context", "t_peak", "t_neighbor", "t_friend", "t_review")
ARMS = {
    "G0": (),
    "G1": (1,),
    "G5": (1, 2, 3, 4, 5),
    "Profile56": (5, 6),
    "G7": (1, 2, 3, 4, 5, 6, 7),
}


def read_matrix(directory, name, reference):
    """Use the same coordinate digest as the split builder, without parsing any archive."""
    import hashlib

    a = sp.load_npz(directory / (name + ".npz")).tocsr()
    if not a.has_canonical_format or not np.all(a.data == 1):
        raise ValueError(f"Invalid binary CSR matrix {name}")
    if reference is not None:
        digest = hashlib.sha256()
        for values in (a.shape, a.indptr, a.indices):
            digest.update(np.asarray(values, dtype="<i8").tobytes())
        if digest.hexdigest() != reference["binary_csr"][name]["coordinate_sha256"]:
            raise ValueError(f"{name} differs from the archived split")
    return a


def read_top(path, train):
    """Validate saved item indices before using them for any metric."""
    with np.load(path, allow_pickle=False) as arrays:
        top = arrays["top"]
    n, m = train.shape
    if top.shape != (n, 40) or top.dtype.kind not in "iu":
        raise ValueError(f"Expected 40 integer item indices per user in {path.name}")
    if top.min() < 0 or top.max() >= m or (np.diff(np.sort(top, axis=1), axis=1) == 0).any():
        raise ValueError(f"Out-of-range or repeated item in {path.name}")
    if gather(train, top).any():
        raise ValueError(f"Observed training item in {path.name}")
    return top


def gather(matrix, top):
    rows = np.repeat(np.arange(top.shape[0]), top.shape[1])
    return np.asarray(matrix[rows, top.ravel()]).reshape(top.shape)


def metrics(labels, top):
    """Each eligible user contributes equally. Compute the ideal DCG for that user."""
    degree = labels.getnnz(axis=1)
    users = np.flatnonzero(degree)
    if not len(users):
        raise ValueError("No eligible users")
    count = degree[users]
    hit = gather(labels, top)[users].astype(np.float64)
    discount = 1.0 / np.log2(np.arange(2, 42))
    ideal = discount.cumsum()
    result = {}
    for k in (10, 20, 40):
        result[f"R{k}"] = float((hit[:, :k].sum(axis=1) / count).mean())
        dcg = (hit[:, :k] * discount[:k]).sum(axis=1)
        result[f"N{k}"] = float((dcg / ideal[np.minimum(k, count) - 1]).mean())
    return result


def select(traces):
    """Select a single epoch across fits. Resolve ties in favor of the earlier epoch."""
    means = {e: float(np.mean([trace[e] for trace in traces])) for e in EPOCHS}
    return {"epoch": max(means, key=means.get), "validation_N20": means}


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, allow_nan=False)
        stream.write("\n")

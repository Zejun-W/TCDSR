"""Exercise the main-split code on generated interactions and tokens in a temporary folder."""

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluate import evaluate, summarize
from fit import fit, messages, setup
from protocol import ARMS, CODE, EPOCHS, MATCHES, SEEDS, metrics, select

sys.path.insert(0, str(CODE / "ciao"))
from profiles import features


def artificial_views(work):
    directory = work / "data" / "ciao"
    directory.mkdir(parents=True)
    n, m = 512, 160
    rng = np.random.default_rng(84)

    def matrix(name, users, items, width):
        a = sp.csr_matrix((np.ones(len(users), "f"), (users, items)), shape=(n, width))
        sp.save_npz(directory / (name + ".npz"), a)
        return a

    items = np.stack([rng.choice(m, 20, replace=False) for _ in range(n)])
    x = matrix("train", np.repeat(np.arange(n), 16), items[:, :16].ravel(), m)
    val = matrix("val", np.repeat(np.arange(n), 2), items[:, 16:18].ravel(), m)
    # Keep the test file absent until fitting has finished.
    users = np.repeat(np.arange(n), 3)
    friends = (users + np.tile([1, 3, 9], n)) % n
    matrix("social", users, friends, n)
    u, i = x.nonzero()
    keep = np.random.default_rng(122312).random(x.nnz) >= 1 / 6
    np.save(directory / "keep.npy", keep)
    retained = matrix("retained", u[keep], i[keep], m)
    for view, a, profile, docs in (
        ("full", x, "user_clean.npy", "review.npz"),
        ("retained", retained, "inner_user.npy", "inner_review.npz"),
    ):
        rows, cols = a.nonzero()
        tokens = [f"term{r % 37} token{c % 41} word{(c+r) % 29}" for r, c in zip(rows, cols)]
        z, _ = features(tokens, rows, n)
        np.save(directory / profile, z)
        vectorizer = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, stop_words="english",
                                     min_df=3, max_df=0.5, max_features=50000)
        reviews = vectorizer.fit_transform(tokens).tocsr()
        reviews.sort_indices()
        sp.save_npz(directory / docs, reviews)
    return lambda: matrix("test", np.repeat(np.arange(n), 2), items[:, 18:].ravel(), m)


def check_metrics():
    # User 0 has hits at ranks 1 and 21. User 1 has no positives and is excluded.
    labels = sp.csr_matrix(([1, 1], ([0, 0], [0, 20])), shape=(2, 45))
    found = metrics(labels, np.tile(np.arange(40), (2, 1)))
    assert found["R10"] == found["R20"] == 0.5 and found["R40"] == 1.0
    np.testing.assert_allclose(found["N20"], 1 / (1 + 1 / np.log2(3)))
    traces = [{e: float(e == 10) for e in EPOCHS} for _ in SEEDS]
    traces[0][55] = 2.0
    assert select(traces)["epoch"] == 10
    rows = [dict(arm=arm, seed=seed, epoch=10, **{key: 0.6 if arm == "G7" else 0.5 for key in found})
            for arm in ARMS for seed in SEEDS]
    assert summarize(rows)["paired_N20"]["G7-Profile56"]["p_two_sided"] == 2 / 32


def check_features():
    # Recompute all seven lexical signals independently in float32 for one user.
    x, _, g, _ = messages.load_graph("ciao", False)
    raw, u, i = messages.rawprofiles("ciao", False, x)
    row = 0
    history = x.getrow(row).indices
    unseen = np.flatnonzero(x.getrow(row).toarray().ravel() == 0)
    direct = (u.getrow(row) @ i.T).toarray().ravel()
    means = np.asarray(i @ np.asarray(u.mean(axis=0)).T).ravel()
    context = (i[history] @ i.T).toarray()
    sim = (u.getrow(row) @ u.T).toarray().ravel()
    reviewer = sim ** 3 @ x
    friend = (sim * g.getrow(row).toarray().ravel()) @ x
    vote = np.zeros(x.shape[1])
    for v in g.getrow(row).indices:
        start, stop = x.indptr[v:v + 2]
        overlap = (u.getrow(row) @ raw[start:stop].T).toarray().ravel()
        np.maximum.at(vote, x.indices[start:stop], overlap)
    centered = direct - means - direct.mean() + means.mean()
    signals = [direct, centered, context.mean(0), (context ** 4).sum(0), reviewer, friend, vote]
    for key, values, scale in zip(MATCHES, signals, (200, None, 200, 1e5, 1e4, 200, 200)):
        actual = np.load(messages.feature_dir("ciao") / f"full_{key}.npy", allow_pickle=False)
        target = np.log1p(scale * values) if scale else values
        # The study path uses half-precision profiles and caches.
        np.testing.assert_allclose(actual[row, unseen], target[unseen], atol=0.01, rtol=0.003)


def run(cuda):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    check_metrics()
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        add_test = artificial_views(work)
        if cuda:
            fit(work, "ciao", synthetic=True)
            check_features()
            add_test()
            result = evaluate(work, "ciao", synthetic=True)
            assert set(result["scores"]) == set(ARMS)
        else:
            setup(work, "ciao", None)
        x, hidden, graph, _ = messages.load_graph("ciao", True)
        raw, u, i = messages.rawprofiles("ciao", True, x)
        pairs = messages.inside_pairs(x, hidden, "ciao")
        rows, cols = hidden.nonzero()
        assert raw.shape[0] == x.nnz and u.shape[1] == i.shape[1]
        assert graph.shape == (x.shape[0], x.shape[0])
        assert pairs.shape == (len(rows), 64)
        np.testing.assert_array_equal(pairs[:, 0], rows * x.shape[1] + cols)
        assert not (x + hidden).toarray().ravel()[pairs[:, 1:]].any()
    print("PASS", "CUDA fitting, matching and evaluation" if cuda else "CPU data and metric checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Also fit one seed and check all seven matches")
    run(parser.parse_args().cuda)

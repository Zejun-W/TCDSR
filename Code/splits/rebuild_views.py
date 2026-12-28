"""Rebuild the study matrices from the archived partitions and matching source records. Only open trusted pickle archives."""
import argparse
import csv
import json
from pathlib import Path
import pickle
import re
import sys

import numpy as np
import scipy
import scipy.sparse as sp
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.random_projection import SparseRandomProjection

EXPECTED = {
    "ciao": (3669, 9752, 99371, 12400, 12384, 70933),
    "epinions": (8190, 14256, 187818, 23431, 23454, 163046),
    "yelp": (11933, 10396, 555989, 69780, 69141, 319076),
}


def binary(a):
    # Earlier Scipy interpreters use row/col instead of coords on COO matrices.
    if "coords" in vars(a):
        a = sp.coo_matrix((a.data, a.coords), shape=a.shape)
    a = a.tocsr().astype("f")
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    a.data.fill(1)
    return a


def split_graphs(name, z):
    x, v, t = [binary(z[key]) for key in ("train", "val", "test")]
    if name == "ciao":
        # The source mapping confused multiple product IDs in one column.
        keep = np.arange(x.shape[1]) != 3896
        x, v, t = (a[:, keep].tocsr() for a in (x, v, t))
    assert x.shape == v.shape == t.shape
    assert not (x.multiply(v).nnz or v.multiply(t).nnz or x.multiply(t).nnz)
    if name == "yelp":
        g = binary(z["trust"])
        assert (g != g.T).nnz == 0
    else:
        us = {raw: i for i, raw in enumerate(z["user_id2raw"])}
        # In both returned graphs the trustor is the ROW, trustee is the COLUMN.
        if name == "ciao":
            with (RAW / "Ciao/dataset/trustnetwork.txt").open(encoding="utf8") as f:
                fields = (line.strip().split("::::")[:2] for line in f)
                edges = {(us[u], us[v]) for v, u in fields if u in us and v in us and u != v}
        else:
            with (RAW / "epinions/dataset/userTrust.csv").open(encoding="latin1", newline="") as f:
                edges = {(us[u], us[v]) for u, v, _ in csv.reader(f) if u in us and v in us and u != v}
        r, c = zip(*edges)
        g = sp.csr_matrix((np.ones(len(edges), dtype="f"), (r, c)), shape=(len(us), len(us)))
        if name == "ciao":
            assert (g != binary(z["trust"]).T).nnz == 0
        else:
            assert g.multiply(binary(z["trust"])).nnz == g.nnz
    assert (*x.shape, x.nnz, v.nnz, t.nnz, g.nnz) == EXPECTED[name]
    assert not g.diagonal().any()
    assert g.shape == (x.shape[0], x.shape[0])
    return dict(train=x, val=v, test=t, social=g)


def features(texts, users, n):
    h = HashingVectorizer(
        n_features=16384,
        stop_words="english",
        alternate_sign=False,
        binary=True,
        norm="l2",
        dtype=np.float32,
    )
    z = h.transform(texts)
    assert z.shape == (len(users), 16384)
    A = sp.csr_matrix((np.ones(len(users), "f"), (users, np.arange(len(users)))), shape=(n, len(users)))
    S = (A @ z).tocsr()
    S = S.multiply((1 + np.log((1 + S.shape[0]) / (1 + S.getnnz(0)))).astype("f")).tocsr()
    S = sp.diags(1 / np.maximum(1.0e-10, np.sqrt(S.multiply(S).sum(1).A1))) @ S
    proj = SparseRandomProjection(n_components=1024, density=1 / 32, random_state=1218)
    T = proj.fit_transform(S).toarray().astype("f")
    T /= np.linalg.norm(T, axis=1, keepdims=True).clip(1.0e-8)
    assert T.shape == (n, 1024) and np.isfinite(T).all()
    np.testing.assert_allclose(np.linalg.norm(T, axis=1), np.ones(n), atol=1e-5)
    return T, int((z.getnnz(1) == 0).sum())


def corpus(name, z, x):
    us = {a: i for i, a in enumerate(z["user_id2raw"])}
    it = {a: i for i, a in enumerate(z["item_id2raw"])}
    if name == "ciao":
        it = {k: i - int(i > 3896) for k, i in it.items() if i != 3896}
    rows, cols = x.nonzero()
    n, m = x.shape
    assert x.shape == (len(us), len(it))
    dest = {int(u) * m + int(i): k for k, (u, i) in enumerate(zip(rows, cols))}
    assert len(dest) == x.nnz
    texts = [""] * x.nnz
    count = np.zeros(x.nnz, np.int32)
    picked = np.zeros(x.nnz, np.int32)

    def rec(u, i, t, seq):
        if u is None or i is None:
            return
        k = dest.get(u * m + i)
        if k is None:
            return
        count[k] += 1
        if not texts[k]:
            texts[k] = " ".join(t[:800].strip().lower().split())[:650]
            if texts[k]:
                picked[k] = seq

    if name == "ciao":
        with (RAW / "Ciao/dataset/rating.txt").open(encoding="utf8", buffering=1 << 21) as fh:
            for j, line in enumerate(fh, 1):
                f = line.split("::::", 7)
                if len(f) >= 7:
                    rec(us.get(f[0].strip()), it.get(f[1].strip()), f[6], j)
    elif name == "epinions":
        csv.field_size_limit(8 * 1024 * 1024)
        for key, u in us.items():
            assert "/" not in key
            with (RAW / "epinions/dataset/reviews" / (key + "_reviews.csv")).open(
                encoding="latin1", newline=""
            ) as fh:
                j = 0
                for seq, a in enumerate(csv.reader(fh), 1):
                    if len(a) == 10 and a[4]:
                        rec(u, it.get(a[4]), a[1], seq)
                        j += 1
                        if j >= 80:
                            break
    else:
        with (RAW / "yelp/yelp_academic_dataset_review.json").open("rb", buffering=1 << 21) as fh:
            for seq, line in enumerate(fh, 1):
                a = json.loads(line)
                if a["user_id"] in us and len(re.sub(" +", " ", a["text"])) >= 80:
                    rec(us[a["user_id"]], it.get(a["business_id"]), a["text"], seq)
    assert count.min() >= 1
    return texts, count, picked



def digest(a):
    """Hash sparse coordinates in a stable order, independent of ZIP timestamps."""
    import hashlib
    h = hashlib.sha256()
    for arr in [a.shape, a.indptr, a.indices]:
        h.update(np.asarray(arr, dtype="<i8").tobytes())
    return h.hexdigest()


def check_matrix(a, path):
    other = sp.load_npz(path)
    if a.shape != other.shape or (other != a).nnz:
        raise ValueError(f"Matrix mismatch at {path.name}")


def process(name, args):
    import hashlib
    filename = args.bundles / name / "dataset.pkl"
    print("Checking", name, flush=True)
    with filename.open("rb") as f:
        record = pickle.load(f)
    for key in ("user_id2raw", "item_id2raw"):
        if len(set(record[key])) != len(record[key]):
            raise ValueError(f"Ambiguous identifiers in {key}")
    matrices = split_graphs(name, record)
    x = matrices["train"]
    u, i = x.nonzero()
    keep = np.random.default_rng(122312).random(x.nnz) >= 1 / 6
    retained = sp.csr_matrix((np.ones(keep.sum(), dtype="f"), (u[keep], i[keep])), shape=x.shape)
    assert retained.nnz == keep.sum() and retained.getnnz(1).min() > 0
    matrices["retained"] = retained
    output = args.output / name if args.output else None
    if output:
        output.mkdir(parents=True, exist_ok=False)
    stats = dict(dataset=name, archive_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
                 dimensions=list(x.shape), hidden=int((~keep).sum()),
                 binary_csr={key: {"nnz": int(a.nnz), "coordinate_sha256": digest(a)}
                             for key, a in matrices.items()},
                 checked_against_existing=bool(args.check),
                 versions=dict(python=sys.version.split()[0], numpy=np.__version__,
                               scipy=scipy.__version__, sklearn=sklearn.__version__))
    for key, matrix in matrices.items():
        if output:
            sp.save_npz(output / (key + ".npz"), matrix)
        if args.check and key != "retained":
            check_matrix(matrix, args.check / name / (key + ".npz"))
    if output:
        np.save(output / "keep.npy", keep)
    if args.check_features:
        np.testing.assert_array_equal(keep, np.load(args.check_features / name / "keep.npy", allow_pickle=False))
    if not args.with_text:
        return stats

    # Both views select one document independently for each visible pair in CSR order.
    # Training text indices are used to check alignment only, never for evaluation.
    from sklearn.feature_extraction.text import TfidfVectorizer
    stats["text"] = {}
    for view, mat in [("full", x), ("retained", retained)]:
        prefix = "" if view == "full" else "inner_"
        profile_key = "user_clean.npy" if name == "ciao" else "user.npy"
        texts, counts, picked = corpus(name, record, mat)
        uu, ii = mat.nonzero()
        index = dict(u=uu, i=ii, match_count=counts, selected_record=picked)
        if view == "full":
            outer_index = index
        else:
            for k in index:
                np.testing.assert_array_equal(outer_index[k][keep], index[k])
        if args.check and view == "full":
            with np.load(args.check / name / "train_text_index.npz", allow_pickle=False) as saved:
                for k in index:
                    np.testing.assert_array_equal(index[k], saved[k])
        z, _ = features(texts, uu, x.shape[0])
        if view == "retained":
            profile_key = "inner_user.npy"
        vec = TfidfVectorizer(sublinear_tf=True, dtype=np.float32, lowercase=True,
                              stop_words="english", ngram_range=(1, 1), min_df=3,
                              max_df=.5, max_features=50000, norm="l2", smooth_idf=True)
        r = vec.fit_transform(texts).tocsr()
        r.sort_indices()
        del texts
        view_stats = dict(documents=len(picked), multiple=int((counts > 1).sum()),
                          empty_text=int((picked == 0).sum()), terms=r.shape[1],
                          zero_tfidf=int((r.getnnz(1) == 0).sum()))
        if output:
            np.save(output / profile_key, z)
            sp.save_npz(output / (prefix + "review.npz"), r)
            np.savez_compressed(output / (prefix + "train_text_index.npz"), **index)
        if args.check_features:
            dest = (args.check if view == "full" else args.check_features) / name
            cache = np.load(dest / profile_key, allow_pickle=False)
            np.testing.assert_allclose(z, cache, atol=1e-6, rtol=0)
            view_stats["max_embedding_difference"] = float(np.max(abs(z - cache)))
            check_matrix(r, args.check_features / name / (prefix + "review.npz"))
            view_stats["tfidf_exact_match"] = True
        stats["text"][view] = view_stats
        del r, z, vec
        print(name, view, view_stats, flush=True)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundles", type=Path, required=True, help="Root of the trusted local archives")
    parser.add_argument("--raw", type=Path, required=True, help="Root of the local source records")
    parser.add_argument("--datasets", nargs="+", choices=EXPECTED, default=list(EXPECTED))
    dest = parser.add_mutually_exclusive_group(required=True)
    dest.add_argument("--output", type=Path, help="Output root. Dataset subdirectories must be new.")
    dest.add_argument("--check", type=Path, help="Read-only comparison with existing matrix directories")
    parser.add_argument("--check-features", type=Path, help="Root containing retained masks and text caches")
    parser.add_argument("--with-text", action="store_true", help="Also reconstruct hashed profiles and TF-IDF")
    parser.add_argument("--report", type=Path, help="New JSON file for aggregate diagnostics")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Please run with assertions enabled.")
    if args.check_features and not args.check:
        parser.error("--check-features requires --check")
    RAW = args.raw
    results = [process(name, args) for name in args.datasets]
    if args.report:
        with args.report.open("x", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
    print("Validated", [row["dataset"] for row in results])


"""Fit TCDSR and the five CRMSR scorer configurations on a rebuilt main split."""

import argparse
import gc
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.preprocessing import normalize

from protocol import ARMS, CODE, EPOCHS, MATCHES, REFERENCE, SEEDS, read_matrix, select, write_json

# The independent Ciao reconstruction ships the same numerical implementation.
sys.path.insert(0, str(CODE / "ciao" / "engine"))
import adapt
import body
import messages


def setup(work, dataset, reference):
    data = work / "data" / dataset
    run = work / "runs" / dataset
    x, val, social, retained = [
        read_matrix(data, name, reference) for name in ("train", "val", "social", "retained")
    ]
    if x.shape != val.shape or x.multiply(val).nnz or social.shape != (x.shape[0],) * 2:
        raise ValueError("Incompatible graphs or overlapping training and validation sets")
    keep = np.load(data / "keep.npy", allow_pickle=False)
    np.testing.assert_array_equal(keep, np.random.default_rng(122312).random(x.nnz) >= 1 / 6)
    if keep.dtype != np.bool_ or retained.shape != x.shape:
        raise ValueError("Invalid retained view")
    rows, cols = x.nonzero()
    np.testing.assert_array_equal(retained.nonzero(), (rows[keep], cols[keep]))

    # Preserve the shared model's directory layout. All generated files stay under work.
    run.mkdir(parents=True, exist_ok=False)
    body.model.ROOT = work
    body.ROOT = messages.ROOT = adapt.ROOT = run
    folder = messages.tdir(dataset)
    folder.mkdir(parents=True)
    for filename in ("keep.npy", "inner_user.npy", "inner_review.npz", "review.npz"):
        shutil.copyfile(data / filename, folder / filename)

    # The original feature routine cross-checks its full profiles against these sums.
    for label, matrix, filename in (("retained", retained, "inner_review.npz"), ("full", x, "review.npz")):
        reviews = sp.load_npz(folder / filename).tocsr()
        if reviews.shape[0] != matrix.nnz or not np.isfinite(reviews.data).all():
            raise ValueError(f"Invalid document matrix for {label}")
        if reference is not None:
            expected = reference["text"][label]
            if reviews.shape[1] != expected["terms"] or (reviews.getnnz(1) == 0).sum() != expected["zero_tfidf"]:
                raise ValueError(f"Unexpected vocabulary or empty document count for {label}")
    for ids, size, name in ((rows, x.shape[0], "user"), (cols, x.shape[1], "item")):
        incidence = sp.csr_matrix(
            (np.ones(x.nnz, "f"), (ids, np.arange(x.nnz))), shape=(size, x.nnz)
        )
        sp.save_npz(folder / (name + ".npz"), normalize(incidence @ reviews, copy=False))
    return run


def train_scorers(run, dataset, seeds):
    inside, keys = adapt.load_messages(dataset, True)
    outside, full_keys = adapt.load_messages(dataset, False)
    idx = adapt.on(np.load(adapt.feature_dir(dataset) / "trainpairs.npy", allow_pickle=False).ravel())
    assert len(idx) == inside.shape[1] and keys == full_keys
    assert len(keys) == 22 and tuple(keys[15:]) == MATCHES
    validation = {arm: [] for arm in ARMS}
    for seed in seeds:
        hidden = adapt.latent(dataset, seed, True, idx)
        full, mask, val = adapt.latent(dataset, seed, False)
        for arm, active in ARMS.items():
            destination = run / "scores" / arm / str(seed)
            destination.mkdir(parents=True)
            # train_one masks names starting in t_. All arms have the same input width.
            flags = [1] * 15 + [int(j in active) for j in range(1, 8)]
            names = ["keep_" + name if use else name for name, use in zip(keys, flags)]
            net, snapshots = adapt.train_one(
                inside, names, hidden, seed, "remove_local_text", EPOCHS
            )
            trace = {}
            for epoch, params in snapshots.items():
                assert params["keep"].tolist() == flags
                net.load_state_dict(params)
                top = adapt.predict(net, full, outside, mask)
                trace[epoch] = float(body.model.validate(val, top))
                np.savez_compressed(destination / f"ep{epoch}.npz", top=top)
                torch.save(params, destination / f"ep{epoch}.pt")
            validation[arm].append(trace)
            write_json(destination / "dev.json", trace)
            print(dataset, seed, arm, trace, flush=True)
        del hidden, full, mask
    choices = {arm: select(traces) for arm, traces in validation.items()}
    write_json(run / "locked.json", {"dataset": dataset, "seeds": seeds, "choices": choices})


def fit(work, dataset, *, synthetic=False):
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    if not torch.cuda.is_available():
        raise RuntimeError("Fitting requires CUDA. Run smoke.py for the CPU checks.")
    seeds = (2024,) if synthetic else SEEDS
    run = setup(work, dataset, None if synthetic else REFERENCE[dataset])
    assert tuple(adapt.SEEDS) == SEEDS and tuple(adapt.BUDGET) == EPOCHS
    # settings() rescales the recovery weights once per process.
    body.settings()
    assert body.model.PARAM[dataset][2] == (0.005 if dataset == "ciao" else 0.01)
    print(dataset, torch.__version__, torch.cuda.get_device_name(), flush=True)
    for seed in seeds:
        for train in (body.fit_inner, body.fit_full):
            train(dataset, seed)
            gc.collect()
            torch.cuda.empty_cache()
    with torch.no_grad():
        for inner in (True, False):
            messages.channels(dataset, inner)
            gc.collect()
            torch.cuda.empty_cache()
    train_scorers(run, dataset, seeds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="Parent directory of data/")
    parser.add_argument("--dataset", required=True, choices=REFERENCE)
    args = parser.parse_args()
    fit(args.work.resolve(), args.dataset)

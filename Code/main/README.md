# Fit and evaluate CRMSR on the main splits

The scripts here run the two TCDSR encoders and the five scorer configurations in Table IV for Ciao, Epinions and Yelp. G7 is also the CRMSR row in Table III. The [separate Ciao protocol](../ciao/README.md) starts from source files and uses a different split for Table S3.

| Scorer | Active review matches | Ciao epoch | Epinions epoch | Yelp epoch |
|---|---|---:|---:|---:|
| G0 | None | 35 | 55 | 55 |
| G1 | 1 | 35 | 55 | 55 |
| G5 | 1–5 | 55 | 55 | 55 |
| Profile56 | 5, 6 | 55 | 55 | 55 |
| G7 | 1–7 | 10 | 55 | 35 |

These epochs describe the recorded runs. Fresh fits select their own checkpoints from validation scores. All scorers receive the same collaborative score and 15 graph features. They use a common network width and mask inactive matches after standardization.

## Check the installation without study data

The study environment used Linux, Python 3.10.20, NumPy 1.23.5, SciPy 1.10.1, scikit-learn 1.2.2 and PyTorch 2.5.1+cu121. Use a compatible PyTorch build for your device. Keep Python assertions enabled. Run commands from the repository root.

```sh
python -B Code/main/smoke.py
python -B Code/main/smoke.py --cuda
```

The first command works with CPU PyTorch. It checks the input layout, document profiles, negative sampling, ranking metrics and selection logic. The second uses CUDA to train both encoders and all five scorers on generated data with 512 users, 160 items and one seed. It checks the seven review features for one user's unseen items against independent sparse computations. The test file appears only after fitting. Both commands use a temporary folder.

## Run a main split

The [input guide](../splits/SPLITS.md) gives the directory layout, data provenance and limitations. Obtain authorized copies of the historical partitions, identifier maps and matching source records. The exact outer assignments cannot be recovered from source records alone. Only load trusted pickle archives.

Set `BUNDLES` and `RAW` to the two input roots and `WORK` to a new, private directory outside the repository. Keep the prepared arrays, model weights and rankings private. Set `D` to `ciao`, `epinions` or `yelp`. Each dataset needs fresh output directories. Use a separate Python process for each fit.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
D=ciao
python -B Code/splits/rebuild_views.py --bundles "$BUNDLES" --raw "$RAW" \
  --datasets "$D" --output "$WORK/data" --with-text --report "$WORK/$D.json"
python -B Code/splits/check_reference.py "$WORK/$D.json"
python -B Code/main/fit.py --work "$WORK" --dataset "$D"
python -B Code/main/evaluate.py --work "$WORK" --dataset "$D"
```

Fitting requires CUDA, including CUDA graph capture and sparse CSR operations. The full feature cache alone occupies 44 bytes per user–item pair, about 5.46 GB on Yelp. Dense products, model state, retained-view features, training batches and copies of sparse inputs require additional GPU memory, host memory and disk space.

1. [rebuild_views.py](../splits/rebuild_views.py) creates both views of the training data. It fits the hash-based encoder profiles and TF–IDF review representations separately in each view. [check_reference.py](../splits/check_reference.py) checks the split fingerprints and summary counts. Vocabulary counts alone cannot establish feature equality.
2. [fit.py](fit.py) reads training, validation and social matrices. It withholds each training interaction and its review with probability 1/6 using seed 122312. For seeds 2024–2028, it trains the retained encoder for 60 epochs and selects the full encoder by validation NDCG@20 every five epochs through 60. The retained scorer uses 63 negatives per hidden interaction sampled with replacement outside the full training history, using seed 12741.
3. Each scorer ranks the full catalog after excluding training interactions. Validation items remain eligible. Ties favor smaller item indices. The script saves the top 40 items per user at epochs 4, 10, 20, 35 and 55. It selects the epoch with the highest mean validation NDCG@20 over five seeds for each configuration and writes `$WORK/runs/$D/locked.json`.
4. [evaluate.py](evaluate.py) checks every validation ranking and selection before reading the test matrix. It writes `validation.csv`, `test_scores.csv` and `summary.json` in `$WORK/runs/$D/evaluation/`. The metrics average over users with at least one relevant item. The summary includes sample standard deviations over seeds and exact two-sided paired sign-flip tests for NDCG@20. Compare each run with the catalog rows for Table IV in [Supplementary Data 1](../../Supplementary_Data_1.csv).

## Implementation and verification scope

The shared [encoder](../ciao/core/model.py), [optimizer](../ciao/core/train.py), [view handling](../ciao/engine/body.py), [graph and review features](../ciao/engine/messages.py) and [scorer](../ciao/engine/adapt.py) are used directly. The folder name `ciao` reflects the separate source-based experiment that also uses them. The main entry point supplies the dataset and working directories and fits each encoder from scratch. Some original runs reused previously fitted full-view encoders with matching settings.

Both generated-data checks passed in the study environment. In a separate local check, the metric and selection functions in [protocol.py](protocol.py) recovered all 15 selected epochs from 375 archived validation rankings. The 75 selected test rankings yielded 450 recall and NDCG values at cutoffs 10, 20 and 40. All matched the values in Supplementary Data 1. These checks used archived rankings. A fresh five-seed training run on the three main datasets has not been performed with this entry point. GPU arithmetic may change individual ranks.

This entry point covers the five CRMSR configurations above. Training scripts for external baselines, alternate encoders, permutations, perturbations and reranking comparisons are outside its scope. The study's source records, main partition archives, identifier maps, per-user rankings and weights are excluded from the release.

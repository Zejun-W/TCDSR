# Reconstructed Ciao split in Table S3

## Check the reported numbers

Run this command from the `ciao` directory with Python 3.10. It uses only the standard library.

```sh
python -B verify_reference.py
```

The script checks 75 validation scores and 15 test scores in [reference](reference/). It selects one epoch per scorer by averaging validation NDCG@20 across five training seeds. It then checks the reported means, sample standard deviations and paired NDCG@20 contrasts. It also prints paired recall contrasts. A two-sided sign-flip test uses all 32 sign patterns.

| Scorer | Selected epoch | Recall@20 | NDCG@20 |
|---|---:|---:|---:|
| G0 | 55 | 0.137740 | 0.081165 |
| Profile56 | 55 | 0.138873 | 0.082031 |
| G7 | 55 | 0.154711 | 0.089817 |

G7 exceeds Profile56 by 0.007786 in mean NDCG@20, a relative difference of 9.49%. All five paired differences are positive. The two-sided probability is 0.0625.

The check starts from scores for individual fits. Checking predictions against held-out interactions requires the source-based run below. Verifying the overlap with the main Ciao split also requires the archived partition and its identifier mappings described in [the main split notes](../splits/SPLITS.md). Local row and column numbers need not match across splits.

## Rebuild and fit the models

Use a fresh working copy of this directory. The original run used Linux, Python 3.10.20, NumPy 1.23.5, SciPy 1.10.1, scikit-learn 1.2.2 and PyTorch 2.5.1+cu121 on a GeForce RTX 4060 Ti with 16 GB of memory. Fitting requires a CUDA-enabled PyTorch build. Keep Python assertions enabled.

Supply authorised copies of `rating.txt` and `trustnetwork.txt` in a single directory. The study files contained 304,544 and 145,826 lines respectively. The loader splits each rating line on `::::` at most seven times. Fields 1 and 2 identify the user and item. Field 7 contains the review text, so a ratings-only release cannot supply the inputs. In trust records the second field identifies the trustor and the first identifies the trustee.

Set `CIAO_SOURCE` to the directory containing the two files. Execute these commands from `ciao` in order.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B prepare.py "$CIAO_SOURCE"
python -B verify_reference.py --prepared prepared.json
python -B fit.py
python -B score.py
```

1. [prepare.py](prepare.py) merges duplicate pairs and iteratively removes users with fewer than ten items and items with fewer than five users. It sorts identifiers lexicographically. A single PCG64 generator seeded with 20261225 permutes each user's items in order. For a user with h items, the first floor(h/10) go to validation and the next floor(h/10) to testing. All remaining pairs form the training graph. Social links are restricted to retained users and self-links are removed.
2. The input check compares the new dimensions, counts, coordinate digests and text-view summaries with [prepared.json](reference/prepared.json). The expected counts are 3,660 users, 9,751 items, 102,114 training pairs and 10,995 pairs in each held-out partition. The retained training view has 85,226 pairs. A pair receives the first nonempty cleaned text encountered in file order. The two training views use separately fitted vocabularies.
3. [fit.py](fit.py) fits one pair of encoders per seed. G0, Profile56 and G7 share these encoders and 15 graph features. [design.json](design.json) specifies the active review matches, seeds and candidate epochs. Model selection uses validation scores at epochs 4, 10, 20, 35 and 55. The program stores the selections in `locked.json` before test scoring.
4. [score.py](score.py) checks the saved rankings and validation selections before evaluating each selected scorer. Compare the resulting `summary.json`, `validation.csv` and `test_scores.csv` with their counterparts in [reference](reference/). Floating-point arithmetic and GPU sparse operations can change some ranks.

The reconstructed and archived Ciao partitions share source records. Five seeds measure training variation on this one reconstructed split. Keep all locally generated features, identifiers, model parameters and ranked lists private.

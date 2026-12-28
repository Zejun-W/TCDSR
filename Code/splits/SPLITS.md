# Main interaction partitions, social graphs and text views

## Required inputs and limits

Reconstructing the main analyses requires authorised access to the historical interaction partitions, the matching user and item identifier maps, and the source records. The original study used one SoCoRec-format archive per dataset. No public distribution of the exact archives and mappings has been verified.

The final archived matrices and their mappings determine the study inputs. The original filtering sequence, assignment algorithm and random seed for the outer split could not be established. Source records alone cannot recover those exact partitions. The separate [Ciao reconstruction in Table S3](../ciao/README.md) starts from source records and uses a documented new split.

The package supplies construction scripts, counts and checksums. It omits source reviews, data archives, identifier maps, model weights and user-level recommendations. Only load trusted local pickle files. A checksum can help identify an archive version but does not establish that a file is safe to load. Serialising the same objects again may change the file checksum.

## Input tree

```text
archives/
    ciao/dataset.pkl
    epinions/dataset.pkl
    yelp/dataset.pkl
raw/
    Ciao/dataset/trustnetwork.txt
    Ciao/dataset/rating.txt
    epinions/dataset/userTrust.csv
    epinions/dataset/reviews/<raw-user-id>_reviews.csv
    yelp/yelp_academic_dataset_review.json
```

The sparse arrays `train`, `val`, `test` and `trust` and the ordered sequences `user_id2raw` and `item_id2raw` come from the same archive. Preserve their index order. Review selection also depends on file order. The Epinions text pass needs only the 8,190 user files referenced by the archive.

## Commands

The reconstruction used Python 3.10.20, NumPy 1.23.5, SciPy 1.10.1 and scikit-learn 1.2.2. Use an environment with those versions and keep Python assertions enabled. Run the following from the `splits` directory and adjust the relative paths to your authorised inputs.

```sh
python -B rebuild_views.py --bundles archives --raw raw --output rebuilt --with-text --report result.json
python -B check_reference.py result.json
```

Omit `--with-text` for matrices and the training mask alone. To select Ciao alone, append `--datasets ciao` to the reconstruction command. Each run needs fresh dataset output directories and a fresh report filename. Keep locally generated files private. The document indices can reveal individual interactions.

The optional comparison mode checks an existing copy without writing new arrays. When the matrix and feature directories coincide, give the same directory twice. Use a new report filename for each comparison.

```sh
python -B rebuild_views.py --bundles archives --raw raw --check rebuilt --check-features rebuilt --with-text --report comparison.json
```

## Partition rules and counts

All arrays use zero-based indices. Merge duplicate coordinates, discard zero entries, sort each row and set remaining entries to one. Each nonzero interaction counts as a positive regardless of the rating. Verify that the three outer partitions have no user–item pairs in common.

| Dataset | Users | Items | Train | Validation | Test | Social arcs | Hidden | Retained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ciao | 3,669 | 9,752 | 99,371 | 12,400 | 12,384 | 70,933 | 16,441 | 82,930 |
| Epinions | 8,190 | 14,256 | 187,818 | 23,431 | 23,454 | 163,046 | 31,134 | 156,684 |
| Yelp | 11,933 | 10,396 | 555,989 | 69,780 | 69,141 | 319,076 | 92,430 | 463,559 |

- Ciao originally has 9,753 columns. Exclude column 3896 from all three matrices owing to a mixed product mapping. This removes 329 training, 35 validation and 38 test entries. Shift later item indices down by one in both the matrices and the document join. The archived trust matrix is transposed relative to the direction used in the study. Read the second source field as trustor and the first as trustee, then check exact agreement with that transpose.
- Epinions uses the first two columns of `userTrust.csv` as trustor and trustee. Use this directed source graph in place of the 268,991-arc archived graph. Verify that the rebuilt arcs are contained in the latter. For both trust datasets keep only mapped endpoints, remove self-links and deduplicate ordered pairs.
- Yelp retains the archived symmetric friendship graph. The 319,076 arcs represent 159,538 unordered friendships. Each row lists neighbours whose messages the row user can receive.

For each dataset initialise NumPy's default random generator with seed 122312. Draw one uniform variate per training nonzero in sorted row-major order. Hide entries with draws below 1/6. Every training seed shares this draw. The retained mask is `keep.npy`. The hidden labels and associated documents cannot enter the retained graph or its text profiles. A single social graph serves both views. This is a static comparison with no global time cutoff.

## Text construction and checks

Repeat the source join and all vocabulary fitting separately on the complete and retained training graphs. Only visible pairs can supply documents. For each pair take the first matching nonempty cleaned record. Slice the first 800 characters of the field, strip, lowercase, collapse whitespace and truncate to 650 characters. Preserve empty rows. Each TF–IDF row corresponds to one visible nonzero in sorted CSR order.

- Ciao uses field 7 of each rating line, splitting on `::::` at most seven times. This excludes the subsequent helpfulness field.
- Epinions uses the title in field 2 of the first 80 records per author having exactly ten fields and a nonempty item identifier in field 5, or all such records if fewer. Each eligible record consumes one slot even when its item is outside the visible pairs. Only matched visible titles contribute words.
- Yelp requires at least 80 characters after compressing consecutive ordinary spaces in the review body. Apply the shared cleaning procedure to the original field of each eligible record.

Fit TF–IDF with English stop-word filtering, one-word terms, logarithmic term frequency, smoothed inverse document frequency, minimum count of three documents, maximum document fraction of 0.5 and up to 50,000 terms. Store the normalised document matrices in `review.npz` and `inner_review.npz`. The separate encoder pipeline uses 16,384 unsigned, binary hash bins and a sparse 1,024-dimensional projection with seed 1218. The full profile file is `user_clean.npy` on Ciao and `user.npy` elsewhere. The retained file is `inner_user.npy`.

| Dataset | Full terms | Retained terms | Full zero TF–IDF rows | Retained zero TF–IDF rows |
|---|---:|---:|---:|---:|
| Ciao | 48,696 | 44,678 | 8 | 7 |
| Epinions | 16,348 | 14,835 | 3,472 | 3,078 |
| Yelp | 50,000 | 50,000 | 0 | 0 |

## Meaning of the verification

`reference.json` describes the study run. Each binary matrix fingerprint covers its shape, CSR row pointers and sorted column indices, in that order, as little-endian 64-bit integers. This avoids dependence on compression and file timestamps. The reference includes the three archive file checksums. The summary checker compares the five matrix fingerprints and, when requested, the document and vocabulary counts. Those counts alone cannot establish equality of individual features.

In comparison mode the reconstruction script also verifies the visible text indices and selected source record numbers, checks TF–IDF values against existing sparse matrices, and checks dense encoder profiles with absolute tolerance 0.000001. For the study archives, all three train, validation, test and social matrix sets and all three retained masks matched the cached versions. Across six text views, all TF–IDF matrices matched exactly and the largest absolute difference in projected profiles was zero. The reconstruction stops at the inputs. Reproducing a training run additionally requires the model implementation and optimisation settings. The held-out pairs were used during study development. This audit does not establish performance on an unseen partition.

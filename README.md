# CRMSR: Candidate-Aware Review Matching for Social Recommendation

A reviewer may describe one pair of shoes as waterproof and another as lightweight. Swapping the two comments leaves the reviewer's profile unchanged. CRMSR keeps each comment linked to its item and compares the user with both the reviewers and the comments they wrote about that item.

This repository contains the CRMSR training and evaluation code, the recorded ranking results, and scripts for checking the tables and plotting Figures 5–8. The earlier TCDSR implementation is preserved under [tcdsr-legacy](https://github.com/Zejun-W/TCDSR/tree/tcdsr-legacy).

## Run a check without the study datasets

From the repository root, use Python 3.10 with assertions enabled. The following check uses the standard library. It selects checkpoints and recalculates the statistics for the second Ciao split from the recorded validation and test results.

```bash
python -B Code/ciao/verify_reference.py
```

For the synthetic smoke test, install the scientific Python dependencies and a PyTorch build compatible with your hardware. The reference environment used Python 3.10, PyTorch 2.5.1 and CUDA 12.1. The CPU test covers data preparation, metrics and checkpoint selection. The CUDA test also trains the encoder and all five scoring variants on a generated graph.

```bash
python -m pip install -r requirements.txt
python -B Code/main/smoke.py
python -B Code/main/smoke.py --cuda
```

## Experiments

| Task | Instructions | Inputs |
| --- | --- | --- |
| Fit G0, G1, G5, Profile56 and G7 on Ciao, Epinions and Yelp | [Main experiments](Code/main/README.md) | Source records, historical graph partitions, identifier maps, CUDA |
| Prepare the training views | [Input formats and checksums](Code/splits/SPLITS.md) | Authorized archives and source records |
| Rebuild a separate Ciao split | [Ciao procedure](Code/ciao/README.md) | Ciao source records |
| Check numerical entries in the manuscript and supplement | [Table checks](Code/README.md) | Two Word documents and the included result files |
| Draw Figures 5–8 | [Plotting instructions](Code/figures/README.md) | Included aggregate CSVs |

## What the comparisons measure

The full model (G7) uses seven matches. Profile56 retains the two reviewer-profile matches, 5 and 6. Adding matches 1–4 and 7 tests the value of keeping reviews associated with their items. G5 answers a separate question. It uses matches 1–5, which do not use social links directly.

| Dataset | Profile56 | G7 | Relative gain in NDCG@20 |
| --- | ---: | ---: | ---: |
| Ciao | 0.083419 | 0.091465 | 9.65% |
| Epinions | 0.073196 | 0.075264 | 2.83% |
| Yelp | 0.113279 | 0.120890 | 6.72% |

Means use five training seeds (2024–2028). Relative gains use the unrounded means. [Supplementary Data 1](Supplementary_Data_1.csv) contains the paired results. [Data 2](Supplementary_Data_2.csv) covers the within-author permutations. [Data 3](Supplementary_Data_3.csv) and [Data 4](Supplementary_Data_4.csv) contain the additional refits.

## Data access

- [Ciao](https://cse.msu.edu/~tangjili/Ciao.rar) and [Epinions](https://cse.msu.edu/~tangjili/Epinions.rar) are available from the [original data page](https://cse.msu.edu/~tangjili/trust.html).
- [Yelp Dataset, version 4](https://www.kaggle.com/datasets/yelp-dataset/yelp-dataset/versions/4) is distributed by Yelp through Kaggle.

Follow each provider's access and use terms. The main experiments used historical SoCoRec-format partitions and matching identifier maps. The source records alone do not determine those assignments. The second Ciao split can be reconstructed from the source records.

This release includes the main CRMSR implementation and recorded aggregate comparisons. It excludes source reviews, user-level rankings, dataset archives, identifier maps, trained weights and external baseline training pipelines.

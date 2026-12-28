# Recreate Figures 5–8

Run the following commands in this directory with Python 3.12. The script reads the four CSV files beside it and writes one vector PDF and one 720 dpi PNG per figure to `output/`.

```sh
python -m pip install reportlab pymupdf
python plot_figures.py
```

The plotting step runs offline. All inputs contain aggregate values. The script checks the data keys and reads the recorded uncertainty estimates directly.

| Figure | Input | Rows | Output size in points |
| --- | --- | ---: | ---: |
| 5 | `fig05_activity.csv` | 48 | 475 × 134 |
| 6 | `fig06_added_links.csv` | 12 | 252 × 137 |
| 7 | `fig07_jaccard.csv` | 36 | 252 × 128 |
| 8 | `fig08_validation.csv` | 75 | 475 × 139 |

## Data definitions

- **Figure 5.** Each bar gives the mean test NDCG@20 across five fits for one method and one activity group. Quartiles use training interaction counts within each dataset. Ties stay together. Groups run from least active to most active.
- **Figure 6.** For each graph sequence, the relative change equals 100 times the ratio of the perturbed score to the original score, minus 100. The plotted mean and sample standard deviation use five sequences at each positive rate. The SD is in percentage points. The original graph defines zero change and has a blank SD. The x-axis is linear, so the interval from 20% to 40% is twice as wide as the interval from 10% to 20%.
- **Figure 7.** Each row gives the mean Jaccard similarity and the pointwise 95% interval from 1,000 node-bootstrap replicates for one of 12 multiplier bins. Bins run from low to high multipliers. Each dataset's Spearman correlation uses individual links and repeats across its 12 rows.
- **Figure 8.** Each point gives the mean validation NDCG@20 over five training seeds at the indicated scorer epoch. The three panels use separate vertical scales.

## Fonts

The default uses the standard PDF Times fonts. To match the manuscript typography, place `LiberationSerif-Regular.ttf` and `LiberationSerif-Bold.ttf` in a `fonts/` subdirectory before running the script. Neither font file is required for the default plots.

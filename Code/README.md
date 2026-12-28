# Supplementary Code for CRMSR

## Start here

- [Fit and evaluate CRMSR](main/README.md) with the scripts in Code/main.
- [Rebuild the archived inputs](splits/SPLITS.md) with authorized data.
- [Reconstruct the second Ciao split](ciao/README.md) from source records.
- [Draw Figures 5–8](figures/README.md) from aggregate results.

## Check the manuscript and its supplement

Use the directory containing Code and the four CSVs as the working directory. From the directory containing Code, use Python 3.10 or later with assertions enabled. Both commands use the standard library. Replace the two example document names with the actual paths if necessary.

```sh
python -B Code/verify_results.py Manuscript.docx Supplement.docx
python -B Code/ciao/verify_reference.py
```

The first command reads the manuscript and supplement in that order. Supply the folder containing Supplementary_Data_1.csv through Supplementary_Data_4.csv as an optional third argument if it differs from the manuscript folder. The script prints the positions of Tables I–VII and S1–S14. It locates them by shape, count of numeric entries and document order, allowing separate sections and unrelated layout tables. Missing or ambiguous matches cause an error.

The result check recalculates 1,143 displayed values in Tables III–VII and S1–S14 from recorded scores. These include point estimates, sample standard deviations and paired sign-flip probabilities. It also checks the dataset counts in Table I, the 60 original and reassigned validation records, and the six corresponding means in the text. Table II is identified by structure. Its hyperparameters are outside the numeric audit. The expected last line is PASS.

Row and column order must match the distributed version. Method keys in the main tables are aligned by row to accommodate shortened labels. The script reports changed labels for manual review. It does not authenticate labels, evaluate figures, or rerun training. The CSV identifiers 3–7 designate Tables III–VII. The archival section identifier 4.3.2 denotes the within-author review reassignment experiment, irrespective of the section numbering in the paper.

* Supplementary_Data_1.csv contains scores by run, including the ranking and reranking comparisons.
* Supplementary_Data_2.csv records validation scores for the original assignment and the three within-author permutations.
* Supplementary_Data_3.csv and Supplementary_Data_4.csv give validation trajectories and selected test scores for Tables S13 and S14. Blank test cells indicate unselected checkpoints. Within each dataset and variant, select the checkpoint with the highest mean validation NDCG@20 across five seeds.
* evidence/ contains the additional aggregate records used by the checks, including auxiliary comparisons and training controls. Values displayed more than once are checked at every location.

## Rebuild inputs and run the independent split procedure

The second check above recomputes validation selection and Table S3 from the supplied reference scores. For a fresh run on source records follow [ciao/README.md](ciao/README.md) in a separate working directory. This includes the split builder, text pipeline, model fitting and scoring for the second Ciao partition. The two Ciao partitions draw on the same source records.

For main-split input versions, data processing, visibility masks and checksums see [splits/SPLITS.md](splits/SPLITS.md). The main partitions require separate authorised access to the existing SoCoRec-format files and identifier maps. The original records alone cannot reconstruct those partitions. This archive contains neither the source data nor a full training distribution for every comparison method. No user-level predictions, identifiers, weights or review text are distributed.

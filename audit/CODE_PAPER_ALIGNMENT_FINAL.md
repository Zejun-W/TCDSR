# CODE-PAPER ALIGNMENT FINAL

## 1. Frozen paper authority

- `D:\office_doc\论文一相关\translate\03_translation\05_global\06_whole_paper_FINAL_authoritative.md`
- Read-only; not modified in this pass.

## 2. Fig.1 author-approved exception

- Recovered social representation participates in user-side ranking fusion
  (`_fuse_social`, `diff_pred_weight`).
- Current diffusion recovery / reverse process (`p_sample`,
  `_recover_inference`) retained.
- These were NOT changed to conform to the paper text.

## 3. Files changed

- `socialrec/config.py` - help/comment semantics for `recovery_loss_weight`
  (mu), `diff_pred_weight` (NOT mu), `edge_reweight_alpha` (gamma),
  `cfg_scale` (omega), `align_weight` (lambda_align^max); added
  `--legacy_cfg_rescale` (default False).
- `socialrec/models/diffusion.py` - default CFG is exactly
  `uncond + omega*(cond-uncond)` (Eq.13); old std-rescale + 0.7/0.3 blend and
  step ramp isolated behind `legacy_cfg_rescale`.
- `socialrec/trainer.py` - passes `legacy_cfg_rescale` through to `p_sample`.
- `scripts/run_ciao.sh`, `scripts/run_yelp.sh`, `scripts/run_epinions.sh` -
  Table 2 parameters, `recovery_loss_weight`, `use_text_edge_reweight` (Ciao),
  `legacy_cfg_rescale 0`.
- `README.md` - data-flow, notation mapping, dataset/text-embedding expected
  content, Table 2 parameters, Fig.1 exception note.
- Added: `scripts/check_paper_alignment.py`, `scripts/test_paper_alignment.py`.

## 4. x_u / p_u status

- `x_u` (normalized `user_text_emb`) is the social-edge similarity/weight
  source (`data.py::_edge_weights`); no `p_u` usage there.
- `p_u` (`text_proj`) used for gated initialization, diffusion condition, and
  semantic-collaborative alignment. Unchanged.

## 5. Table 2 parameter mapping

| Dataset | reg | T | gamma | cfg_scale | recovery_loss_weight | align_weight | reweight |
|---|---|---|---|---|---|---|---|
| Ciao | 0.020 | 30 | 0.30 | 1.50 | 0.50 | 0.05 | 1 |
| Yelp | 0.003 | 20 | 0.30 | 1.50 | 1.00 | 0.05 | 1 |
| Epinions | 0.010 | 20 | 0.30 | 1.50 | 1.00 | 0.05 | 1 |

## 6. mu mapping

- mu -> `recovery_loss_weight`; `diff_pred_weight` documented as ranking
  fusion coefficient, NOT mu.

## 7. CFG alignment

- Official default: `pred = pred_uncond + omega*(pred_cond - pred_uncond)`.
- Legacy std-rescale/0.7-0.3 blend + step ramp: `--legacy_cfg_rescale`
  (default False), off in all three official scripts.

## 8. Ciao reweight status

- `use_text_edge_reweight 1`, `edge_reweight_alpha 0.30`; source remains `x_u`.

## 9. README status

- Updated with data flow, notation mapping, expected dataset/text-embedding
  contents, Table 2, and the Fig.1 exception.

## 10. Dataset preprocessing limitation

- `dataset.pkl` must contain the 8:1:1 train/val/test split; the public repo
  has no raw-data-to-pickle pipeline and does not claim full raw-data
  reproduction. `user_text_emb_bge.npy` must come from training reviews only.

## 11. Smoke/static tests

- `scripts/test_paper_alignment.py`: 12/12 PASS (incl. numeric standard-CFG
  check with CPU torch).
- `scripts/check_paper_alignment.py`: PAPER ALIGNMENT CHECK: PASS.
- `py_compile` of all Python sources: PASS.

## 12. Unresolved reproducibility gaps

- Dataset binaries, checkpoints, raw-data preparation pipeline, and trained
  models are not in the public repo (as documented).
- No GPU experiment rerun was performed in this pass.

## 13. Experiment rerun status

- experiment_rerun: NO (no training; Table 3/Fig.2-5 numbers untouched).

## 14. Final verdict

- paper_modified: NO
- figure_modified: NO
- experiment_rerun: NO
- audit_verdict: PASS
- repository_status: ALIGNED_WITH_FROZEN_PAPER_EXCEPT_AUTHOR_APPROVED_FIG1_BEHAVIOR

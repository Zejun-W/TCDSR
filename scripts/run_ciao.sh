#!/usr/bin/env bash
set -euo pipefail

python main.py \
  --dataset ciao \
  --desc ciao_best_locked \
  --save_name ciao_best_locked_run \
  --model_dir ./Model/ciao/ \
  --use_text 1 \
  --text_emb_file ./datasets/ciao/user_text_emb_bge.npy \
  --text_emb_dim 1024 \
  --use_cond_diff 1 \
  --use_cfg 1 \
  --cfg_scale 1.5 \
  --cond_dropout 0.1 \
  --align_weight 0.05 \
  --degree_alpha 0.0 \
  --diff_pred_weight 0.5 \
  --text_pred_weight 0.0 \
  --text_residual 0.0 \
  --use_text_edge_reweight 0 \
  --use_text_pseudo_neighbors 0 \
  --lr 5e-3 \
  --difflr 1e-3 \
  --reg 1e-2 \
  --steps 20 \
  --sampling_steps 0 \
  --noise_scale 1.0 \
  --batch_size 2048 \
  --patience 20 \
  --max_decay_epochs 150

#!/usr/bin/env bash
set -euo pipefail

python main.py \
  --dataset ciao \
  --cuda 0 \
  --seed 2026 \
  --save_name ciao_811_tune_cfg_scale_cfg_scale2_s2026 \
  --model_dir ./Model/ciao \
  --text_emb_file ./datasets/ciao/user_text_emb_bge.npy \
  --text_emb_dim 1024 \
  --use_text 1 \
  --use_cond_diff 1 \
  --use_cfg 1 \
  --cfg_scale 1.5 \
  --legacy_cfg_rescale 0 \
  --cond_dropout 0.10 \
  --align_weight 0.05 \
  --degree_alpha 0.0 \
  --diff_pred_weight 0.5 \
  --recovery_loss_weight 0.50 \
  --text_residual 0.0 \
  --use_text_edge_reweight 1 \
  --edge_reweight_alpha 0.30 \
  --lr 5e-3 \
  --difflr 1e-3 \
  --reg 2e-2 \
  --steps 30 \
  --sampling_steps 0 \
  --noise_scale 1.0 \
  --batch_size 2048 \
  --patience 20 \
  --max_decay_epochs 150 \
  --topks 10,20,40

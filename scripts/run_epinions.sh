#!/usr/bin/env bash
set -euo pipefail

python main.py \
  --dataset epinions \
  --cuda 0 \
  --save_name epinions_best \
  --desc epinions_best \
  --model_dir ./Model/epinions/ \
  --text_emb_file ./datasets/epinions/user_text_emb_bge.npy \
  --n_hid 64 \
  --n_layers 2 \
  --s_layers 2 \
  --dropout 0.10 \
  --lr 5e-3 \
  --difflr 1e-3 \
  --reg 1e-2 \
  --batch_size 2048 \
  --topk 20 \
  --patience 20 \
  --steps 20 \
  --noise_schedule linear-var \
  --noise_min 1e-4 \
  --noise_max 1e-2 \
  --use_text 1 \
  --use_text_edge_reweight 1 \
  --edge_reweight_alpha 0.30 \
  --use_cond_diff 1 \
  --cond_dropout 0.10 \
  --cond_scale 1.0 \
  --use_cfg 1 \
  --cfg_scale 1.5 \
  --align_weight 0.05 \
  --diff_pred_weight 1.0 \
  --max_decay_epochs 50 \
  --topks 10,20

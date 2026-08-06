# TCDSR

Implementation of the TCDSR social recommendation experiments for the Ciao, Yelp, and Epinions datasets.

## Project structure

```text
.
├── socialrec/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── trainer.py
│   ├── utils.py
│   └── models/
│       ├── __init__.py
│       ├── diffusion.py
│       ├── gcn.py
│       └── recovery.py
├── scripts/
│   ├── run_ciao.sh
│   ├── run_yelp.sh
│   └── run_epinions.sh
├── main.py
├── README.md
└── requirements.txt
```

## Environment

The code was tested with Python 3.10.14, PyTorch 2.2.2, CUDA 12.1, and DGL 2.4.0+cu121.

The CUDA-enabled DGL package may need to be installed from the official DGL wheel repository corresponding to PyTorch 2.2 and CUDA 12.1.

Create and activate a Python 3.10 environment, then install PyTorch and the remaining dependencies:

```bash
pip install torch==2.2.2
pip install dgl==2.4.0+cu121 -f https://data.dgl.ai/wheels/torch-2.2/cu121/repo.html
pip install numpy==1.26.4 scipy==1.15.2 tqdm==4.67.3
```

The pinned versions are also listed in `requirements.txt`. Because the CUDA-enabled DGL wheel may not be available from the default PyPI index, install it from the official DGL wheel repository as shown above if a normal `pip install -r requirements.txt` fails.

## Data

Place each processed dataset and its BGE user-text embeddings under the corresponding directory:

```text
datasets/
├── ciao/
│   └── user_text_emb_bge.npy
├── yelp/
│   └── user_text_emb_bge.npy
└── epinions/
    └── user_text_emb_bge.npy
```

Dataset files and trained checkpoints are not included in this repository.

Expected contents:

- `dataset.pkl` must contain the already prepared split following the paper
  protocol: keys `train`, `val`, `test`, `trust`, `userCount`, `itemCount`
  (an 8:1:1 train / validation / test split). The current public repository
  does **not** include a raw-data-to-`dataset.pkl` preparation pipeline, so no
  full raw-data reproduction is claimed.
- `user_text_emb_bge.npy` must be the offline preference-semantic vectors
  (shape `[num_users, text_emb_dim]`) built **only from training-set reviews**:
  training reviews -> offline LLM summary -> frozen BGE embedding -> normalized
  `x_u` -> cached semantic vectors. Validation/test reviews must not be used.
  The code L2-normalizes the vectors on load and uses them directly as the
  social-edge semantic similarity source.

## Run experiments

Run the scripts from the repository root:

```bash
bash scripts/run_ciao.sh
bash scripts/run_yelp.sh
bash scripts/run_epinions.sh
```

Checkpoints are written below `Model/<dataset>/`, while training logs are written below `History/<dataset>/`.

## Paper alignment

The official paper configuration lives in the three run scripts
(`scripts/run_ciao.sh`, `scripts/run_yelp.sh`, `scripts/run_epinions.sh`) and
matches the frozen Table 2 parameters:

| Dataset | reg (lambda_reg) | T | gamma | cfg_scale (omega) | recovery_loss_weight (mu) | align_weight (lambda_align^max) |
|---|---|---|---|---|---|---|
| Ciao | 0.020 | 30 | 0.30 | 1.50 | 0.50 | 0.05 |
| Yelp | 0.003 | 20 | 0.30 | 1.50 | 1.00 | 0.05 |
| Epinions | 0.010 | 20 | 0.30 | 1.50 | 1.00 | 0.05 |

Key notation mapping:

- `recovery_loss_weight` is **mu** in the paper (diffusion recovery loss
  coefficient). It is **not** the social ranking fusion coefficient.
- `diff_pred_weight` is the ranking fusion coefficient of the raw/recovered
  social representation (author-approved Figure-1 mechanism). It is **not**
  mu in the paper.
- `edge_reweight_alpha` is **gamma**, the base retention coefficient in
  `w = gamma + (1-gamma) * sim^rho`; the similarity is computed from the
  normalized preference semantic vectors `x_u`.
- `cfg_scale` is **omega** in Eq.(13): `pred = pred_uncond + omega * (pred_cond - pred_uncond)`.
  The official path uses this standard classifier-free guidance only.
  `--legacy_cfg_rescale` (default `false`) isolates the old experimental
  std-rescale / 0.7-0.3 blending path; the official scripts keep it off.
- `align_weight` is `lambda_align^max` (maximum semantic-collaborative
  alignment weight); the warmup/cosine-decay scheduling is unchanged.

Core data flow (paper Section 3):

1. Training-set reviews are summarized offline, embedded with a frozen BGE
   model, and normalized into fixed preference semantic vectors `x_u`.
2. `x_u` computes the endpoint semantic similarity and the social-edge
   propagation weights (no gradient updates; the graph structure is kept).
3. The projected semantic representation `p_u` is used for gated shared
   initialization, as the text condition for recovery, and in
   semantic-collaborative alignment.
4. Author-approved Figure-1 behavior is retained: the recovered social
   representation participates in user-side ranking fusion, and the current
   diffusion recovery / reverse process is kept.

Run the static alignment check after changing any configuration:

```bash
python scripts/check_paper_alignment.py
```

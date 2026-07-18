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

## Run experiments

Run the scripts from the repository root:

```bash
bash scripts/run_ciao.sh
bash scripts/run_yelp.sh
bash scripts/run_epinions.sh
```

Checkpoints are written below `Model/<dataset>/`, while training logs are written below `History/<dataset>/`.

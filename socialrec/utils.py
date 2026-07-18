import json
import logging
import os
import pickle
import random
from typing import Any, Dict

import numpy as np
import torch


def fix_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def setup_logger(log_path: str):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger = logging.getLogger('socialrec')
    logger.handlers = []
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter('%(asctime)s %(message)s', datefmt='%m/%d %I:%M:%S %p')

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger


def count_trainable_parameters(model) -> int:
    if model is None:
        return 0
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def save_checkpoint(encoder, recovery_model, optimizer_main, optimizer_recovery, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    payload = {
        'model_state': encoder.state_dict(),
        'recovery_state': recovery_model.state_dict() if recovery_model is not None else None,
        'optimizer_main': optimizer_main.state_dict(),
        'optimizer_recovery': optimizer_recovery.state_dict() if optimizer_recovery is not None else None,
    }
    # Keep old keys readable by earlier analysis scripts.
    payload['diffusion_state'] = payload['recovery_state']
    payload['optimizer_diff'] = payload['optimizer_recovery']
    torch.save(payload, save_path)


def save_history(history: Dict, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'wb') as f:
        pickle.dump(history, f)


def _json_safe(value: Any):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    return value


def save_metrics_json(metrics: Dict, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(_json_safe(metrics), f, indent=2, ensure_ascii=False)

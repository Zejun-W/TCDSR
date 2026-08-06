#!/usr/bin/env python3
"""Minimal static/smoke tests for TCDSR paper-code alignment (no training)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding='utf-8')


def test_01_xu_is_edge_weight_source():
    """social-edge similarity must use normalized x_u (user_text_emb), not p_u."""
    data = read('socialrec/data.py')
    seg = data[data.index('def _edge_weights'):data.index('def _build_uu_graph')]
    assert 'self.user_text_emb' in seg, 'edge weights must use user_text_emb (x_u)'
    assert 'text_proj' not in seg, 'edge weights must NOT use projected semantics (p_u)'


def test_02_ciao_reweight_enabled():
    flags = dict(re.findall(r'--([a-z_0-9]+)\s+(\S+)', read('scripts/run_ciao.sh')))
    assert flags['use_text_edge_reweight'] == '1'
    assert flags['edge_reweight_alpha'] == '0.30'


def test_03_table2_params():
    expected = {
        'ciao': {'reg': '2e-2', 'steps': '30', 'cfg_scale': '1.5',
                 'recovery_loss_weight': '0.50', 'align_weight': '0.05',
                 'edge_reweight_alpha': '0.30'},
        'yelp': {'reg': '3e-3', 'steps': '20', 'cfg_scale': '1.5',
                 'recovery_loss_weight': '1.00', 'align_weight': '0.05',
                 'edge_reweight_alpha': '0.30'},
        'epinions': {'reg': '1e-2', 'steps': '20', 'cfg_scale': '1.5',
                     'recovery_loss_weight': '1.00', 'align_weight': '0.05',
                     'edge_reweight_alpha': '0.30'},
    }
    for name, want in expected.items():
        flags = dict(re.findall(r'--([a-z_0-9]+)\s+(\S+)', read(f'scripts/run_{name}.sh')))
        for key, value in want.items():
            assert flags[key] == value, f'{name} --{key} = {flags[key]}, expected {value}'


def test_04_mu_maps_recovery_loss_weight():
    config = read('socialrec/config.py')
    assert 'corresponding to mu in the paper' in config
    assert 'NOT the social ranking fusion coefficient' in config


def test_05_diff_pred_weight_not_mu():
    config = read('socialrec/config.py')
    assert 'NOT mu in the paper' in config
    trainer = read('socialrec/trainer.py')
    assert 'diff_pred_weight' in trainer  # fusion coefficient preserved (Fig.1 exception)


def test_06_standard_cfg_default():
    diff = read('socialrec/models/diffusion.py')
    assert 'cfg_pred = pred_uncond + cfg_scale * (pred_cond - pred_uncond)' in diff
    # default branch must assign standard CFG output directly
    assert 'pred_xstart = cfg_pred' in diff
    assert 'legacy_cfg_rescale' in diff
    config = read('socialrec/config.py')
    assert re.search(r"legacy_cfg_rescale.*?default=False", config, re.S)


def test_07_legacy_cfg_off_in_scripts():
    for name in ('ciao', 'yelp', 'epinions'):
        flags = dict(re.findall(r'--([a-z_0-9]+)\s+(\S+)', read(f'scripts/run_{name}.sh')))
        assert flags.get('legacy_cfg_rescale', '0') == '0'


def test_08_gated_initialization_present():
    gcn = read('socialrec/models/gcn.py')
    assert 'gate' in gcn.lower() or 'sigmoid' in gcn.lower()
    assert 'text_proj' in gcn


def test_09_alignment_uses_projected_semantics():
    trainer = read('socialrec/trainer.py')
    assert 'text_proj' in trainer
    assert 'def _align_loss' in trainer


def test_10_recovered_social_fusion_present():
    trainer = read('socialrec/trainer.py')
    assert 'def _fuse_social' in trainer
    assert 'recovered_social' in trainer


def test_11_recovery_reverse_process_present():
    diff = read('socialrec/models/diffusion.py')
    assert 'def p_sample' in diff
    trainer = read('socialrec/trainer.py')
    assert 'def _recover_inference' in trainer
    assert 'p_sample(' in trainer


def test_12_standard_cfg_numeric():
    """Default CFG must equal uncond + omega*(cond-uncond) exactly (Eq.(13))."""
    try:
        import torch
    except Exception as exc:  # pragma: no cover
        print('  (torch unavailable, numeric CFG test skipped)')
        return
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        'diffusion_standalone',
        ROOT / 'socialrec' / 'models' / 'diffusion.py',
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    GaussianDiffusion = module.GaussianDiffusion

    gd = GaussianDiffusion(
        noise_schedule='linear-var',
        noise_scale=1.0,
        noise_min=1e-4,
        noise_max=1e-2,
        steps=20,
        device='cpu',
    )

    class DummyModel:
        def __call__(self, x, t, cond_emb=None, cond_drop_prob=0.0, force_uncond=False):
            if force_uncond:
                return torch.zeros_like(x)
            return torch.ones_like(x)

    x = torch.zeros(4, 8)
    t = torch.zeros(4, dtype=torch.long)
    model = DummyModel()

    omega = 1.5
    pred = gd._predict_xstart(
        model, x, t, cond_emb=torch.zeros(4, 4),
        use_cfg=True, cfg_scale=omega, legacy_cfg_rescale=False,
    )
    expected = torch.zeros_like(x) + omega * (torch.ones_like(x) - torch.zeros_like(x))
    assert torch.allclose(pred, expected), 'default CFG must be exactly uncond + omega*(cond-uncond)'

    pred_legacy = gd._predict_xstart(
        model, x, t, cond_emb=torch.zeros(4, 4),
        use_cfg=True, cfg_scale=omega, legacy_cfg_rescale=True,
    )
    assert not torch.allclose(pred_legacy, expected), 'legacy rescale path must differ from standard CFG'


def main() -> int:
    tests = [fn for name, fn in sorted(globals().items()) if name.startswith('test_')]
    failures = 0
    for fn in tests:
        try:
            fn()
            print(f'PASS {fn.__name__}')
        except AssertionError as exc:
            failures += 1
            print(f'FAIL {fn.__name__}: {exc}')
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f'ERROR {fn.__name__}: {exc!r}')
    print('TESTS:', 'PASS' if failures == 0 else f'FAIL ({failures})')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())

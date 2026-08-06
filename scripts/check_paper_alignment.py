#!/usr/bin/env python3
"""Static paper-alignment checker for TCDSR repository configurations.

Verifies that the three official dataset run scripts match the frozen
Table 2 parameters of the paper and that the official CFG path is the
standard classifier-free guidance of Eq.(13).

Exit code 0 and the line "PAPER ALIGNMENT CHECK: PASS" mean the formal
paper configurations have not drifted.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


EXPECTED = {
    'ciao': {
        'reg': 0.020,
        'steps': 30,
        'edge_reweight_alpha': 0.30,
        'cfg_scale': 1.50,
        'recovery_loss_weight': 0.50,
        'align_weight': 0.05,
        'use_text_edge_reweight': 1,
    },
    'yelp': {
        'reg': 0.003,
        'steps': 20,
        'edge_reweight_alpha': 0.30,
        'cfg_scale': 1.50,
        'recovery_loss_weight': 1.00,
        'align_weight': 0.05,
        'use_text_edge_reweight': 1,
    },
    'epinions': {
        'reg': 0.010,
        'steps': 20,
        'edge_reweight_alpha': 0.30,
        'cfg_scale': 1.50,
        'recovery_loss_weight': 1.00,
        'align_weight': 0.05,
        'use_text_edge_reweight': 1,
    },
}


def parse_script_flags(name: str) -> dict:
    text = (ROOT / 'scripts' / f'run_{name}.sh').read_text(encoding='utf-8')
    flags = {}
    for key, value in re.findall(r'--([a-z_0-9]+)\s+(\S+)', text):
        flags[key] = value
    return flags


def check_script(name: str, expected: dict) -> list[str]:
    errors = []
    flags = parse_script_flags(name)
    for key, want in expected.items():
        if key not in flags:
            errors.append(f'{name}: missing --{key}')
            continue
        got = flags[key]
        try:
            got_num = float(got)
        except ValueError:
            errors.append(f'{name}: --{key} is not numeric: {got!r}')
            continue
        if abs(got_num - float(want)) > 1e-9:
            errors.append(f'{name}: --{key}={got}, expected {want}')
    # Official scripts must not enable the legacy CFG rescale path.
    if flags.get('legacy_cfg_rescale', '0') not in ('0', 'false', 'False'):
        errors.append(f'{name}: --legacy_cfg_rescale must be off (got {flags.get("legacy_cfg_rescale")!r})')
    return errors


def check_config_defaults() -> list[str]:
    errors = []
    text = (ROOT / 'socialrec' / 'config.py').read_text(encoding='utf-8')
    if 'legacy_cfg_rescale' not in text:
        errors.append('config.py: --legacy_cfg_rescale argument missing')
    if re.search(r"legacy_cfg_rescale.*?default=False", text, re.S) is None:
        errors.append('config.py: --legacy_cfg_rescale default must be False')
    if 'corresponding to mu in the paper' not in text:
        errors.append('config.py: recovery_loss_weight help must state it is mu in the paper')
    if 'NOT mu in the paper' not in text:
        errors.append('config.py: diff_pred_weight help must state it is NOT mu')
    return errors


def main() -> int:
    errors = []
    for name, expected in EXPECTED.items():
        errors.extend(check_script(name, expected))
    errors.extend(check_config_defaults())

    if errors:
        print('PAPER ALIGNMENT CHECK: FAIL')
        for err in errors:
            print(' -', err)
        return 1

    print('PAPER ALIGNMENT CHECK: PASS')
    return 0


if __name__ == '__main__':
    sys.exit(main())

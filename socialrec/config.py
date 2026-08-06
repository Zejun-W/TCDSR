import argparse
from pathlib import Path


DATASET_DIRS = {
    'ciao': './datasets/ciao',
    'yelp': './datasets/yelp',
    'epinions': './datasets/epinions',
}


def str2bool(v):
    if isinstance(v, bool):
        return v
    if isinstance(v, int):
        return bool(v)
    v = str(v).lower()
    if v in {'yes', 'true', 't', '1', 'y'}:
        return True
    if v in {'no', 'false', 'f', '0', 'n'}:
        return False
    raise argparse.ArgumentTypeError(f'Boolean value expected, got: {v}')


def parse_topks(value: str):
    topks = []
    for item in str(value).split(','):
        item = item.strip()
        if item:
            topks.append(int(item))
    topks = sorted(set(topks))
    if not topks:
        raise ValueError('topks must contain at least one integer.')
    return topks


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            'TCDSR with controlled dual-stage, recovery-backbone, conditioning, '
            'and social-perturbation experiments.'
        )
    )

    parser.add_argument('--dataset', type=str, choices=sorted(DATASET_DIRS.keys()), required=True)
    parser.add_argument('--cuda', type=str, default='0')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--save_name', type=str, required=True)
    parser.add_argument('--desc', type=str, default='', help=argparse.SUPPRESS)
    parser.add_argument('--variant', type=str, default='full')
    parser.add_argument('--model_dir', type=str, required=True)
    parser.add_argument('--history_dir', type=str, default='./History')

    parser.add_argument('--n_hid', type=int, default=64)
    parser.add_argument('--n_layers', type=int, default=2)
    parser.add_argument('--s_layers', type=int, default=2)
    parser.add_argument('--weight', type=str2bool, default=True)
    parser.add_argument('--dropout', type=float, default=0.10)
    parser.add_argument('--text_proj_dropout', type=float, default=0.10)

    parser.add_argument('--lr', type=float, default=5e-3)
    parser.add_argument('--difflr', type=float, default=1e-3)
    parser.add_argument('--reg', type=float, default=1e-2)
    parser.add_argument('--decay', type=float, default=0.985)
    parser.add_argument('--decay_step', type=int, default=1)
    parser.add_argument('--n_epoch', type=int, default=999)
    parser.add_argument('--patience', type=int, default=80)
    parser.add_argument('--eval_interval', type=int, default=5)
    parser.add_argument('--max_decay_epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--test_batch_size', type=int, default=1024)
    parser.add_argument('--num_workers', type=int, default=0)

    parser.add_argument('--topks', type=str, default='10,20,40')
    parser.add_argument('--topk', type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        '--selection_k',
        type=int,
        default=20,
        help='Select the best checkpoint using validation NDCG@selection_k.',
    )
    parser.add_argument(
        '--test_mask_val',
        type=int,
        choices=[0, 1],
        default=0,
        help='If 1, test ranking masks both training and validation positives. Default 0 preserves the old protocol.',
    )

    parser.add_argument('--time_type', type=str, default='cat')
    parser.add_argument('--dims', type=int, default=64)
    parser.add_argument('--norm', type=str2bool, default=True)
    parser.add_argument('--emb_size', type=int, default=16)

    parser.add_argument('--steps', type=int, default=20)
    parser.add_argument('--noise_schedule', type=str, default='linear-var')
    parser.add_argument('--noise_scale', type=float, default=1.0)
    parser.add_argument('--noise_min', type=float, default=1e-4)
    parser.add_argument('--noise_max', type=float, default=1e-2)
    parser.add_argument('--sampling_noise', type=str2bool, default=False)
    parser.add_argument('--sampling_steps', type=int, default=0)
    parser.add_argument('--reweight', type=str2bool, default=True)

    parser.add_argument('--use_text', type=int, choices=[0, 1], default=1)
    parser.add_argument('--text_emb_file', type=str, default='')
    parser.add_argument('--text_emb_dim', type=int, default=1024)
    parser.add_argument('--text_residual', type=float, default=0.0)
    parser.add_argument('--text_pred_weight', type=float, default=0.0, help=argparse.SUPPRESS)
    parser.add_argument(
        '--align_weight',
        type=float,
        default=0.05,
        help='Maximum semantic-collaborative alignment weight, corresponding to lambda_align^max in the paper. The existing warmup/cosine-decay scheduling is unchanged.',
    )
    parser.add_argument('--degree_alpha', type=float, default=0.0)

    parser.add_argument('--use_text_edge_reweight', type=int, choices=[0, 1], default=1)
    parser.add_argument(
        '--edge_reweight_alpha',
        type=float,
        default=0.30,
        help='Gamma / base retention coefficient in the paper: w = gamma + (1-gamma) * sim^rho. The similarity uses the normalized preference semantic vectors x_u.',
    )
    parser.add_argument('--edge_reweight_power', type=float, default=1.0)
    parser.add_argument('--edge_reweight_clip_min', type=float, default=0.05)
    parser.add_argument('--use_text_pseudo_neighbors', type=int, choices=[0, 1], default=0, help=argparse.SUPPRESS)

    # Backward-compatible switch. New experiments should mainly use recovery_type.
    parser.add_argument('--use_cond_diff', type=int, choices=[0, 1], default=1)
    parser.add_argument(
        '--recovery_type',
        type=str,
        choices=['diffusion', 'mlp', 'autoencoder', 'none'],
        default='diffusion',
        help='Representation recovery backbone.',
    )
    parser.add_argument(
        '--social_fusion_mode',
        type=str,
        choices=['recovered', 'raw', 'none'],
        default='recovered',
        help='Fuse recovered social representation, raw social representation, or no social representation.',
    )
    parser.add_argument(
        '--recovery_condition_mode',
        type=str,
        choices=['text', 'uncond', 'shuffle'],
        default='text',
        help='Use correct text, no text condition, or a fixed shuffled user-text condition only in recovery.',
    )
    parser.add_argument(
        '--recovery_loss_weight',
        type=float,
        default=1.0,
        help='Weight of the diffusion recovery loss, corresponding to mu in the paper. NOT the social ranking fusion coefficient.',
    )
    parser.add_argument('--recovery_hidden_mult', type=int, default=2)
    parser.add_argument('--recovery_bottleneck', type=int, default=16)
    parser.add_argument('--cond_dropout', type=float, default=0.10)
    parser.add_argument('--cond_scale', type=float, default=1.0)

    parser.add_argument('--use_cfg', type=int, choices=[0, 1], default=1)
    parser.add_argument(
        '--cfg_scale',
        type=float,
        default=1.5,
        help='Omega in the paper, Eq.(13): pred = pred_uncond + omega * (pred_cond - pred_uncond).',
    )
    parser.add_argument(
        '--legacy_cfg_rescale',
        type=str2bool,
        default=False,
        help='EXPERIMENTAL/LEGACY: after standard CFG, apply the old std-based CFG rescale, 0.7/0.3 blending, and step-dependent CFG ramp. Default False; the official paper path uses standard CFG only.',
    )
    parser.add_argument(
        '--diff_pred_weight',
        type=float,
        default=1.0,
        help='Ranking fusion coefficient for raw or recovered social representation (author-approved Figure-1 mechanism). NOT mu in the paper.',
    )

    parser.add_argument('--use_degree_diff_residual', type=int, choices=[0, 1], default=0)
    parser.add_argument('--degree_diff_alpha', type=float, default=0.35)
    parser.add_argument('--degree_diff_min', type=float, default=0.20)
    parser.add_argument('--degree_diff_max', type=float, default=1.00)
    parser.add_argument('--degree_diff_use_total', type=int, choices=[0, 1], default=1)

    parser.add_argument(
        '--social_noise_ratio',
        type=float,
        default=0.0,
        help='Randomly add ratio * |E_social| directed edges at runtime. The original graph is kept for diagnostics.',
    )
    parser.add_argument('--social_noise_seed_offset', type=int, default=7919)
    parser.add_argument('--save_diagnostics', type=int, choices=[0, 1], default=0)

    parser.add_argument(
        '--user_branch_mode',
        type=str,
        choices=['full', 'ui_only', 'uu_only'],
        default='full',
    )

    return parser


def parse_args():
    parser = build_parser()
    args = parser.parse_args()

    args.topks = parse_topks(args.topks)
    args.topk = max(args.topks)
    if args.selection_k not in args.topks:
        raise ValueError(f'selection_k={args.selection_k} must be included in topks={args.topks}.')

    args.dataset_dir = DATASET_DIRS[args.dataset]
    if not args.text_emb_file:
        args.text_emb_file = str(Path(args.dataset_dir) / 'user_text_emb_bge.npy')

    if not 0.0 <= args.social_noise_ratio:
        raise ValueError('social_noise_ratio must be non-negative.')
    if args.recovery_loss_weight < 0.0:
        raise ValueError('recovery_loss_weight must be non-negative.')
    if args.eval_interval <= 0:
        raise ValueError('eval_interval must be positive.')

    if args.use_text == 0:
        args.use_text_edge_reweight = 0
        args.recovery_condition_mode = 'uncond'
        args.use_cfg = 0
        args.align_weight = 0.0
        args.text_residual = 0.0

    # Preserve old --use_cond_diff 0 behavior unless a non-diffusion recovery is explicitly requested.
    if args.use_cond_diff == 0 and args.recovery_type == 'diffusion':
        args.recovery_type = 'none'
    if args.recovery_type == 'none':
        args.use_cond_diff = 0
        args.use_cfg = 0
        if args.social_fusion_mode == 'recovered':
            args.social_fusion_mode = 'none'
    else:
        args.use_cond_diff = 1

    if args.social_fusion_mode == 'recovered' and args.recovery_type == 'none':
        raise ValueError('social_fusion_mode=recovered requires a non-none recovery_type.')
    if args.recovery_condition_mode == 'uncond':
        args.use_cfg = 0
    if args.recovery_type != 'diffusion':
        args.use_cfg = 0

    return args

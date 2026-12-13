"""PACES prepublication interface; the experiment executor is not distributed.

Help and release-status inspection use only the Python standard library.
Training and evaluation stop before loading models or reading input data.
"""

import argparse
import json
import sys


BLOCKED_EXIT_CODE = 3


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            'PACES prepublication method-review interface. '
            'Training/evaluation execution is not included in this release.'
        ),
        epilog=(
            'Help and --release-status are available. All training/evaluation '
            'requests exit with code 3; see README.md and METHOD_MAP.md.'
        ),
        allow_abbrev=False,
    )
    parser.add_argument('--release-status', action='store_true',
                        help='Print release status without loading data or models')
    parser.add_argument('--data_dir', default='data/')
    parser.add_argument('--runs_dir', default='runs/')
    parser.add_argument('--output_dir', default='output/')
    parser.add_argument('--data_name', default='Tenrec')
    parser.add_argument('--seed', default=42, type=int)
    parser.add_argument('--epochs', default=400, type=int)
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--hidden_size', default=64, type=int)
    parser.add_argument('--nlayers', default=2, type=int)
    parser.add_argument('--nhead', default=8, type=int)
    parser.add_argument('--context_length', default=10, type=int)
    parser.add_argument('--encoder_length', default=10, type=int)
    parser.add_argument('--max_timestep', default=200, type=int)
    parser.add_argument('--item_size', default=None, type=int)
    parser.add_argument('--behaviour_size', default=2, type=int)
    parser.add_argument('--learning_rate', default=0.005, type=float)
    parser.add_argument('--weight_decay', default=0.0, type=float)
    parser.add_argument('--betas', nargs=2, default=(0.9, 0.999), type=float)
    parser.add_argument('--lr_decay', action='store_true')
    parser.add_argument('--warmup_tokens', default=512 * 20, type=int)
    parser.add_argument('--final_tokens', default=512 * 200, type=int)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--log_freq', default=1, type=int)
    parser.add_argument('--eval_freq', default=50, type=int)
    parser.add_argument('--action_relabel', action='store_true', default=True,
                        help=argparse.SUPPRESS)
    parser.add_argument('--share_encoder', action='store_true', default=True,
                        help=argparse.SUPPRESS)
    parser.add_argument('--debias_evaluation_k', default=0, type=int)
    parser.add_argument('--augment_strategy', default='bootstrap',
                        choices=('bootstrap', 'random_exposed'),
                        help='bootstrap: PACES-S; random_exposed: random candidates')
    parser.add_argument('--aug_length', default=10, type=int)
    parser.add_argument('--lambda_val', default=0.03, type=float)
    parser.add_argument('--beta', default=0.01, type=float)
    parser.add_argument('--eta', default=0.01, type=float)
    parser.add_argument('--tau_max', default=0.5, type=float)
    parser.add_argument('--tau_min', default=0.1, type=float)
    parser.add_argument('--aug_ratio', default=0.6, type=float)
    parser.add_argument('--target_return', default=1.0, type=float)
    parser.add_argument('--replace_prob', default=1.0, type=float)
    parser.add_argument('--discount', default=1.0, type=float)
    parser.add_argument('--mmd_bandwidth', default=1.0, type=float)
    parser.add_argument('--do_eval', action='store_true',
                        help='Describe an evaluation request; execution stays unavailable')
    parser.add_argument('--checkpoint', default=None,
                        help='Unreleased checkpoint input for the evaluation interface')
    return parser


def release_status():
    return {
        'project': 'PACES',
        'publication_stage': 'prepublication-method-review',
        'training_execution_available': False,
        'evaluation_execution_available': False,
        'blocked_exit_code': BLOCKED_EXIT_CODE,
        'method_index': 'METHOD_MAP.md',
        'unreleased_materials': [
            'exact preprocessing, experiment splits and item mappings',
            'complete experiment configurations and execution backend',
            'paper checkpoints, experiment records and benchmark orchestration',
        ],
    }


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.release_status:
        print(json.dumps(release_status(), ensure_ascii=True, indent=2))
        return 0

    message = (
        'PACES PREPUBLICATION RELEASE: execution is unavailable. '
        'This distribution contains method implementations and an interface '
        'description, but no complete training/evaluation executor. '
        'Exact preprocessing, splits, mappings, experiment configurations and '
        'paper checkpoints are not released. '
        'Supplying input files or changing command options does not enable execution. '
        'See README.md, METHOD_MAP.md and REVIEW_STATUS.md for the review scope.'
    )
    print(message, file=sys.stderr)
    return BLOCKED_EXIT_CODE


if __name__ == '__main__':
    raise SystemExit(main())

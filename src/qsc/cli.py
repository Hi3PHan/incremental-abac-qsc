"""Run, describe or verify the validated QSC experiment profile."""
import argparse
import json
from pathlib import Path
import sys

from .api import run_experiment, verify_result
from .contract import DATASETS, PROFILES, STRATEGIES, REGISTRY, read_json, verify_runtime


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run', help='Run one fixed synthetic-log experiment')
    run.add_argument('--dataset', required=True, choices=DATASETS)
    run.add_argument('--seed', required=True, type=int)
    run.add_argument('--strategy', choices=STRATEGIES, default='tail')
    run.add_argument('--profile', choices=PROFILES, default='qsc')
    run.add_argument('--output', required=True, type=Path, help='New output directory; existing paths are refused')
    check = commands.add_parser('verify', help='Verify a completed receipt and artifact checksums')
    check.add_argument('output', type=Path)
    commands.add_parser('describe', help='Show the fixed version, domain routing and scope without running')
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            result = run_experiment(dataset=args.dataset, seed=args.seed, strategy=args.strategy,
                                    profile=args.profile, output=args.output)
        elif args.command == 'verify':
            result = verify_result(args.output)
        else:
            manifest = verify_runtime()
            registry = read_json(REGISTRY)
            result = {k: v for k, v in registry.items() if k != 'profiles'}
            result['runtime_bundle_sha256'] = manifest['bundle_sha256']
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

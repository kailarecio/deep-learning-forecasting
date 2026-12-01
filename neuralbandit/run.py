"""
Run every (setting, algorithm, seed) in config.yaml that is not cached yet, then write the summary table and figures.
Usage: python run.py [--settings stationary drift] [--algorithms NB2 NB3 ...] [--workers N] [--no-report]
"""
import argparse
import logging

from src.config import load_config
from src.runner import run_all

if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', datefmt='%H:%M:%S')
    parser = argparse.ArgumentParser()
    parser.add_argument('--settings', nargs='*')
    parser.add_argument('--algorithms', nargs='*')
    parser.add_argument('--workers', type=int, help='override n_workers')
    parser.add_argument('--no-report', action='store_true')
    args = parser.parse_args()
    cfg = load_config()
    if args.workers:
        cfg.n_workers = args.workers
    run_all(cfg, args.settings, args.algorithms)
    if not args.no_report:
        from src.report import write_report
        write_report(cfg, args.algorithms)

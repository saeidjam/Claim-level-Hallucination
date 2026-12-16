import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chp.config import load_config
from chp.retrieval import build_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--passages", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-dense", action="store_true")
    args = ap.parse_args()
    cfg = load_config(args.config)
    n = build_index(args.passages, cfg["retrieval"]["index_dir"],
                    None if args.no_dense else cfg["retrieval"]["dense_model"], args.limit)
    print("indexed", n, "passages into", cfg["retrieval"]["index_dir"])


if __name__ == "__main__":
    main()

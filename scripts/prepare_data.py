import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chp.data import prepare_triviaqa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/triviaqa_500.jsonl")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    prepare_triviaqa(args.out, args.n, args.seed)
    print("written", args.out)


if __name__ == "__main__":
    main()

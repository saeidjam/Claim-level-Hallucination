import argparse
import glob
import json
import os
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tqdm import tqdm

from chp.analysis import EpisodeProcessor
from chp.config import load_config
from chp.data import load_questions
from chp.labeler import Labeler
from chp.llm import LLM
from chp.matching import Matcher
from chp.retrieval import Retriever


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    llm = LLM(cfg)
    matcher = Matcher(cfg)
    retriever = Retriever(cfg)
    labeler = Labeler(cfg, llm, retriever, load_questions(cfg))
    proc = EpisodeProcessor(cfg, labeler, matcher)
    root = cfg["experiment"]["out_dir"]
    os.makedirs(os.path.join(root, "processed"), exist_ok=True)
    for plan_dir in sorted(glob.glob(os.path.join(root, "raw", "*"))):
        plan = os.path.basename(plan_dir)
        files = sorted(glob.glob(os.path.join(plan_dir, "*.json")))

        def work(path):
            try:
                with open(path) as f:
                    ep = json.load(f)
                rec = proc.process(ep)
                rec["plan"] = plan
                return rec
            except Exception:
                traceback.print_exc()
                return None

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            recs = [r for r in tqdm(ex.map(work, files), total=len(files), desc=plan) if r is not None]
        with open(os.path.join(root, "processed", f"{plan}.jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        print(plan, len(recs))


if __name__ == "__main__":
    main()

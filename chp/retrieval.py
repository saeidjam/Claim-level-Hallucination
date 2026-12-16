import json
import os
import pickle
import re

import numpy as np


def tokenize(text):
    return re.findall(r"\w+", text.lower())


class Retriever:
    def __init__(self, cfg):
        self.cfg = cfg["retrieval"]
        self.dir = self.cfg["index_dir"]
        self.passages = None
        self.bm25 = None
        self.dense = None
        self.encoder = None

    def available(self):
        return os.path.exists(os.path.join(self.dir, "passages.jsonl"))

    def _load(self):
        if self.passages is not None:
            return
        with open(os.path.join(self.dir, "passages.jsonl")) as f:
            self.passages = [json.loads(l) for l in f]
        with open(os.path.join(self.dir, "bm25.pkl"), "rb") as f:
            self.bm25 = pickle.load(f)
        dense_path = os.path.join(self.dir, "dense.npy")
        if os.path.exists(dense_path):
            self.dense = np.load(dense_path, mmap_mode="r")
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(self.cfg["dense_model"])

    def search(self, query, k=None):
        if not self.available():
            return []
        self._load()
        k = k or self.cfg["k_final"]
        scores = self.bm25.get_scores(tokenize(query))
        bm_top = list(np.argsort(-scores)[: self.cfg["k_bm25"]])
        ranks = {}
        for r, i in enumerate(bm_top):
            ranks[int(i)] = ranks.get(int(i), 0.0) + 1.0 / (self.cfg["rrf_k"] + r + 1)
        if self.dense is not None:
            q = self.encoder.encode([query], normalize_embeddings=True)[0]
            ds = np.asarray(self.dense @ q)
            for r, i in enumerate(np.argsort(-ds)[: self.cfg["k_dense"]]):
                ranks[int(i)] = ranks.get(int(i), 0.0) + 1.0 / (self.cfg["rrf_k"] + r + 1)
        best = sorted(ranks, key=lambda i: -ranks[i])[:k]
        return [self.passages[i] for i in best]


def build_index(passages_path, out_dir, dense_model=None, limit=None):
    from rank_bm25 import BM25Okapi
    os.makedirs(out_dir, exist_ok=True)
    passages = []
    with open(passages_path) as f:
        for line in f:
            if passages_path.endswith(".tsv"):
                parts = line.rstrip("\n").split("\t")
                if parts[0] == "id":
                    continue
                passages.append({"id": parts[0], "text": parts[1], "title": parts[2] if len(parts) > 2 else ""})
            else:
                passages.append(json.loads(line))
            if limit and len(passages) >= limit:
                break
    with open(os.path.join(out_dir, "passages.jsonl"), "w") as f:
        for p in passages:
            f.write(json.dumps(p) + "\n")
    bm25 = BM25Okapi([tokenize(p.get("title", "") + " " + p["text"]) for p in passages])
    with open(os.path.join(out_dir, "bm25.pkl"), "wb") as f:
        pickle.dump(bm25, f)
    if dense_model:
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer(dense_model)
        vecs = enc.encode([p.get("title", "") + ". " + p["text"] for p in passages], batch_size=256,
                          normalize_embeddings=True, show_progress_bar=True)
        np.save(os.path.join(out_dir, "dense.npy"), vecs.astype(np.float32))
    return len(passages)


def format_evidence(passages):
    if not passages:
        return "(no passages retrieved)"
    return "\n".join(f"[{i + 1}] {p.get('title', '')}: {p['text']}" for i, p in enumerate(passages))

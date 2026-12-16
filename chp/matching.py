import hashlib
import json
import re
import threading

import numpy as np

from .llm import Cache


def normalize(text):
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def jaccard(a, b):
    sa, sb = set(normalize(a).split()), set(normalize(b).split())
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


class Matcher:
    def __init__(self, cfg):
        self.cfg = cfg["matching"]
        self.backend = self.cfg.get("backend", "nli")
        self.cache = Cache(self.cfg.get("cache_path", "cache/match.sqlite"))
        self.lock = threading.Lock()
        self._embedder = None
        self._nli = None
        self._emb_cache = {}

    def _load(self):
        if self.backend == "nli" and self._embedder is None:
            from sentence_transformers import CrossEncoder, SentenceTransformer
            self._embedder = SentenceTransformer(self.cfg["embed_model"])
            self._nli = CrossEncoder(self.cfg["nli_model"])
            labels = getattr(self._nli.model.config, "id2label", {0: "contradiction", 1: "entailment", 2: "neutral"})
            self._entail_idx = [i for i, l in labels.items() if "entail" in l.lower()][0]

    def embed(self, texts):
        texts = list(texts)
        missing = [t for t in texts if t not in self._emb_cache]
        if missing:
            if self.backend == "nli":
                with self.lock:
                    self._load()
                    vecs = self._embedder.encode(missing, normalize_embeddings=True, batch_size=64)
            else:
                from sklearn.feature_extraction.text import HashingVectorizer
                hv = HashingVectorizer(n_features=2 ** 12, alternate_sign=False, norm="l2")
                vecs = hv.transform([normalize(t) for t in missing]).toarray()
            for t, v in zip(missing, vecs):
                self._emb_cache[t] = np.asarray(v, dtype=np.float32)
        return np.stack([self._emb_cache[t] for t in texts]) if texts else np.zeros((0, 1))

    def cosine(self, a, b):
        ea, eb = self.embed([a, b])
        na, nb = np.linalg.norm(ea), np.linalg.norm(eb)
        if na == 0 or nb == 0:
            return 0.0
        return float(ea @ eb / (na * nb))

    def _key(self, a, b, context):
        x, y = sorted([normalize(a), normalize(b)])
        return hashlib.sha256(json.dumps([x, y, context or ""]).encode()).hexdigest()

    def equivalent(self, a, b, context=None):
        if normalize(a) == normalize(b):
            return True
        key = self._key(a, b, context)
        hit = self.cache.get(key)
        if hit is not None:
            return hit
        if self.backend == "lexical":
            res = jaccard(a, b) >= self.cfg.get("lexical_threshold", 0.8)
        else:
            if self.cosine(a, b) < self.cfg.get("cos_prefilter", 0.55):
                res = False
            else:
                with self.lock:
                    self._load()
                    pa = f"{context} {a}" if context else a
                    pb = f"{context} {b}" if context else b
                    logits = self._nli.predict([(pa, pb), (pb, pa)], apply_softmax=True)
                thr = self.cfg.get("entail_threshold", 0.5)
                res = bool(logits[0][self._entail_idx] >= thr and logits[1][self._entail_idx] >= thr)
        self.cache.put(key, res)
        return res

    def find(self, text, candidates, context=None):
        for i, c in enumerate(candidates):
            if self.equivalent(text, c, context):
                return i
        return -1

    def cluster(self, texts, context=None):
        reps, assign = [], []
        for t in texts:
            j = self.find(t, reps, context)
            if j == -1:
                reps.append(t)
                j = len(reps) - 1
            assign.append(j)
        return reps, assign

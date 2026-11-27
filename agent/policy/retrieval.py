from collections import Counter
import json
import math
import os
from pathlib import Path
import queue
import re
import subprocess
import threading
import time
import hashlib

import numpy as np

from agent.policy.corpus import applicability
from contracts.provenance import ROOT, digest


def tokens(text):
    return re.findall(r"[a-z0-9_]+|[\u4e00-\u9fff]", text.lower())


class DenseEncoder:
    def __init__(self, python, model, log_dir):
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.stderr = (log_dir / "embedding.stderr.log").open("a", encoding="utf-8")
        self.process = subprocess.Popen([str(python), "-m", "agent.policy.embedding_worker", "--model", str(model)],
                                        cwd=ROOT, env=os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false", "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"},
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True, encoding="utf-8",
                                        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
        self.queue = queue.Queue()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.metadata = self._receive()
        if not self.metadata.get("ready"):
            self.close()
            raise RuntimeError("Embedding worker not ready")
        self.metadata["asset_sha256"] = {}
        for path in sorted(Path(model).rglob("*")):
            if path.is_file():
                with path.open("rb") as stream:
                    self.metadata["asset_sha256"][path.relative_to(model).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()

    def _read(self):
        for line in self.process.stdout:
            self.queue.put(line)
        self.queue.put(None)

    def _receive(self):
        try:
            line = self.queue.get(timeout=120)
        except queue.Empty:
            self.close()
            raise TimeoutError("Embedding deadline exceeded") from None
        if line is None:
            raise RuntimeError("Embedding worker exited")
        result = json.loads(line)
        if "error_type" in result:
            raise RuntimeError("Embedding failed: " + result["error_type"])
        return result

    def encode(self, texts):
        self.process.stdin.write(json.dumps({"texts": texts}, ensure_ascii=False) + "\n")
        self.process.stdin.flush()
        result = self._receive()
        self.last_usage = {k:result.get(k) for k in ["input_tokens", "embedding_truncated"]}
        return np.asarray(result["vectors"], dtype=np.float32)

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=10)
        self.reader.join(timeout=5)
        for stream in [self.process.stdin, self.process.stdout, self.stderr]:
            stream.close()


class Retriever:
    def __init__(self, corpus, encoder=None):
        self.corpus, self.encoder = corpus, encoder
        self.rows = corpus["clauses"]
        if len({r["policy_id"] for r in self.rows}) != len(self.rows):
            raise ValueError("Duplicate policy IDs")
        self.documents = [tokens(r["section"] + " " + r["text"]) for r in self.rows]
        self.counts = [Counter(d) for d in self.documents]
        self.df = Counter(t for d in self.documents for t in set(d))
        self.average = sum(map(len, self.documents)) / len(self.documents)
        self.vectors = None

    def search(self, query, operation=None, facts=None, method="bm25", top_k=5, backend="tau2"):
        if method not in {"bm25", "dense"} or not 1 <= top_k <= 12 or not isinstance(query, str) or not query.strip():
            raise ValueError("Invalid retrieval request")
        started = time.perf_counter()
        facts = facts or {}
        if method == "dense":
            if self.encoder is None:
                raise ValueError("Dense requires the declared real embedding model")
            if self.vectors is None:
                self.vectors = self.encoder.encode([r["section"] + "\n" + r["text"] for r in self.rows])
                self.corpus_usage = getattr(self.encoder, "last_usage", None)
            scores = self.vectors @ self.encoder.encode([query])[0]
        else:
            scores = []
            for words, counts in zip(self.documents, self.counts):
                score = 0.0
                for token in tokens(query):
                    frequency = counts[token]
                    idf = math.log(1 + (len(self.rows) - self.df[token] + 0.5) / (self.df[token] + 0.5))
                    score += idf * frequency * 2.5 / (frequency + 1.5 * (0.25 + 0.75 * len(words) / self.average))
                scores.append(score)
        candidates = [i for i,r in enumerate(self.rows) if r["backend"] == backend and
                      not (operation and r.get("operations", [r["operation"]] if r["operation"] else [])
                           and operation not in r.get("operations", [r["operation"]]))]
        selected = sorted(candidates, key=lambda i: (-float(scores[i]), self.rows[i]["policy_id"]))[:top_k]
        hits = [{**self.rows[i], **applicability(self.rows[i], operation, facts), "score": float(scores[i])} for i in selected]
        applicable_rows = [r for r in self.rows if r["backend"] == backend and r.get("operation") == operation and r.get("required_order_status")]
        groups = {}
        for r in applicable_rows:
            groups.setdefault(r.get("rule_key"), set()).add(r["required_order_status"])
        conflict = any(len(values) > 1 for values in groups.values())
        return {"query": query, "operation": operation, "method": method, "backend": backend,
                "corpus_sha256": self.corpus["sha256"], "facts_sha256": digest(facts), "hits": hits,
                "status": "CONFLICT" if conflict else "UNKNOWN" if not hits or not operation or not facts.get("order") or (method == "bm25" and max(float(scores[i]) for i in selected) <= 0) else "EVIDENCE_RETURNED",
                "missing_facts": ["order"] if not facts.get("order") else [],
                "elapsed_seconds": time.perf_counter() - started,
                "embedding_usage": getattr(self.encoder, "last_usage", None) if method == "dense" else None,
                "note": "Ranking is not authorization. Restrictions remain relevant even when an order is ineligible."}

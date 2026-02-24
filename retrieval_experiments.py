#!/usr/bin/env python3
"""
Retrieval experiments: TF-IDF, BM25, SimHash, MinHash
- Define docs via a Doc dataclass (example instances included)
- Define queries
- Define ground truth mapping: query -> relevant doc ids

Evaluation (same metrics for all):
- Precision@k, Recall@k, MRR, nDCG@k

Install:
  pip install numpy scikit-learn
Optional:
  pip install rank-bm25 datasketch

Run:
  python retrieval_experiments.py
"""

from __future__ import annotations

import re
import math
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional BM25
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except Exception:
    HAS_BM25 = False

# Optional MinHash
try:
    from datasketch import MinHash
    HAS_MINHASH = True
except Exception:
    HAS_MINHASH = False


# -----------------------------
# Data model
# -----------------------------
@dataclass(frozen=True)
class Doc:
    doc_id: str
    title: str
    text: str
    tags: Tuple[str, ...] = ()

    def full_text(self) -> str:
        tag_str = " ".join(self.tags) if self.tags else ""
        return f"{self.title}\n{tag_str}\n{self.text}".strip()


# -----------------------------
# Example corpus (edit these!)
# -----------------------------
DOCS: List[Doc] = [
    Doc(
        doc_id="D1",
        title="Onboarding: staging access and MFA",
        tags=("onboarding", "access", "security"),
        text=(
            "Request access to the staging environment, confirm your account, and set up MFA. "
            "If you cannot log in, reset your password and verify multifactor authentication."
        ),
    ),
    Doc(
        doc_id="D2",
        title="Chunking for retrieval: splitting documents",
        tags=("rag", "chunking", "retrieval"),
        text=(
            "We split documents into chunks to improve search and reduce context length. "
            "Chunk boundaries can be chosen by semantic similarity dips across adjacent windows."
        ),
    ),
    Doc(
        doc_id="D3",
        title="Ranking baselines: TF-IDF and BM25",
        tags=("retrieval", "ranking", "baseline"),
        text=(
            "TF-IDF cosine similarity and BM25 are common baselines for ranking documents or chunks. "
            "BM25 uses term frequency saturation and document length normalization."
        ),
    ),
    Doc(
        doc_id="D4",
        title="Evaluation: precision, recall, MRR, and nDCG",
        tags=("evaluation", "metrics"),
        text=(
            "Evaluate retrieval using Precision@k and Recall@k for set quality, "
            "MRR for how early the first relevant item appears, and nDCG for graded ranking quality."
        ),
    ),
    Doc(
        doc_id="D5",
        title="Deployment: CI, canary releases, rollback",
        tags=("deployment", "devops"),
        text=(
            "Deployment requires CI with tests. Use canary releases to reduce risk, monitor latency "
            "and error rates, and roll back quickly if metrics regress."
        ),
    ),
]


# -----------------------------
# Queries + Ground truth
# -----------------------------
QUERIES: List[str] = [
    "How do I get access to staging and set up MFA?",
    "What are common baselines for ranking documents in retrieval?",
    "Which metrics should I use to evaluate retrieval quality?",
    "How do I split documents into chunks for RAG?",
    "What is the safest way to deploy changes and roll back?",
]

# Ground truth: query -> relevant doc_ids
GROUND_TRUTH: Dict[str, Set[str]] = {
    QUERIES[0]: {"D1"},
    QUERIES[1]: {"D3"},
    QUERIES[2]: {"D4"},
    QUERIES[3]: {"D2"},
    QUERIES[4]: {"D5"},
}


# -----------------------------
# Tokenization / shingles
# -----------------------------
_WORD_RE = re.compile(r"[a-z0-9]+")

def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())

def shingles(tokens: List[str], k: int = 5) -> Set[str]:
    if len(tokens) < k:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i:i+k]) for i in range(len(tokens) - k + 1)}


# -----------------------------
# Metrics (same for all)
# -----------------------------
def precision_at_k(ranked: List[str], relevant: Set[str], k: int) -> float:
    topk = ranked[:k]
    if not topk:
        return 0.0
    return sum(1 for d in topk if d in relevant) / float(len(topk))

def recall_at_k(ranked: List[str], relevant: Set[str], k: int) -> float:
    if not relevant:
        return 0.0
    topk = ranked[:k]
    return sum(1 for d in topk if d in relevant) / float(len(relevant))

def reciprocal_rank(ranked: List[str], relevant: Set[str]) -> float:
    for i, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1.0 / float(i)
    return 0.0

def ndcg_at_k(ranked: List[str], relevant: Set[str], k: int) -> float:
    """
    Binary relevance nDCG@k.
    DCG = sum_{i=1..k} rel_i / log2(i+1)
    IDCG computed from perfect ranking of relevant docs.
    """
    def dcg(items: List[str]) -> float:
        s = 0.0
        for i, d in enumerate(items[:k], start=1):
            rel = 1.0 if d in relevant else 0.0
            s += rel / math.log2(i + 1)
        return s

    dcg_val = dcg(ranked)
    ideal = list(relevant) + [d for d in ranked if d not in relevant]
    idcg_val = dcg(ideal)
    return (dcg_val / idcg_val) if idcg_val > 0 else 0.0


def evaluate_method(
    name: str,
    rankings: Dict[str, List[str]],
    ground_truth: Dict[str, Set[str]],
    k: int = 3,
) -> Dict[str, float]:
    ps, rs, mrrs, ndcgs = [], [], [], []
    for q, ranked in rankings.items():
        rel = ground_truth.get(q, set())
        ps.append(precision_at_k(ranked, rel, k))
        rs.append(recall_at_k(ranked, rel, k))
        mrrs.append(reciprocal_rank(ranked, rel))
        ndcgs.append(ndcg_at_k(ranked, rel, k))
    return {
        "method": name,
        f"P@{k}": float(np.mean(ps)) if ps else 0.0,
        f"R@{k}": float(np.mean(rs)) if rs else 0.0,
        "MRR": float(np.mean(mrrs)) if mrrs else 0.0,
        f"nDCG@{k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
    }


# -----------------------------
# TF-IDF retrieval
# -----------------------------
def rank_tfidf(docs: List[Doc], queries: List[str]) -> Dict[str, List[str]]:
    corpus = [d.full_text() for d in docs]
    doc_ids = [d.doc_id for d in docs]

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
    X = vec.fit_transform(corpus)

    rankings: Dict[str, List[str]] = {}
    for q in queries:
        qv = vec.transform([q])
        sims = cosine_similarity(qv, X)[0]
        order = np.argsort(-sims)
        rankings[q] = [doc_ids[i] for i in order]
    return rankings


# -----------------------------
# BM25 retrieval
# -----------------------------
def rank_bm25(docs: List[Doc], queries: List[str]) -> Dict[str, List[str]]:
    if not HAS_BM25:
        raise RuntimeError("rank-bm25 not installed.")

    tokenized_docs = [tokenize(d.full_text()) for d in docs]
    doc_ids = [d.doc_id for d in docs]

    bm25 = BM25Okapi(tokenized_docs)
    rankings: Dict[str, List[str]] = {}
    for q in queries:
        q_tokens = tokenize(q)
        scores = bm25.get_scores(q_tokens)  # np array
        order = np.argsort(-scores)
        rankings[q] = [doc_ids[i] for i in order]
    return rankings


# -----------------------------
# SimHash retrieval (nearest by Hamming distance)
# -----------------------------
def simhash(tokens: List[str], n_bits: int = 64) -> int:
    v = np.zeros(n_bits, dtype=np.int64)
    for t in tokens:
        h = int(hashlib.md5(t.encode("utf-8")).hexdigest(), 16)
        for b in range(n_bits):
            v[b] += 1 if ((h >> b) & 1) else -1
    out = 0
    for b in range(n_bits):
        if v[b] >= 0:
            out |= (1 << b)
    return out

def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()

def rank_simhash(docs: List[Doc], queries: List[str], n_bits: int = 64) -> Dict[str, List[str]]:
    doc_ids = [d.doc_id for d in docs]
    doc_hashes = [simhash(tokenize(d.full_text()), n_bits=n_bits) for d in docs]

    rankings: Dict[str, List[str]] = {}
    for q in queries:
        qh = simhash(tokenize(q), n_bits=n_bits)
        dists = np.array([hamming(qh, dh) for dh in doc_hashes], dtype=np.int32)
        order = np.argsort(dists)  # smaller distance = more similar
        rankings[q] = [doc_ids[i] for i in order]
    return rankings


# -----------------------------
# MinHash retrieval (nearest by Jaccard of signatures)
# -----------------------------
def minhash_sig(tokens: List[str], num_perm: int = 128, k_shingle: int = 5) -> "MinHash":
    mh = MinHash(num_perm=num_perm)
    for s in shingles(tokens, k=k_shingle):
        mh.update(s.encode("utf-8"))
    return mh

def rank_minhash(
    docs: List[Doc],
    queries: List[str],
    num_perm: int = 128,
    k_shingle: int = 5,
) -> Dict[str, List[str]]:
    if not HAS_MINHASH:
        raise RuntimeError("datasketch not installed.")

    doc_ids = [d.doc_id for d in docs]
    doc_mhs = [minhash_sig(tokenize(d.full_text()), num_perm=num_perm, k_shingle=k_shingle) for d in docs]

    rankings: Dict[str, List[str]] = {}
    for q in queries:
        qmh = minhash_sig(tokenize(q), num_perm=num_perm, k_shingle=k_shingle)
        # Higher jaccard = more similar => sort descending
        sims = np.array([qmh.jaccard(dmh) for dmh in doc_mhs], dtype=np.float32)
        order = np.argsort(-sims)
        rankings[q] = [doc_ids[i] for i in order]
    return rankings


# -----------------------------
# Main
# -----------------------------
def main():
    k = 3

    print("\n=== Docs ===")
    for d in DOCS:
        print(f"{d.doc_id}: {d.title}  tags={list(d.tags)}")

    print("\n=== Queries + Ground truth ===")
    for q in QUERIES:
        print(f"- {q}\n  relevant={sorted(GROUND_TRUTH.get(q, set()))}")

    results = []

    # TF-IDF
    tfidf_rankings = rank_tfidf(DOCS, QUERIES)
    results.append(evaluate_method("TF-IDF", tfidf_rankings, GROUND_TRUTH, k=k))

    # BM25
    if HAS_BM25:
        bm25_rankings = rank_bm25(DOCS, QUERIES)
        results.append(evaluate_method("BM25", bm25_rankings, GROUND_TRUTH, k=k))
    else:
        print("\n[NOTE] rank-bm25 not installed -> skipping BM25. (pip install rank-bm25)")

    # SimHash
    simhash_rankings = rank_simhash(DOCS, QUERIES, n_bits=64)
    results.append(evaluate_method("SimHash", simhash_rankings, GROUND_TRUTH, k=k))

    # MinHash
    if HAS_MINHASH:
        minhash_rankings = rank_minhash(DOCS, QUERIES, num_perm=128, k_shingle=5)
        results.append(evaluate_method("MinHash", minhash_rankings, GROUND_TRUTH, k=k))
    else:
        print("[NOTE] datasketch not installed -> skipping MinHash. (pip install datasketch)")

    print("\n=== Aggregate metrics ===")
    cols = ["method", f"P@{k}", f"R@{k}", "MRR", f"nDCG@{k}"]
    # pretty print
    widths = {c: max(len(c), *(len(f"{r[c]:.3f}") if c != "method" else len(r[c]) for r in results)) for c in cols}
    header = "  ".join(c.ljust(widths[c]) for c in cols)
    print(header)
    print("-" * len(header))
    for r in results:
        row = []
        for c in cols:
            if c == "method":
                row.append(r[c].ljust(widths[c]))
            else:
                row.append(f"{r[c]:.3f}".ljust(widths[c]))
        print("  ".join(row))

    # Optional: show per-query top-k for quick debugging
    print("\n=== Per-query top results (top 3) ===")
    methods = [("TF-IDF", tfidf_rankings)]
    if HAS_BM25:
        methods.append(("BM25", bm25_rankings))
    methods.append(("SimHash", simhash_rankings))
    if HAS_MINHASH:
        methods.append(("MinHash", minhash_rankings))

    for q in QUERIES:
        print(f"\nQ: {q}")
        print(f"GT: {sorted(GROUND_TRUTH.get(q, set()))}")
        for name, ranks in methods:
            print(f"  {name:7s}: {ranks[q][:3]}")

    print("\nDone.\n")


if __name__ == "__main__":
    main()
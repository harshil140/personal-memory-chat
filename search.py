"""Hybrid (vector + keyword) search. Usage: python search.py "your question" [-k 5]"""
import argparse, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from retrieval import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("query")
ap.add_argument("-k", type=int, default=5)
a = ap.parse_args()

for r in Retriever().search(a.query, a.k):
    print(f"--- [{r['date']}] {r['title']}  (rrf {r['score']:.4f}, {r['via']})")
    print(r["text"][:600], "\n")

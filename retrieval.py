"""Hybrid retrieval (vector + FTS5 keyword, merged with reciprocal rank fusion)."""
import os, re, sqlite3
import chromadb
from sentence_transformers import SentenceTransformer

BASE = os.environ.get("MEMORY_DIR", os.path.dirname(os.path.abspath(__file__)))
DB_DIR = os.path.join(BASE, "db")
SQLITE_PATH = os.path.join(BASE, "memory.sqlite")
MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
POOL = 30
RRF_K = 60


class Retriever:
    def __init__(self):
        self.db = sqlite3.connect(SQLITE_PATH)
        self.col = chromadb.PersistentClient(path=DB_DIR).get_collection("chatgpt")
        self.model = SentenceTransformer(MODEL, device="cpu")

    def search(self, query, k=6):
        """Return [{id, text, title, date, score, via}] best-first."""
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
        vec_ids = self.col.query(query_embeddings=q, n_results=POOL)["ids"][0]

        fts_ids = []
        terms = re.findall(r"\w+", query)
        if terms:
            match = " OR ".join(f'"{t}"' for t in terms)
            rows = self.db.execute(
                "SELECT chunk_id FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                (match, POOL)).fetchall()
            fts_ids = [r[0] for r in rows]

        score = {}
        for ranked in (vec_ids, fts_ids):
            for rank, cid in enumerate(ranked):
                score[cid] = score.get(cid, 0) + 1 / (RRF_K + rank + 1)

        out = []
        for cid in sorted(score, key=score.get, reverse=True)[:k]:
            text, title, date = self.db.execute(
                "SELECT c.text, v.title, v.created FROM chunks c JOIN conversations v ON v.id=c.conv_id WHERE c.id=?",
                (cid,)).fetchone()
            out.append({"id": cid, "text": text, "title": title, "date": date, "score": score[cid],
                        "via": ("V" if cid in vec_ids else "") + ("K" if cid in fts_ids else "")})
        return out

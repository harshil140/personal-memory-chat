"""Export memory.sqlite to a gzipped JSON file that the Claude artifact (artifact.html) loads in the browser.

Usage: python export_for_artifact.py        -> memory_export.json.gz

Nothing is uploaded: you pick this file inside the artifact and it is kept in your browser's IndexedDB.
"""
import gzip, json, os, sqlite3

BASE = os.environ.get("MEMORY_DIR", os.path.dirname(os.path.abspath(__file__)))
SQLITE_PATH = os.path.join(BASE, "memory.sqlite")
OUT = os.path.join(BASE, "memory_export.json.gz")

db = sqlite3.connect(SQLITE_PATH)
convs = db.execute("SELECT id, title, created FROM conversations ORDER BY created, id").fetchall()
index = {cid: i for i, (cid, _, _) in enumerate(convs)}
chunks = [[index[c], t] for c, t in db.execute("SELECT conv_id, text FROM chunks ORDER BY conv_id, idx") if c in index]
data = {"v": 1, "convs": [[title, created] for _, title, created in convs], "chunks": chunks}
with gzip.open(OUT, "wt", encoding="utf-8", compresslevel=9) as f:
    json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
print(f"wrote {OUT}: {len(convs)} conversations, {len(chunks)} chunks")

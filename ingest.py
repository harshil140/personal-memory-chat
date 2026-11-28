"""Ingest a ChatGPT export into SQLite (+FTS5) and a local ChromaDB vector store.

Low-memory and resumable: one conversation at a time, small embedding batches,
and a conversation is marked done only after all its data is written.

Usage: python ingest.py [--limit-convs N] [--reset]
"""
import argparse, gc, glob, json, os, datetime, sqlite3
import chromadb
from sentence_transformers import SentenceTransformer

BASE = os.environ.get("MEMORY_DIR", os.path.dirname(os.path.abspath(__file__)))
EXPORT = os.environ.get("CHATGPT_EXPORT", os.path.join(BASE, "chatgpt-export"))
DB_DIR = os.path.join(BASE, "db")
SQLITE_PATH = os.path.join(BASE, "memory.sqlite")
MODEL = "BAAI/bge-small-en-v1.5"
MAX_CHARS = 1500
BATCH = 16


def active_messages(conv):
    """Walk from current_node to root, return [(role, text)] in order."""
    mapping = conv["mapping"]
    node_id, chain = conv.get("current_node"), []
    while node_id:
        node = mapping.get(node_id)
        if not node:
            break
        chain.append(node)
        node_id = node.get("parent")
    out = []
    for node in reversed(chain):
        m = node.get("message")
        if not m:
            continue
        role = (m.get("author") or {}).get("role")
        if role not in ("user", "assistant"):
            continue
        content = m.get("content") or {}
        if content.get("content_type") not in ("text", "multimodal_text"):
            continue
        parts = [p for p in content.get("parts", []) if isinstance(p, str)]
        text = "\n".join(parts).strip()
        if text:
            out.append((role, text))
    return out


def chunk_turns(msgs):
    """Group into user+assistant turns, split long ones to MAX_CHARS."""
    turns, cur = [], ""
    for role, text in msgs:
        label = "User" if role == "user" else "Assistant"
        if role == "user" and cur:
            turns.append(cur)
            cur = ""
        cur += f"{label}: {text}\n"
    if cur:
        turns.append(cur)
    chunks = []
    for t in turns:
        while len(t) > MAX_CHARS:
            cut = t.rfind("\n", 0, MAX_CHARS)
            cut = cut if cut > MAX_CHARS // 2 else MAX_CHARS
            chunks.append(t[:cut])
            t = t[cut:].lstrip()
        if t.strip():
            chunks.append(t)
    return chunks


def fmt(ts):
    return datetime.datetime.fromtimestamp(ts).strftime("%Y-%m-%d") if ts else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit-convs", type=int, default=0)
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()

    client = chromadb.PersistentClient(path=DB_DIR)
    if args.reset:
        try:
            client.delete_collection("chatgpt")
        except Exception:
            pass
    col = client.get_or_create_collection("chatgpt", metadata={"hnsw:space": "cosine"})

    db = sqlite3.connect(SQLITE_PATH)
    if args.reset:
        db.executescript("DROP TABLE IF EXISTS chunks; DROP TABLE IF EXISTS chunks_fts; DROP TABLE IF EXISTS conversations;")
    db.executescript("""
    CREATE TABLE IF NOT EXISTS conversations(id TEXT PRIMARY KEY, title TEXT, created TEXT, updated TEXT, model TEXT, n_chunks INT);
    CREATE TABLE IF NOT EXISTS chunks(id TEXT PRIMARY KEY, conv_id TEXT, idx INT, text TEXT);
    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(chunk_id UNINDEXED, text, title, tokenize='porter unicode61');
    """)
    done = {r[0] for r in db.execute("SELECT id FROM conversations")}
    print(f"already done: {len(done)} conversations", flush=True)

    model = SentenceTransformer(MODEL, device="cpu")

    n_conv = n_new = n_chunks = 0
    for f in sorted(glob.glob(os.path.join(EXPORT, "conversations-*.json"))):
        with open(f, encoding="utf-8") as fh:
            convs = json.load(fh)
        for conv in convs:
            if args.limit_convs and n_conv >= args.limit_convs:
                break
            n_conv += 1
            cid_conv = conv["id"]
            if cid_conv in done:
                continue
            title = conv.get("title") or "Untitled"
            date = fmt(conv.get("create_time"))
            chunks = chunk_turns(active_messages(conv))
            ids = [f"{cid_conv}:{i}" for i in range(len(chunks))]

            # clear any partial leftovers from an interrupted run
            db.execute("DELETE FROM chunks_fts WHERE chunk_id LIKE ?", (cid_conv + ":%",))
            db.execute("DELETE FROM chunks WHERE conv_id=?", (cid_conv,))

            for s in range(0, len(chunks), BATCH):
                b = slice(s, s + BATCH)
                emb = model.encode(chunks[b], batch_size=BATCH, normalize_embeddings=True).tolist()
                col.upsert(ids=ids[b], documents=chunks[b], embeddings=emb,
                           metadatas=[{"title": title, "date": date, "conv_id": cid_conv}] * len(ids[b]))
            for i, (cid, c) in enumerate(zip(ids, chunks)):
                db.execute("INSERT INTO chunks VALUES(?,?,?,?)", (cid, cid_conv, i, c))
                db.execute("INSERT INTO chunks_fts(chunk_id, text, title) VALUES(?,?,?)", (cid, c, title))
            db.execute("INSERT OR REPLACE INTO conversations VALUES(?,?,?,?,?,?)",
                       (cid_conv, title, date, fmt(conv.get("update_time")),
                        conv.get("default_model_slug"), len(chunks)))
            db.commit()  # conversation counts as done only now
            n_new += 1
            n_chunks += len(chunks)
            if n_new % 25 == 0:
                print(f"{n_new} new convs, {n_chunks} chunks ({os.path.basename(f)})", flush=True)
        del convs
        gc.collect()
        print(f"finished {os.path.basename(f)}", flush=True)
        if args.limit_convs and n_conv >= args.limit_convs:
            break
    print(f"done. new convs: {n_new}, new chunks: {n_chunks}, collection count: {col.count()}", flush=True)
    db.close()
    os._exit(0)  # avoid hang on exit from background threads


if __name__ == "__main__":
    main()

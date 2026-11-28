# Personal Memory Chat

## The problem

Years of ChatGPT conversations hold useful context about your own work, but a new assistant cannot see any of it.

## Approach and architecture

```
ChatGPT export -> ingest.py -> SQLite (FTS5 keyword index) + ChromaDB (bge-small embeddings)
                                   |
        retrieval.py: vector + keyword search merged with reciprocal rank fusion
                                   |
   search.py (terminal search)   chat.py (chat with Claude)   profile.py (distil a profile)
export_for_artifact.py -> memory_export.json.gz -> artifact.html (browser version)
```

Conversations are split into user and assistant turns of up to 1,500 characters. Ingestion is resumable and
processes one conversation at a time to keep memory use low.

## Privacy

Indexing and search run locally. `chat.py`, `profile.py` and `artifact.html` send retrieved excerpts or your
messages to Anthropic's models. No conversation data is included here, and `.gitignore` excludes it.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

1. Export your data from ChatGPT and unzip it into `chatgpt-export/` (or set `CHATGPT_EXPORT`).
2. `python ingest.py`
3. `python search.py "your question"`
4. Set `ANTHROPIC_API_KEY`, then `python chat.py`
5. Optional: `python profile.py --estimate`, then `python profile.py --all`

`artifact.html` is written to run as a Claude artifact; it is not a standalone web page.

## Results

No retrieval accuracy or speed benchmark has been run.

## Licence

MIT, covering the code in this repository. See [LICENSE](LICENSE).

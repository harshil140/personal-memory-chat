"""Distill a personal profile from your ChatGPT history.

  python profile.py --estimate   # local only: size + cost estimate, no API calls
  python profile.py --map        # extract facts per batch with a cheap model (resumable)
  python profile.py --reduce     # merge facts into profile.md with a strong model
  python profile.py --all        # map then reduce

Needs ANTHROPIC_API_KEY for --map/--reduce. Your messages (user text only) are sent to
the Anthropic API during --map. Env: MAP_MODEL (claude-haiku-5-5), REDUCE_MODEL (claude-opus-5-5).
"""
import argparse, json, os, re, sqlite3, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = os.environ.get("MEMORY_DIR", os.path.dirname(os.path.abspath(__file__)))
SQLITE_PATH = os.path.join(BASE, "memory.sqlite")
PROFILE_PATH = os.path.join(BASE, "profile.md")
MAP_MODEL = os.environ.get("MAP_MODEL", "claude-haiku-5-5")
REDUCE_MODEL = os.environ.get("REDUCE_MODEL", "claude-opus-5-5")
BATCH_CHARS = 60_000     # user text per map call
PER_MSG_CHARS = 1_200    # truncate very long pasted messages
# $/MTok (input, output) from the model table
PRICE = {"claude-haiku-5-5": (0.10, 0.50), "claude-opus-5-5": (4.00, 20.00)}

MAP_SYSTEM = """You extract durable facts about a person from their own past chat messages with an AI \
assistant. Input: several conversations, each with a date, title and the person's messages (the assistant's \
replies are omitted).

Extract facts about THE USER that would help a personal assistant know them: background, education, work and \
skills, projects they are building, goals, interests, preferences and communication style, tools/stack they use, \
people and organisations they mention in a role (employer, family business, school), recurring situations, \
decisions. Prefer stable facts over one-off questions. Don't record what they merely asked about unless it \
reveals an interest, goal or situation.

NEVER extract: passwords, API keys, tokens, card/bank/account numbers, government ID numbers, exact home \
address, phone numbers, email addresses, or detailed medical/health information.

Output ONLY a JSON array (no prose). Each item: {"fact": "<one self-contained sentence, third person: \
'The user ...'>", "category": "<background|work|education|projects|goals|interests|preferences|tools|people|other>", \
"date": "<YYYY-MM-DD of the conversation>", "confidence": "<high|medium|low>"}. Use [] if there is nothing."""

REDUCE_SYSTEM = """You write a personal profile of a user for their AI assistant, from a list of facts extracted \
from years of their chat history. Each fact has a category, date and confidence.

Write markdown, under 1,200 words, with sections: Background, Work & skills, Education & goals, Current \
projects, Interests, Preferences & communication style, People & organisations, Open threads. Rules:
- Merge duplicates. When facts conflict, the newest wins; state outdated things as past ("previously ...").
- Weight facts mentioned repeatedly or in many months more than one-off mentions; skip low-confidence \
single mentions.
- Write in compact third-person bullets. Include approximate dates for time-sensitive items (e.g. "as of 2025-11").
- Don't speculate beyond the facts. No secrets, contact details or sensitive health information.
- Start with one line: 'Profile generated from chat history through <latest date in the facts>.'"""


def user_text(chunk):
    """Pull the user's messages out of a stored 'User: ...\\nAssistant: ...' chunk."""
    out = []
    for part in re.split(r"(?m)^(?=User: |Assistant: )", chunk):
        if part.startswith("User: "):
            out.append(part[6:].strip()[:PER_MSG_CHARS])
    return "\n".join(out)


def build_batches(db):
    convs = db.execute("SELECT id, title, created FROM conversations ORDER BY created, id").fetchall()
    batches, cur, size = [], [], 0
    for cid, title, created in convs:
        chunks = db.execute("SELECT text FROM chunks WHERE conv_id=? ORDER BY idx", (cid,)).fetchall()
        text = "\n".join(t for t in (user_text(c[0]) for c in chunks) if t)
        if not text.strip():
            continue
        block = f'<conversation date="{created}" title="{title}">\n{text}\n</conversation>'
        if cur and size + len(block) > BATCH_CHARS:
            batches.append(cur)
            cur, size = [], 0
        cur.append((cid, block))
        size += len(block)
    if cur:
        batches.append(cur)
    return batches


def init(db):
    db.executescript("""
    CREATE TABLE IF NOT EXISTS facts(id INTEGER PRIMARY KEY, batch_key TEXT, fact TEXT, category TEXT, date TEXT, confidence TEXT);
    CREATE TABLE IF NOT EXISTS facts_done(batch_key TEXT PRIMARY KEY);
    """)


def estimate(db):
    batches = build_batches(db)
    chars = sum(len(b) for batch in batches for _, b in batch)
    in_tok = chars / 3.5 + len(batches) * 500          # rough: ~3.5 chars/token + system prompt
    out_tok = len(batches) * 2500
    p_in, p_out = PRICE["claude-haiku-5-5"]
    map_cost = in_tok / 1e6 * p_in + out_tok / 1e6 * p_out
    r_in, r_out = PRICE["claude-opus-5-5"]
    reduce_cost = (len(batches) * 40 * 30) / 1e6 * r_in + 3000 / 1e6 * r_out  # ~40 facts/batch * ~30 tok
    print(f"conversations with user text: {sum(len(b) for b in batches)}")
    print(f"map batches: {len(batches)}   user text: {chars/1e6:.1f}M chars (~{in_tok/1e6:.1f}M input tokens)")
    print(f"estimated cost (very rough): map ~${map_cost:.2f} ({MAP_MODEL}), reduce ~${reduce_cost:.2f} ({REDUCE_MODEL})")
    print("No API calls were made.")


def parse_json_array(text):
    s, e = text.find("["), text.rfind("]")
    if s == -1 or e == -1:
        return []
    try:
        return json.loads(text[s:e + 1])
    except json.JSONDecodeError:
        return []


def run_map(db):
    import anthropic
    client = anthropic.Anthropic()
    batches = build_batches(db)
    done = {r[0] for r in db.execute("SELECT batch_key FROM facts_done")}
    todo = [b for b in batches if b[0][0] not in done]
    print(f"{len(batches)} batches, {len(done)} already done, {len(todo)} to go", flush=True)
    for i, batch in enumerate(todo, 1):
        key = batch[0][0]
        content = "\n\n".join(b for _, b in batch)
        try:
            r = client.messages.create(model=MAP_MODEL, max_tokens=8000, system=MAP_SYSTEM,
                                       output_config={"effort": "low"},
                                       messages=[{"role": "user", "content": content}])
        except anthropic.AuthenticationError:
            sys.exit("Authentication failed - check ANTHROPIC_API_KEY.")
        except anthropic.APIStatusError as e:
            print(f"batch {key}: API error {e.status_code}, skipping for now", flush=True)
            continue
        if r.stop_reason == "max_tokens":
            print(f"batch {key}: output truncated (partial facts kept)", flush=True)
        if r.stop_reason == "refusal":
            print(f"batch {key}: refused, skipping", flush=True)
            continue
        text = "".join(b.text for b in r.content if b.type == "text")
        facts = parse_json_array(text)
        for f in facts:
            if isinstance(f, dict) and f.get("fact"):
                db.execute("INSERT INTO facts(batch_key, fact, category, date, confidence) VALUES(?,?,?,?,?)",
                           (key, f["fact"], f.get("category", "other"), f.get("date", ""), f.get("confidence", "medium")))
        if r.stop_reason != "max_tokens":
            db.execute("INSERT OR REPLACE INTO facts_done VALUES(?)", (key,))
        db.commit()
        print(f"[{i}/{len(todo)}] {len(facts)} facts", flush=True)


def run_reduce(db):
    import anthropic
    client = anthropic.Anthropic()
    rows = db.execute("SELECT DISTINCT lower(fact), fact, category, date, confidence FROM facts "
                      "ORDER BY category, date").fetchall()
    if not rows:
        sys.exit("No facts yet - run --map first.")
    lines = [f"[{cat}|{date}|{conf}] {fact}" for _, fact, cat, date, conf in rows]
    print(f"reducing {len(lines)} facts with {REDUCE_MODEL}...", flush=True)
    with client.messages.stream(model=REDUCE_MODEL, max_tokens=16000, system=REDUCE_SYSTEM,
                                messages=[{"role": "user", "content": "\n".join(lines)}]) as stream:
        final = stream.get_final_message()
    if final.stop_reason == "refusal":
        sys.exit("The model declined to write the profile.")
    text = "".join(b.text for b in final.content if b.type == "text")
    with open(PROFILE_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"wrote {PROFILE_PATH} ({len(text.split())} words). Review it before relying on it.")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    for flag in ("estimate", "map", "reduce", "all"):
        g.add_argument(f"--{flag}", action="store_true")
    a = ap.parse_args()
    db = sqlite3.connect(SQLITE_PATH)
    init(db)
    if a.estimate:
        estimate(db)
        return
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first.")
    if a.map or a.all:
        run_map(db)
    if a.reduce or a.all:
        run_reduce(db)


if __name__ == "__main__":
    main()

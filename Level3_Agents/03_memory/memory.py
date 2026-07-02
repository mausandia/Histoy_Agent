"""
MODULE 3.03 — Memory
Concept: Agents need persistent memory to be useful across turns and sessions.
         Different memory types serve different purposes.

Memory types:
  - Short-term (in-context): conversation history within a session
  - Long-term (external):    SQLite-stored facts and retrieved knowledge
  - Semantic memory:         vector-indexed concepts for associative recall
  - Episodic memory:         session log — what was discussed, when, outcome

Key questions:
  - Why is conversation history alone insufficient for long-running agents?
  - What is the difference between storing text and storing embeddings?
  - How do you decide what to write to long-term memory?
  - What are the risks of unbounded memory growth?
"""

import sys, os, json, sqlite3, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime
from backend.hybrid_client import client

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../data")
DB_PATH  = os.path.join(DATA_DIR, "agent_memory.db")


# ── Database setup ────────────────────────────────────────────────────────────

def init_db(path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS facts (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            content   TEXT NOT NULL,
            source    TEXT,
            topic     TEXT,
            timestamp TEXT DEFAULT (datetime('now')),
            access_count INTEGER DEFAULT 0
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id        INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role       TEXT NOT NULL,
            content    TEXT NOT NULL,
            timestamp  TEXT DEFAULT (datetime('now'))
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS topics_covered (
            topic     TEXT PRIMARY KEY,
            first_seen TEXT,
            times_asked INTEGER DEFAULT 1
        )
    """)
    conn.commit()
    return conn


# ── Short-term memory (in-context conversation) ───────────────────────────────

class ConversationMemory:
    """Sliding window of recent messages with token budget enforcement."""

    def __init__(self, max_messages: int = 20, max_chars: int = 8000):
        self.messages:     list[dict] = []
        self.max_messages: int        = max_messages
        self.max_chars:    int        = max_chars

    def add(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})
        self._trim()

    def _trim(self):
        total_chars = sum(len(m["content"]) for m in self.messages)
        while len(self.messages) > self.max_messages or total_chars > self.max_chars:
            removed = self.messages.pop(0)
            total_chars -= len(removed["content"])

    def get_messages(self) -> list[dict]:
        return list(self.messages)

    def summary(self) -> str:
        return (
            f"{len(self.messages)} messages | "
            f"{sum(len(m['content']) for m in self.messages)} chars"
        )


# ── Long-term memory (SQLite facts) ──────────────────────────────────────────

class LongTermMemory:
    """Persist and retrieve facts extracted from conversations."""

    def __init__(self, conn: sqlite3.Connection):
        self.conn = conn

    def store_fact(self, content: str, source: str = "", topic: str = "") -> int:
        cur = self.conn.execute(
            "INSERT INTO facts (content, source, topic) VALUES (?, ?, ?)",
            (content, source, topic)
        )
        self.conn.commit()
        return cur.lastrowid

    def search_facts(self, keyword: str, limit: int = 5) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, content, topic, timestamp, access_count FROM facts "
            "WHERE content LIKE ? OR topic LIKE ? ORDER BY access_count DESC, timestamp DESC LIMIT ?",
            (f"%{keyword}%", f"%{keyword}%", limit)
        ).fetchall()
        # Increment access count
        for row in rows:
            self.conn.execute("UPDATE facts SET access_count = access_count + 1 WHERE id = ?", (row[0],))
        self.conn.commit()
        return [{"id": r[0], "content": r[1], "topic": r[2], "timestamp": r[3], "access_count": r[4]} for r in rows]

    def get_all_facts(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, content, topic, timestamp, access_count FROM facts ORDER BY timestamp DESC"
        ).fetchall()
        return [{"id": r[0], "content": r[1], "topic": r[2], "timestamp": r[3], "access_count": r[4]} for r in rows]

    def forget_old_facts(self, days_old: int = 30):
        self.conn.execute(
            "DELETE FROM facts WHERE timestamp < datetime('now', ?)",
            (f"-{days_old} days",)
        )
        self.conn.commit()


# ── Semantic memory (vector-indexed) ─────────────────────────────────────────

@dataclass
class MemoryEntry:
    content: str
    topic:   str
    vector:  list[float] = field(default_factory=list)

class SemanticMemory:
    """Associate recall: find memories by meaning, not keywords."""

    def __init__(self):
        self.entries: list[MemoryEntry] = []

    def remember(self, content: str, topic: str = ""):
        vec = client.embed(content).vector
        self.entries.append(MemoryEntry(content=content, topic=topic, vector=vec))

    def recall(self, query: str, top_k: int = 3) -> list[tuple[MemoryEntry, float]]:
        if not self.entries:
            return []
        q_vec = np.array(client.embed(query).vector)
        scored = []
        for entry in self.entries:
            ev    = np.array(entry.vector)
            score = float(np.dot(q_vec, ev) / (np.linalg.norm(q_vec) * np.linalg.norm(ev)))
            scored.append((entry, score))
        return sorted(scored, key=lambda x: x[1], reverse=True)[:top_k]

    def size(self) -> int:
        return len(self.entries)


# ── Episodic memory (session log) ─────────────────────────────────────────────

class EpisodicMemory:
    """Track what topics were covered across sessions."""

    def __init__(self, conn: sqlite3.Connection, session_id: str):
        self.conn       = conn
        self.session_id = session_id

    def log(self, role: str, content: str):
        self.conn.execute(
            "INSERT INTO sessions (session_id, role, content) VALUES (?, ?, ?)",
            (self.session_id, role, content)
        )
        self.conn.commit()

    def mark_topic(self, topic: str):
        self.conn.execute("""
            INSERT INTO topics_covered (topic, first_seen, times_asked)
            VALUES (?, datetime('now'), 1)
            ON CONFLICT(topic) DO UPDATE SET times_asked = times_asked + 1
        """, (topic,))
        self.conn.commit()

    def get_session_history(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content, timestamp FROM sessions WHERE session_id = ? ORDER BY timestamp",
            (self.session_id,)
        ).fetchall()
        return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows]

    def get_topics_covered(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT topic, first_seen, times_asked FROM topics_covered ORDER BY times_asked DESC"
        ).fetchall()
        return [{"topic": r[0], "first_seen": r[1], "times_asked": r[2]} for r in rows]


# ── Memory-augmented history tutor ───────────────────────────────────────────

class HistoryTutor:
    """
    A persistent history tutor that:
    - Maintains conversation context (short-term)
    - Stores facts it learns (long-term)
    - Recalls related concepts semantically (semantic)
    - Tracks topics covered across sessions (episodic)
    """

    def __init__(self, session_id: str = None):
        session_id   = session_id or f"session_{int(time.time())}"
        self.conn    = init_db()
        self.stm     = ConversationMemory(max_messages=10)
        self.ltm     = LongTermMemory(self.conn)
        self.sem     = SemanticMemory()
        self.ep      = EpisodicMemory(self.conn, session_id)
        self.session = session_id

    def chat(self, user_message: str) -> str:
        # Recall relevant facts from long-term memory
        keyword   = user_message.split()[0] if user_message else ""
        ltm_facts = self.ltm.search_facts(keyword, limit=3)
        sem_mems  = self.sem.recall(user_message, top_k=2)

        # Build context from memories
        memory_context = ""
        if ltm_facts:
            facts_str = "; ".join(f["content"] for f in ltm_facts)
            memory_context += f"\n[Stored facts]: {facts_str}"
        if sem_mems:
            sem_str = "; ".join(f"{e.content[:80]}" for e, _ in sem_mems)
            memory_context += f"\n[Related memories]: {sem_str}"

        system = (
            "You are a knowledgeable history tutor with persistent memory. "
            "You remember previous conversations and build on prior knowledge."
            + memory_context
        )

        # Add user message to short-term memory
        self.stm.add("user", user_message)
        self.ep.log("user", user_message)

        # Generate response using conversation history
        messages = self.stm.get_messages()
        response = client.generate(
            messages[-1]["content"],
            system=system,
            max_tokens=400,
        )
        answer = response.text

        # Update all memory stores
        self.stm.add("assistant", answer)
        self.ep.log("assistant", answer)
        self.sem.remember(f"Q: {user_message} A: {answer[:100]}", topic=keyword)

        # Extract and store key facts from the answer
        key_fact = answer.split(".")[0] if answer else ""
        if len(key_fact) > 20:
            self.ltm.store_fact(key_fact, source="tutor_response", topic=keyword)

        # Track topic
        self.ep.mark_topic(keyword.lower())

        return answer

    def status(self) -> dict:
        return {
            "session":         self.session,
            "short_term":      self.stm.summary(),
            "long_term_facts": len(self.ltm.get_all_facts()),
            "semantic_entries": self.sem.size(),
            "topics_covered":  self.ep.get_topics_covered(),
        }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f"Provider: {client.status()['active_provider']}\n")

    # Simulate a multi-turn tutoring session
    tutor = HistoryTutor(session_id="demo_session_001")

    questions = [
        "What caused the fall of the Roman Empire?",
        "How does that compare to the collapse of the Han Dynasty?",
        "What role did disease play in both cases?",
        "Can you summarize the key patterns we've discussed so far?",
    ]

    print("=== TUTORING SESSION ===")
    for q in questions:
        print(f"\nUser: {q}")
        answer = tutor.chat(q)
        print(f"Tutor: {answer[:250]}...")

    print("\n=== MEMORY STATUS ===")
    status = tutor.status()
    print(f"Short-term : {status['short_term']}")
    print(f"Long-term  : {status['long_term_facts']} facts")
    print(f"Semantic   : {status['semantic_entries']} entries")
    print(f"Topics     : {[t['topic'] for t in status['topics_covered']]}")

    print("\n=== SEMANTIC RECALL TEST ===")
    query = "economic collapse of empires"
    print(f"Query: '{query}'")
    memories = tutor.sem.recall(query, top_k=3)
    for entry, score in memories:
        print(f"  {score:.3f}  {entry.content[:100]}")

    print("\n=== LONG-TERM FACT SEARCH ===")
    facts = tutor.ltm.search_facts("Roman", limit=3)
    for f in facts:
        print(f"  [{f['id']}] ({f['access_count']}x accessed) {f['content'][:100]}")


if __name__ == "__main__":
    main()

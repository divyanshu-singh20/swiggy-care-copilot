"""Part E: conversation memory = buffer + key facts + vector memory, with a context-window guard."""
import re

from src.rag import cosine_sim

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words
CUSTOMER_TOKEN_BUDGET = 10_000  # class notes, problem 1: all of one customer's queries must fit in 10k tokens

_NAME = re.compile(r"\b(?:I am|I'm|My name is|my name is|i am)\s+([A-Z][a-zA-Z]+)")
_CITY = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")
_ORDER = re.compile(r"\bORD\d{6}\b")


def n_tokens(text):
    return len(str(text).split())


class Memory:
    """Three memory parts:
    - buffer: every turn as {"role": "user" | "AI", "text": ...}
    - key_facts: name, city, last_order_id (always read with .get and a default)
    - vectors: each user turn's embedding with its turn number, searchable with recall()
    """

    def __init__(self, session_id="default", token_budget=CUSTOMER_TOKEN_BUDGET):
        self.session_id = session_id
        self.token_budget = token_budget
        self.tokens_used = 0      # prompt + answer tokens spent so far in this session
        self.tickets = {}         # key (order or category) -> ticket record, so one issue gets one ticket
        self.buffer = []
        self.key_facts = {}
        self.vectors = []  # (turn_number, text, vector)
        self.user_turns = 0

    # ---------------------------------------------------------------- writing
    def add_user(self, text):
        """Store a user turn in the buffer, update key facts and embed it. Returns its turn number."""
        from src.text import embed
        self.user_turns += 1
        self.buffer.append({"role": "user", "text": text, "turn": self.user_turns})
        self.update_facts(text)
        if str(text).strip():
            self.vectors.append((self.user_turns, text, embed([text])[0]))
        return self.user_turns

    def add_ai(self, text):
        self.buffer.append({"role": "AI", "text": text, "turn": self.user_turns})

    def update_facts(self, text):
        m = _NAME.search(text)
        if m:
            self.key_facts["name"] = m.group(1)
        m = _CITY.search(text)
        if m:
            self.key_facts["city"] = m.group(1)
        ids = _ORDER.findall(text)
        if ids:
            self.key_facts["last_order_id"] = ids[-1]

    # ---------------------------------------------------------------- reading
    def fact(self, key, default=None):
        return self.key_facts.get(key, default)

    def facts_text(self):
        return (f"name={self.key_facts.get('name', 'unknown')}; city={self.key_facts.get('city', 'unknown')}; "
                f"last_order_id={self.key_facts.get('last_order_id', 'none')}")

    def recall(self, query, k=2, exclude_turn=None):
        """Return the k most similar past user turns: [{"turn", "text", "score"}] by cosine similarity."""
        from src.text import embed
        q = embed([query])[0]
        scored = [{"turn": t, "text": txt, "score": cosine_sim(q, v)} for t, txt, v in self.vectors
                  if t != exclude_turn]
        scored.sort(key=lambda r: (-r["score"], r["turn"]))
        return scored[:k]

    def history_for_prompt(self, max_tokens=MAX_CONTEXT_TOKENS):
        """Most recent buffer turns whose total word count fits max_tokens (older turns drop out of this view only)."""
        view, total = [], 0
        for turn in reversed(self.buffer):
            n = n_tokens(turn["text"])
            if total + n > max_tokens:
                break
            view.append(turn)
            total += n
        return list(reversed(view))

    def buffer_stats(self):
        view = self.history_for_prompt()
        return {"buffer_turns": len(self.buffer), "view_turns": len(view),
                "view_tokens": sum(n_tokens(t["text"]) for t in view),
                "total_tokens": sum(n_tokens(t["text"]) for t in self.buffer), "dropped": len(self.buffer) - len(view)}

"""Part E: the care agent. run_agent(message, session) -> {"answer", "trace", ...}

Stages: Perceive -> Reason (validate, pick tools by an explicit rule table) -> Act (call tools) -> Observe
(feed tool results and memory to build_prompt + mock_llm). Every trace entry has thought, action, action_input,
observation. The rule table is documented in docs/agent_report.md.
"""
import re

from src.agent_store import log_interaction, raise_ticket
from src.llm import NO_POLICY, build_prompt, mock_llm
from src.memory import Memory, n_tokens
from src.tools import check_delay_compensation, get_order_details, predict_refund_risk, search_policy

ANY_ORDER_TOKEN = re.compile(r"\bORD\d+\b", re.I)
VALID_ORDER = re.compile(r"^ORD\d{6}$")
LATENESS_WORDS = re.compile(r"\b(late|delay\w*|compensat\w*|credit|wait\w*|on time|eta)\b", re.I)
RECALL_WORDS = re.compile(r"\b(what did i ask|did i ask|asked earlier|earlier|before)\b", re.I)
FACT_WORDS = re.compile(r"\b(remind me|my name|which order|who am i)\b", re.I)
GREETING = re.compile(r"^\s*(hi|hello|hey|namaste)\b", re.I)
COMPLAINT_CATEGORIES = {"wrong_or_missing_item", "food_quality", "payment_failure", "refund_status", "app_or_account"}
TICKET_MIN_CONFIDENCE = 0.6
HANDOFF_RESERVE = 60  # tokens kept back so the hand-off reply itself still fits in the budget

RULE_TABLE = [
    ("R0", "message empty or whitespace only", "refuse politely, no tool"),
    ("R1", "message contains an ORD token that is not ORD + exactly six digits", "refuse politely, no tool"),
    ("R2", "well-formed order ID in the message (any category)",
     "get_order_details; if not found -> refuse, no other tool; else check_delay_compensation + predict_refund_risk"),
    ("R3", "no order ID, message is about lateness/compensation, an order ID is remembered",
     "same as R2 with the remembered order ID"),
    ("R4", "asks what was asked earlier (recall words)", "no tool; vector-memory recall -> [MEMORY] chunk first"),
    ("R5", "asks for name / which order / 'remind me'", "no tool; key facts -> [MEMORY] chunk first"),
    ("R6", "greeting or self-introduction with no question", "no tool; greeting built from key facts [MEMORY]"),
    ("R7", "any other message (a policy question, any category)", "search_policy; refuse if top-1 score < MIN_SCORE"),
    ("R8", "the session's 10,000-token budget would be exceeded (checked after R0 and again before the answer is "
           "written: used + prompt + 80-word answer + 60 reserve > budget)",
     "do not answer; raise_ticket so a care executive continues; tell the customer"),
]
TICKET_RULES = [
    ("T1", "R2/R3 and the order qualifies for P01 compensation (delay >= 30 min)", "raise_ticket (priority high if "
     "predict_refund_risk says high risk), once per order per session"),
    ("T2", "R2/R3 and the message is a complaint of another category (classifier confidence >= 0.6)",
     "raise_ticket with that category, once per order per session"),
    ("T3", "R7, the message is a statement (no '?') and the classifier is confident (>= 0.6)",
     "raise_ticket with the predicted category, once per category per session"),
]


def _refuse(reason, thought, trace):
    trace.append({"thought": thought, "action": "refuse", "action_input": reason, "observation": "no tool called"})
    return f"Sorry, I can't help with that yet: {reason}. Please check and send it again."


def run_agent(message, session=None):
    """Handle one customer message in a session (a Memory). Returns a dict with answer, trace, tools_called,
    category, order_id, rule and memory stats."""
    from src.rag import MIN_SCORE
    from src.text import classify_ticket

    mem = session if session is not None else Memory()
    msg = "" if message is None else str(message)
    trace, tools = [], []

    # ---------------- Perceive
    tokens = ANY_ORDER_TOKEN.findall(msg)
    valid = [t.upper() for t in tokens if VALID_ORDER.match(t.upper())]
    malformed = [t for t in tokens if not VALID_ORDER.match(t.upper())]
    category, conf = (classify_ticket(msg) if msg.strip() else (None, 0.0))
    perceived = {"text": msg, "order_id": valid[0] if valid else None, "category": category,
                 "confidence": round(conf, 4)}
    turn = mem.add_user(msg)
    recalled = mem.recall(msg, k=2, exclude_turn=turn) if msg.strip() else []

    def finish(answer, rule, extra=None):
        extra = extra or {}
        mem.add_ai(answer)
        prompt = extra.get("prompt")
        turn_tokens = (n_tokens(prompt) if prompt else n_tokens(msg)) + n_tokens(answer)
        mem.tokens_used += turn_tokens
        ticket = extra.get("ticket")
        log_interaction(session_id=mem.session_id, turn=turn, message=msg, category=category,
                        confidence=round(conf, 4), rule=rule, tools=tools, answer=answer,
                        ticket_id=ticket["ticket_id"] if ticket else None, turn_tokens=turn_tokens,
                        tokens_used=mem.tokens_used)
        out = {"answer": answer, "trace": trace, "tools_called": tools, "rule": rule, "perceived": perceived,
               "turn": turn, "recalled": [{**r, "score": round(r["score"], 4)} for r in recalled],
               "memory": {**mem.buffer_stats(), "key_facts": dict(mem.key_facts)},
               "ticket": ticket,
               "token_budget": {"turn_tokens": turn_tokens, "used": mem.tokens_used, "limit": mem.token_budget,
                                "remaining": max(0, mem.token_budget - mem.tokens_used)}}
        out.update({k: v for k, v in extra.items() if k != "ticket"})
        return out

    def open_ticket(key, cat, order, priority, reason, thought):
        """Raise one ticket per issue per session; a repeat of the same issue reuses the open ticket."""
        if key in mem.tickets:
            trace.append({"thought": thought + " A ticket is already open for this issue; reuse it.",
                          "action": "reuse_ticket", "action_input": {"key": list(key)},
                          "observation": mem.tickets[key]})
            return mem.tickets[key]
        t = raise_ticket(mem.session_id, cat, msg, order_id=order, priority=priority, reason=reason)
        tools.append("raise_ticket")
        trace.append({"thought": thought, "action": "raise_ticket",
                      "action_input": {"category": cat, "order_id": order, "priority": priority}, "observation": t})
        mem.tickets[key] = t
        return t

    # ---------------- Reason: validation first
    if not msg.strip():
        return finish(_refuse("the message is empty", "Validation: empty message, nothing to act on.", trace), "R0")
    def handoff(why):
        mem.handed_off = True
        t = open_ticket(("budget",), category or "app_or_account", valid[0] if valid else mem.fact("last_order_id"),
                        "normal", "customer token budget used up",
                        f"Budget: {why}; hand over to a person.")
        return finish(f"This chat has reached its {mem.token_budget:,}-token limit, so I have raised ticket "
                      f"{t['ticket_id']} and a care executive will continue from here.", "R8", {"ticket": t})

    if getattr(mem, "handed_off", False) or mem.tokens_used + HANDOFF_RESERVE >= mem.token_budget:
        return handoff(f"{mem.tokens_used} of {mem.token_budget} tokens already used")
    if malformed:
        return finish(_refuse(f"'{malformed[0]}' is not a valid order ID (it must be ORD followed by six digits)",
                              f"Validation: {malformed[0]} is malformed, so no tool may be called.", trace), "R1")

    order_id, rule = None, None
    if valid:
        order_id, rule = valid[0], "R2"
    elif LATENESS_WORDS.search(msg) and mem.fact("last_order_id"):
        order_id, rule = mem.fact("last_order_id"), "R3"
    elif RECALL_WORDS.search(msg) and recalled:
        rule = "R4"
    elif FACT_WORDS.search(msg):
        rule = "R5"
    elif GREETING.match(msg) and "?" not in msg:
        rule = "R6"
    else:
        rule = "R7"

    facts_chunk = {"source": "MEMORY", "text": f"Key facts: {mem.facts_text()}."}
    recall_chunks = [{"source": "MEMORY", "text": f"Recalled turn {r['turn']} (similarity {r['score']:.3f}): "
                                                 f"\"{r['text']}\"."} for r in recalled]
    history = mem.history_for_prompt()[:-1]  # the current user turn is the Question section
    context, sufficient, ticket = [], True, None

    # ---------------- Act
    if rule in ("R2", "R3"):
        why = "found in the message" if rule == "R2" else "remembered from earlier in this session"
        d = get_order_details(order_id)
        tools.append("get_order_details")
        trace.append({"thought": f"Order {order_id} is {why}; category '{category}'. Look the order up first.",
                      "action": "get_order_details", "action_input": {"order_id": order_id}, "observation": d})
        if "error" in d:
            return finish(_refuse(f"I could not find order {order_id}",
                                  "The order lookup failed, so no other tool is called.", trace), rule)
        c = check_delay_compensation(order_id)
        tools.append("check_delay_compensation")
        trace.append({"thought": "Apply policy P01 to the real delay of this order.", "action": "check_delay_compensation",
                      "action_input": {"order_id": order_id}, "observation": c})
        r = predict_refund_risk(order_id)
        tools.append("predict_refund_risk")
        trace.append({"thought": "Score refund risk so care can act proactively.", "action": "predict_refund_risk",
                      "action_input": {"order_id": order_id}, "observation": r})
        if c["compensation_inr"] > 0:
            ctext = (f"Order {order_id} arrived {c['delay_min']} minutes after the promised time (promised "
                     f"{c['promised_eta_min']}, actual {c['actual_delivery_min']} minutes), so it gets a "
                     f"{c['compensation_inr']} INR wallet credit under policy P01. Credits are added automatically "
                     "within 24 hours and do not need a request.")
        else:
            ctext = (f"Order {order_id} arrived {c['delay_min']} minutes after the promised time (promised "
                     f"{c['promised_eta_min']}, actual {c['actual_delivery_min']} minutes), which is below the "
                     "30-minute limit of policy P01, so the compensation is 0 INR.")
        context = [{"source": "P01", "text": ctext},
                   {"source": "TOOL:get_order_details", "text": str(d)},
                   {"source": "TOOL:predict_refund_risk", "text": str(r)}, facts_chunk] + recall_chunks
        priority = "high" if r.get("is_high_risk") else "normal"
        if c["compensation_inr"] > 0:  # T1
            ticket = open_ticket(("order", order_id), "late_delivery", order_id, priority,
                                 f"P01 credit of {c['compensation_inr']} INR for a {c['delay_min']}-minute delay",
                                 f"T1: the order qualifies for P01 compensation; open a {priority}-priority ticket.")
        elif category in COMPLAINT_CATEGORIES and conf >= TICKET_MIN_CONFIDENCE:  # T2
            ticket = open_ticket(("order", order_id), category, order_id, priority, f"{category} complaint",
                                 f"T2: the message is a {category} complaint about {order_id}; open a ticket.")
    elif rule == "R4":
        top = recalled[0]
        trace.append({"thought": "The customer asks about an earlier question; use vector-memory recall.",
                      "action": "memory.recall", "action_input": {"query": msg, "k": 2},
                      "observation": [{**x, "score": round(x["score"], 4)} for x in recalled]})
        context = [{"source": "MEMORY", "text": f"Earlier, in turn {top['turn']}, you asked: \"{top['text']}\" "
                                               f"(recalled turn {top['turn']}, similarity {top['score']:.3f})."},
                   facts_chunk] + recall_chunks[1:]
    elif rule == "R5":
        name, oid = mem.fact("name", "not given yet"), mem.fact("last_order_id", "none so far")
        trace.append({"thought": "The customer asks about remembered facts; read the key-facts store.",
                      "action": "memory.key_facts", "action_input": ["name", "last_order_id", "city"],
                      "observation": dict(mem.key_facts)})
        context = [{"source": "MEMORY", "text": f"Your name is {name} and the order you complained about is {oid}. "
                                               f"You are from {mem.fact('city', 'an unknown city')}."}] + recall_chunks
    elif rule == "R6":
        name = mem.fact("name")
        trace.append({"thought": "Greeting with no question; store the facts and invite the customer to ask.",
                      "action": "memory.key_facts", "action_input": msg, "observation": dict(mem.key_facts)})
        hello = f"Hello {name}" if name else "Hello"
        city = f" from {mem.fact('city')}" if mem.fact("city") else ""
        context = [{"source": "MEMORY", "text": f"{hello}{city}, welcome to Swiggy Care. How can I help you with "
                                               "your order today?"}, facts_chunk] + recall_chunks
    else:
        s = search_policy(msg)
        tools.append("search_policy")
        trace.append({"thought": f"No order ID; category '{category}'. Treat it as a policy question and retrieve.",
                      "action": "search_policy", "action_input": {"query": msg}, "observation": s})
        context = [{"source": x["policy_id"], "text": x["text"]} for x in s["results"]] + [facts_chunk] + recall_chunks
        sufficient = s["results"][0]["score"] >= MIN_SCORE
        if "?" not in msg and category and conf >= TICKET_MIN_CONFIDENCE:  # T3
            ticket = open_ticket(("category", category), category, None, "normal",
                                 f"{category} complaint without an order ID",
                                 f"T3: a {category} complaint statement (confidence {conf:.2f}); open a ticket.")

    # ---------------- Observe
    prompt = build_prompt(msg, context, history, sufficient=sufficient)
    from src.llm import MAX_WORDS
    need = n_tokens(prompt) + MAX_WORDS
    if mem.tokens_used + need + HANDOFF_RESERVE > mem.token_budget:  # answering would break the budget
        return handoff(f"{mem.tokens_used} used, this answer needs up to {need}, limit {mem.token_budget}")
    answer = mock_llm(prompt)
    trace.append({"thought": "Write the answer from the first context chunk only and cite its source.",
                  "action": "mock_llm", "action_input": "prompt (Goal, Context, Constraint, Format, Example)",
                  "observation": answer})
    return finish(answer, rule, {"prompt": prompt, "refused": answer == NO_POLICY, "ticket": ticket})


SESSION_SCRIPT = [
    "Hi, I am Aarav from Pune.", "My order ORD000266 was very late.", "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?", "Can I use two promo codes next time?",
    "How do I change my registered mobile number?", "Do Gold members get free delivery?",
    "The app freezes on the cart page.", "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get?", {"delay": 104, "inr": 100, "policy": "P01"}),
    ("Order ORD000047 arrived late", {"delay": 58, "inr": 50, "policy": "P01"}),
    ("ORD000009 reached after a long wait", {"delay": 30, "inr": 50, "policy": "P01"}),
    ("ORD000001 was a bit late", {"delay": 29, "inr": 0}),
    ("ORD000002 was fine, just checking the status", {"delay": 8, "inr": 0}),
    ("ORD999999 never reached me", {"only": ["get_order_details"], "refused": True}),
    ("Where is ORD00026?", {"only": [], "refused": True}),
    ("How long does a card refund take?", {"only": ["search_policy"], "cite": "P02"}),
]


def _comp(res):
    for t in res["trace"]:
        if t["action"] == "check_delay_compensation":
            return t["observation"]
    return None


def main():
    import json
    import os
    import tempfile
    os.environ.setdefault("SCC_RUNTIME_DB", os.path.join(tempfile.mkdtemp(), "report_runtime.db"))

    from src.md import rows_to_md

    md = lambda s: str(s).replace("|", "/").replace("\n", " ")
    L = ["# Agent report (Part E)", "", "All output below is printed by `python -m src.agent` (mock LLM only, no network "
         "service).", ""]
    L += ["## 1. Tools (`src/tools.py`)", "",
          rows_to_md(["tool", "returns"], [
              ["get_order_details(order_id)", "order_id, city, payment_mode, promised_eta_min, actual_delivery_min, "
               "delay_min, order_value_inr, membership_level; or {'error': ...} for a malformed (not ORD + 6 digits) or "
               "unknown ID"],
              ["check_delay_compensation(order_id)", "order_id, promised/actual minutes, delay_min, compensation_inr "
               "(P01: >= 60 min -> 100, >= 30 min -> 50, else 0), policy_id 'P01'; or the error"],
              ["predict_refund_risk(order_id)", "order_id, risk_probability from models/model_v2.pkl (features built with "
               "the Part A functions), risk_threshold, is_high_risk, model_version; or the error"],
              ["search_policy(query)", "query and the top-3 results (policy_id, text, score) from the Part D retriever"],
              ["raise_ticket(...) (class-notes extension)", "ticket_id, order_id, category, priority, status, reason; "
               "see docs/extensions_report.md for the ticket rules T1-T3"]]),
          ""]
    L += ["## 2. Agent loop and rule table (`src/agent.py`)", "",
          "**Perceive**: raw text, any `ORD...` token found by a regular expression, and the ticket category from "
          "`classify_ticket`. The user turn is written to memory (buffer, key facts, vector memory) and the two most "
          "similar earlier turns are recalled. **Reason**: validate first, then pick exactly one rule below, top to bottom "
          "(the first that matches wins); the class label only matters for the default policy path. **Act**: call the "
          "rule's tools. **Observe**: tool results, key facts, the buffer view and recalled turns go into "
          "`build_prompt` (tool results and memory in the Context section, the buffer view as History) and `mock_llm` "
          "writes the answer. Every trace entry has `thought`, `action`, `action_input`, `observation`.", "",
          rows_to_md(["rule", "condition", "action"], [list(r) for r in RULE_TABLE]), "",
          "Every prompt that reaches `mock_llm` carries the key facts and the recalled turns in its Context section and "
          "the buffer view in its History section; the three refusals (R0, R1, unknown order) stop before any prompt. "
          "Context ordering: for R2/R3 the first chunk is the P01 compensation result (so the answer states the delay and "
          "INR amount and cites [P01]); for R4/R5/R6 it is a [MEMORY] chunk; for R7 it is the top retrieved policy.", ""]

    # validation
    L += ["## 3. Validation behaviour", ""]
    for msg in ["Where is ORD00026?", "   ", "ORD999999 never reached me"]:
        r = run_agent(msg, Memory())
        L += [f"**Message:** `{msg!r}` -> rule {r['rule']}, tools called: {r['tools_called'] or 'none'}", "",
              f"Answer: {r['answer']}", "", "Trace:", "", "```json", json.dumps(r["trace"], indent=2, default=str), "```", ""]

    # session
    mem = Memory()
    rows, detail = [], []
    for i, msg in enumerate(SESSION_SCRIPT, 1):
        r = run_agent(msg, mem)
        st = r["memory"]
        rec = "; ".join(f"turn {x['turn']} ({x['score']:.3f})" for x in r["recalled"]) or "-"
        rows.append([i, md(msg), md(r["answer"]), ", ".join(r["tools_called"]) or "none", r["rule"], st["total_tokens"], st["view_tokens"],
                     f"yes ({st['dropped']} of {st['buffer_turns']} turns)" if st["dropped"] else "no", rec])
        detail.append(r)
    L += ["## 4-5. Memory and the scripted 12-turn session", "",
          "`src/memory.py` `Memory` has a **conversation buffer** (every turn as {role, text}), **key facts** (name from "
          "'I am'/'My name is', city from 'from', last order ID; all reads use `.get()` with a default) and **vector "
          "memory** (each user turn embedded with all-MiniLM-L6-v2 and stored with its turn number; `recall(query, k=2)` "
          "returns the most similar past turns by cosine similarity). `history_for_prompt()` returns the most recent turns "
          "whose word count fits `MAX_CONTEXT_TOKENS = 150`; older turns drop out of that view but are never deleted from "
          "the vector memory or key facts. Every prompt includes the key facts, the buffer view and the recalled turns.", "",
          "Tokens = whitespace-separated words after the turn (user + AI turns), for the whole buffer and for the view passed to the prompt. 'Recalled' = the two most similar "
          "earlier user turns with cosine similarity.", "",
          rows_to_md(["turn", "user", "answer", "tools called", "rule", "full buffer tokens", "buffer view tokens", "older turns dropped",
                      "recalled turns"], rows), ""]
    t3, t11, t12 = detail[2], detail[10], detail[11]
    c3 = _comp(t3) or {}
    L += ["Checks:", "",
          f"- **Turn 3** has no order ID; rule {t3['rule']} used the order remembered in **key facts** "
          f"(last_order_id = {t3['memory']['key_facts'].get('last_order_id')}). Answer states delay "
          f"{c3.get('delay_min')} minutes and INR {c3.get('compensation_inr')}.",
          f"- **Turn 11** is answered from **key facts** (rule {t11['rule']}) while the buffer view holds only "
          f"{t11['memory']['view_turns']} of {t11['memory']['buffer_turns']} turns (turn 1 and turn 2, where the name and "
          "order were given, are no longer in it).",
          f"- **Turn 12** is answered from **vector memory** (rule {t12['rule']}): recalled turn "
          f"{t12['recalled'][0]['turn'] if t12['recalled'] else '-'} with similarity "
          f"{t12['recalled'][0]['score'] if t12['recalled'] else '-'} (\"{t12['recalled'][0]['text'] if t12['recalled'] else ''}\").",
          f"- The buffer view never exceeds 150 tokens (maximum seen: {max(r['memory']['view_tokens'] for r in detail)}).", ""]

    # scenarios
    srows = []
    for i, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        c = _comp(r)
        got_delay = c["delay_min"] if c else "-"
        got_inr = c["compensation_inr"] if c else "-"
        ok = True
        if "delay" in exp:
            ok &= c is not None and c["delay_min"] == exp["delay"] and c["compensation_inr"] == exp["inr"]
            if "policy" in exp:
                ok &= r["answer"].endswith(f"[{exp['policy']}]")
        if "only" in exp:
            ok &= r["tools_called"] == exp["only"]
        if exp.get("refused"):
            ok &= r["answer"].startswith("Sorry")
        if "cite" in exp:
            ok &= r["answer"].endswith(f"[{exp['cite']}]")
        exp_s = ", ".join(f"{k}={v}" for k, v in exp.items())
        srows.append([i, md(msg), ", ".join(r["tools_called"]) or "none", got_delay, got_inr, md(r["answer"]), exp_s,
                      "✓" if ok else "✗"])
    L += ["## 6. Scenario evaluation (fresh session each)", "",
          rows_to_md(["#", "message", "tools called", "delay", "INR", "answer", "expected", "match"], srows), "",
          f"Matches: **{sum(r[-1] == '✓' for r in srows)}/8**.", ""]

    L += ["## 7. Single agent or several", "",
          "One agent is enough here: every message needs at most one short chain (look up an order and apply P01, or",
          "retrieve one policy, or read memory), the four tools are cheap and deterministic, and one rule table keeps the",
          "behaviour easy to test and explain. Several agents would add hand-offs that can lose context without adding",
          "capability. I would split it when the work grows: for example a Triage agent (classifies the ticket, validates",
          "the order ID, decides urgency) hands {category, order_id, customer facts} to either an Order-resolution agent",
          "(order lookup, compensation, refund risk, and actions such as issuing credits with human approval for high-risk",
          "orders) or a Policy agent (retrieval and cited answers); a Memory/Profile agent would own the customer's facts",
          "and history and pass a short summary to whichever agent answers. Splitting pays off when tools need different",
          "permissions (issuing money versus reading policy), when queues need different SLAs, or when one prompt becomes",
          "too long to stay reliable.", ""]
    open(os.path.join("docs", "agent_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[-40:]))
    for r in srows:
        print(r[0], r[2], r[3], r[4], r[-1])


if __name__ == "__main__":
    main()

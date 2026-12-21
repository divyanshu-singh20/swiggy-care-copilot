# Agent report (Part E)

All output below is printed by `python -m src.agent` (mock LLM only, no network service).

## 1. Tools (`src/tools.py`)

| tool | returns |
|---|---|
| get_order_details(order_id) | order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr, membership_level; or {'error': ...} for a malformed (not ORD + 6 digits) or unknown ID |
| check_delay_compensation(order_id) | order_id, promised/actual minutes, delay_min, compensation_inr (P01: >= 60 min -> 100, >= 30 min -> 50, else 0), policy_id 'P01'; or the error |
| predict_refund_risk(order_id) | order_id, risk_probability from models/model_v2.pkl (features built with the Part A functions), risk_threshold, is_high_risk, model_version; or the error |
| search_policy(query) | query and the top-3 results (policy_id, text, score) from the Part D retriever |
| raise_ticket(...) (class-notes extension) | ticket_id, order_id, category, priority, status, reason; see docs/extensions_report.md for the ticket rules T1-T3 |

## 2. Agent loop and rule table (`src/agent.py`)

**Perceive**: raw text, any `ORD...` token found by a regular expression, and the ticket category from `classify_ticket`. The user turn is written to memory (buffer, key facts, vector memory) and the two most similar earlier turns are recalled. **Reason**: validate first, then pick exactly one rule below, top to bottom (the first that matches wins); the class label only matters for the default policy path. **Act**: call the rule's tools. **Observe**: tool results, key facts, the buffer view and recalled turns go into `build_prompt` (tool results and memory in the Context section, the buffer view as History) and `mock_llm` writes the answer. Every trace entry has `thought`, `action`, `action_input`, `observation`.

| rule | condition | action |
|---|---|---|
| R0 | message empty or whitespace only | refuse politely, no tool |
| R1 | message contains an ORD token that is not ORD + exactly six digits | refuse politely, no tool |
| R2 | well-formed order ID in the message (any category) | get_order_details; if not found -> refuse, no other tool; else check_delay_compensation + predict_refund_risk |
| R3 | no order ID, message is about lateness/compensation, an order ID is remembered | same as R2 with the remembered order ID |
| R4 | asks what was asked earlier (recall words) | no tool; vector-memory recall -> [MEMORY] chunk first |
| R5 | asks for name / which order / 'remind me' | no tool; key facts -> [MEMORY] chunk first |
| R6 | greeting or self-introduction with no question | no tool; greeting built from key facts [MEMORY] |
| R7 | any other message (a policy question, any category) | search_policy; refuse if top-1 score < MIN_SCORE |
| R8 | the session's 10,000-token budget would be exceeded (checked after R0 and again before the answer is written: used + prompt + 80-word answer + 60 reserve > budget) | do not answer; raise_ticket so a care executive continues; tell the customer |

Every prompt that reaches `mock_llm` carries the key facts and the recalled turns in its Context section and the buffer view in its History section; the three refusals (R0, R1, unknown order) stop before any prompt. Context ordering: for R2/R3 the first chunk is the P01 compensation result (so the answer states the delay and INR amount and cites [P01]); for R4/R5/R6 it is a [MEMORY] chunk; for R7 it is the top retrieved policy.

## 3. Validation behaviour

**Message:** `'Where is ORD00026?'` -> rule R1, tools called: none

Answer: Sorry, I can't help with that yet: 'ORD00026' is not a valid order ID (it must be ORD followed by six digits). Please check and send it again.

Trace:

```json
[
  {
    "thought": "Validation: ORD00026 is malformed, so no tool may be called.",
    "action": "refuse",
    "action_input": "'ORD00026' is not a valid order ID (it must be ORD followed by six digits)",
    "observation": "no tool called"
  }
]
```

**Message:** `'   '` -> rule R0, tools called: none

Answer: Sorry, I can't help with that yet: the message is empty. Please check and send it again.

Trace:

```json
[
  {
    "thought": "Validation: empty message, nothing to act on.",
    "action": "refuse",
    "action_input": "the message is empty",
    "observation": "no tool called"
  }
]
```

**Message:** `'ORD999999 never reached me'` -> rule R2, tools called: ['get_order_details']

Answer: Sorry, I can't help with that yet: I could not find order ORD999999. Please check and send it again.

Trace:

```json
[
  {
    "thought": "Order ORD999999 is found in the message; category 'late_delivery'. Look the order up first.",
    "action": "get_order_details",
    "action_input": {
      "order_id": "ORD999999"
    },
    "observation": {
      "error": "order ORD999999 not found"
    }
  },
  {
    "thought": "The order lookup failed, so no other tool is called.",
    "action": "refuse",
    "action_input": "I could not find order ORD999999",
    "observation": "no tool called"
  }
]
```

## 4-5. Memory and the scripted 12-turn session

`src/memory.py` `Memory` has a **conversation buffer** (every turn as {role, text}), **key facts** (name from 'I am'/'My name is', city from 'from', last order ID; all reads use `.get()` with a default) and **vector memory** (each user turn embedded with all-MiniLM-L6-v2 and stored with its turn number; `recall(query, k=2)` returns the most similar past turns by cosine similarity). `history_for_prompt()` returns the most recent turns whose word count fits `MAX_CONTEXT_TOKENS = 150`; older turns drop out of that view but are never deleted from the vector memory or key facts. Every prompt includes the key facts, the buffer view and the recalled turns.

Tokens = whitespace-separated words after the turn (user + AI turns), for the whole buffer and for the view passed to the prompt. 'Recalled' = the two most similar earlier user turns with cosine similarity.

| turn | user | answer | tools called | rule | full buffer tokens | buffer view tokens | older turns dropped | recalled turns |
|---|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav from Pune, welcome to Swiggy Care. How can I help you with your order today? [MEMORY] | none | R6 | 24 | 24 | no | - |
| 2 | My order ORD000266 was very late. | Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134 minutes), so it gets a 100 INR wallet credit under policy P01. Credits are added automatically within 24 hours and do not need a request. [P01] | get_order_details, check_delay_compensation, predict_refund_risk, raise_ticket | R2 | 69 | 69 | no | turn 1 (0.152) |
| 3 | Will I get any compensation for it? | Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134 minutes), so it gets a 100 INR wallet credit under policy P01. Credits are added automatically within 24 hours and do not need a request. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | R3 | 115 | 115 | no | turn 2 (0.113); turn 1 (0.045) |
| 4 | Also what is the refund timeline for UPI? | Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | R7 | 159 | 135 | yes (2 of 8 turns) | turn 2 (0.271); turn 3 (0.218) |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08] | search_policy | R7 | 186 | 117 | yes (4 of 10 turns) | turn 2 (0.240); turn 3 (0.153) |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | R7 | 228 | 113 | yes (6 of 12 turns) | turn 5 (0.220); turn 2 (0.135) |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | R7 | 266 | 143 | yes (7 of 14 turns) | turn 2 (0.192); turn 3 (0.188) |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy, raise_ticket | R7 | 307 | 148 | yes (8 of 16 turns) | turn 2 (0.188); turn 7 (0.130) |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07] | search_policy | R7 | 349 | 121 | yes (12 of 18 turns) | turn 4 (0.324); turn 7 (0.306) |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | R7 | 382 | 148 | yes (13 of 20 turns) | turn 7 (0.420); turn 9 (0.230) |
| 11 | Remind me which order I complained about and what is my name? | Your name is Aarav and the order you complained about is ORD000266. You are from Pune. [MEMORY] | none | R5 | 411 | 145 | yes (14 of 22 turns) | turn 2 (0.492); turn 3 (0.188) |
| 12 | What did I ask earlier about changing my number? | Earlier, in turn 6, you asked: "How do I change my registered mobile number?" (recalled turn 6, similarity 0.555). [MEMORY] | none | R4 | 440 | 133 | yes (16 of 24 turns) | turn 6 (0.555); turn 11 (0.306) |

Checks:

- **Turn 3** has no order ID; rule R3 used the order remembered in **key facts** (last_order_id = ORD000266). Answer states delay 104 minutes and INR 100.
- **Turn 11** is answered from **key facts** (rule R5) while the buffer view holds only 8 of 22 turns (turn 1 and turn 2, where the name and order were given, are no longer in it).
- **Turn 12** is answered from **vector memory** (rule R4): recalled turn 6 with similarity 0.5552 ("How do I change my registered mobile number?").
- The buffer view never exceeds 150 tokens (maximum seen: 148).

## 6. Scenario evaluation (fresh session each)

| # | message | tools called | delay | INR | answer | expected | match |
|---|---|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? | get_order_details, check_delay_compensation, predict_refund_risk, raise_ticket | 104 | 100 | Order ORD000266 arrived 104 minutes after the promised time (promised 30, actual 134 minutes), so it gets a 100 INR wallet credit under policy P01. Credits are added automatically within 24 hours and do not need a request. [P01] | delay=104, inr=100, policy=P01 | ✓ |
| 2 | Order ORD000047 arrived late | get_order_details, check_delay_compensation, predict_refund_risk, raise_ticket | 58 | 50 | Order ORD000047 arrived 58 minutes after the promised time (promised 41, actual 99 minutes), so it gets a 50 INR wallet credit under policy P01. Credits are added automatically within 24 hours and do not need a request. [P01] | delay=58, inr=50, policy=P01 | ✓ |
| 3 | ORD000009 reached after a long wait | get_order_details, check_delay_compensation, predict_refund_risk, raise_ticket | 30 | 50 | Order ORD000009 arrived 30 minutes after the promised time (promised 37, actual 67 minutes), so it gets a 50 INR wallet credit under policy P01. Credits are added automatically within 24 hours and do not need a request. [P01] | delay=30, inr=50, policy=P01 | ✓ |
| 4 | ORD000001 was a bit late | get_order_details, check_delay_compensation, predict_refund_risk | 29 | 0 | Order ORD000001 arrived 29 minutes after the promised time (promised 31, actual 60 minutes), which is below the 30-minute limit of policy P01, so the compensation is 0 INR. [P01] | delay=29, inr=0 | ✓ |
| 5 | ORD000002 was fine, just checking the status | get_order_details, check_delay_compensation, predict_refund_risk | 8 | 0 | Order ORD000002 arrived 8 minutes after the promised time (promised 29, actual 37 minutes), which is below the 30-minute limit of policy P01, so the compensation is 0 INR. [P01] | delay=8, inr=0 | ✓ |
| 6 | ORD999999 never reached me | get_order_details | - | - | Sorry, I can't help with that yet: I could not find order ORD999999. Please check and send it again. | only=['get_order_details'], refused=True | ✓ |
| 7 | Where is ORD00026? | none | - | - | Sorry, I can't help with that yet: 'ORD00026' is not a valid order ID (it must be ORD followed by six digits). Please check and send it again. | only=[], refused=True | ✓ |
| 8 | How long does a card refund take? | search_policy | - | - | Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | only=['search_policy'], cite=P02 | ✓ |

Matches: **8/8**.

## 7. Single agent or several

One agent is enough here: every message needs at most one short chain (look up an order and apply P01, or
retrieve one policy, or read memory), the four tools are cheap and deterministic, and one rule table keeps the
behaviour easy to test and explain. Several agents would add hand-offs that can lose context without adding
capability. I would split it when the work grows: for example a Triage agent (classifies the ticket, validates
the order ID, decides urgency) hands {category, order_id, customer facts} to either an Order-resolution agent
(order lookup, compensation, refund risk, and actions such as issuing credits with human approval for high-risk
orders) or a Policy agent (retrieval and cited answers); a Memory/Profile agent would own the customer's facts
and history and pass a short summary to whichever agent answers. Splitting pays off when tools need different
permissions (issuing money versus reading policy), when queues need different SLAs, or when one prompt becomes
too long to stay reliable.


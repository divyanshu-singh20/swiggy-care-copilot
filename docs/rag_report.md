# RAG report (Part D)

All numbers are printed by `python -m src.rag`.

## 1. Chunking

| chunker | chunks |
|---|---|
| section chunker (one per policy, keeps its ID) | 12 |
| fixed-size chunker (200 characters) | 15 |

The handbook is 2964 characters long. Three fixed-size chunks that begin or end in the middle of a word:

- **F001** (characters 200-400, overlaps P01, P02; ends mid-word):
  `more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request. ## P02 - Refund Timelines Approved refunds go back to the original paymen`
- **F002** (characters 400-600, overlaps P02; starts and ends mid-word):
  `t method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was plac`
- **F003** (characters 600-800, overlaps P02, P03; starts and ends mid-word):
  `ed. ## P03 - Missing or Wrong Items A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, w`

What this does to meaning: F001 ends with the fragment 'paymen', and it also says 'the credit is 100 INR' without the '60 minutes or' condition, which was cut into the previous chunk, so a question about a 35-minute delay could retrieve it and wrongly promise 100 INR. F002 starts with the fragment 't' and ends with the fragment 'plac'. F003 starts with the fragment 'ed.' and ends with the fragment 'w'; it mixes the end of P02 with the start of P03, so one vector averages two unrelated rules and neither is retrieved cleanly. The section chunker keeps each rule whole and tagged with its policy ID, which is what an answer must cite.

## 2. Embeddings and cosine similarity

Both chunk sets are embedded with all-MiniLM-L6-v2: section matrix (12, 384), fixed-size matrix (15, 384) (384 columns asserted in code). `cosine_sim(a, b) = a.b / (|a| |b|)` is implemented with NumPy dot products and square roots and compared with `sklearn.metrics.pairwise.cosine_similarity` on 30 random vector pairs: **largest absolute difference = 2.776e-16** (below 1e-6, asserted in code).

## 3. Store and retrieve

The section store is `data/processed/policy_store_sections.jsonl` (the fixed-size store is `policy_store_fixed.jsonl`): one JSON object per line with the chunk `id`, its `source` policy ID, the original `text`, and its 384-number `vector`. `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with `cosine_sim`, and returns the top k chunk IDs, texts and scores in descending order. No vector database is used.

## 4. Retrieval evaluation (12 labelled in-scope questions)

For fixed-size chunks a result counts as correct if it overlaps the text of the correct policy section.

| method | hit@1 | hit@1 % | hit@3 | hit@3 % |
|---|---|---|---|---|
| semantic (section) | 10/12 | 83.3 | 11/12 | 91.7 |
| semantic (fixed-size) | 9/12 | 75.0 | 12/12 | 100.0 |
| keyword (section) | 5/12 | 41.7 | 8/12 | 66.7 |

Top-1 result per question (score in brackets; fixed-size chunks show the policies they overlap):

| # | question | correct | semantic (section) | semantic (fixed-size) | keyword (section) |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.383) ✗ | F004/P03,P04 (0.416) ✗ | P04 (2) ✗ |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.526) ✓ | F006/P05,P06 (0.495) ✗ | P05 (1) ✗ |
| 3 | They forgot to include my raita | P03 | P03 (0.259) ✓ | F003/P02,P03 (0.303) ✓ | P01 (0) ✗ |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.235) ✓ | F004/P03,P04 (0.261) ✓ | P04 (1) ✓ |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.481) ✓ | F005/P04,P05 (0.456) ✓ | P02 (2) ✗ |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.530) ✓ | F007/P06,P07 (0.462) ✓ | P01 (1) ✗ |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.364) ✓ | F008/P07 (0.426) ✓ | P07 (3) ✓ |
| 8 | Can I use two coupons together? | P08 | P08 (0.392) ✓ | F009/P07,P08 (0.388) ✓ | P01 (0) ✗ |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.474) ✓ | F010/P08,P09 (0.459) ✓ | P09 (2) ✓ |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.529) ✓ | F011/P09,P10 (0.361) ✓ | P10 (1) ✓ |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.608) ✓ | F012/P10,P11 (0.523) ✓ | P11 (4) ✓ |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.316) ✗ | F003/P02,P03 (0.331) ✗ | P02 (1) ✗ |

Where the keyword baseline fails but semantic (section) retrieval succeeds, the vocabulary gap is:

- Q2: 'money back', 'bank' vs 'refund', 'UPI', 'card'.
- Q3: 'forgot to include' vs 'missing item'.
- Q5: 'debited' and 'did not go through' vs 'deducted', 'not confirmed'.
- Q6: 'cash' alone vs 'Cash on Delivery' (also matches 'cash option' only weakly).
- Q8: 'coupons' vs 'promo code'.

Where semantic retrieval fails at top-1:

- Q1, semantic (section): top-1 was P04 (P04) instead of P01; the question talks about food that 'reached after an hour', and P04 is about food that arrived in a bad state with a '1 hour' limit, while P01 speaks of 'ETA', 'minutes' and 'wallet credit'; time words plus 'food' pull the embedding to P04.
- Q1, semantic (fixed-size): top-1 was F004 (P03, P04) instead of P01; the correct policy is split across fixed-size chunks, so no single chunk carries the full meaning while a neighbouring chunk matches the wording better.
- Q2, semantic (fixed-size): top-1 was F006 (P05, P06) instead of P02; the correct policy is split across fixed-size chunks, so no single chunk carries the full meaning while a neighbouring chunk matches the wording better.
- Q12, semantic (section): top-1 was P03 (P03) instead of P12; the question describes an unsolved complaint in everyday words ('nobody solved my issue', 'three days'), while P12 uses formal terms ('unresolved', '48 hours', 'escalated', 'senior care executive'); the general complaint tone matches the complaint-handling wording of P03 more closely.
- Q12, semantic (fixed-size): top-1 was F003 (P02, P03) instead of P12; the correct policy is split across fixed-size chunks, so no single chunk carries the full meaning while a neighbouring chunk matches the wording better.

## 5. Prompt and mock LLM

`src/llm.build_prompt(query, chunks, history)` returns one string with the labelled sections **Goal, Context, Constraint, Format, Example** (then History and Question). Each Context line starts with its source tag, a policy ID such as `[P05]` or `[MEMORY]`. The static sections live in `prompts/system_prompt.md`, including two worked examples (one cited answer, one refusal). `mock_llm(prompt)` is deterministic and offline: it reads only the Context section, returns exactly `No policy found for this question.` when the context is marked `CONTEXT_STATUS: INSUFFICIENT`, and otherwise answers from the first context line only (its sentences that best match the question, at most two, under 80 words), ending with that line's tag in square brackets.

### Choosing MIN_SCORE from evidence

MIN_SCORE was set on calibration queries that are not part of the graded checks: 60 random real tickets (in-domain, random_state=42) and 12 off-topic questions written for calibration only.

| calibration set | n | min top-1 | 5th percentile | median | max top-1 |
|---|---|---|---|---|---|
| in-domain tickets | 60 | 0.1448 | 0.2303 | 0.4283 | 0.5803 |
| off-topic questions | 12 | 0.0288 | 0.0402 | 0.0787 | 0.2479 |

The midpoint between the in-domain 5th percentile (0.230) and the off-topic maximum (0.248) is 0.24, written as **MIN_SCORE = 0.24** in `src/rag.py`. The same single threshold is applied to all 15 queries below.

Example prompt built for question 5 (as passed to `mock_llm`):

```text
### Goal
You are the Swiggy Care assistant. Answer the customer's question about an order or a care policy so that a
care agent could send your answer as it is.

### Context
[P05] P05 - Failed Payments with Amount Deducted. If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
[P06] P06 - Cash on Delivery Rules. Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.
[P07] P07 - Order Cancellation. An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

### Constraint
- Answer only from the Context section. Do not use outside knowledge and do not invent rules, amounts or timelines.
- Cite the source tag of the context line you used: a policy ID such as [P05], or [MEMORY] for remembered facts.
- If the Context section says CONTEXT_STATUS: INSUFFICIENT, or does not contain the answer, reply exactly:
  No policy found for this question.
- Keep the answer under 80 words.

### Format
Answer: <one to three plain sentences taken from the context> [<SOURCE TAG>]

### Example
Example 1 (answer with a citation)
Context:
[P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Question: My UPI money got deducted but there is no order.
Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]

Example 2 (refusal, no policy applies)
Context:
CONTEXT_STATUS: INSUFFICIENT
Question: What is the capital of Australia?
Answer: No policy found for this question.

### History
(none)

### Question
Amount debited from my UPI but the order did not go through
```

## 6. Hallucination check

| query | expected | top-1 score | >= MIN_SCORE 0.24 | answer | correct |
|---|---|---|---|---|---|
| My food reached after an hour, do I get anything for the wait? | P01 | 0.3832 | yes | Complaints about cold, stale, spilled or unhygienic food must be raised within 1 hour of delivery. Verified complaints receive a refund of up to 100 percent of the affected item value and the restaurant is flagged for review. [P04] | ✗ |
| How long until the money is back in my bank account after cancelling? | P02 | 0.5258 | yes | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. [P02] | ✓ |
| They forgot to include my raita | P03 | 0.2592 | yes | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | ✓ |
| The biryani was stone cold and soggy when it arrived | P04 | 0.2352 | no (refused) | No policy found for this question. | ✗ |
| Amount debited from my UPI but the order did not go through | P05 | 0.4813 | yes | If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05] | ✓ |
| Can I pay by cash for a 3000 rupee order? | P06 | 0.5299 | yes | Cash on Delivery is available only for orders up to 2000 INR. Customers with repeated refused deliveries may lose the cash option. [P06] | ✓ |
| I changed my mind right after placing the order, any charge? | P07 | 0.3642 | yes | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. [P07] | ✓ |
| Can I use two coupons together? | P08 | 0.3919 | yes | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. [P08] | ✓ |
| I got a new SIM and need to update my registered number | P09 | 0.4738 | yes | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | ✓ |
| The app freezes whenever I open the cart | P10 | 0.5293 | yes | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | ✓ |
| Do Gold members pay delivery fee on small orders? | P11 | 0.6077 | yes | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | ✓ |
| Nobody solved my issue for three days, who do I talk to? | P12 | 0.3156 | yes | A missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery, whichever the customer prefers. [P03] | ✗ |
| What is the capital of Australia? | out of scope | 0.0665 | no (refused) | No policy found for this question. | ✓ |
| Recommend a good laptop under 60000 rupees | out of scope | 0.1769 | no (refused) | No policy found for this question. | ✓ |
| How do I invest in mutual funds? | out of scope | 0.0545 | no (refused) | No policy found for this question. | ✓ |

- In-scope questions returning the correct policy ID: **9/12**.
- Out-of-scope questions refused with exactly `No policy found for this question.`: **3/3**.
- In-scope questions wrongly refused by this MIN_SCORE: **1**: 'The biryani was stone cold and soggy when it arrived' (top-1 0.2352). Its top-1 result is the correct policy, but the score is just under the threshold. MIN_SCORE was not lowered to rescue it, because that would tune the threshold on the graded questions; a larger calibration set would be the honest way to revisit it.
- Wrong policy cited: Q1 (P04 instead of P01) and Q12 (P03 instead of P12), the two top-1 retrieval misses in section 4; the mock LLM answers faithfully from the first chunk, so a retrieval miss becomes a wrong citation.

## 7. RAG versus fine-tuning

The care handbook changes often: the 30-minute and 60-minute delay limits, the 50/100 INR credits or the refund
timelines can be revised at any time. With retrieval, a policy change is a text edit to `policies.md` followed by
re-embedding twelve short chunks, which takes seconds and needs no labelled data. A fine-tuned model would have
the old numbers baked into its weights; it would need new training examples, a retraining run and a fresh
evaluation for every change, and until then it would state outdated rules with confidence. Retrieval also lets
every answer cite the exact policy ID it used, so a care manager can audit it, and lets the system refuse when no
policy is close enough. A trained model is the better tool for predicting refund risk (Part B): the answer is a
probability learned from thousands of labelled orders and numeric patterns such as delay and rating, which no
handbook text contains, so there is nothing to retrieve. Ticket routing (Part C) is the same kind of task.


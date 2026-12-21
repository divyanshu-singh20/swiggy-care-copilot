# Text report (Part C)

All numbers are printed by `python -m src.text` (random_state=42).

## 1. Cleaning

`clean_text(s)` applies, in this order: lowercase; remove web addresses (`https?://...`, `www...`); remove order references such as `order #ORD000123` (done before hashtags so the whole reference goes); remove mentions (`@word`) and hashtags (`#word`); replace every non-letter (punctuation and digits) with a space; split on whitespace. `preprocess(s)` then drops scikit-learn's built-in English stop words and applies the NLTK **Porter stemmer**. The check that no web address, mention, hashtag, order reference, punctuation mark or digit is left passes on all 900 tickets (asserted in code).

| original ticket | clean_text | preprocess |
|---|---|---|
| `I was promised a refund but nothing has come back to my account, very disappointed!!!` | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |
| `GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT` | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| `CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT` | card was charged and the app says payment pending this is urgent | card charg app say payment pend urgent |
| `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| `MONEY GOT DEBITED FROM MY ACCOUNT BUT THE ORDER WAS NOT CONFIRMED, ALSO FOOD QUALITY WAS TERRIBLE, KINDLY RESOLVE` | money got debited from my account but the order was not confirmed also food quality was terrible kindly resolve | money got debit account order confirm food qualiti terribl kindli resolv |

(Original tickets are shown as code so that the synthetic example web addresses are not rendered as links.)

Stemming versus lemmatization on words from this corpus (NLTK PorterStemmer vs WordNetLemmatizer):

| word | Porter stem | lemma (default noun POS) | lemma (verb POS) |
|---|---|---|---|
| delivery | deliveri | delivery | delivery |
| quality | qualiti | quality | quality |
| charged | charg | charged | charge |
| received | receiv | received | receive |
| delayed | delay | delayed | delay |

**Chosen: stemming.** For routing, what matters is that variants of one complaint word collapse to the same feature (refund/refunded, charge/charged, delay/delayed), whether or not the result is a real word ('deliveri', 'qualiti'). The lemmatizer only merges 'delayed' or 'charged' when it is told the part of speech, which would need a POS tagger on short, ungrammatical, often all-caps tickets; the stemmer needs no dictionary or tagger, is fast and deterministic, and is free.

## 2. Bag of Words and TF-IDF

| matrix | shape | vocabulary size | zero cells % |
|---|---|---|---|
| Bag of Words (CountVectorizer) | (900, 170) | 170 | 96.13 |
| TF-IDF (TfidfVectorizer) | (900, 170) | 170 | 96.13 |

Both use `preprocess` as the analyzer, so the vocabulary is the stemmed, stop-word-free tokens.

### tfidf_manual worked example: ticket index 7 (T0353), term `refund`

- Original: "money got debited from my account but the order was not confirmed, also how many more days will the refund take to reflect, thanks"
- Preprocessed tokens (10): `money got debit account order confirm day refund reflect thank`
- tf = count / total terms = 1 / 10 = **0.100000**
- df = tickets containing `refund` = 129; idf = ln(N / df) = ln(900 / 129) = ln(6.976744) = **1.942582**
- tf-idf = 0.100000 x 1.942582 = **0.194258**
- `tfidf_manual(corpus, 7, 'refund')` returns **0.194258** (same to 6 decimals).

Five highest-scoring terms of this ticket under `tfidf_manual`:

| term | tf-idf |
|---|---|
| confirm | 0.366690 |
| debit | 0.366690 |
| reflect | 0.366690 |
| day | 0.316481 |
| account | 0.261274 |

## 3. Class balance

| category | tickets |
|---|---|
| app_or_account | 150 |
| food_quality | 150 |
| late_delivery | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| wrong_or_missing_item | 150 |

The classes are perfectly balanced (150 each), so macro-F1 and accuracy tell a similar story.

## 4. Classifier 1: TF-IDF + logistic regression

80/20 split stratified on category, random_state=42: 720 train, 180 test tickets (30 per class in test). The TfidfVectorizer is inside the Pipeline, so it is fitted on training tickets only. LogisticRegression(C=10, max_iter=2000).

| category | precision | recall | F1 | support |
|---|---|---|---|---|
| app_or_account | 0.9333 | 0.9333 | 0.9333 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |
| **macro-F1** |  |  | 0.9555 | 180 |

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

Saved to `models/ticket_tfidf_v1.pkl`.

## 5. Classifier 2: sentence embeddings + PyTorch network

Tickets are lightly cleaned with `clean_text` (no stop-word removal, no stemming) and encoded with `all-MiniLM-L6-v2`; the code asserts the matrix is 900 x 384 (384 columns). Same split as classifier 1.

- Network: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)`; `nn.CrossEntropyLoss` on raw logits with integer class indices.
- Optimiser: Adam, learning rate 0.001, weight_decay 0.0001; 200 full-batch epochs; torch.manual_seed(42).
- Loop per epoch: `zero_grad()` -> forward -> loss -> `backward()` -> `step()`, in that order.
- Regularization: **dropout 0.3** (randomly silences hidden units so the network cannot rely on a few co-adapted features of only 720 examples) plus a small **weight decay** (L2 penalty on weights).
- Test evaluation runs after `net.eval()` (dropout off) inside `torch.no_grad()`, so no gradients or updates.

Training loss every 10 epochs (test loss and accuracies are measured in eval mode for the overfitting check only; nothing is tuned on them):

| epoch | train loss | test loss | train acc | test acc |
|---|---|---|---|---|
| 10 | 1.6916 | 1.6781 | 0.7708 | 0.7833 |
| 20 | 1.5242 | 1.5049 | 0.8847 | 0.8944 |
| 30 | 1.3018 | 1.2771 | 0.9042 | 0.9167 |
| 40 | 1.0498 | 1.0151 | 0.9236 | 0.9333 |
| 50 | 0.7937 | 0.7604 | 0.9292 | 0.9444 |
| 60 | 0.5861 | 0.5507 | 0.9389 | 0.9500 |
| 70 | 0.4283 | 0.4009 | 0.9403 | 0.9500 |
| 80 | 0.3355 | 0.3022 | 0.9431 | 0.9500 |
| 90 | 0.2653 | 0.2381 | 0.9542 | 0.9611 |
| 100 | 0.2189 | 0.1956 | 0.9625 | 0.9611 |
| 110 | 0.1934 | 0.1664 | 0.9625 | 0.9611 |
| 120 | 0.1671 | 0.1451 | 0.9667 | 0.9667 |
| 130 | 0.1457 | 0.1291 | 0.9708 | 0.9667 |
| 140 | 0.1363 | 0.1172 | 0.9750 | 0.9722 |
| 150 | 0.1261 | 0.1079 | 0.9778 | 0.9722 |
| 160 | 0.0961 | 0.1001 | 0.9778 | 0.9778 |
| 170 | 0.0961 | 0.0943 | 0.9806 | 0.9778 |
| 180 | 0.0874 | 0.0889 | 0.9861 | 0.9778 |
| 190 | 0.0781 | 0.0846 | 0.9889 | 0.9778 |
| 200 | 0.0752 | 0.0812 | 0.9958 | 0.9778 |

The training loss falls steadily from 1.692 to 0.075 and the test loss follows it down to 0.081, so the network is still learning general patterns rather than memorising. The final gap between train accuracy (0.996) and test accuracy (0.978) is small, so there is little overfitting.

| category | precision | recall | F1 | support |
|---|---|---|---|---|
| app_or_account | 0.9375 | 1.0000 | 0.9677 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 1.0000 | 0.9667 | 0.9831 | 30 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 30 |
| refund_status | 0.9655 | 0.9333 | 0.9492 | 30 |
| wrong_or_missing_item | 0.9677 | 1.0000 | 0.9836 | 30 |
| **macro-F1** |  |  | 0.9778 | 180 |

| true \ predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
|---|---|---|---|---|---|---|
| app_or_account | 30 | 0 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 0 | 0 | 0 | 30 |

Weights saved to `models/ticket_mlp_v1.pt`.

## 6. Comparison and error analysis

| category | F1 TF-IDF + LR | F1 MiniLM + MLP |
|---|---|---|
| app_or_account | 0.9333 | 0.9677 |
| food_quality | 0.9831 | 0.9831 |
| late_delivery | 0.9508 | 0.9831 |
| payment_failure | 0.9677 | 1.0000 |
| refund_status | 0.9474 | 0.9492 |
| wrong_or_missing_item | 0.9508 | 0.9836 |
| **macro-F1** | 0.9555 | 0.9778 |

Misclassified test tickets (better classifier's errors first):

| ticket text | true | predicted | classifier | likely cause |
|---|---|---|---|---|
| Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | MiniLM embeddings + MLP (both) | second distracting complaint ('also they packed the wrong item and forgot the extra side') is a wrong_or_missing_item complaint and outweighs the main one |
| cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | MiniLM embeddings + MLP (both) | second distracting complaint ('also the app crashes every time i open the cart') is a app_or_account complaint and outweighs the main one |
| The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | MiniLM embeddings + MLP | second distracting complaint ('also i was promised a refund but nothing has come back to my acco') is a refund_status complaint and outweighs the main one |
| the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | MiniLM embeddings + MLP (both) | second distracting complaint ('also the promo code field does not load and the screen goes blank') is a app_or_account complaint and outweighs the main one |
| refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | TF-IDF + logistic regression | second distracting complaint ('also transaction declined error but balance reduced') is a payment_failure complaint and outweighs the main one |
| MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | TF-IDF + logistic regression | second distracting complaint ('also the delivery partner is taking forever and the tracker is st') is a late_delivery complaint and outweighs the main one |
| kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | app_or_account | late_delivery | TF-IDF + logistic regression | second distracting complaint ('also the delivery partner is taking forever and the tracker is st') is a late_delivery complaint and outweighs the main one |
| the masala dosa was spilled everywhere and the packing was leaking, also the item I paid for is missing in the delivery order #ORD001101 | food_quality | wrong_or_missing_item | TF-IDF + logistic regression | second distracting complaint ('also the item i paid for is missing in the delivery') is a wrong_or_missing_item complaint and outweighs the main one |

Errors on the test set: TF-IDF + LR 8, MiniLM + MLP 4 (of 180). Almost every error carries a second complaint joined with 'also', which the generator adds to about a quarter of tickets; a single-label classifier must pick one, and a long or vivid second clause can win.

**Routing choice: MiniLM embeddings + MLP** (`ROUTING_CLASSIFIER = 'mlp'` in `src/text.py`), because its test macro-F1 is 0.9778 versus 0.9555 for TF-IDF, a clear gain; sentence embeddings understand paraphrases that share no words with the training tickets, which matters for live customer messages, and the embedding model is loaded anyway for policy retrieval. The choice is made by looking at the test set, as the brief allows for this one decision; a fresh labelled sample should confirm it.


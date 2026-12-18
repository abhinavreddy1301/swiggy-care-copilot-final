# Text report (Part C)

Every number below is written by `python -m src.text_experiments` from `data/raw/tickets.csv`.

## 1. Text cleaning

`clean_text(s)` (in this order): lowercase; remove web addresses, order references such as `order #ORD000123`, `@mentions` and `#hashtags` with regular expressions; replace punctuation and digits with spaces; split into word tokens. `preprocess(s)` additionally removes scikit-learn's English stop words (keeping negations such as *not*, *never*, *no*, which carry the complaint in "has not arrived" or "otp never arrives") and applies the NLTK **Porter stemmer**.

| ticket | original | `clean_text` | `preprocess` |
|---|---|---|---|
| T0261 | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | incomplete order delivered the raita is absent | incomplet order deliv raita absent |
| T0814 | `kyc verification is stuck and I cannot continue @support #worstservice` | kyc verification is stuck and i cannot continue | kyc verif stuck cannot continu |
| T0542 | `how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456` | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help |
| T0545 | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | i was promised a refund but nothing has come back to my account very disappointed | promis refund noth come account disappoint |
| T0161 | `GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT` | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |

Check over all 900 tickets: 0 cleaned tickets still contain a web address, mention, hashtag, order reference, punctuation mark or digit.

**Stemming versus lemmatization on words from this corpus** (NLTK `WordNetLemmatizer`, default noun part of speech and with `pos='v'`):

| word     | Porter stem (chosen)   | WordNet lemma (noun)   | WordNet lemma (verb)   |
|:---------|:-----------------------|:-----------------------|:-----------------------|
| charged  | charg                  | charged                | charge                 |
| deducted | deduct                 | deducted               | deduct                 |
| delayed  | delay                  | delayed                | delay                  |
| freezing | freez                  | freezing               | freeze                 |
| received | receiv                 | received               | receive                |

With the default (noun) part of speech the lemmatizer leaves *delayed*, *charged*, *freezing* and *deducted* unchanged, so they do not match *delay*, *charge*, *freeze*, *deduct*; it only joins them when told each word's part of speech, which needs a tagger. The stemmer joins them without any tagging (*delay*, *charg*, *freez*, *deduct*), although its outputs are not dictionary words.

**Chosen: stemming.** For routing, what matters is that every inflection of a complaint verb (*charged*, *charges*, *charging*) becomes the same feature so a few hundred training tickets cover them all; readable output is not needed because no person reads the features, and the stemmer is fast and needs no extra data.

## 2. Bag of Words and TF-IDF (all 900 preprocessed tickets)

| matrix | shape | vocabulary size | non-zero cells | zero cells (%) |
|---|---|---|---|---|
| Bag of Words (`CountVectorizer`) | (900, 176) | 176 | 6329 | 96.00% |
| TF-IDF (`TfidfVectorizer`) | (900, 176) | 176 | 6329 | 96.00% |

Both matrices have the same non-zero pattern (a term present in a ticket gets a count and a weight), so they are equally sparse: each ticket uses only a handful of the vocabulary.

**`tfidf_manual` worked example.** Ticket T0545 (row 0): "I was promised a refund but nothing has come back to my account, very disappointed!!!"

Preprocessed tokens (6): `promis refund noth come account disappoint`

1. term frequency: tf = count("refund") / total terms = 1 / 6 = **0.166667**
2. document frequency: "refund" appears in 129 of the 900 tickets
3. inverse document frequency: idf = ln(900 / 129) = ln(6.976744) = **1.942582**
4. tf-idf = 0.166667 x 1.942582 = **0.323764**

`tfidf_manual(docs, 0, "refund")` returns **0.323764** (difference from the hand calculation: 0.0e+00).

Five highest-scoring terms of this ticket under `tfidf_manual`:

| rank | term | tf-idf |
|---|---|---|
| 1 | noth | 0.597253 |
| 2 | come | 0.597253 |
| 3 | promis | 0.468902 |
| 4 | account | 0.435457 |
| 5 | disappoint | 0.423286 |

## 3. Class balance

| category              |   tickets |
|:----------------------|----------:|
| late_delivery         |       150 |
| wrong_or_missing_item |       150 |
| payment_failure       |       150 |
| refund_status         |       150 |
| food_quality          |       150 |
| app_or_account        |       150 |

Total: 900 tickets; the classes are exactly balanced, so macro-F1 and accuracy tell a similar story here.

## 4. Classifier 1: TF-IDF + logistic regression

Split: `train_test_split(test_size=0.2, random_state=42, stratify=category)` -> 720 train / 180 test tickets (30 to 30 per class in test). The `TfidfVectorizer(analyzer=preprocess)` is fitted inside the pipeline on the training tickets only (training vocabulary 176 terms). Saved to `models/ticket_tfidf_v1.pkl`.

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| late_delivery         |      0.9667 |   0.9667 |     0.9667 |        30 |
| wrong_or_missing_item |      0.9333 |   0.9333 |     0.9333 |        30 |
| payment_failure       |      0.9375 |   1.0000 |     0.9677 |        30 |
| refund_status         |      0.9310 |   0.9000 |     0.9153 |        30 |
| food_quality          |      1.0000 |   0.9000 |     0.9474 |        30 |
| app_or_account        |      0.9062 |   0.9667 |     0.9355 |        30 |
| macro avg             |      0.9458 |   0.9444 |     0.9443 |       180 |

**Macro-F1 = 0.9443**

Confusion matrix (rows = true class, columns = predicted class):

|                            |   pred late_delivery |   pred wrong_or_missing_item |   pred payment_failure |   pred refund_status |   pred food_quality |   pred app_or_account |   row total |
|:---------------------------|---------------------:|-----------------------------:|-----------------------:|---------------------:|--------------------:|----------------------:|------------:|
| true late_delivery         |                   29 |                            0 |                      0 |                    0 |                   0 |                     1 |          30 |
| true wrong_or_missing_item |                    1 |                           28 |                      0 |                    1 |                   0 |                     0 |          30 |
| true payment_failure       |                    0 |                            0 |                     30 |                    0 |                   0 |                     0 |          30 |
| true refund_status         |                    0 |                            1 |                      1 |                   27 |                   0 |                     1 |          30 |
| true food_quality          |                    0 |                            1 |                      0 |                    1 |                  27 |                     1 |          30 |
| true app_or_account        |                    0 |                            0 |                      1 |                    0 |                   0 |                    29 |          30 |

## 5. Classifier 2: sentence embeddings + PyTorch network

Input: `light_clean(text)` (the `clean_text` tokens joined, no stop-word removal or stemming) encoded with `all-MiniLM-L6-v2`; the code asserts the matrices have 384 columns (train (720, 384), test (180, 384)). Same split as classifier 1.

| setting | value |
|---|---|
| architecture | `Linear(384, 128)` -> `ReLU` -> `Dropout(0.3)` -> `Linear(128, 6)` (raw logits) |
| loss | `nn.CrossEntropyLoss` on raw logits and integer class indices |
| optimiser | Adam, learning rate 0.001, weight decay 0.0001 |
| epochs | 150, full batch of 720 tickets, `torch.manual_seed(42)` |
| loop | `zero_grad()` -> forward -> loss -> `backward()` -> `step()` |
| regularization | dropout 0.3 and weight decay 0.0001 |

**Why dropout and weight decay:** with 720 training examples and about 50,054 parameters, the network can memorise the training tickets; dropout stops it relying on any single hidden unit and weight decay keeps the weights small, both of which push it towards patterns that generalise to new tickets.

Training loss every 10 epochs (train accuracy and test loss are measured in evaluation mode with no gradient; the test loss is only monitored, never used for any choice):

|   epoch |   training loss |   train accuracy (eval mode) |   test loss (monitoring only) |
|--------:|----------------:|-----------------------------:|------------------------------:|
|      10 |          1.6846 |                       0.7208 |                        1.6690 |
|      20 |          1.5118 |                       0.9083 |                        1.4898 |
|      30 |          1.2876 |                       0.9278 |                        1.2630 |
|      40 |          1.0431 |                       0.9319 |                        1.0096 |
|      50 |          0.7956 |                       0.9375 |                        0.7651 |
|      60 |          0.5899 |                       0.9375 |                        0.5622 |
|      70 |          0.4416 |                       0.9431 |                        0.4143 |
|      80 |          0.3440 |                       0.9472 |                        0.3145 |
|      90 |          0.2751 |                       0.9528 |                        0.2485 |
|     100 |          0.2255 |                       0.9569 |                        0.2040 |
|     110 |          0.2037 |                       0.9583 |                        0.1731 |
|     120 |          0.1745 |                       0.9639 |                        0.1509 |
|     130 |          0.1511 |                       0.9708 |                        0.1344 |
|     140 |          0.1422 |                       0.9736 |                        0.1219 |
|     150 |          0.1217 |                       0.9778 |                        0.1120 |

Test-set evaluation (`net.eval()` and `torch.no_grad()`, no parameter updates):

|                       |   precision |   recall |   f1-score |   support |
|:----------------------|------------:|---------:|-----------:|----------:|
| late_delivery         |      1.0000 |   0.9333 |     0.9655 |        30 |
| wrong_or_missing_item |      0.9677 |   1.0000 |     0.9836 |        30 |
| payment_failure       |      1.0000 |   1.0000 |     1.0000 |        30 |
| refund_status         |      0.9333 |   0.9333 |     0.9333 |        30 |
| food_quality          |      1.0000 |   0.9667 |     0.9831 |        30 |
| app_or_account        |      0.9375 |   1.0000 |     0.9677 |        30 |
| macro avg             |      0.9731 |   0.9722 |     0.9722 |       180 |

**Macro-F1 = 0.9722**

|                            |   pred late_delivery |   pred wrong_or_missing_item |   pred payment_failure |   pred refund_status |   pred food_quality |   pred app_or_account |   row total |
|:---------------------------|---------------------:|-----------------------------:|-----------------------:|---------------------:|--------------------:|----------------------:|------------:|
| true late_delivery         |                   28 |                            0 |                      0 |                    1 |                   0 |                     1 |          30 |
| true wrong_or_missing_item |                    0 |                           30 |                      0 |                    0 |                   0 |                     0 |          30 |
| true payment_failure       |                    0 |                            0 |                     30 |                    0 |                   0 |                     0 |          30 |
| true refund_status         |                    0 |                            1 |                      0 |                   28 |                   0 |                     1 |          30 |
| true food_quality          |                    0 |                            0 |                      0 |                    1 |                  29 |                     0 |          30 |
| true app_or_account        |                    0 |                            0 |                      0 |                    0 |                   0 |                    30 |          30 |

**Overfitting.** The training loss falls smoothly from 1.685 at epoch 10 to 0.122 at epoch 150, and the monitored test loss falls with it (0.112 at the end) instead of turning upwards, which is the classic sign of overfitting. Final training accuracy (97.8%) and test accuracy (97.2%) are close, so with dropout and weight decay the network is not memorising the training tickets.

## 6. Comparison and error analysis

|                          |   TF-IDF + logistic regression |   MiniLM embeddings + MLP |
|:-------------------------|-------------------------------:|--------------------------:|
| F1 late_delivery         |                         0.9667 |                    0.9655 |
| F1 wrong_or_missing_item |                         0.9333 |                    0.9836 |
| F1 payment_failure       |                         0.9677 |                    1.0000 |
| F1 refund_status         |                         0.9153 |                    0.9333 |
| F1 food_quality          |                         0.9474 |                    0.9831 |
| F1 app_or_account        |                         0.9355 |                    0.9677 |
| macro-F1                 |                         0.9443 |                    0.9722 |

Errors on the 180 test tickets: TF-IDF 10, embeddings + MLP 5.

Wrong predictions (the better classifier's first, then the other's):

| # | ticket | classifier | text | true | predicted | likely cause |
|---|---|---|---|---|---|---|
| 1 | T0010 | MiniLM embeddings + MLP | `My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665` | late_delivery | refund_status | Second distracting complaint: "also where is my refund" adds the strongest refund_status word; the sentence embedding mixes both complaints and the refund clause wins. |
| 2 | T0596 | MiniLM embeddings + MLP (TF-IDF also wrong) | `Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!` | refund_status | wrong_or_missing_item | Second distracting complaint: the "wrong item / forgot the extra side" clause is a complete wrong-item sentence, while the true complaint never uses the word refund (only "money has not returned"). |
| 3 | T0514 | MiniLM embeddings + MLP (TF-IDF also wrong) | `cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice` | refund_status | app_or_account | Second distracting complaint with very distinctive vocabulary (app, crashes, cart); the refund complaint again has no explicit refund word. |
| 4 | T0646 | MiniLM embeddings + MLP (TF-IDF also wrong) | `The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!` | food_quality | refund_status | Genuine ambiguity: the customer complains about stale food and about a missing refund; "refund" is a strong single-word cue for refund_status. |
| 5 | T0091 | MiniLM embeddings + MLP (TF-IDF also wrong) | `the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank` | late_delivery | app_or_account | Vocabulary overlap plus a distractor: "tracker is stuck" already sounds like an app fault, and the "promo code field does not load and the screen goes blank" clause is pure app_or_account language. |

Every error in the table contains a second complaint joined by "also"; both classifiers read a ticket as one bag of evidence and cannot tell the main complaint from the add-on. A production router could split on "also" and classify the first clause, or allow two labels.

**Routing choice: MiniLM embeddings + MLP** (macro-F1 0.9722 versus 0.9443). It is better or equal on most classes and makes about half as many errors, because sentence embeddings recognise paraphrases ("money has not returned" is close to "refund not received") that share no stemmed words. The cost is that every call runs the 384-dimensional MiniLM encoder (a few milliseconds on a CPU and a one-time model download); the TF-IDF pipeline stays saved as a lightweight fallback. `classify_ticket(text)` in `src/text.py` uses the chosen classifier (`ROUTING_CLASSIFIER = "mlp"`).

Limitation: this choice is made on the 180-ticket test set (as the brief allows), so the winning score is slightly optimistic; with 30 tickets per class one ticket moves a class F1 by about 0.03.

Check: `classify_ticket("my order has not arrived and it is late")` returns `('late_delivery', 0.9606667160987854)`.

Run time of this script: 7 s.


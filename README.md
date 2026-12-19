# Swiggy Care Copilot

## Overview

One Python repository that helps a food-delivery care team act before customers complain:

- **Refund-risk model (Parts A-B).** Cleans 4,000 synthetic orders, engineers features, segments customers with K-Means, and trains, tunes, thresholds and versions a classifier that predicts `refund_requested`.
- **Ticket triage (Part C).** Cleans ticket text and routes each ticket to one of six queues (TF-IDF + logistic regression, and MiniLM sentence embeddings + a PyTorch network).
- **Grounded policy answers (Part D).** Retrieves the right section of the 12-policy care handbook with `all-MiniLM-L6-v2` embeddings and answers through a deterministic mock LLM that cites the policy ID, or refuses with `No policy found for this question.`
- **Care agent (Part E).** A Perceive -> Reason -> Act -> Observe agent with four tools (order lookup, P01 delay compensation, refund risk, policy search) and memory (buffer, key facts, vector recall).
- **API (Part F).** A local FastAPI service exposing `/health`, `/predict-risk`, `/triage` and `/ask`.

All data is **synthetic**, produced by `src/generate_data.py` (seed 2604). It imitates a food-delivery care operation and contains no real customer information. No paid service, API key or cloud deployment is used; the "LLM" is the plain-Python `mock_llm` in `src/llm.py`. Every number in `docs/` is written by the scripts in `src/`.

## Setup

Python 3.13 (3.10 or newer should work) on a laptop CPU.

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

The stemming-versus-lemmatization table in the text report needs the NLTK WordNet data:

```bash
python -m nltk.downloader wordnet omw-1.4
```

`all-MiniLM-L6-v2` is downloaded once from the public Hugging Face hub (no key needed) the first time an embedding is computed, then cached locally. On macOS run `brew install libomp` before using XGBoost. A CPU-only PyTorch build is sufficient.

## How to reproduce

Run from the repository root, in this order. Each command regenerates the files listed next to it. The whole sequence takes about 2-3 minutes on a laptop CPU after the model download.

| step | command | writes |
|---|---|---|
| 1 | `python src/generate_data.py` | `data/raw/orders.csv`, `tickets.csv`, `policies.md` |
| 2 | `python -m src.data` | `data/processed/orders_clean.csv`, `cleaning_params.json`, `docs/data_audit.md` |
| 3 | `python -m src.eda` | `docs/eda_findings.md` |
| 4 | `python -m src.features` | `data/processed/orders_features.csv` |
| 5 | `python -m src.segments` | `data/processed/customer_segments.csv`, `orders_model.csv`, `segments_report_fragment.md`, `models/segmenter.pkl` |
| 6 | `python -m src.train` | `models/model_v1.pkl`, `model_v2.pkl`, `model_registry.md`, `feature_columns.json`, `docs/modelling_report.md` |
| 7 | `python -m src.text_experiments` | `models/ticket_tfidf_v1.pkl`, `ticket_mlp_v1.pt`, `ticket_mlp_v1.json`, `docs/text_report.md` |
| 8 | `python -m src.rag_experiments` | `data/processed/policy_store.jsonl`, `docs/rag_report.md` |
| 9 | `python -m src.agent_experiments` | `docs/agent_report.md` |
| 10 | `python -m src.api_log` | starts the API, sends real requests, writes `docs/api_log.md` and `data/processed/orders_scored.csv` |

To serve the API yourself (localhost only):

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

A full rebuild from an empty `data/processed/`, `models/` and `docs/` was checked: the raw files match the committed ones byte for byte and every report number is identical; only measured run times differ.

Run `python -m unittest discover -s tests -v` after setup with the saved models and data. The tests exercise routing, validation, memory and policy answers.

## Repository layout

```text
README.md              this file (overview, results, model card, monitoring, versioning, checklist)
requirements.txt       pinned third-party packages
app.py                 Part F  FastAPI service
data/raw/              generator output, never edited (orders.csv, tickets.csv, policies.md)
data/processed/        every derived file (clean, features, model table, segments, policy vector store, scores)
notebooks/             optional exploration (empty, not graded)
src/generate_data.py   the given generator, unchanged
src/data.py            Part A  read_orders, read_tickets, audit_orders, clean_orders (+ audit report)
src/eda.py             Part A  EDA report
src/features.py        Part A  build_features
src/segments.py        Part B  customer K-Means segments
src/train.py           Part B  split, models, CV, tuning, threshold, L1/L2, importances, fairness, registry
src/predict.py         Parts B and F  RISK_THRESHOLD, load_model, predict_one, predict_batch, timing
src/text.py            Part C  clean_text, preprocess, tfidf_manual, embeddings, classify_ticket
src/text_experiments.py Part C classifiers and report
src/rag.py             Part D  chunkers, cosine_sim, store, retrieve, keyword baseline, answer
src/llm.py             Part D  build_prompt and mock_llm
src/rag_experiments.py Part D  evaluation and report
src/tools.py           Part E  the four agent tools
src/memory.py          Part E  Memory (buffer, key facts, vector recall, context guard)
src/order_ids.py       Part E  shared validation of order references
src/agent.py           Part E  run_agent and the rule table
src/agent_experiments.py Part E scripted session and scenarios
src/api_log.py         Part F  request log and batch-versus-real-time timing
tests/test_care.py     Parts D-E  regression tests
models/                serialized models, feature list and model_registry.md
prompts/system_prompt.md  static part of the prompt (Goal, Constraint, Format, Example)
docs/                  data_audit, eda_findings, modelling_report, text_report, rag_report, agent_report, api_log
```

## Versions used

The original training environment is listed below. The updated retrieval, agent and API reports were rerun with Python 3.12.14 and the pinned libraries using CPU builds of PyTorch and XGBoost.

| item | version |
|---|---|
| Python | 3.13.18 |
| NumPy | 2.5.3 |
| pandas | 3.0.5 |
| scikit-learn | 1.10.0 |
| XGBoost | 3.4.1 |
| PyTorch | 2.16.0 |
| sentence-transformers | 6.3.0 |
| FastAPI / uvicorn | 0.168.3 / 0.54.0 |

The brief's reference run used NumPy 2.5.5 and pandas 3.1.1. With the versions above, the generator produces exactly the reference counts: 4,080 x 21 orders, 80 duplicates, 4,000 unique orders, 1,048 customers, 169 / 195 missing `restaurant_rating` / `customer_age` cells (165 / 189 after de-duplication), 427 refunds (10.675%), 900 tickets (150 per category) and 12 policies. The Part E orders have the quoted times (for example ORD000266: promised 30, actual 134 minutes).

`scikit-learn` 1.10 replaced `LogisticRegression(penalty=..., C=...)` with `l1_ratio` and `alpha = 1/C`; `src/train.py` detects which API is installed so the L1/L2 comparison runs on either.

## Results summary

All numbers are copied from the reports in `docs/` (test sets: 800 orders, 180 tickets).

| part | what | metric | value | source |
|---|---|---|---|---|
| B | champion v2: tuned XGBoost (chosen by 5-fold CV average precision 0.4079) | test ROC AUC | 0.7906 | modelling_report section 5 |
| B | champion at RISK_THRESHOLD = 0.2 | precision / recall / F1 | 0.3540 / 0.4706 / 0.4040 | modelling_report section 6 |
| B | champion at RISK_THRESHOLD = 0.2 | test cost (FP INR 15, FN INR 120) | INR 6,495 (INR 8,055 at 0.5) | modelling_report section 6 |
| B | baseline v1: logistic regression | test ROC AUC / F1 at 0.5 | 0.7934 / 0.3429 | modelling_report sections 3-4 |
| B | always "no refund" | test accuracy | 0.8938 | modelling_report section 3 |
| C | TF-IDF + logistic regression | test macro-F1 | 0.9443 | text_report section 4 |
| C | MiniLM embeddings + MLP (used for routing) | test macro-F1 | 0.9722 | text_report section 5 |
| D | expanded semantic retrieval, section chunks | hit@1 / hit@3 | 12/12 (100.0%) / 12/12 (100.0%) | rag_report section 4 |
| D | expanded semantic retrieval, fixed-size chunks | hit@1 / hit@3 | 11/12 (91.7%) / 11/12 (91.7%) | rag_report section 4 |
| D | keyword baseline | hit@1 / hit@3 | 5/12 (41.7%) / 8/12 (66.7%) | rag_report section 4 |
| D | grounded answers, MIN_SCORE = 0.24 | in-scope correct / out-of-scope refused | 12/12 / 3/3 | rag_report section 5 |
| E | agent scenarios | matching expected result | 8/8 | agent_report section 4 |

## Model card

**Model.** `models/model_v2.pkl`, a tuned XGBoost classifier (500 trees, depth 3, learning rate 0.01) inside a scikit-learn pipeline, served with `RISK_THRESHOLD = 0.2`. `models/model_v1.pkl` (logistic regression) is the registered fallback.

**Intended use.** Rank delivered orders by the probability that the customer will ask for a refund, so care managers can make a proactive check (an apology, a P01 credit, a quality follow-up) on the riskiest orders. It supports a person's decision. It must not be used to refuse refunds, to judge customers, or for any decision about an individual customer's account.

**Data.** Synthetic only: 4,000 orders from `src/generate_data.py`, of which 80 percent (3,200, stratified, `random_state=42`) are used for training and 800 for testing. Refund labels come from a known formula driven mainly by delivery delay and restaurant rating. The data says nothing about real Swiggy customers.

**Metrics (test set).** ROC AUC 0.7906. At the 0.2 threshold: precision 0.354, recall 0.471, F1 0.404. Of 85 test refunds, 40 are caught with 73 false alarms, which is the cheapest of the four thresholds tried (INR 6,495). Cross-validated average precision is 0.408 ± 0.056, statistically tied with logistic regression (0.413).

**Fairness (Part B section 8, test set, threshold 0.2).**

| group | test orders | refunds | flagged | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 12.8% | 0.448 | 0.370 |
| Tier-2 | 166 | 18 | 19.3% | 0.556 | 0.313 |

The absolute gaps are 0.065 (share flagged), 0.108 (recall) and 0.058 (precision). Tier-2 is flagged more often because its deliveries are later, not because the model uses the tier. These gaps are judged acceptable but only indicative, because Tier-2 has just 18 test refunds. If they widen, the mitigation is per-tier thresholds chosen on out-of-fold predictions.

**Known limitations.**
- The threshold was chosen on the test set, as the brief instructs, so the test cost is optimistic, and the cost was still falling at 0.2, the lowest threshold tried.
- Cleaning medians, IQR fences and the K-Means segments were fitted on all 4,000 orders before the split (a stated simplification).
- Precision is low: about two of three flags are false alarms.
- Features like `actual_delivery_min` are only known after delivery, so the model scores delivered orders, not orders in flight.
- The ticket router can confuse two complaints in one ticket. Query expansion improved policy answers from 9/12 to 12/12 on the same questions used to refine the search rules. This score does not estimate accuracy on unseen messages. See `docs/rag_report.md` for the unexpanded baseline.

**Human oversight rule.** A care executive must review every order the model flags before any customer-facing action other than the automatic P01 credit. No refund may be rejected automatically because of a risk score (policy P12: high-risk orders are reviewed by a human before any automatic rejection). The agent's answers quote policy text only, and anything it cannot ground ends in `No policy found for this question.` and a hand-off to a person.

## Monitoring and retraining

| signal | how it is measured | trigger that starts retraining or review |
|---|---|---|
| Refund rate | weekly share of delivered orders with `refund_requested = 1` (training: 10.7%) | outside 8% to 13.5% for two consecutive weeks |
| Delivery-delay distribution | weekly mean and 90th percentile of `delay_min`; population stability index (PSI) against the training data | PSI > 0.2, or the mean delay moves by more than 5 minutes |
| Live model quality | once refund labels arrive (about 7 days later), weekly ROC AUC and recall at the threshold | ROC AUC < 0.74 or recall < 0.40 for two weeks |
| Ticket category mix | weekly share of each of the six routed categories (training: 16.7% each) | any category's share moves by more than 10 points, or more than 5% of tickets get a routing confidence below 0.5 |
| Policy retrieval coverage | share of `/ask` policy questions refused by `MIN_SCORE` | refusal rate above 15% (new topics, or the handbook changed), or any edit to `policies.md` (rebuild the store immediately) |
| Fairness | monthly recall and flag-rate gap between Metro and Tier-2 | recall gap > 0.15 with at least 50 refunds per group |

## Versioning

- **Git** holds everything that is small and written by people: `src/`, `app.py`, `prompts/`, the reports in `docs/`, `requirements.txt`, `models/model_registry.md`, and in this project also the small raw and processed data and models, because the brief requires them in one repository.
- **A data-and-model version control system such as DVC** is the right home for large or regenerated binary artefacts in a real deployment. That covers `data/raw/*.csv` as new order and ticket exports arrive, `data/processed/*` (including `policy_store.jsonl`), and `models/*.pkl` and `*.pt`. Git then stores only small pointer files with content hashes, while the files themselves live in remote storage.
- **Why code alone is not enough.** A model is a function of the code, the exact data version, the library versions and the random seeds. Re-running `src/train.py` on a new export of `orders.csv` gives a different model, even with identical code. To reproduce v2 you need the data version it was trained on, which is why the registry records the training data file and a data and model tool would record its hash.

## Responsible AI checklist

| item | status | evidence |
|---|---|---|
| Data representativeness | **not met** | The data is synthetic from one generator; it represents its own assumptions, not real customers, cities or seasons (only January to June 2026). Tier-2 has only 166 test orders. Documented in the Model card. |
| Missing data and outliers handled | met | `docs/data_audit.md` section 4: medians fill 165 ratings and 189 ages with reasons; 410 high-value orders flagged, not deleted |
| Bias evaluated on all groups | met (for the available group) | `docs/modelling_report.md` section 8: demographic parity, recall and precision gaps for Metro and Tier-2 with sample sizes. No other protected attribute is in the data. |
| Stability under cross-validation | met | `docs/modelling_report.md` sections 4-5: 5-fold stratified CV mean and standard deviation for every model; train-versus-CV gaps reported |
| Explainability | met | `docs/modelling_report.md` section 7: L1/L2 coefficients, impurity and permutation importance; the agent's trace shows every Thought, Action and Observation (`docs/agent_report.md`) |
| Privacy | met | Synthetic data with no real names, phone numbers or addresses; the API runs on localhost and stores session memory only in process; no secrets in the repository |
| Human oversight for high-risk decisions | met | Model card "Human oversight rule": flags are reviewed by a person, no automatic refund rejection (P12); the agent refuses when it cannot ground an answer |
| Continuous monitoring | **not met** (designed, not running) | The signals and triggers in "Monitoring and retraining" are specified, but no monitoring job runs because nothing is deployed |

# Small Business Helper – AI Customer-Support Assistant
**Course:** ITAI 2377 – Data Science in AI · **Team AI DataNex:** Khalida Bestani & Xueqin Zhou

## Problem Statement
Small shops answer the same customer questions every day, and giving an old price or policy is risky. We built an assistant that answers **only from the shop's own documents**, never uses expired information, and **hands off to a person** when unsure.

## Data
- **Bitext Customer Support** (Hugging Face): 26,872 questions, 27 intents → balanced sample of 4,000
- **UCI Online Retail**: 541,909 sales → 60,000 rows → price list of 3,358 products
- **Own knowledge base**: 17 policy/hours/promo chunks + 150 product chunks, each with dates, version and deprecated flag
Data is downloaded automatically by the notebook (public sources, a backup sample is built in).

## Approach
1. Cleaning: missing IDs → "guest", remove returns/bad prices/duplicates, cap + log prices (skewness 116.7 → 0.58), text cleaning (vocabulary −17.5%)
2. Feature engineering: 7 features (keyword flags, length, order number, negative words); Random Forest importance
3. Intent classification: TF-IDF + Logistic Regression
4. Remove expired/old document versions → TF-IDF + cosine retrieval → fixed answer template with source
5. Hand-off to a human when low confidence, angry customer or off-topic

## Results
| Metric | Ours | Baseline |
|---|---|---|
| Intent accuracy | ~97% | 22% (keyword rules) |
| Right passage first (Hit@1, 30 questions) | 0.93 | 0.60 |
| Stale (outdated) answers | 0% | 36.7% |
| Off-topic questions handed off | 100% | – |

Charts are in [`results/`](results/). Full report: [Report PDF](Report_FN_KhalidaBestani_AIDataNex_ITAI2377.pdf).

## Learning Outcomes
- Measuring data quality before/after cleaning
- Building and evaluating features honestly against baselines
- Designing a safe retrieval system (versioning, dates, human hand-off)

## How to Run
Open the notebook in Google Colab and select **Runtime → Run all** (~2–3 minutes, free). Locally: `pip install -r requirements.txt`.

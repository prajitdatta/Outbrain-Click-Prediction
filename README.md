<div align="center">

# 📰 Outbrain Click Prediction

### Ranking Ads by Click Probability Using Bayesian Smoothed CTR — Score 0.638

[![Kaggle Competition](https://img.shields.io/badge/Kaggle-Competition-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)](https://www.kaggle.com/competitions/outbrain-click-prediction)
[![R](https://img.shields.io/badge/R-data.table-276DC3?style=for-the-badge&logo=r&logoColor=white)](https://rdatatable.gitlab.io/data.table/)
[![MAP@12](https://img.shields.io/badge/MAP%4012-0.638-brightgreen?style=for-the-badge)](#results)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

</div>

---

## The Problem

Outbrain is a content recommendation platform — when you finish reading an article, the "Recommended For You" widget at the bottom is often powered by Outbrain. For each page view (a "display"), Outbrain shows a set of sponsored content ads. The challenge: **given a display and its candidate ads, predict which ad the user will click.**

This is a ranking problem, not a classification problem. I don't need to predict the exact probability — I need to rank the candidate ads from most likely to least likely to be clicked. The evaluation metric reflects this:

**Metric:** MAP@12 (Mean Average Precision at 12) — measures how well the ranking puts the clicked ad near the top.

---

## The Data

This is one of the largest datasets on Kaggle — **2 billion+ rows** across multiple relational tables.

| Table | Rows | Key Columns |
|-------|------|-------------|
| `clicks_train.csv` | ~87M | `display_id`, `ad_id`, `clicked` (0/1) |
| `clicks_test.csv` | ~32M | `display_id`, `ad_id` |
| `events.csv` | ~23M | `display_id`, `platform`, `geo_location`, `timestamp` |
| `promoted_content.csv` | ~560K | `ad_id`, `document_id`, `campaign_id`, `advertiser_id` |
| `documents_*.csv` | Various | Topic, entity, and category metadata |

The sheer volume made this competition as much about engineering as modeling. Most complex models would take days to train. I took a different approach.

---

## My Approach — Bayesian Smoothed CTR

Instead of building a complex ML model, I focused on a single, powerful statistical feature: **the historical click-through rate of each ad conditioned on the platform it was shown on.**

### The Core Insight

The most predictive single feature for "will this ad be clicked?" is simply "how often has this ad been clicked before?" But raw click rates are noisy for ads with few impressions — an ad shown 3 times with 2 clicks has a 67% CTR, but that's unreliable. I needed smoothing.

### Bayesian Smoothing (Additive Smoothing)

I used **additive smoothing** to blend each ad's observed CTR with the global average:

```r
get_probs <- function(dt, var, target, w) {
    p = dt[, sum(get(target)) / .N]          # Global click probability
    dt[, .(prob = (sum(get(target)) + w * p) / (.N + w)), by = eval(var)]
}
```

This computes a smoothed probability:

```
                    clicks + w × global_ctr
smoothed_ctr = ─────────────────────────────
                  impressions + w
```

Where `w = 15` is the smoothing weight. The effect:

| Scenario | Raw CTR | Smoothed CTR (w=15) |
|----------|---------|---------------------|
| Ad shown 1,000 times, 200 clicks | 20.0% | 19.4% (barely changes) |
| Ad shown 3 times, 2 clicks | 66.7% | 14.3% (pulled toward global mean) |
| Ad never seen before | undefined | 7.8% (falls back to global mean) |

High-impression ads keep their observed rate. Low-impression ads are pulled toward the global average. Unknown ads get the global average as a prior. This is exactly what Bayesian estimation does — `w` controls how much you trust the prior vs. the observed data.

### Platform as an Interaction Feature

I didn't just compute CTR per ad — I computed it per **ad × platform** combination:

```r
clicks_train[, ad_id_pl := paste0(ad_id, '_', platform)]
ad_id_pl_probs <- get_probs(clicks_train, "ad_id_pl", "clicked", 15)
```

The platform field has three values (desktop, mobile, tablet). The same ad can have very different click rates on desktop vs. mobile — a mobile-optimized landing page converts better on phones, while a long-form article works better on desktop. By conditioning on platform, I captured this interaction without any feature engineering.

I also cleaned a data quality issue: platform values below `"1"` (likely missing or corrupt) were mapped to `"2"`:

```r
events[platform < "1", platform := "2"]
```

### Ranking by Probability

Once every ad in the test set has a smoothed CTR, I sorted by probability (ascending) and reversed the order within each display:

```r
setkey(clicks_test, "prob")
submission <- clicks_test[, .(ad_id = paste(rev(ad_id), collapse = " ")), by = display_id]
```

The `setkey` + `rev` pattern is a `data.table` idiom: keying by probability sorts the table, then `rev(ad_id)` within each group puts the highest-probability ads first. The result is a space-separated ranked list of ad IDs for each display.

### Memory Management

With 87M training rows and 32M test rows, memory was a constraint. I used several `data.table` patterns to stay efficient:

**Selective column loading** — only loaded `display_id` and `platform` from events (not all 6 columns):
```r
events <- fread("events.csv", select = c("display_id", "platform"))
```

**In-place NA replacement** — `data.table::set()` modifies columns by reference, no copies:
```r
DT_fill_NA <- function(DT, replacement = 0) {
    for (j in seq_len(ncol(DT)))
        set(DT, which(is.na(DT[[j]])), j, replacement)
}
```

**Eager garbage collection** — freed the training data immediately after computing probabilities:
```r
rm(clicks_train)
gc()
```

---

## Results

| Metric | Score |
|--------|-------|
| **MAP@12** | **0.638** |

This is a competitive score for a solution that uses **a single feature** (ad × platform CTR) with **zero ML** — no gradient boosting, no neural nets, no feature engineering beyond one interaction term. The entire pipeline runs in minutes on a single machine.

---

## What I Learned

**Bayesian smoothing is the most important technique in CTR prediction.** Raw click rates are dominated by noise for low-impression items. Additive smoothing with a prior (the global CTR) solves this elegantly — it's the same principle behind Laplace smoothing in Naive Bayes, empirical Bayes in A/B testing, and Thompson sampling in bandits.

**The weight parameter `w` controls the bias-variance tradeoff.** Higher `w` means more trust in the global prior (lower variance, higher bias). Lower `w` means more trust in the observed data (higher variance, lower bias). I settled on `w = 15` through experimentation — roughly saying "treat 15 prior pseudo-observations as equivalent to the data."

**Platform is the highest-leverage interaction feature for ad CTR.** User behavior differs fundamentally across devices. Mobile users scroll faster, have smaller screens, and different intent. Conditioning on platform was worth more than adding dozens of content features.

**`data.table` makes large-scale data manipulation feasible in R.** The same operations in pandas would be 5-10x slower and use 2-3x more memory. Key-based joins, in-place modification, and column-level operations made it possible to process 87M rows on a Kaggle kernel.

**Simple models that you understand beat complex models you don't.** This single-feature Bayesian approach scored 0.638. Top solutions with hundreds of features, stacked models, and weeks of compute scored ~0.70. The marginal return on complexity was small — and the simple model is interpretable, debuggable, and runs in minutes.

---

## Repository Structure

```
outbrain-click-prediction/
│
├── src/
│   └── solution.R                    # Full solution script (cleaned)
│
├── README.md
└── LICENSE
```

---

## Tech Stack

| Component | Tool |
|-----------|------|
| Language | R |
| Data Handling | data.table (fread, keyed joins, set-by-reference) |
| Statistical Method | Bayesian additive smoothing (empirical Bayes) |
| Feature | Ad × Platform interaction CTR |
| Ranking | Sort by smoothed probability, reverse within group |

---

## References

- [Outbrain Click Prediction — Kaggle Competition](https://www.kaggle.com/competitions/outbrain-click-prediction)
- [data.table Documentation](https://rdatatable.gitlab.io/data.table/)
- [Additive (Laplace) Smoothing](https://en.wikipedia.org/wiki/Additive_smoothing)
- [Mean Average Precision (MAP)](https://en.wikipedia.org/wiki/Evaluation_measures_(information_retrieval)#Mean_average_precision)

---

## License

MIT — see [LICENSE](LICENSE) for details.

---

<div align="center">

**[Prajit Datta](https://www.prajitdatta.com)** · [Blog](https://www.prajitdatta.com/thoughtsandresearch) · [Kaggle](https://www.kaggle.com/prajitdatta) · [Medium](https://medium.com/@prajitdatta)

</div>

# ──────────────────────────────────────────────────────────────────────────────
# Outbrain Click Prediction — Bayesian Smoothed CTR Solution
# 
# Approach:  Rank ads by their Bayesian-smoothed click-through rate,
#            conditioned on the ad × platform interaction.
# Score:     MAP@12 = 0.638
# Author:    Prajit Datta
# ──────────────────────────────────────────────────────────────────────────────

library(data.table)

# ─── Utility Functions ────────────────────────────────────────────────────────

get_probs <- function(dt, var, target, w) {
    # Bayesian additive smoothing:
    #
    #   smoothed_ctr = (clicks + w * global_ctr) / (impressions + w)
    #
    # - High-impression items keep their observed rate
    # - Low-impression items are pulled toward the global mean
    # - Unseen items fall back to the global mean entirely
    # - w controls the strength of the prior (higher = more smoothing)
    
    p <- dt[, sum(get(target)) / .N]  # Global click probability (prior)
    dt[, .(prob = (sum(get(target)) + w * p) / (.N + w)), by = eval(var)]
}

DT_fill_NA <- function(DT, replacement = 0) {
    # Replace NAs in-place using data.table::set() — no memory copies
    for (j in seq_len(ncol(DT)))
        set(DT, which(is.na(DT[[j]])), j, replacement)
}

super_fread <- function(file, key_var = NULL) {
    # Read CSV and optionally set key for fast joins
    dt <- fread(file)
    if (!is.null(key_var)) setkeyv(dt, c(key_var))
    return(dt)
}

# ─── Load Events (display metadata) ──────────────────────────────────────────
# Only load display_id and platform — we don't need the other columns.
# Platform has 3 values: 1 (desktop), 2 (mobile), 3 (tablet).
# Some entries have platform < "1" (likely missing/corrupt) — map to "2".

events <- fread("../input/events.csv",
                select = c("display_id", "platform"),
                colClasses = c(rep("numeric", 4), "character", "numeric"))

events[platform < "1", platform := "2"]
setkeyv(events, "display_id")

# ─── Process Training Data ────────────────────────────────────────────────────
# Join clicks with events to get platform for each impression.
# Create ad_id × platform interaction feature.
# Compute Bayesian-smoothed CTR with w=15.

clicks_train <- super_fread("../input/clicks_train.csv", key_var = "display_id")
clicks_train <- merge(clicks_train, events, all.x = FALSE)
clicks_train[, ad_id_pl := paste0(ad_id, "_", platform)]
setkeyv(clicks_train, "ad_id_pl")

# Global click probability (used as fallback for unknown ads)
click_prob <- clicks_train[, .(sum(clicked) / .N)]

# Smoothed CTR per ad × platform combination (w=15)
ad_id_pl_probs <- get_probs(clicks_train, "ad_id_pl", "clicked", 15)

# Free training data — we only need the probability table from here
rm(clicks_train)
gc()

# ─── Score Test Data ──────────────────────────────────────────────────────────
# Join test clicks with events to get platform.
# Create same interaction feature and merge with probability table.
# Unknown ad × platform combos get the global click probability as fallback.

clicks_test <- super_fread("../input/clicks_test.csv", key_var = "display_id")
clicks_test <- merge(clicks_test, events, all.x = TRUE)
clicks_test[, ad_id_pl := paste0(ad_id, "_", platform)]
setkeyv(clicks_test, "ad_id_pl")

clicks_test <- merge(clicks_test, ad_id_pl_probs, all.x = TRUE)

# Fill NAs (unseen ad × platform combos) with global click probability
DT_fill_NA(clicks_test, click_prob)

# ─── Generate Submission ──────────────────────────────────────────────────────
# Sort by probability (ascending), then reverse within each display_id
# so the highest-probability ads come first in the ranked list.

clicks_test[, display_id := as.integer(display_id)]
setkey(clicks_test, "prob")
submission <- clicks_test[, .(ad_id = paste(rev(ad_id), collapse = " ")),
                          by = display_id]
setkey(submission, "display_id")

write.csv(submission, file = "submission.csv", row.names = FALSE)

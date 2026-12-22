####################################################################
# Significance testing for the per-class F1 comparisons across all
# nine augmentation methods (Results Sections 3.1 and 3.2).
#
# Data: per_fold_metrics.csv - one row per (architecture, method,
# class, fold) with precision/recall/F1, for the five minority
# classes (CET, FAL, LMA, PLS, SBL) across all nine methods (five
# single + four hybrid/super-hybrid) and both architectures.
# Extracted directly from each method's cv_eval_summary.json.
#
# Method: Friedman test, not the pairwise Wilcoxon test used
# earlier. The Friedman test is the standard non-parametric choice
# for comparing several related methods evaluated on the same
# repeated blocks - here, the 9 methods are the "treatments" and
# the 5 cross-validation folds are the "blocks" (the same 5 folds
# are shared across every method, so the comparison is paired by
# fold, exactly as a randomized block design). Demsar (2006, JMLR,
# "Statistical Comparisons of Classifiers over Multiple Data Sets")
# recommends the Friedman test for comparing several classifiers over
# multiple data sets; here the blocks are cross-validation folds of
# one data set, which share training data and are therefore not fully
# independent (see Methods, Section 2.10).
#
# A pairwise Wilcoxon test run separately for every pair of methods
# both (a) inflates the false-positive rate across repeated tests,
# and (b) is capped at a minimum p-value of 0.0625 with only 5
# folds, so it can never show significance here no matter how large
# the true effect is. The Friedman test instead asks one omnibus
# question per class/architecture - "do the 9 methods differ at
# all" - using the ranks of all 9 methods within each fold, which
# is a better-powered use of the same data. If the omnibus test is
# significant, a Nemenyi post-hoc test identifies which specific
# pairs of methods differ.
#
# CAVEAT: N=5 blocks (folds) is still small for the Friedman test's
# chi-squared approximation. The Iman-Davenport F-transformation
# (reported alongside) is a standard correction that behaves better
# than the raw chi-squared statistic in small samples and is
# reported as the primary result; the classic chi-squared statistic
# is reported too for reference. SBL is excluded: every method
# scores F1 = 1.000 in every fold, so there is no variation for the
# test to use.
####################################################################

# install.packages("PMCMRplus")  # only needed if you want its built-in
# Nemenyi test as a cross-check; this script implements Nemenyi directly
# in base R so it runs without any extra packages.

DATA_PATH <- "../data/per_fold_metrics.csv"  # run from 4_analysis/statistics/
df <- read.csv(DATA_PATH, stringsAsFactors = FALSE)

MINORITY_CLASSES <- c("CET", "FAL", "LMA", "PLS", "SBL")  # the 5 minority classes
CLASSES <- c("CET", "FAL", "LMA", "PLS")  # SBL held out below: zero variance
ARCHS <- c("cnn", "vit")
METHODS <- c("baseline", "standard", "background", "chatgpt_occlusions",
             "random_occlusions", "hybrid_chatgpt_occlusions",
             "hybrid_random_occlusions", "super_hybrid_chatgpt_occlusions",
             "super_hybrid_random_occlusions")

# ---- Friedman test + Iman-Davenport correction, one class/arch at a time ----
run_friedman <- function(cls, arch, metric = "f1") {
  sub <- df[df$class == cls & df$arch == arch, ]
  # wide matrix: rows = fold, columns = method, in a fixed method order
  wide <- reshape(sub[, c("fold", "method", metric)],
                   idvar = "fold", timevar = "method", direction = "wide")
  wide <- wide[order(wide$fold), ]
  mat <- as.matrix(wide[, paste0(metric, ".", METHODS)])
  colnames(mat) <- METHODS

  ft <- friedman.test(mat)
  k <- ncol(mat); N <- nrow(mat)
  chi2 <- ft$statistic
  # Iman-Davenport F-transformation (more reliable than raw chi-squared
  # for small N): F = (N-1)*chi2 / (N*(k-1) - chi2), df1=k-1, df2=(k-1)(N-1)
  F_stat <- (N - 1) * chi2 / (N * (k - 1) - chi2)
  df1 <- k - 1; df2 <- (k - 1) * (N - 1)
  F_p <- pf(F_stat, df1, df2, lower.tail = FALSE)

  # average rank per method (rank 1 = worst F1 in that fold, rank k = best)
  ranks <- t(apply(mat, 1, rank))
  avg_rank <- colMeans(ranks)

  list(class = cls, arch = arch, chi2 = unname(chi2), chi2_p = ft$p.value,
       F_stat = unname(F_stat), F_p = F_p, N = N, k = k,
       avg_rank = sort(avg_rank, decreasing = TRUE))
}

# ---- Nemenyi post-hoc (base R only, no extra packages) ---------------------
nemenyi_pvalue <- function(rank_i, rank_j, k, N) {
  se <- sqrt(k * (k + 1) / (6 * N))
  z <- abs(rank_i - rank_j) / se
  # Nemenyi uses the studentized range distribution; ptukey wants z*sqrt(2)
  ptukey(z * sqrt(2), k, Inf, lower.tail = FALSE)
}

cat("==================== SBL check (5th minority class) ====================\n")
sbl <- df[df$class == "SBL", "f1"]
cat(sprintf("SBL F1 across all methods, folds, both architectures: min = %.3f, max = %.3f, unique values = %s\n",
            min(sbl), max(sbl), paste(sort(unique(sbl)), collapse = ", ")))
cat("-> Every method scores F1 = 1.000 for SBL in every fold. There is no variation for the\n")
cat("   Friedman test to rank, so it is excluded from the omnibus test below (not an oversight -\n")
cat("   perfect, tied performance across the board, which is itself worth reporting as a finding).\n\n")

cat("==================== Friedman test (all 9 methods, per class/arch) ====================\n")
cat(sprintf("Run for %d of the 5 minority classes (%s); SBL held out, see above.\n",
            length(CLASSES), paste(CLASSES, collapse = ", ")))
friedman_results <- list()
for (cls in CLASSES) {
  for (arch in ARCHS) {
    r <- run_friedman(cls, arch)
    friedman_results[[paste(cls, arch)]] <- r
    cat(sprintf("\n-- %s / %s --\n", cls, toupper(arch)))
    cat(sprintf("  chi-squared = %.3f, df = %d, p = %.4f\n", r$chi2, r$k - 1, r$chi2_p))
    cat(sprintf("  Iman-Davenport F = %.3f, df = (%d, %d), p = %.4f  [primary]\n",
                r$F_stat, r$k - 1, (r$k - 1) * (r$N - 1), r$F_p))
    cat("  Average rank by method (higher = better F1):\n")
    for (m in names(r$avg_rank)) cat(sprintf("    %-32s %.2f\n", m, r$avg_rank[m]))
  }
}

# ---- Post-hoc Nemenyi for the six headline pairs from 3.1/3.2 --------------
headline_pairs <- list(
  list("FAL", "cnn", "super_hybrid_random_occlusions", "standard"),
  list("FAL", "cnn", "super_hybrid_chatgpt_occlusions", "standard"),
  list("LMA", "vit", "super_hybrid_random_occlusions", "standard"),
  list("LMA", "vit", "super_hybrid_chatgpt_occlusions", "standard"),
  list("CET", "vit", "super_hybrid_random_occlusions", "random_occlusions"),
  list("PLS", "cnn", "hybrid_random_occlusions", "standard")
)

cat("\n\n==================== Nemenyi post-hoc: headline pairs ====================\n")
posthoc <- do.call(rbind, lapply(headline_pairs, function(p) {
  cls <- p[[1]]; arch <- p[[2]]; ma <- p[[3]]; mb <- p[[4]]
  r <- friedman_results[[paste(cls, arch)]]
  p_val <- nemenyi_pvalue(r$avg_rank[ma], r$avg_rank[mb], r$k, r$N)
  data.frame(class = cls, arch = arch, method_a = ma, method_b = mb,
             rank_a = round(r$avg_rank[ma], 2), rank_b = round(r$avg_rank[mb], 2),
             omnibus_F_p = round(r$F_p, 4), nemenyi_p = round(p_val, 4))
}))
print(posthoc, row.names = FALSE)

write.csv(posthoc, "significance_test_results.csv", row.names = FALSE)
cat("\nSaved: significance_test_results.csv\n")


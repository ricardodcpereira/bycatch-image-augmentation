####################################################################
# Differences in per-class F1-score between each augmentation method
# and the no-augmentation baseline, with 95% confidence intervals
# (Table S2 and Figure S1).
#
# For each architecture, minority class and method, the per-fold
# difference (method - baseline) is computed on the same five
# cross-validation folds. The interval is the mean difference
# +/- t(0.975, 4) * SD / sqrt(5), with the sample SD of the five
# differences. Intervals are not adjusted for multiple comparisons.
# SBL is excluded (F1 = 1.000 for every method and fold).
#
# Run from 4_analysis/statistics/. Base R only.
####################################################################

DATA_PATH <- "../data/per_fold_metrics.csv"
df <- read.csv(DATA_PATH, stringsAsFactors = FALSE)

CLASSES <- c("CET", "FAL", "LMA", "PLS")
ARCHS <- c("cnn", "vit")
METHODS <- c("standard", "background", "chatgpt_occlusions", "random_occlusions",
             "hybrid_chatgpt_occlusions", "hybrid_random_occlusions",
             "super_hybrid_chatgpt_occlusions", "super_hybrid_random_occlusions")

f1_by_fold <- function(arch, method, cls) {
  sub <- df[df$arch == arch & df$method == method & df$class == cls, ]
  sub$f1[order(sub$fold)]
}

rows <- list()
for (arch in ARCHS) {
  for (cls in CLASSES) {
    base <- f1_by_fold(arch, "baseline", cls)
    for (m in METHODS) {
      d <- f1_by_fold(arch, m, cls) - base
      n <- length(d)
      half <- qt(0.975, df = n - 1) * sd(d) / sqrt(n)
      rows[[length(rows) + 1]] <- data.frame(
        arch = arch, class = cls, method = m,
        mean_diff = mean(d), ci_low = mean(d) - half, ci_high = mean(d) + half,
        excludes_zero = (mean(d) - half > 0) | (mean(d) + half < 0))
    }
  }
}
res <- do.call(rbind, rows)

single <- c("standard", "background", "chatgpt_occlusions", "random_occlusions")
cat(sprintf("Single methods: %d of %d intervals exclude zero\n",
            sum(res$excludes_zero[res$method %in% single]), sum(res$method %in% single)))
cat(sprintf("Hybrid and super-hybrid methods: %d of %d intervals exclude zero\n\n",
            sum(res$excludes_zero[!res$method %in% single]), sum(!res$method %in% single)))
print(res[res$excludes_zero, ], digits = 3, row.names = FALSE)

write.csv(res, "ci_vs_baseline_results.csv", row.names = FALSE)

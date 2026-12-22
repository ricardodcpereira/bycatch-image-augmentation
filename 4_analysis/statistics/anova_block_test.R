####################################################################
# Two-way ANOVA (randomized block design) for the per-class F1
# comparisons across all nine augmentation methods (Sections 3.1/3.2).
#
# Model:  F1 ~ Method + Fold
#   Method (9 levels)  - fixed effect, the variable of scientific
#                         interest ("does augmentation method change
#                         performance?").
#   Fold   (5 levels)  - fixed BLOCK effect, included only to remove
#                         fold-to-fold noise (some folds are harder/
#                         easier for every method at once). Not a
#                         variable of interest on its own.
#
# This is the direct parametric analogue of the Friedman test used
# earlier: same randomized-block design (Method = treatment, Fold =
# block), but using the raw F1 values instead of within-fold ranks.
# Fold is entered as FIXED, not as a random intercept, because 5
# levels is too few to reliably estimate a random-effect variance
# (standard mixed-model guidance, e.g. Bolker et al. 2009).
#
# CAVEAT, stated up front: this model's validity rests on residual
# normality and sphericity across Method's 9 levels - both are
# essentially untestable with only 5 folds. Shapiro-Wilk on the
# residuals is reported below for transparency, but a non-significant
# result with n=5*9=45 residuals per class/arch should not be read as
# strong evidence of normality, only as "nothing screamed non-normal".
# Treat this analysis as a complementary, not superior, check against
# the Friedman/Nemenyi results already in significance_tests.R.
#
# SBL excluded for the same reason as before: F1 = 1.000 in every
# fold/method/arch, zero residual variance, ANOVA is not applicable.
####################################################################

DATA_PATH <- "../data/per_fold_metrics.csv"  # run from 4_analysis/statistics/
df <- read.csv(DATA_PATH, stringsAsFactors = FALSE)

CLASSES <- c("CET", "FAL", "LMA", "PLS")  # SBL held out: zero variance
ARCHS <- c("cnn", "vit")
METHODS <- c("baseline", "standard", "background", "chatgpt_occlusions",
             "random_occlusions", "hybrid_chatgpt_occlusions",
             "hybrid_random_occlusions", "super_hybrid_chatgpt_occlusions",
             "super_hybrid_random_occlusions")

cat("==================== SBL check ====================\n")
sbl <- df[df$class == "SBL", "f1"]
cat(sprintf("SBL F1: min = %.3f, max = %.3f -> zero variance, excluded from ANOVA.\n\n",
            min(sbl), max(sbl)))

run_anova <- function(cls, arch, metric = "f1") {
  sub <- df[df$class == cls & df$arch == arch, ]
  sub$Method <- factor(sub$method, levels = METHODS)
  sub$Fold <- factor(sub$fold)

  model <- aov(as.formula(paste(metric, "~ Method + Fold")), data = sub)
  at <- summary(model)[[1]]
  method_row <- at["Method", ]

  sw <- shapiro.test(residuals(model))

  list(class = cls, arch = arch, model = model,
       F_stat = method_row$`F value`, F_p = method_row$`Pr(>F)`,
       df_method = method_row$Df, df_resid = at["Residuals", "Df"],
       shapiro_W = sw$statistic, shapiro_p = sw$p.value)
}

cat("==================== Two-way ANOVA: F1 ~ Method + Fold ====================\n")
anova_results <- list()
for (cls in CLASSES) {
  for (arch in ARCHS) {
    r <- run_anova(cls, arch)
    anova_results[[paste(cls, arch)]] <- r
    cat(sprintf("\n-- %s / %s --\n", cls, toupper(arch)))
    cat(sprintf("  Method effect: F(%d,%d) = %.3f, p = %.4f\n", r$df_method, r$df_resid, r$F_stat, r$F_p))
    cat(sprintf("  Shapiro-Wilk on residuals: W = %.3f, p = %.4f  (low p = residuals look non-normal)\n",
                r$shapiro_W, r$shapiro_p))
  }
}

# ---- Post-hoc Tukey HSD for the six headline pairs from 3.1/3.2 ------------
headline_pairs <- list(
  list("FAL", "cnn", "super_hybrid_random_occlusions", "standard"),
  list("FAL", "cnn", "super_hybrid_chatgpt_occlusions", "standard"),
  list("LMA", "vit", "super_hybrid_random_occlusions", "standard"),
  list("LMA", "vit", "super_hybrid_chatgpt_occlusions", "standard"),
  list("CET", "vit", "super_hybrid_random_occlusions", "random_occlusions"),
  list("PLS", "cnn", "hybrid_random_occlusions", "standard")
)

cat("\n\n==================== Tukey HSD post-hoc: headline pairs ====================\n")
posthoc <- do.call(rbind, lapply(headline_pairs, function(p) {
  cls <- p[[1]]; arch <- p[[2]]; ma <- p[[3]]; mb <- p[[4]]
  r <- anova_results[[paste(cls, arch)]]
  tk <- TukeyHSD(r$model, "Method")$Method
  pair_name_1 <- paste(ma, mb, sep = "-")
  pair_name_2 <- paste(mb, ma, sep = "-")
  row <- if (pair_name_1 %in% rownames(tk)) tk[pair_name_1, ] else tk[pair_name_2, ]
  data.frame(class = cls, arch = arch, method_a = ma, method_b = mb,
             mean_diff = round(row["diff"], 4),
             ci_lo = round(row["lwr"], 4), ci_hi = round(row["upr"], 4),
             omnibus_F_p = round(r$F_p, 4), tukey_p_adj = round(row["p adj"], 4))
}))
print(posthoc, row.names = FALSE)

write.csv(posthoc, "anova_test_results.csv", row.names = FALSE)
cat("\nSaved: anova_test_results.csv\n")

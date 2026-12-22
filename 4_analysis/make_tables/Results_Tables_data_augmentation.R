####################################################################
# Results tables (mean +/- standard deviation across the 5 cross-
# validation folds, standard deviation computed with n = 5):
#
#   table_single_methods.csv   Table 2: precision, recall and F1-score
#                              of the five minority classes, baseline
#                              and single methods, CNN and ViT
#   table_combined_methods.csv Table 6: the same for the hybrid and
#                              super-hybrid methods
#   table_overall.csv          overall accuracy and macro-averaged
#                              F1-score over all 11 classes (Table S1)
#
# Data: ../data/results_summary.csv (one row per architecture and
# method, with fold means and standard deviations).
#
# Run from 4_analysis/make_tables/. R with dplyr.
####################################################################

library(dplyr)

DATA_PATH <- "../data/results_summary.csv"
df <- read.csv(DATA_PATH, stringsAsFactors = FALSE)

CLASSES <- c("CET", "FAL", "LMA", "PLS", "SBL")
SINGLE <- c(baseline = "Baseline",
            standard = "Standard",
            background = "Background",
            chatgpt_occlusions = "MLLM-placed occlusions",
            random_occlusions = "Random-placed occlusions")
COMBINED <- c(hybrid_chatgpt_occlusions = "Hybrid (MLLM-placed occlusions)",
              hybrid_random_occlusions = "Hybrid (random-placed occlusions)",
              super_hybrid_chatgpt_occlusions = "Super-hybrid (MLLM-placed occlusions)",
              super_hybrid_random_occlusions = "Super-hybrid (random-placed occlusions)")

fmt <- function(m, s) sprintf("%.3f \u00b1 %.3f", m, s)

# One row per method and class; CNN and ViT side by side
class_table <- function(methods) {
  rows <- list()
  for (m in names(methods)) {
    for (cls in CLASSES) {
      row <- data.frame(Method = methods[[m]], Class = cls, check.names = FALSE)
      for (a in c("cnn", "vit")) {
        r <- df %>% filter(model == a, condition == m)
        for (metric in c("precision", "recall", "f1")) {
          mean_col <- paste0(cls, "_mean_", metric)
          sd_col <- paste0(cls, "_std_", metric)
          label <- paste(c(cnn = "CNN", vit = "ViT")[[a]], if (metric == "f1") "F1" else metric)
          row[[label]] <- fmt(r[[mean_col]], r[[sd_col]])
        }
      }
      rows[[length(rows) + 1]] <- row
    }
  }
  bind_rows(rows)
}

table_single <- class_table(SINGLE)
table_combined <- class_table(COMBINED)

methods_all <- c(SINGLE, COMBINED)
table_overall <- bind_rows(lapply(names(methods_all), function(m) {
  cnn <- df %>% filter(model == "cnn", condition == m)
  vit <- df %>% filter(model == "vit", condition == m)
  data.frame(Method = methods_all[[m]],
             `CNN accuracy` = fmt(cnn$mean_accuracy, cnn$std_accuracy),
             `CNN macro F1` = fmt(cnn$mean_f1_macro, cnn$std_f1_macro),
             `ViT accuracy` = fmt(vit$mean_accuracy, vit$std_accuracy),
             `ViT macro F1` = fmt(vit$mean_f1_macro, vit$std_f1_macro),
             check.names = FALSE)
}))

write.csv(table_single, "table_single_methods.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(table_combined, "table_combined_methods.csv", row.names = FALSE, fileEncoding = "UTF-8")
write.csv(table_overall, "table_overall.csv", row.names = FALSE, fileEncoding = "UTF-8")
cat("Saved: table_single_methods.csv, table_combined_methods.csv, table_overall.csv\n")

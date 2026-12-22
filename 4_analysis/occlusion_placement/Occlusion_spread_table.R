####################################################################
# Table 8: mean within-image occlusion placement spread, by minority
# class and occlusion method (MLLM-placed vs random-placed), with an
# "All classes" row (mean over all images).
#
# Data: ../data/occlusion_spread_by_photo.csv, written by
# occlusion_box_placement_analysis.R (one row per source image and
# method).
#
# Output: occlusion_spread_table.csv (values rounded to 3 decimals).
#
# Run from 4_analysis/occlusion_placement/. R with dplyr.
####################################################################

library(dplyr)

DATA_PATH <- "../data/occlusion_spread_by_photo.csv"
df <- read.csv(DATA_PATH, stringsAsFactors = FALSE)

by_class <- df %>%
  group_by(class) %>%
  summarise(llm = mean(spread[method == "llm_placed"]),
            random = mean(spread[method == "random_placed"]),
            .groups = "drop") %>%
  arrange(class)

all_classes <- df %>%
  summarise(class = "All classes",
            llm = mean(spread[method == "llm_placed"]),
            random = mean(spread[method == "random_placed"]))

table8 <- bind_rows(by_class, all_classes)
names(table8) <- c("Class", "MLLM-placed: mean spread", "Random-placed: mean spread")
table8[, 2:3] <- lapply(table8[, 2:3], function(v) sprintf("%.3f", v))

print(as.data.frame(table8), row.names = FALSE)
write.csv(table8, "occlusion_spread_table.csv", row.names = FALSE)
cat("\nSaved: occlusion_spread_table.csv\n")

####################################################################
# Figure S1: difference in F1-score between each augmentation method
# and the baseline (method minus baseline), by minority class
# (columns) and architecture (rows: CNN, ViT).
#
# Bars show the 95% confidence interval of the mean paired
# difference across the 5 cross-validation folds (t distribution,
# 4 degrees of freedom, not adjusted for multiple comparisons; as in
# 4_analysis/statistics/ci_vs_baseline.R), the horizontal line in each
# bar shows the mean difference, and points show the individual
# folds. SBL is excluded (F1 = 1.000 for every method and fold).
#
# Data: ../data/per_fold_metrics.csv. Class illustrations are
# optional: set ICONS_DIR to a folder holding CET.png ... PLS.png
# (not included in this repository); they are skipped if missing.
#
# Run from 4_analysis/make_figures/. R (base graphics) and imager.
####################################################################

library(imager)

DATA_PATH <- "../data/per_fold_metrics.csv"
ICONS_DIR <- "path/to/Marine Species illustrations"   # optional
FONT <- "sans"

df <- read.csv(DATA_PATH, stringsAsFactors = FALSE)

CLASSES <- c("CET", "FAL", "LMA", "PLS")
ARCHS <- c(cnn = "CNN", vit = "ViT")
ARCH_COL <- c(cnn = "#B39684", vit = "#E6CDB4")   # brown and light brown
METHODS <- c(standard = "Standard",
             background = "Background",
             chatgpt_occlusions = "MLLM-placed\nocclusions",
             random_occlusions = "Random-placed\nocclusions",
             hybrid_chatgpt_occlusions = "Hybrid\n(MLLM-placed)",
             hybrid_random_occlusions = "Hybrid\n(random-placed)",
             super_hybrid_chatgpt_occlusions = "Super-hybrid\n(MLLM-placed)",
             super_hybrid_random_occlusions = "Super-hybrid\n(random-placed)")
YLIM <- c(-0.57, 0.52)

f1 <- function(a, m, cls) {
  d <- df[df$arch == a & df$method == m & df$class == cls, ]
  d$f1[order(d$fold)]
}

read_icon <- function(cls) {
  f <- file.path(ICONS_DIR, paste0(cls, ".png"))
  if (!file.exists(f)) return(NULL)
  a <- as.array(load.image(f))[, , 1, , drop = TRUE]   # x, y, channel
  a <- aperm(a, c(2, 1, 3))                            # y, x, channel
  if (dim(a)[3] == 4) {
    keep <- a[, , 4] > 0
    rows <- range(which(rowSums(keep) > 0))
    cols <- range(which(colSums(keep) > 0))
    a <- a[rows[1]:rows[2], cols[1]:cols[2], ]
  }
  a
}

draw_icon <- function(a, fx0, fy0, fx1, fy1) {
  if (is.null(a)) return(invisible())
  u <- par("usr"); pin <- par("pin")
  bw <- (fx1 - fx0) * pin[1]; bh <- (fy1 - fy0) * pin[2]
  asp <- dim(a)[1] / dim(a)[2]
  w <- min(bw, bh / asp); h <- w * asp
  x1 <- u[1] + fx1 * (u[2] - u[1]); y0 <- u[3] + fy0 * (u[4] - u[3])
  x0 <- x1 - w / pin[1] * (u[2] - u[1]); y1 <- y0 + h / pin[2] * (u[4] - u[3])
  rasterImage(a, x0, y0, x1, y1)
}

png("Figure_S1.png", width = 18, height = 9.6, units = "in", res = 300,
    family = FONT, pointsize = 13, type = "cairo")
layout(rbind(c(1, 1, 1, 1), 2:5, 6:9), heights = c(0.35, 4, 4.55))
par(mar = c(0, 0, 0, 0))
plot.new()
legend("center", horiz = TRUE, bty = "n", cex = 1.15, x.intersp = 0.6,
       text.width = c(0.08, 0.08, 0.1, 0.05),
       legend = c("CNN 95% CI", "ViT 95% CI", "Mean difference", "Fold"),
       fill = c(ARCH_COL, NA, NA), border = c("#8B6A55", "#CDB094", NA, NA),
       lty = c(NA, NA, 1, NA), lwd = c(NA, NA, 2.5, NA),
       pch = c(NA, NA, NA, 16), col = c(NA, NA, "#3A2410", "black"),
       merge = TRUE)

set.seed(3)
for (a in names(ARCHS)) {
  for (k in seq_along(CLASSES)) {
    cls <- CLASSES[k]
    bottom <- if (a == "vit") 6.2 else 1.0
    par(mar = c(bottom, if (k == 1) 5.6 else 2.2, 1.0, 0.8),
        mgp = c(3.2, 0.6, 0), tcl = -0.3, las = 1)
    plot.new()
    plot.window(xlim = c(0.4, length(METHODS) + 0.6), ylim = YLIM,
                xaxs = "i", yaxs = "i")
    abline(h = seq(-0.4, 0.4, 0.2), col = "#eeeeee", lwd = 1.3)
    abline(v = 4.5, col = "#cccccc", lwd = 1.3)
    abline(h = 0, col = "#555555", lwd = 1.3, lty = 2)
    base <- f1(a, "baseline", cls)
    for (j in seq_along(METHODS)) {
      d <- f1(a, names(METHODS)[j], cls) - base
      half <- qt(0.975, df = length(d) - 1) * sd(d) / sqrt(length(d))
      m <- mean(d)
      rect(j - 0.3, m - half, j + 0.3, m + half, col = ARCH_COL[[a]], border = NA)
      segments(j - 0.3, m, j + 0.3, m, col = "#3A2410", lwd = 2.5)
      points(j + runif(length(d), -0.15, 0.15), d, pch = 16, cex = 0.6)
    }
    axis(2, at = seq(-0.4, 0.4, 0.2), labels = if (k == 1)
         sprintf("%.1f", seq(-0.4, 0.4, 0.2)) else FALSE,
         lwd = 0, lwd.ticks = 1, cex.axis = 0.95)
    axis(1, at = seq_along(METHODS), labels = FALSE, lwd = 0, lwd.ticks = 1)
    if (a == "vit") {
      text(seq_along(METHODS) + 0.25, YLIM[1] - 0.06, unname(METHODS),
           srt = 40, adj = c(1, 1), xpd = NA, cex = 0.9)
    }
    box(bty = "l", lwd = 1.3)
    if (k == 1) mtext(paste0(ARCHS[[a]], "\nDifference in F1-score from baseline"),
                      side = 2, line = 3.0, las = 0, cex = 0.9)
    usr <- par("usr")
    text(usr[1] + 0.975 * (usr[2] - usr[1]), usr[3] + 0.03 * (usr[4] - usr[3]),
         cls, adj = c(1, 0), cex = 1.3)
    draw_icon(read_icon(cls), 0.55, 0.07, 0.83, 0.2)
  }
}
dev.off()
cat("Saved: Figure_S1.png\n")

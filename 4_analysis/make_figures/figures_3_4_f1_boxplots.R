####################################################################
# Figures 3 and 4: per-fold F1-score of the four minority classes
# (CET, FAL, LMA, PLS) by augmentation method and architecture.
#
#   Figure 3: baseline and the four single methods
#   Figure 4: baseline and the hybrid and super-hybrid methods
#
# Boxes show the median and interquartile range for the CNN (blue)
# and the ViT (orange); whiskers extend to the most extreme fold
# value within 1.5 times the interquartile range; points show the
# individual folds. SBL is omitted (F1 = 1.000 for every method).
#
# Data: ../data/per_fold_metrics.csv (one row per architecture,
# method, class and fold). Class illustrations are optional: set
# ICONS_DIR to a folder holding CET.png, FAL.png, LMA.png and PLS.png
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
ARCH_COL <- c(cnn = "#4C72B0", vit = "#DD8452")
ARCH_OFFSET <- c(cnn = -0.18, vit = 0.18)

METHODS <- list(
  "3" = c(baseline = "Baseline",
          standard = "Standard",
          background = "Background",
          chatgpt_occlusions = "MLLM-placed\nocclusions",
          random_occlusions = "Random-placed\nocclusions"),
  "4" = c(baseline = "Baseline",
          hybrid_chatgpt_occlusions = "Hybrid\n(MLLM-placed)",
          hybrid_random_occlusions = "Hybrid\n(random-placed)",
          super_hybrid_chatgpt_occlusions = "Super-hybrid\n(MLLM-placed)",
          super_hybrid_random_occlusions = "Super-hybrid\n(random-placed)")
)

# ---- Helpers ------------------------------------------------------

# Box, whiskers (1.5 x IQR), caps and median for one set of values
draw_box <- function(x, v, col, width = 0.36, cap = 0.09) {
  q <- quantile(v, c(0.25, 0.5, 0.75), type = 7, names = FALSE)
  iqr <- q[3] - q[1]
  lo <- min(v[v >= q[1] - 1.5 * iqr])
  hi <- max(v[v <= q[3] + 1.5 * iqr])
  segments(x, lo, x, q[1], col = "#333333", lwd = 1.7)
  segments(x, q[3], x, hi, col = "#333333", lwd = 1.7)
  segments(x - cap, c(lo, hi), x + cap, c(lo, hi), col = "#333333", lwd = 1.7)
  rect(x - width / 2, q[1], x + width / 2, q[3],
       col = adjustcolor(col, alpha.f = 0.5), border = "#555555", lwd = 1.3)
  segments(x - width / 2, q[2], x + width / 2, q[2], col = "#333333", lwd = 1.7)
}

# Read a class illustration with imager and return it as an
# RGBA array (rows = y, columns = x) cropped to its visible pixels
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

# Draw an icon inside a box given in fractions of the plot region,
# keeping its aspect ratio and anchoring it to the bottom-right
draw_icon <- function(a, fx0, fy0, fx1, fy1) {
  if (is.null(a)) return(invisible())
  u <- par("usr"); pin <- par("pin")
  bw <- (fx1 - fx0) * pin[1]; bh <- (fy1 - fy0) * pin[2]    # inches
  asp <- dim(a)[1] / dim(a)[2]
  w <- min(bw, bh / asp); h <- w * asp
  x1 <- u[1] + fx1 * (u[2] - u[1]); y0 <- u[3] + fy0 * (u[4] - u[3])
  x0 <- x1 - w / pin[1] * (u[2] - u[1]); y1 <- y0 + h / pin[2] * (u[4] - u[3])
  rasterImage(a, x0, y0, x1, y1)
}

# ---- Figure -------------------------------------------------------

make_figure <- function(fig) {
  M <- METHODS[[fig]]
  out <- paste0("Figure_", fig, ".png")
  png(out, width = 13.8, height = 9.6, units = "in", res = 300,
      family = FONT, pointsize = 13, type = "cairo")
  par(mfrow = c(2, 2), mar = c(3.6, 4.2, 1.0, 0.8), oma = c(0, 0, 0, 0),
      mgp = c(2.6, 0.6, 0), tcl = -0.3, las = 1)
  set.seed(3)
  for (k in seq_along(CLASSES)) {
    cls <- CLASSES[k]
    plot.new()
    plot.window(xlim = c(-0.55, length(M) - 0.45), ylim = c(-0.02, 1.08),
                xaxs = "i", yaxs = "i")
    abline(h = seq(0, 1, 0.2), col = "#e5e5e5", lwd = 1.3)
    for (j in seq_along(M)) {
      for (a in c("cnn", "vit")) {
        v <- df$f1[df$arch == a & df$method == names(M)[j] & df$class == cls]
        x <- (j - 1) + ARCH_OFFSET[[a]]
        draw_box(x, v, ARCH_COL[[a]])
        points(x + runif(length(v), -0.04, 0.04), v, pch = 21, cex = 1.05,
               bg = adjustcolor(ARCH_COL[[a]], alpha.f = 0.85),
               col = "white", lwd = 0.8)
      }
    }
    axis(2, at = seq(0, 1, 0.2), labels = sprintf("%.1f", seq(0, 1, 0.2)),
         lwd = 0, lwd.ticks = 1, cex.axis = 0.95)
    axis(1, at = seq_along(M) - 1, labels = FALSE, lwd = 0, lwd.ticks = 1)
    text(seq_along(M) - 1, par("usr")[3] - 0.045, unname(M), xpd = NA,
         adj = c(0.5, 1), cex = 0.85)
    box(bty = "l", lwd = 1.3)
    if (k %in% c(1, 3)) mtext("F1 score", side = 2, line = 2.8, las = 0)
    usr <- par("usr")
    text(usr[1] + 0.985 * (usr[2] - usr[1]), usr[3] + 0.03 * (usr[4] - usr[3]),
         cls, adj = c(1, 0), cex = 1.45)
    draw_icon(read_icon(cls), 0.60, 0.085, 0.90, 0.305)
    if (k == 1) legend("bottomleft", legend = c("CNN", "ViT"),
                       fill = adjustcolor(ARCH_COL, alpha.f = 0.5),
                       border = "#555555", bty = "n", cex = 1)
  }
  dev.off()
  cat("Saved:", out, "\n")
}

for (fig in c("3", "4")) make_figure(fig)

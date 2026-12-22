####################################################################
# Figure 5: within-image occlusion placement spread, by minority
# class and occlusion method (MLLM-placed vs random-placed).
#
# Within-image spread is the square root of the summed sample
# variances of the occluder centre coordinates (relative to the
# animal bounding box) across the ~10 augmented copies of each
# source image (see 4_analysis/occlusion_placement/). Boxes show the
# median and interquartile range; whiskers extend to the most extreme
# value within 1.5 times the interquartile range; points show the
# individual images. The dashed line marks the value expected under
# uniform random placement (about 0.25). Values above the plotted
# range are drawn as a triangle at the top with their value.
#
# Data: ../data/occlusion_spread_by_photo.csv. Class illustrations
# are optional: set ICONS_DIR to a folder holding CET.png ... SBL.png
# (not included in this repository); they are skipped if missing.
#
# Run from 4_analysis/make_figures/. R (base graphics) and imager.
####################################################################

library(imager)

DATA_PATH <- "../data/occlusion_spread_by_photo.csv"
ICONS_DIR <- "path/to/Marine Species illustrations"   # optional
FONT <- "sans"

df <- read.csv(DATA_PATH, stringsAsFactors = FALSE)

CLASSES <- c("CET", "FAL", "LMA", "PLS", "SBL")
METHOD_COL <- c(llm_placed = "#3F7A3F", random_placed = "#C44E52")
METHOD_LAB <- c(llm_placed = "MLLM-placed", random_placed = "Random-placed")
OFFSET <- c(llm_placed = -0.18, random_placed = 0.18)
YMAX <- 0.52

# ---- Helpers (as in figures_3_4_f1_boxplots.R) ---------------------

draw_box <- function(x, v, col, width = 0.30, cap = 0.08) {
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

# Draw an icon centred on x, below the axis, with a given width and
# maximum height in inches
draw_icon_below <- function(a, x, top_in, w_in, h_max_in) {
  if (is.null(a)) return(invisible())
  u <- par("usr"); pin <- par("pin")
  asp <- dim(a)[1] / dim(a)[2]
  w <- min(w_in, h_max_in / asp); h <- w * asp
  ux <- (u[2] - u[1]) / pin[1]; uy <- (u[4] - u[3]) / pin[2]
  y1 <- u[3] - top_in * uy
  rasterImage(a, x - w / 2 * ux, y1 - h * uy, x + w / 2 * ux, y1, xpd = NA)
}

# ---- Figure -------------------------------------------------------

png("Figure_5.png", width = 13.66, height = 6.89, units = "in", res = 300,
    family = FONT, pointsize = 13, type = "cairo")
par(mar = c(8.2, 5.2, 0.8, 0.6), mgp = c(3.4, 0.6, 0), tcl = -0.3, las = 1)
plot.new()
plot.window(xlim = c(-0.55, length(CLASSES) - 0.45), ylim = c(-0.03, 0.55),
            xaxs = "i", yaxs = "i")
abline(h = seq(0, 0.5, 0.1), col = "#e5e5e5", lwd = 1.3)
abline(h = 0.25, col = "#444444", lwd = 1.5, lty = 2)

set.seed(3)
for (i in seq_along(CLASSES)) {
  for (m in names(METHOD_COL)) {
    v <- df$spread[df$class == CLASSES[i] & df$method == m]
    x <- (i - 1) + OFFSET[[m]]
    draw_box(x, v, METHOD_COL[[m]])
    inside <- v <= YMAX
    points(x + runif(sum(inside), -0.06, 0.06), v[inside], pch = 21,
           cex = 0.95, bg = adjustcolor(METHOD_COL[[m]], alpha.f = 0.75),
           col = "white", lwd = 0.8)
    for (o in v[!inside]) {                       # off-scale values
      points(x, 0.537, pch = 17, cex = 1.4, col = METHOD_COL[[m]], xpd = NA)
      text(x + 0.05, 0.537, sprintf("%.2f", o), adj = c(0, 0.5), cex = 0.85,
           col = "#333333", xpd = NA)
    }
  }
}

axis(2, at = seq(0, 0.5, 0.1), labels = sprintf("%.1f", seq(0, 0.5, 0.1)),
     lwd = 0, lwd.ticks = 1)
axis(1, at = seq_along(CLASSES) - 1, labels = FALSE, lwd = 0, lwd.ticks = 1)
text(seq_along(CLASSES) - 1, par("usr")[3] - 0.022, CLASSES, xpd = NA,
     adj = c(0.5, 1))
box(bty = "l", lwd = 1.3)
mtext("Within-image spread\n(lower = more consistent placement)", side = 2,
      line = 2.6, las = 0)
for (i in seq_along(CLASSES)) {
  draw_icon_below(read_icon(CLASSES[i]), i - 1, top_in = 0.42, w_in = 1.5,
                  h_max_in = 0.75)
}
legend("topright", inset = c(0.01, 0.0),
       legend = c(METHOD_LAB, "Expected under random placement (\u2248 0.25)"),
       fill = c(adjustcolor(METHOD_COL, alpha.f = 0.5), NA),
       border = c("#555555", "#555555", NA),
       lty = c(NA, NA, 2), lwd = c(NA, NA, 1.5), col = c(NA, NA, "#444444"),
       merge = TRUE, bty = "n", cex = 1, y.intersp = 1.3)
dev.off()
cat("Saved: Figure_5.png\n")

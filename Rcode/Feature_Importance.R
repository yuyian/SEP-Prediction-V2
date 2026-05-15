# Feature importance for operational SEP prediction (Future_OSEP_label).
#
# Methods
# -------
# 1. Data: rolling 24 h windows from Data/rolling_combinded_seq_24hours.csv
#    (built by Data_Aggregation.R). Rows with current-window OSEP (OSEP_label == 1)
#    are dropped so the model targets future events only.
# 2. Preprocessing: drop all-NA columns; min-max scale each feature to [0, 1];
#    impute remaining NA with the column median after scaling.
# 3. Model: Random Forest (randomForest) with class-balanced bootstrap samples
#    (sampsize = min(n_pos, n_neg) per class), 1000 trees, stratified by label.
# 4. Importance: mean decrease in accuracy (MDA), type = 1, per fold.
# 5. Validation: repeated stratified 5-fold CV (caret::createMultiFolds, k = 5,
#    times = 5 -> 25 resamples). Summarize MDA across folds (mean, sd, median,
#    IQR, count of folds with positive importance).
# 6. Output: Data/Feature_imp2.csv (full ranking) and a boxplot grid for the
#    top 12 features by mean MDA.
#
# Requires: randomForest, caret, data.table, dplyr, ggplot2, tidyr, purrr, ggpubr

rm(list = ls())

library(randomForest)
library(caret)
library(data.table)
library(dplyr)
library(ggplot2)
library(tidyr)
library(purrr)
library(ggpubr)

REPO_ROOT <- normalizePath("~/pphd-files/SEP-Prediction-V2", mustWork = FALSE)
if (!dir.exists(file.path(REPO_ROOT, "Data"))) {
  stop("Repository root not found. Set REPO_ROOT to your SEP-Prediction-V2 clone.")
}
setwd(REPO_ROOT)

RNG_SEED <- 123L
CV_FOLDS <- 5L
CV_REPEATS <- 5L
RF_NTREES <- 1000L
TOP_N_TABLE <- 20L
TOP_N_PLOT <- 12L

set.seed(RNG_SEED)

INPUT_CSV <- "Data/rolling_combinded_seq_24hours.csv"
OUTPUT_CSV <- "Data/Feature_imp2.csv"

if (!file.exists(INPUT_CSV)) {
  stop("Missing ", INPUT_CSV, ". Run Rcode/Data_Aggregation.R first.", call. = FALSE)
}

rolling_combinded2 <- fread(file = INPUT_CSV)
rolling_combinded2 <- na.omit(rolling_combinded2)
rolling_combinded2 <- rolling_combinded2[rolling_combinded2$OSEP_label == 0, ]

label_col <- "Future_OSEP_label"

#' Min-max scale to [0, 1]; constant columns map to 1; optional floor eps.
scale_01_pos <- function(x, eps = 0) {
  x <- as.numeric(x)
  rng <- range(x[is.finite(x)], na.rm = TRUE)
  if (rng[1] == rng[2]) {
    out <- ifelse(is.na(x), NA, 1)
  } else {
    out <- (x - rng[1]) / (rng[2] - rng[1])
    out <- out * (1 - eps) + eps
  }
  out
}

# Feature columns: exclude window timestamps and label / future-summary fields.
pattern <- paste(c("window_", "_label", "Future_"), collapse = "|")
matching_names <- names(rolling_combinded2)[grep(pattern, names(rolling_combinded2))]
feature_cols <- setdiff(names(rolling_combinded2), matching_names)

for (fi in feature_cols) {
  ri <- as.numeric(rolling_combinded2[[fi]])
  if (length(ri[is.na(ri)]) == length(ri)) {
    feature_cols <- setdiff(feature_cols, fi)
  }
}

df_num <- data.frame(rolling_combinded2)[, feature_cols, drop = FALSE]
df_scaled <- data.frame(lapply(df_num, scale_01_pos))

for (fi in feature_cols) {
  med <- median(df_scaled[[fi]], na.rm = TRUE)
  if (!is.finite(med)) {
    med <- 0
  }
  df_scaled[[fi]][is.na(df_scaled[[fi]])] <- med
}

df_scaled[[label_col]] <- factor(rolling_combinded2[[label_col]], levels = c(0, 1))

message("Class balance (Future_OSEP_label): ", paste(names(table(df_scaled[[label_col]])), table(df_scaled[[label_col]]), sep = "=", collapse = ", "))
message("Features: ", length(feature_cols))

# Repeated stratified CV (5 folds x 5 repeats).
folds <- createMultiFolds(df_scaled[[label_col]], k = CV_FOLDS, times = CV_REPEATS)

#' Fit balanced RF on one fold and return MDA (mean decrease in accuracy).
get_fold_importance <- function(train_idx, dat, feature_cols, label_col) {
  tr <- dat[train_idx, , drop = FALSE]
  n_pos <- sum(tr[[label_col]] == 1)
  n_neg <- sum(tr[[label_col]] == 0)
  bag_n <- min(n_pos, n_neg)

  rf <- randomForest(
    x = tr[, feature_cols, drop = FALSE],
    y = tr[[label_col]],
    ntree = RF_NTREES,
    importance = TRUE,
    strata = tr[[label_col]],
    sampsize = c(bag_n, bag_n)
  )

  imp <- importance(rf, type = 1, scale = FALSE)
  data.frame(
    Feature = rownames(imp),
    Importance = imp[, 1],
    stringsAsFactors = FALSE
  )
}

imp_list <- lapply(
  folds,
  get_fold_importance,
  dat = df_scaled,
  feature_cols = feature_cols,
  label_col = label_col
)

imp_summary <- bind_rows(imp_list, .id = "Resample") %>%
  group_by(Feature) %>%
  summarise(
    mean_imp = mean(Importance, na.rm = TRUE),
    sd_imp = sd(Importance, na.rm = TRUE),
    median_imp = median(Importance, na.rm = TRUE),
    q25 = quantile(Importance, 0.25, na.rm = TRUE),
    q75 = quantile(Importance, 0.75, na.rm = TRUE),
    n_pos = sum(Importance > 0, na.rm = TRUE),
    .groups = "drop"
  ) %>%
  arrange(desc(mean_imp))

top_feats <- imp_summary %>% slice_head(n = TOP_N_TABLE)
print(top_feats)

dir.create("Data", showWarnings = FALSE, recursive = TRUE)
fwrite(imp_summary, file = OUTPUT_CSV)
message("Wrote feature importance table to ", OUTPUT_CSV)

# Boxplots: top features vs Future_OSEP_label
top_plot_feats <- imp_summary %>% slice_head(n = TOP_N_PLOT) %>% pull(Feature)

df_long <- melt(
  as.data.table(df_scaled[, c(label_col, top_plot_feats), with = FALSE]),
  id.vars = label_col,
  variable.name = "Feature",
  value.name = "Value"
)

ggarrange(
  plotlist = lapply(split(df_long, df_long$Feature), function(d) {
    ggplot(d, aes(x = .data[[label_col]], y = Value, fill = .data[[label_col]])) +
      geom_boxplot(outlier.shape = NA, alpha = 0.7) +
      geom_jitter(width = 0.15, alpha = 0.15, size = 0.6) +
      theme_bw() +
      theme(axis.text.x = element_text(angle = 45, hjust = 1)) +
      labs(title = unique(d$Feature), x = label_col, y = "Scaled value")
  }),
  ncol = 3,
  nrow = 4
)

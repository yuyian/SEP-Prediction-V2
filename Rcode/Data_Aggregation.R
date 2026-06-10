# Build 24-hour rolling-window feature table for model training.
# Input:  Data/All_features.RData (from All_features_RData.R)
# Output: Data/rolling_combinded_seq_24hours.csv
#
# Each row is one UTC day [window_begin, window_end):
#   - Past 24 h: min/max/mean of SHARP, flare, CME, proton flux, XRS, SEP labels
#   - Next 24 h: future SEP / proton / XRS summaries (prediction targets)

rm(list = ls())

library(lubridate)
library(readr)
library(data.table)

REPO_ROOT <- normalizePath("~/pphd-files/SEP-Prediction-V2", mustWork = FALSE)
if (!dir.exists(file.path(REPO_ROOT, "Features-1986-2025"))) {
  stop("Repository root not found. Set REPO_ROOT to your SEP-Prediction-V2 clone.")
}
setwd(REPO_ROOT)

RDATA_PATH <- "Data/All_features.RData"
if (!file.exists(RDATA_PATH)) {
  stop(
    "Missing ", RDATA_PATH, ". Run Rcode/All_features_RData.R first.",
    call. = FALSE
  )
}
load(file = RDATA_PATH)

#' Min, max, and mean for a numeric vector; NaN if empty or all NA.
safe_stats <- function(x, na.rm = TRUE) {
  if (length(x) == 0 || all(is.na(x)) || !is.numeric(x)) {
    return(list(min = NaN, max = NaN, avg = NaN))
  }
  list(
    min = ifelse(all(is.na(x)), NaN, min(x, na.rm = na.rm)),
    max = ifelse(all(is.na(x)), NaN, max(x, na.rm = na.rm)),
    avg = ifelse(all(is.na(x)), NaN, mean(x, na.rm = na.rm))
  )
}

#' Assign min/max/avg columns with a name prefix.
assign_stats <- function(Matched, prefix, x) {
  stats <- safe_stats(x)
  Matched[[paste0(prefix, "_min")]] <- stats$min
  Matched[[paste0(prefix, "_max")]] <- stats$max
  Matched[[paste0(prefix, "_avg")]] <- stats$avg
  Matched
}

#' Assign min/max/avg for each feature column in a feature list.
assign_feature_stats <- function(Matched, prefix, dt, feature_names) {
  for (ci in feature_names) {
    stats <- safe_stats(dt[[ci]])
    Matched[[paste0(prefix, ci, "_min")]] <- stats$min
    Matched[[paste0(prefix, ci, "_max")]] <- stats$max
    Matched[[paste0(prefix, ci, "_avg")]] <- stats$avg
  }
  Matched
}

#' Fill min/max/avg feature columns with a constant (or NA).
fill_feature_stats <- function(Matched, prefix, feature_names, value) {
  for (ci in feature_names) {
    Matched[[paste0(prefix, ci, "_min")]] <- value
    Matched[[paste0(prefix, ci, "_max")]] <- value
    Matched[[paste0(prefix, ci, "_avg")]] <- value
  }
  Matched
}

# --- GOES SEP event catalog --------------------------------------------------
SEP_CSV <- "GOES_integral_PRIMARY.1986-02-03.2025-09-10_sep_events.csv"
if (!file.exists(SEP_CSV)) {
  stop("Missing SEP catalog: ", SEP_CSV, call. = FALSE)
}

df_SEP <- read.csv(SEP_CSV, check.names = FALSE)
df_SEP[["Operational_start_time"]] <- as.POSIXct(
  df_SEP[[">10.0 MeV 10.0 pfu SEP Start Time"]],
  format = "%Y/%m/%d %H:%M",
  tz = "UTC"
)
df_SEP[["Operational_end_time"]] <- as.POSIXct(
  df_SEP[[">10.0 MeV 10.0 pfu SEP End Time"]],
  format = "%Y/%m/%d %H:%M",
  tz = "UTC"
)
df_SEP[["General_start_time"]] <- as.POSIXct(
  df_SEP[[">10.0 MeV 1e-06 pfu SEP Start Time"]],
  format = "%Y/%m/%d %H:%M",
  tz = "UTC"
)
df_SEP[["General_end_time"]] <- as.POSIXct(
  df_SEP[[">10.0 MeV 1e-06 pfu SEP End Time"]],
  format = "%Y/%m/%d %H:%M",
  tz = "UTC"
)
df_SEP[["period_start_time"]] <- as.POSIXct(
  df_SEP[["Time Period Start"]],
  format = "%Y/%m/%d %H:%M",
  tz = "UTC"
)
df_SEP[["period_end_time"]] <- as.POSIXct(
  df_SEP[["Time Period End"]],
  format = "%Y/%m/%d %H:%M",
  tz = "UTC"
)

OSEP_start_time <- df_SEP[["Operational_start_time"]]
OSEP_end_time <- df_SEP[["Operational_end_time"]]
GSEP_start_time <- df_SEP[["General_start_time"]]
GSEP_end_time <- df_SEP[["General_end_time"]]

# --- Rolling windows (24 h current + 24 h future) ----------------------------
WINDOW_HOURS <- 24L
range_start <- as.POSIXct("1986-02-03 00:00:00", tz = "UTC")
range_end <- as.POSIXct("2025-09-09 23:59:00", tz = "UTC")

window_start <- seq(from = range_start, to = range_end, by ="1 hours") # by = paste(WINDOW_HOURS, "hours"))
window_start <- as.POSIXct(window_start, format = "%Y/%m/%d %H:%M:%S", tz = "UTC")

Time_SMHARP <- All_features$SMHARP$T_REC_posix
Time_Flare <- All_features$Flare$peak_time_posix
Time_CDAWDONKICME <- All_features$CDAWDONKICME$cme_time_posix
Time_CDAWCME <- All_features$CDAWCME$cme_time_posix
Time_ProtonFlux <- All_features$ProtonFlux$time_posix
Time_XRS <- All_features$XRS$time_posix

# Default log10 flare strength when no flares in the window (1e-10 W/m^2).
FLARE_LOG_STRENGTH_EMPTY <- log10(1e-10)


message(
  "Aggregating ", length(window_start), " windows (",
  WINDOW_HOURS, " h + ", WINDOW_HOURS, " h future) ..."
)

rolling_combinded <- vector("list", length(window_start))
list_i <- 1L

for (start in window_start) {
  start <- as.POSIXct(start, format = "%Y/%m/%d %H:%M:%S", tz = "UTC")
  end <- start + hours(WINDOW_HOURS)
  future_start <- end
  future_end <- future_start + hours(WINDOW_HOURS)

  OSEP <- df_SEP[which(OSEP_start_time < end & OSEP_end_time >= start), ]
  GSEP <- df_SEP[which(GSEP_start_time < end & GSEP_end_time >= start), ]
  future_OSEP <- df_SEP[which(OSEP_start_time < future_end & OSEP_end_time >= future_start), ]
  future_GSEP <- df_SEP[which(GSEP_start_time < future_end & GSEP_end_time >= future_start), ]

  SMHARP <- All_features$SMHARP[which(Time_SMHARP >= start & Time_SMHARP < end), ]
  flare_win <- All_features$Flare[which(Time_Flare >= start & Time_Flare < end), ]
  future_flare <- All_features$Flare[which(Time_Flare >= future_start & Time_Flare < future_end), ]

  cdaw_donki <- All_features$CDAWDONKICME[which(Time_CDAWDONKICME >= start & Time_CDAWDONKICME < end), ]
  future_cdaw_donki <- All_features$CDAWDONKICME[
    which(Time_CDAWDONKICME >= future_start & Time_CDAWDONKICME < future_end),
  ]

  cdaw_cme <- All_features$CDAWCME[which(Time_CDAWCME >= start & Time_CDAWCME < end), ]
  future_cdaw_cme <- All_features$CDAWCME[
    which(Time_CDAWCME >= future_start & Time_CDAWCME < future_end),
  ]

  proton_win <- All_features$ProtonFlux[which(Time_ProtonFlux >= start & Time_ProtonFlux < end), ]
  future_proton <- All_features$ProtonFlux[
    which(Time_ProtonFlux >= future_start & Time_ProtonFlux < future_end),
  ]

  xrs_win <- All_features$XRS[which(Time_XRS >= start & Time_XRS < end), ]
  future_xrs <- All_features$XRS[which(Time_XRS >= future_start & Time_XRS < future_end), ]

  Matched <- list(
    window_begin = start,
    window_end = end
  )

  Matched[["OSEP_label"]] <- as.integer(nrow(OSEP) > 0)
  Matched[["GSEP_label"]] <- as.integer(nrow(GSEP) > 0)

  # SHARP (all active regions in window)
  if (nrow(SMHARP) > 0) {
    Matched[["SHARP_label"]] <- 1L
    Matched[["SHARP_From_SMARP_label"]] <- as.integer(sum(SMHARP$From_SMARP) > 0)
    Matched <- assign_feature_stats(
      Matched, "SHARP_", SMHARP, All_features$features_SHARP
    )
  } else {
    Matched[["SHARP_label"]] <- 0L
    Matched[["SHARP_From_SMARP_label"]] <- 0L
    Matched <- fill_feature_stats(Matched, "SHARP_", All_features$features_SHARP, NA)
  }

  # SHARP at NOAA ARs that flared in the same window
  flare_ar <- unique(flare_win$ar_noaanum)
  smharp_ar <- SMHARP[which(SMHARP$NOAA_AR %in% flare_ar), ]

  if (nrow(smharp_ar) > 0) {
    Matched[["SHARP_AR_label"]] <- 1L
    Matched[["SHARP_AR_From_SMARP_label"]] <- as.integer(sum(smharp_ar$From_SMARP) > 0)
    Matched <- assign_feature_stats(
      Matched, "SHARP_AR_", smharp_ar, All_features$features_SHARP
    )
  } else {
    Matched[["SHARP_AR_label"]] <- 0L
    Matched[["SHARP_AR_From_SMARP_label"]] <- 0L
    Matched <- fill_feature_stats(Matched, "SHARP_AR_", All_features$features_SHARP, NA)
  }

  # Flares
  if (nrow(flare_win) > 0) {
    Matched[["Flare_label"]] <- 1L
    Matched[["Flare_num"]] <- nrow(flare_win)
    Matched <- assign_feature_stats(
      Matched, "Flare_", flare_win, All_features$features_Flare
    )
  } else {
    Matched[["Flare_label"]] <- 0L
    Matched[["Flare_num"]] <- 0L
    Matched[["Flare_Duration_min"]] <- 0
    Matched[["Flare_Duration_max"]] <- 0
    Matched[["Flare_Duration_avg"]] <- 0
    Matched[["Flare_RisenTime_min"]] <- 0
    Matched[["Flare_RisenTime_max"]] <- 0
    Matched[["Flare_RisenTime_avg"]] <- 0
    Matched[["Flare_log_Strength_min"]] <- FLARE_LOG_STRENGTH_EMPTY
    Matched[["Flare_log_Strength_max"]] <- FLARE_LOG_STRENGTH_EMPTY
    Matched[["Flare_log_Strength_avg"]] <- FLARE_LOG_STRENGTH_EMPTY
  }

  # DONKI / fused CME catalog
  if (nrow(cdaw_donki) > 0) {
    Matched[["DONKICME_label"]] <- 1L
    Matched[["DONKICME_num"]] <- nrow(cdaw_donki)
    Matched[["DONKICME_From_CDAW_label"]] <- as.integer(sum(cdaw_donki$From_CDAW) > 0)
    Matched <- assign_feature_stats(
      Matched, "DONKICME_", cdaw_donki, All_features$features_DONKICME
    )
  } else {
    Matched[["DONKICME_label"]] <- 0L
    Matched[["DONKICME_num"]] <- 0L
    Matched[["DONKICME_From_CDAW_label"]] <- 0L
    Matched <- fill_feature_stats(Matched, "DONKICME_", All_features$features_DONKICME, 0)
  }

  # CDAW CME catalog
  if (nrow(cdaw_cme) > 0) {
    Matched[["CDAWCME_label"]] <- 1L
    Matched[["CDAWCME_num"]] <- nrow(cdaw_cme)
    Matched <- assign_feature_stats(
      Matched, "CDAWCME_", cdaw_cme, All_features$features_CDAWCME
    )
  } else {
    Matched[["CDAWCME_label"]] <- 0L
    Matched[["CDAWCME_num"]] <- 0L
    Matched <- fill_feature_stats(Matched, "CDAWCME_", All_features$features_CDAWCME, 0)
  }

  # GOES proton flux (current window)
  if (nrow(proton_win) > 0) {
    Matched[["ProtonFlux_label"]] <- 1L
    Matched <- assign_stats(Matched, "ProtonFlux", proton_win$ProtonFlux)
  } else {
    Matched[["ProtonFlux_label"]] <- 0L
    Matched <- assign_stats(Matched, "ProtonFlux", 0)
  }

  # GOES XRS (current window)
  if (nrow(xrs_win) > 0) {
    Matched[["XRS_label"]] <- 1L
    Matched <- assign_stats(Matched, "XRSB", xrs_win$xrsb)
  } else {
    Matched[["XRS_label"]] <- 0L
    Matched <- assign_stats(Matched, "XRSB", 0)
  }

  # Future 24 h labels and summaries (prediction horizon)
  Matched[["Future_OSEP_label"]] <- as.integer(nrow(future_OSEP) > 0)
  Matched[["Future_GSEP_label"]] <- as.integer(nrow(future_GSEP) > 0)
  Matched[["Future_Flare_num"]] <- nrow(future_flare)
  Matched[["Future_DONKICME_num"]] <- nrow(future_cdaw_donki)
  Matched[["Future_CDAWCME_num"]] <- nrow(future_cdaw_cme)
  
  if(nrow(future_cdaw_donki)>0){
    Matched[["Future_DONKICME_speed_km_s_max"]]=max(future_cdaw_donki$speed_km_s)
    Matched[["Future_log_DONKICME_speed_km_s_max"]]=log10(max(future_cdaw_donki$speed_km_s)+10^-4)
    
  }else{ 
    Matched[["Future_DONKICME_speed_km_s_max"]]=0
    Matched[["Future_log_DONKICME_speed_km_s_max"]]=log10(10^-4)
    }
  
  if (nrow(future_proton) > 0) {
    Matched[["Future_ProtonFlux_max"]] <- max(future_proton$ProtonFlux)
    Matched[["Future_log_ProtonFlux_max"]] <- log10(max(future_proton$ProtonFlux))
  } else {
    Matched[["Future_ProtonFlux_max"]] <- NA
    Matched[["Future_log_ProtonFlux_max"]] <- NA
  }

  if (nrow(future_xrs) > 0) {
    Matched[["Future_XRSB_max"]] <- max(future_xrs$xrsb)
    Matched[["Future_log_XRSB_max"]] <- log10(max(future_xrs$xrsb))
  } else {
    Matched[["Future_XRSB_max"]] <- NA
    Matched[["Future_log_XRSB_max"]] <- NA
  }

  rolling_combinded[[list_i]] <- as.data.table(Matched)
  list_i <- list_i + 1L
}

rolling_combinded2 <- data.frame(rbindlist(rolling_combinded, fill = TRUE))
rolling_combinded2$window_begin <- as.POSIXct(
  rolling_combinded2$window_begin,
  format = "%Y/%m/%d %H:%M:%S",
  tz = "UTC"
)
rolling_combinded2$window_end <- as.POSIXct(
  rolling_combinded2$window_end,
  format = "%Y/%m/%d %H:%M:%S",
  tz = "UTC"
)

OUT_CSV <- "Data/rolling_combinded_seq_1hours.csv"
dir.create("Data", showWarnings = FALSE, recursive = TRUE)
write.csv(rolling_combinded2, file = OUT_CSV, row.names = FALSE)

message("Wrote ", nrow(rolling_combinded2), " rows to ", OUT_CSV)
message("Future_OSEP_label counts:")
print(table(factor(rolling_combinded2$Future_OSEP_label)))

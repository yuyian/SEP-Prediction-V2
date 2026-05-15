# Build All_features.RData from raw feature tables under Features-1986-2025/.
# Run from the repository root or set REPO_ROOT below.

rm(list = ls())

library(lubridate)
library(readr)
library(data.table)

REPO_ROOT <- normalizePath("~/pphd-files/SEP-Prediction-V2", mustWork = FALSE)
if (!dir.exists(file.path(REPO_ROOT, "Features-1986-2025"))) {
  stop("Repository root not found. Set REPO_ROOT to your SEP-Prediction-V2 clone.")
}
setwd(REPO_ROOT)

# --- SHARP / SMARP -----------------------------------------------------------
SMHARP <- fread("Features-1986-2025/SMHARP.csv")
SMHARP$T_REC_posix <- as.POSIXct(
  SMHARP$T_REC_posix,
  format = "%Y.%m.%d_%H:%M:%S",
  tz = "UTC"
)
features_SHARP <- setdiff(
  names(SMHARP),
  c("ARPNUM", "NOAA_AR", "T_REC_posix", "From_SMARP")
)
for (feat in features_SHARP) {
  SMHARP[[feat]] <- as.numeric(SMHARP[[feat]])
}

# --- Flares ------------------------------------------------------------------
Flare <- fread("Features-1986-2025/flare_raw.csv")
Flare$start_time_posix <- as.POSIXct(Flare$start_time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
Flare$end_time_posix <- as.POSIXct(Flare$end_time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
Flare$peak_time_posix <- as.POSIXct(Flare$peak_time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
features_Flare <- c("Duration", "RisenTime", "log_Strength")

#' Map GOES flare class labels (e.g. M5.2, SF) to flux (W/m^2).
label_to_Flux <- function(x) {
  # Normalize: comma to dot, strip non-alphanumeric, uppercase; SF maps to C class.
  x_clean <- toupper(gsub("[^ABCMXSF0-9]", "", gsub(",", ".", x)))
  x_clean <- ifelse(x_clean == "SF", "C", x_clean)

  m <- regexec("^([ABCMX])([0-9.]*)$", x_clean)
  parts <- regmatches(x_clean, m)

  sapply(seq_along(x), function(i) {
    p <- parts[[i]]
    if (length(p) != 3) {
      return(NA_real_)
    }

    class <- p[2]
    mag_str <- p[3]

    if (mag_str == "") {
      mag <- 1.0
    } else {
      mag <- as.numeric(mag_str)
      if (is.na(mag) || mag <= 0) {
        mag <- 1.0
      }
    }

    base <- switch(
      class,
      "A" = 1e-8,
      "B" = 1e-7,
      "C" = 1e-6,
      "M" = 1e-5,
      "X" = 1e-4,
      NA_real_
    )

    mag * ifelse(is.na(base), NA_real_, base)
  })
}

#' Derive flare duration, rise time, and log10 peak flux; fix inconsistent timestamps.
Flare_feature_extraction <- function(FlareDataFrame) {
  start_time_posix <- as.POSIXct(FlareDataFrame$start_time_posix, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
  peak_time_posix <- as.POSIXct(FlareDataFrame$peak_time_posix, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
  end_time_posix <- as.POSIXct(FlareDataFrame$end_time_posix, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")

  # Peak after end: swap peak and end.
  swap_idx <- which(peak_time_posix > end_time_posix)
  if (length(swap_idx) > 0) {
    temp <- peak_time_posix[swap_idx]
    peak_time_posix[swap_idx] <- end_time_posix[swap_idx]
    end_time_posix[swap_idx] <- temp
  }

  # Peak before start: set peak to midnight on the end date (legacy rule).
  fix_idx <- which(peak_time_posix < start_time_posix)
  if (length(fix_idx) > 0) {
    temp <- end_time_posix[fix_idx]
    temp <- as.POSIXct(
      paste0(
        year(temp), "-", sprintf("%02d", month(temp)), "-", sprintf("%02d", day(temp)),
        " 00:00:00"
      ),
      format = "%Y-%m-%d %H:%M:%S",
      tz = "UTC"
    )
    peak_time_posix[fix_idx] <- temp
  }

  bad <- which(peak_time_posix < start_time_posix | peak_time_posix > end_time_posix)
  if (length(bad) > 0) {
    message("Flares with inconsistent peak time after repair: ", length(bad))
    print(FlareDataFrame[bad, ])
  }

  FlareDataFrame$Duration <- as.numeric(end_time_posix - start_time_posix, units = "mins")
  FlareDataFrame$RisenTime <- as.numeric(peak_time_posix - start_time_posix, units = "mins")
  FlareDataFrame$Strength <- label_to_Flux(FlareDataFrame$label)
  FlareDataFrame$log_Strength <- log10(FlareDataFrame$Strength)
  FlareDataFrame
}

FlareData <- Flare_feature_extraction(Flare)

# --- CME catalogs (DONKI merge and CDAW) -------------------------------------
CDAWDONKICME <- fread("Features-1986-2025/CDAWDONKI_CME.csv")
CDAWDONKICME$cme_time_posix <- as.POSIXct(
  CDAWDONKICME$cme_time_posix,
  format = "%Y-%m-%d %H:%M:%S",
  tz = "UTC"
)
features_DONKICME <- setdiff(names(CDAWDONKICME), c("cme_time_posix", "From_CDAW"))

CDAWCME <- fread("Features-1986-2025/CDAW_CME.csv")
CDAWCME$cme_time_posix <- as.POSIXct(
  CDAWCME$cme_time_posix,
  format = "%Y-%m-%d %H:%M:%S",
  tz = "UTC"
)
features_CDAWCME <- setdiff(names(CDAWCME), c("cme_time_posix"))

# --- GOES proton flux and XRS ------------------------------------------------
ProtonFlux <- fread("Features-1986-2025/GOESHAPI_ProtonFlux.csv")
ProtonFlux$time_posix <- as.POSIXct(ProtonFlux$time_posix, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")

XRS <- fread("Features-1986-2025/GOES-XRS/Merged_XRays.csv")
XRS$time_posix <- as.POSIXct(XRS$time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")

# --- Save --------------------------------------------------------------------
All_features <- list(
  SMHARP = SMHARP,
  features_SHARP = features_SHARP,
  Flare = FlareData,
  features_Flare = features_Flare,
  CDAWDONKICME = CDAWDONKICME,
  features_DONKICME = features_DONKICME,
  CDAWCME = CDAWCME,
  features_CDAWCME = features_CDAWCME,
  ProtonFlux = ProtonFlux,
  XRS = XRS
)

dir.create("Data", showWarnings = FALSE, recursive = TRUE)
save(All_features, file = "Data/All_features.RData")
message("Saved Data/All_features.RData")

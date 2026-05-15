# =============================================================================
# XRay-rsb_Impute.R
# Resample raw GOES XRS 0.1–0.8 nm (xrsb) flux to a regular 5-minute grid.
#
# Input:  Features-1986-2025/goes_xrs_raw.csv
# Output: Features-1986-2025/XRS.csv
# =============================================================================

rm(list=ls())
library(lubridate)
library(readr)
library(data.table)
library(imputeTS)
setwd("~/pphd-files/SEP-Prediction-V2/")

XRS_raw=fread("Features-1986-2025/goes_xrs_raw.csv")
summary(XRS_raw$time)

# --- Aggregate sub-5-min samples to 5-min means via POSIX epoch binning ---
tt <- as.numeric(XRS_raw$time)
x  <- XRS_raw$xrsb
ok <- !is.na(tt) & !is.na(x)

grp <- tt[ok] %/% 300

sum_x <- rowsum(x[ok], grp, reorder = FALSE)
n_x   <- rowsum(rep(1, length(grp)), grp, reorder = FALSE)

XRS_mean <- data.frame(
  time = as.POSIXct(as.numeric(rownames(sum_x)) * 300,
                    origin = "1970-01-01", tz = "UTC"),
  xrsb = as.numeric(sum_x[, 1] / n_x[, 1])
)

# Full 5-min timeline from first to last observation
XRSB_time <- data.frame(
  time = seq(
    from = as.POSIXct(floor(min(tt, na.rm = TRUE) / 300) * 300,
                      origin = "1970-01-01", tz = "UTC"),
    to   = as.POSIXct(floor(max(tt, na.rm = TRUE) / 300) * 300,
                      origin = "1970-01-01", tz = "UTC"),
    by   = "5 min"
  )
)

XRS_Re <- merge(XRSB_time, XRS_mean, by = "time", all.x = TRUE)
summary(XRS_Re)
fwrite(XRS_Re, file = "Features-1986-2025/XRS.csv")

head(XRS_Re)
which(is.na(XRS_Re$xrsb))

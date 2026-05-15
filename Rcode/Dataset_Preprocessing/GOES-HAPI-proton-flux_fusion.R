# =============================================================================
# GOES-HAPI-proton-flux_fusion.R
# Fill gaps in merged GOES >10 MeV proton flux using HAPI archive values.
#
# Inputs:
#   Features-1986-2025/goes_10mev_flux_raw.csv          — HAPI GOES flux
#   Features-1986-2025/GOES-ProtonFlux-Kathryn/Merged_ProtonFlux10.csv
#
# Output:
#   Features-1986-2025/GOESHAPI_ProtonFlux.csv
# =============================================================================

rm(list=ls())
library(lubridate)
library(readr)
library(data.table)
library(imputeTS)
setwd("~/pphd-files/SEP-Prediction-V2/")

# --- HAPI flux: clean negatives and linearly interpolate ---
hapi_raw=fread("Features-1986-2025/goes_10mev_flux_raw.csv")
hapi_raw$time_posix=as.POSIXct(hapi_raw$time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
hapi_raw$flux[which(hapi_raw$flux <0)]=NA
summary(hapi_raw)
hapi_raw$flux_impute=na_interpolation(hapi_raw$flux,option="linear")
summary(hapi_raw$flux_impute)

# --- GOES merged flux: replace NA rows with HAPI imputed values in same time window ---
GOES_raw=fread("Features-1986-2025/GOES-ProtonFlux-Kathryn/Merged_ProtonFlux10.csv")
summary(GOES_raw)
NA_indices=which(is.na(GOES_raw$ProtonFlux))
GOES_raw_NA=GOES_raw[NA_indices,]
hapi_raw_impute=hapi_raw[which(hapi_raw$time_posix >= min(GOES_raw_NA$time_posix) &
                         hapi_raw$time_posix <= max(GOES_raw_NA$time_posix)),]
GOES_raw[NA_indices,"ProtonFlux"]=hapi_raw_impute$flux_impute

summary(GOES_raw)
fwrite(GOES_raw, file = "Features-1986-2025/GOESHAPI_ProtonFlux.csv")

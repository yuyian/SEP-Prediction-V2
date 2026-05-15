rm(list=ls())
library(lubridate)
library(readr)
library(data.table)
library(imputeTS)
setwd("~/pphd-files/Enhanced SEP/")
hapi_raw=fread("Features-1986-2025/goes_10mev_flux_raw.csv")
hapi_raw$time_posix=as.POSIXct(hapi_raw$time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
hapi_raw$flux[which(hapi_raw$flux <0)]=NA
summary(hapi_raw)
hapi_raw$flux_impute=na_interpolation(hapi_raw$flux,option="linear")
summary(hapi_raw$flux_impute)


GOES_raw=fread("Features-1986-2025/GOES-ProtonFlux-Kathryn/Merged_ProtonFlux10.csv")
summary(GOES_raw)
NA_indices=which(is.na(GOES_raw$ProtonFlux))
GOES_raw_NA=GOES_raw[NA_indices,]
hapi_raw_impute=hapi_raw[which(hapi_raw$time_posix >= min(GOES_raw_NA$time_posix) &
                         hapi_raw$time_posix <= max(GOES_raw_NA$time_posix)),]
GOES_raw[NA_indices,"ProtonFlux"]=hapi_raw_impute$flux_impute

summary(GOES_raw)
fwrite(GOES_raw, file = "Features-1986-2025/GOESHAPI_ProtonFlux.csv")

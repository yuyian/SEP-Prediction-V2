# =============================================================================
# OMNI-HAPI-proton-flux_fusion.R
# Extend GOES HAPI >10 MeV flux backward using OMNI 5-min flux via linear model.
#
# Inputs:
#   Features-1986-2025/goes_10mev_flux_raw.csv
#   Features-1986-2025/omni_gt10_flux_5min_raw.csv
#
# Output:
#   Features-1986-2025/OMNIHAPI_ProtonFlux.csv
# =============================================================================

rm(list=ls())
library(lubridate)
library(readr)
library(data.table)
library(imputeTS)
setwd("~/pphd-files/SEP-Prediction-V2/")

# --- HAPI (GOES) flux preprocessing ---
hapi_raw=fread("Features-1986-2025/goes_10mev_flux_raw.csv")
hapi_raw$time_posix=as.POSIXct(hapi_raw$time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
hapi_raw$flux[which(hapi_raw$flux <0)]=NA
summary(hapi_raw$flux)
hapi_raw$flux_impute=na_interpolation(hapi_raw$flux,option="linear")
summary(hapi_raw$flux_impute)

# --- OMNI flux preprocessing (fill values >= 99999 treated as missing) ---
omni_raw=fread("Features-1986-2025/omni_gt10_flux_5min_raw.csv")
omni_raw$time_posix=as.POSIXct(omni_raw$time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
summary(omni_raw$time_posix)
omni_raw$flux[which(omni_raw$flux >=99999)]=NA
summary(omni_raw$flux)
omni_raw$flux_impute=na_interpolation(omni_raw$flux,option="linear")
summary(omni_raw$flux_impute)

###-----------------------------------------------------------------------------
### Align to overlapping 5-min grid between HAPI and OMNI
###-----------------------------------------------------------------------------
time_start=max(min(hapi_raw$time_posix),min(omni_raw$time_posix))
time_end=min(max(hapi_raw$time_posix),max(omni_raw$time_posix))

hapi_lap=hapi_raw[which(hapi_raw$time_posix >=time_start & hapi_raw$time_posix <= time_end),]
omni_lap=omni_raw[which(omni_raw$time_posix >=time_start & omni_raw$time_posix <= time_end),]
omni_unlap=omni_raw[which(omni_raw$time_posix < time_start),]

# Diagnostic: log-flux comparison on a sample window
library(scales)
hapi_feat=log(hapi_lap$flux_impute+1)
omni_feat=log(omni_lap$flux_impute+1)
ylim_upper=max(hapi_feat,omni_feat)
ylim_lower=min(hapi_feat,omni_feat)
plot(hapi_lap$time_posix[10000:15000], hapi_feat[10000:15000],
     ylim=c(ylim_lower,ylim_upper),type="l",main="log( Proton Flux > 10 MeV +1)",xlab="time",ylab="")
lines(omni_lap$time_posix[10000:15000],omni_feat[10000:15000],type="l",col=alpha("red", 0.4))
legend("topright",  legend = c("hapi", "omni"), col = c("black", alpha("red", 0.4)),  
       lty = c(1, 1), cex = 0.8)  

# Build 5-min merged table for overlap; separate table for pre-HAPI OMNI-only era
Merged_time=as.POSIXct(seq(time_start,time_end,by="5 mins"), format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
Merged_Flux=data.frame(matrix(NA,nrow=length(Merged_time),ncol=3))

Pred_time=as.POSIXct(seq(min(omni_unlap$time_posix),
                         max(omni_unlap$time_posix), by="5 mins"), format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
Pred_Flux=data.frame(matrix(NA,nrow=length(Pred_time),ncol=3))

names(Merged_Flux)=names(Pred_Flux)=c('time_posix','hapi_flux','omni_flux')
Merged_Flux$time_posix=Merged_time
Pred_Flux$time_posix=Pred_time
Merged_Flux$hapi_flux[which(Merged_time %in% hapi_lap$time_posix)]=
  hapi_lap$flux_impute[which(hapi_lap$time %in% Merged_time )]
Merged_Flux$omni_flux[which(Merged_time %in% omni_lap$time_posix)]=
  omni_lap$flux_impute[which(omni_lap$time %in% Merged_time )]
Pred_Flux$omni_flux[which(Pred_time %in% omni_unlap$time_posix)]=
  omni_unlap$flux_impute[which(omni_unlap$time_posix %in% Pred_time )]
summary(Merged_Flux)
summary(Pred_Flux)
Merged_Flux2=na.omit(Merged_Flux)

# --- Fit OMNI -> HAPI mapping on overlap; predict pre-HAPI and gap-fill HAPI ---
LM=lm(hapi_flux ~ omni_flux, data = Merged_Flux2)
summary(LM)
fit = predict(LM)
cor(fit,Merged_Flux2$hapi_flux)
library(Metrics)
rmse(fit,Merged_Flux2$hapi_flux)
cor(Merged_Flux2$omni_flux, Merged_Flux2$hapi_flux)
rmse(Merged_Flux2$omni_flux,Merged_Flux2$hapi_flux)

Pred=predict(LM,newdata=data.frame(omni_flux=Pred_Flux$omni_flux))
Pred_Flux$hapi_flux=Pred
Pred_Flux$HAPI_from_OMNI=1

Merged_Flux$HAPI_from_OMNI=0; Merged_Flux$HAPI_from_OMNI[is.na(Merged_Flux$hapi_flux)]=1
Pred2=predict(LM,newdata=data.frame(omni_flux=Merged_Flux$omni_flux[is.na(Merged_Flux$hapi_flux)]))
Merged_Flux$hapi_flux[which(is.na(Merged_Flux$hapi_flux))]=Pred2

OMNIHAPI_ProtonFlux=rbind(Pred_Flux,Merged_Flux)

summary(OMNIHAPI_ProtonFlux)
fwrite(OMNIHAPI_ProtonFlux, file = "Features-1986-2025/OMNIHAPI_ProtonFlux.csv")

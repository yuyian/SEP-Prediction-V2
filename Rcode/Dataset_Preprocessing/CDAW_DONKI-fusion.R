# =============================================================================
# CDAW_DONKI-fusion.R
# Fuse NASA DONKI and CDAW CME catalogues into a single feature table.
#
# Inputs:
#   Features-1986-2025/donki_cme_raw.csv
#   Features-1986-2025/cdaw_cme_raw.csv
#
# Outputs:
#   Features-1986-2025/CDAWDONKI_CME.csv  — merged DONKI + CDAW-derived features
#   Features-1986-2025/CDAW_CME.csv        — CDAW-only subset for reference
# =============================================================================

rm(list=ls())
library(lubridate)
library(readr)
library(data.table)
setwd("~/pphd-files/SEP-Prediction-V2/")

# --- Load raw catalogues and parse event times (UTC) ---
DONKICME_raw=fread("Features-1986-2025/donki_cme_raw.csv")
DONKICME_raw$cme_time_posix=as.POSIXct(DONKICME_raw$startTime,format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
summary(DONKICME_raw$cme_time_posix)

CDAWCME_raw=fread("Features-1986-2025/cdaw_cme_raw.csv")
CDAWCME_raw$cme_time_posix=as.POSIXct(CDAWCME_raw$cme_time,format = "%Y-%m-%d %H:%M:%S", tz = "UTC")
summary(CDAWCME_raw$cme_time_posix)

# Drop CDAW events flagged as poor quality in the notes field
poor_indices=grep("Poor",CDAWCME_raw$notes, ignore.case = TRUE)
CDAWCME_raw=CDAWCME_raw[-poor_indices,]

# --- Feature columns used from each catalogue ---
DONKI_features=c("lat_deg","lon_deg","halfAngle_deg","speed_km_s")
summary(DONKICME_raw[, ..DONKI_features])
DONKICME_raw$speed_km_s[which(DONKICME_raw$speed_km_s==0)]=NA

CDAW_features=c("central_pa_deg","width_deg","linear_speed_km_s","energy_erg")
summary(CDAWCME_raw[, ..CDAW_features])
CDAWCME_raw$linear_speed_km_s[which(CDAWCME_raw$linear_speed_km_s==0)]=NA
CDAWCME_raw$energy_erg[which(CDAWCME_raw$energy_erg==0)]=NA

###-----------------------------------------------------------------------------
### kNN imputation for missing CME parameters
###-----------------------------------------------------------------------------
library(VIM)
DONKICME_impute = kNN( DONKICME_raw, variable = DONKI_features,
                       k = 5,
                       imp_var = FALSE )

CDAWCME_impute = kNN( CDAWCME_raw, variable = CDAW_features, k = 5, imp_var = FALSE)
summary(DONKICME_impute[, ..DONKI_features])
summary( CDAWCME_impute[, ..CDAW_features])

# Keep imputed features plus event time; harmonise CDAW speed column name
cols_to_keep = c(DONKI_features, "cme_time_posix")
DONKICME_chose = DONKICME_impute[, ..cols_to_keep]
names(DONKICME_chose)
cols_to_keep = c(CDAW_features, "cme_time_posix")
CDAWCME_chose=CDAWCME_impute[, ..cols_to_keep]
names(CDAWCME_chose)[which(names(CDAWCME_chose)=="linear_speed_km_s")]="speed_km_s"
names(CDAWCME_chose)

###-----------------------------------------------------------------------------
### Restrict to overlapping calendar period (both catalogues active)
###-----------------------------------------------------------------------------
time_start=max(min(DONKICME_chose$cme_time_posix),min(CDAWCME_chose$cme_time_posix))
time_end=min(max(DONKICME_chose$cme_time_posix),max(CDAWCME_chose$cme_time_posix))

DONKICME_lap=DONKICME_chose[which(DONKICME_chose$cme_time_posix >=time_start & DONKICME_chose$cme_time_posix <= time_end),]
CDAWCME_lap=CDAWCME_chose[which(CDAWCME_chose$cme_time_posix >=time_start & CDAWCME_chose$cme_time_posix <= time_end),]
CDAWCME_unlap=CDAWCME_chose[which(CDAWCME_chose$cme_time_posix <time_start), ]

# Diagnostic overlay: CDAW vs DONKI speed during overlap
par(mfrow=c(1,1))
feat="speed_km_s"
library(scales)
DONKI_lap_feat=DONKICME_lap[[feat]]
CDAW_lap_feat=CDAWCME_lap[[feat]]
ylim_upper=max(DONKI_lap_feat,CDAW_lap_feat)
ylim_lower=min(DONKI_lap_feat,CDAW_lap_feat)
plot(CDAWCME_lap$cme_time_posix, CDAW_lap_feat,
     ylim=c(ylim_lower,ylim_upper),type="l",main=feat,xlab="time",ylab="")
lines(DONKICME_lap$cme_time_posix,DONKI_lap_feat,type="l",col=alpha("red", 0.4))
legend("topright",  legend = c("CDAW", "DONKI"), col = c("black", alpha("red", 0.4)),  
       lty = c(1, 1), cex = 0.8)  

# --- Pair CDAW events with nearest DONKI event within 24 h (overlap period) ---
DONKI_from_CDAW=setdiff(names(DONKICME_lap),"cme_time_posix")
Merged_CME=data.frame( matrix(NA,nrow = nrow(CDAWCME_lap), 
                              ncol = length(DONKI_from_CDAW)+ncol(CDAWCME_lap)) )
names(Merged_CME)=c(paste0("DONKI_",DONKI_from_CDAW) , paste0("CDAW_",names(CDAWCME_lap)))

# Pre-overlap CDAW-only rows: DONKI columns filled later by regression
Predict_CME=data.frame( matrix(NA,nrow = nrow(CDAWCME_unlap), 
                               ncol = length(DONKI_from_CDAW)+ncol(CDAWCME_unlap)) )
names(Predict_CME)=c(paste0("DONKI_",DONKI_from_CDAW) , paste0("CDAW_",names(CDAWCME_unlap)))
Predict_CME[,paste0("CDAW_",names(CDAWCME_unlap))]=CDAWCME_unlap

for (CDAW_i in 1:nrow(CDAWCME_lap)) {
  time_diffs=abs(difftime(DONKICME_lap$cme_time_posix, CDAWCME_lap[CDAW_i,]$cme_time_posix, units='hours') )
  if(min(time_diffs)<24){
    DONKI_i = which.min(time_diffs)
    Merged_CME[CDAW_i,]=c(DONKICME_lap[DONKI_i,-c("cme_time_posix")] , CDAWCME_lap[CDAW_i,])
  }else{
    Merged_CME[CDAW_i,]=c(rep(NA,ncol(DONKICME_lap)-1), CDAWCME_lap[CDAW_i,])
  }
}
Merged_CME$CDAW_cme_time_posix=as.POSIXct(Merged_CME$CDAW_cme_time_posix,format="%Y-%m-%d %H:%M:%S",tz="UTC")

summary(Merged_CME)
Merged_CME=na.omit(Merged_CME)
Merged_CME2=Merged_CME

plot(Merged_CME$DONKI_speed_km_s~Merged_CME$CDAW_speed_km_s)
COR=cor(Merged_CME$DONKI_speed_km_s, Merged_CME$CDAW_speed_km_s,method = "pearson")
text(2500,3000, paste0("cor=",COR ))

# --- Stepwise regression: predict DONKI features from CDAW where both exist ---
DONKI_features=setdiff(names(Merged_CME)[grep("DONKI_",names(Merged_CME))],"DONKI_cme_time_posix")
DONKI_shared_features=c("DONKI_speed_km_s")
DONKI_specific_features=setdiff(DONKI_features,DONKI_shared_features)
CDAW_features=setdiff(names(Merged_CME)[grep("CDAW_",names(Merged_CME))],"CDAW_cme_time_posix")

library(MASS)
for(DONKI_feat in DONKI_shared_features){
  cat("DONKI_feat:",DONKI_feat,"\n")
  cols_to_keep = c(DONKI_feat, CDAW_features)
  data = as.data.frame(Merged_CME)[, cols_to_keep]
  form = as.formula(paste(DONKI_feat, "~ ."))
  LM = lm(form, data = data)
  stepwise_model <- stepAIC(LM, direction = "both", trace = 0)
  summary(stepwise_model)
  
  fit = predict(stepwise_model)
  actuals = stepwise_model$model[[DONKI_feat]] 
  CDAW_feat=paste0("CDAW_",sub("^DONKI_", "", DONKI_feat))
  
  par(mfrow=c(1,2))
  plot(Merged_CME[[CDAW_feat]]~actuals,xlab = "Actual DONKI", ylab = "Actual CDAW",main=DONKI_feat )
  print( cor(Merged_CME[[CDAW_feat]], actuals,method = "pearson" ) )
  cat("raw r:", cor(Merged_CME[[CDAW_feat]], actuals ,method = "pearson") ,"\n")
  cat("raw rmse:", rmse(c(actuals),c(Merged_CME[[CDAW_feat]])),"\n")
  
  plot(fit ~ actuals, xlab = "Actual DONKI", ylab = "Predicted DONKI from CDAW")
  print( cor(fit, actuals ,method = "pearson") )
  cat("fit r:", cor(fit, actuals ,method = "pearson") ,"\n")
  cat("fit rmse:", rmse(c(actuals),c(fit)),"\n")
  
  Merged_CME2[[DONKI_feat]]=fit
  
  Pred=predict(stepwise_model,newdata = as.data.frame(Predict_CME)[, cols_to_keep] )
  Predict_CME[[DONKI_feat]]=Pred
}
for(DONKI_feat in DONKI_specific_features){
  cat("DONKI_feat:",DONKI_feat,"\n")
  cols_to_keep = c(DONKI_feat,DONKI_shared_features, CDAW_features)
  data = as.data.frame(Merged_CME2)[, cols_to_keep]
  form = as.formula(paste(DONKI_feat, "~ ."))
  LM = lm(form, data = data)
  stepwise_model <- stepAIC(LM, direction = "both", trace = 0)
  summary(stepwise_model)
  
  fit = predict(stepwise_model)
  actuals = stepwise_model$model[[DONKI_feat]] 
  par(mfrow=c(1,1))
  plot(fit ~ actuals, xlab = "Actual DONKI", ylab = "Predicted DONKI from CDAW",main=DONKI_feat)
  print( cor(fit, actuals ,method = "pearson") )
  cat("fit r:", cor(fit, actuals ,method = "pearson") ,"\n")
  cat("fit rmse:", rmse(c(actuals),c(fit)),"\n")
  
  Merged_CME2[[DONKI_feat]]=fit
  
  Pred=predict(stepwise_model,newdata = as.data.frame(Predict_CME)[, cols_to_keep] )
  Predict_CME[[DONKI_feat]]=Pred
}

# --- Combine CDAW-predicted early era with native DONKI era; write outputs ---
features_comb=c(DONKI_features,"CDAW_cme_time_posix")
names_Predict_CME=sub("^CDAW_", "", sub("^DONKI_", "", features_comb))
Predict_CME=Predict_CME[,features_comb]
names(Predict_CME)=names_Predict_CME

library(dplyr)
CDAWDONKI_CME= bind_rows(Predict_CME,DONKICME_chose)
CDAWDONKI_CME=CDAWDONKI_CME[,setdiff(names(CDAWDONKI_CME),"lat_deg")]
CDAWDONKI_CME$From_CDAW=c(rep(1,nrow(Predict_CME)),rep(0,nrow(DONKICME_chose)))
fwrite(CDAWDONKI_CME, file = "Features-1986-2025/CDAWDONKI_CME.csv")
fwrite(CDAWCME_chose, file = "Features-1986-2025/CDAW_CME.csv")

# =============================================================================
# sharp-smarp_fusion.R
# Fuse SDO/HMI SHARP (disk-centre) and SMARP (heliographic) active-region parameters.
# Maps SHARP onto SMARP in 96-min windows, then stepwise-regresses SHARP from SMARP.
#
# Inputs:
#   Features-1986-2025/sharp_raw.csv
#   Features-1986-2025/smarp_raw.csv
#
# Output:
#   Features-1986-2025/SMHARP.csv
# =============================================================================

rm(list=ls())
library(lubridate)
library(readr)
library(data.table)
setwd("~/pphd-files/SEP-Prediction-V2/")

# --- Load SHARP and SMARP; parse HMI T_REC timestamps (UTC) ---
sharp_raw=fread("Features-1986-2025/sharp_raw.csv")
sharp_raw$T_REC_posix=as.POSIXct(gsub("_TAI$", "", sharp_raw$T_REC),format = "%Y.%m.%d_%H:%M:%S", tz = "UTC")

smarp_raw=fread("Features-1986-2025/smarp_raw.csv")
smarp_raw$T_REC_posix=as.POSIXct(gsub("_TAI$", "", smarp_raw$T_REC),format = "%Y.%m.%d_%H:%M:%S", tz = "UTC")
##------------------------------------------------------------------------------
## SMARP: clean metadata, zero-fill sentinels, nearest-time imputation per AR
##------------------------------------------------------------------------------
summary(smarp_raw)
dt_smarp=as.data.table(smarp_raw)
dt_smarp=dt_smarp[, -c("T_OBS","T_REC",
                       "CADENCE","QUALITY",
                       "NOAA_ARS","CDELT1")]
names(dt_smarp)[which(names(dt_smarp)=="TARPNUM")]="ARPNUM"

dt_smarp$USFLUXL[which(dt_smarp$USFLUXL==0)]=NA
dt_smarp$CMASKL[which(dt_smarp$CMASKL==0)]=NA
temp=which( is.na(dt_smarp$USFLUXL)
            & is.na(dt_smarp$CMASKL) & is.na(dt_smarp$MEANGBL) 
            & is.na(dt_smarp$LAT_MIN) & is.na(dt_smarp$LON_MIN) 
            & is.na(dt_smarp$LAT_MAX) & is.na(dt_smarp$LON_MAX) 
            & is.na(dt_smarp$LAT_FWT) & is.na(dt_smarp$LON_FWT))
dt_smarp=dt_smarp[-temp,]

summary(dt_smarp)
char_features=c("T_REC_posix")
sub_dt=dt_smarp[, !..char_features]
features_to_fill=names(sub_dt)[which(is.na(colSums(sub_dt)))]

dt_smarp[, T_REC_posix_target := T_REC_posix]

for (feat in features_to_fill) {
  # Separate missing and valid data for the specific feature
  dt_missing=dt_smarp[is.na(get(feat))]
  dt_valid=dt_smarp[!is.na(get(feat))]
  
  if (nrow(dt_missing) > 0) {
    # Set keys for the rolling join
    setkey(dt_valid, ARPNUM, T_REC_posix_target)
    setkey(dt_missing, ARPNUM, T_REC_posix_target)
    
    # Find the nearest valid time step for the missing active region
    nearest_temporal_matches=dt_valid[dt_missing, roll = "nearest"]
    
    # Isolate the join keys and the new valid values
    imputed_data=nearest_temporal_matches[, c("ARPNUM", "T_REC_posix_target", feat), with = FALSE]
    setnames(imputed_data, feat, "imputed_val")
    
    # Map the valid values back into the original dataset to complete it
    dt_smarp[imputed_data, on = .(ARPNUM, T_REC_posix = T_REC_posix_target), (feat) := i.imputed_val]
  }
}
dt_smarp[, T_REC_posix_target := NULL]

temp=which(is.na(rowSums(dt_smarp[, ..features_to_fill])))
dt_smarp=dt_smarp[-temp,]
summary(dt_smarp)
smarp_impute=dt_smarp
##------------------------------------------------------------------------------
## SHARP: same cleaning pipeline as SMARP (different column set / scaling)
##------------------------------------------------------------------------------
summary(sharp_raw)
dt_sharp=as.data.table(sharp_raw)
dt_sharp=dt_sharp[, -c("T_OBS","T_REC","CADENCE","QUALITY",
                       "NOAA_ARS","GWILL","WAVELENTH","CDELT1")]
names(dt_sharp)[which(names(dt_sharp)=="HARPNUM")]="ARPNUM"
dt_sharp$USFLUXL=as.numeric(dt_sharp$USFLUXL)
dt_sharp$MEANGBL=as.numeric(dt_sharp$MEANGBL)
dt_sharp$CMASKL=as.numeric(dt_sharp$CMASKL)

dt_sharp$USFLUX[which(dt_sharp$USFLUX==0)]=NA
dt_sharp$TOTUSJZ[which(dt_sharp$TOTUSJZ==0 | !is.finite(dt_sharp$TOTUSJZ))]=NA
dt_sharp$MEANJZH[which(!is.finite(dt_sharp$MEANJZH))]=NA
dt_sharp$SAVNCPP[which(dt_sharp$SAVNCPP==0 | !is.finite(dt_sharp$SAVNCPP))]=NA
dt_sharp$TOTPOT[which(dt_sharp$TOTPOT==0)]=NA
dt_sharp$USFLUXL[which(dt_sharp$USFLUXL<=0)]=NA
dt_sharp$CMASKL[which(dt_sharp$CMASKL==0)]=NA
summary(dt_sharp)

temp=which( is.na(dt_sharp$USFLUXL)
            & is.na(dt_sharp$CMASKL) & is.na(dt_sharp$MEANGBL) 
            & is.na(dt_sharp$LAT_MIN) & is.na(dt_sharp$LON_MIN) 
            & is.na(dt_sharp$LAT_MAX) & is.na(dt_sharp$LON_MAX) 
            & is.na(dt_sharp$LAT_FWT) & is.na(dt_sharp$LON_FWT))
dt_sharp=dt_sharp[-temp,]

char_features=c("T_REC_posix","ARPNUM")
sub_dt=dt_sharp[, !..char_features]
features_to_fill=names(sub_dt)[which(is.na(colSums(sub_dt)))]

# Convert to data.table and initialize a helper time column
dt_sharp[, T_REC_posix_target := T_REC_posix]

# Apply the rolling join feature by feature
for (feat in features_to_fill) {
  # Separate missing and valid data for the specific feature
  dt_missing=dt_sharp[is.na(get(feat))]
  dt_valid=dt_sharp[!is.na(get(feat))]
  
  if (nrow(dt_missing) > 0) {
    # Set keys for the rolling join
    setkey(dt_valid, ARPNUM, T_REC_posix_target)
    setkey(dt_missing, ARPNUM, T_REC_posix_target)
    
    # Find the nearest valid time step for the missing active region
    nearest_temporal_matches=dt_valid[dt_missing, roll = "nearest"]
    
    # Isolate the join keys and the new valid values
    imputed_data=nearest_temporal_matches[, c("ARPNUM", "T_REC_posix_target", feat), with = FALSE]
    setnames(imputed_data, feat, "imputed_val")
    
    # Map the valid values back into the original dataset to complete it
    dt_sharp[imputed_data, on = .(ARPNUM, T_REC_posix = T_REC_posix_target), (feat) := i.imputed_val]
  }
}
dt_sharp[, T_REC_posix_target := NULL]
temp=which(is.na(rowSums(dt_sharp[, ..features_to_fill])))
dt_sharp=dt_sharp[-temp,]
summary(dt_sharp)
sharp_impute=dt_sharp
###-----------------------------------------------------------------------------
### Overlap era: SMARP (1986+) extended backward using SHARP (2010+) via mapping
###-----------------------------------------------------------------------------

time_start_sharp=min(sharp_impute$T_REC_posix)
time_end_smarp=max(smarp_impute$T_REC_posix)


sharp_lap=sharp_impute[which(sharp_impute$T_REC_posix <= time_end_smarp),]
table(sharp_lap$NOAA_AR)
smarp_lap=smarp_impute[which(smarp_impute$T_REC_posix >= time_start_sharp),]
table(smarp_lap$NOAA_AR)
smarp_unlap=smarp_impute[which(smarp_impute$T_REC_posix < time_start_sharp),]


names(smarp_lap)
features_lap=c("USFLUXL","MEANGBL","SIZE",
              "AREA","SIZE_ACR","AREA_ACR",
              "LAT_MIN","LON_MIN","LAT_MAX",
              "LON_MAX","LAT_FWT","LON_FWT",
              "R_VALUE","CAR_ROT","CMASKL","CRLT_OBS",
              "CRLN_OBS","DSUN_OBS","RSUN_OBS")

# * means for SMARP, this should be rescaled
# USFLUXL* : Total line-of-sight unsigned magnetic flux, Maxwells 
# MEANGBL* : Mean value of the line-of-sight field gradient, Gauss/Mm
# SIZE     : Total area of the patch
# SIZE_ACR : Area of magnetically active pixels within the patch
# AREA_ACR : de‐projected area of active pixels on the sphere
# LAT_MIN  : Minimum latitude of the bounding box, degree
# LON_MIN  : Minimum longitude of the bounding box, degree
# LAT_MAX  : Maximum latitude of the bounding box, degree
# LON_MAX  : Maximum longitude of the bounding box, degree
# LAT_FWT  : Stonyhurst latitude of the flux-weighted center of active pixels, degree
# LON_FWT  : Stonyhurst longitude of the flux-weighted center of active pixels, degree
# R_VALUE* : Unsigned flux near polarity inversion lines Maxwells
# CAR_ROT  : Carrington rotation number of CRLN_OBS, number
# CMASKL*  : CEA (cylindrical equal-area) pixels in the active region, number
# CRLT_OBS : Carrington latitude of the observer degreel
# DSUN_OBS : Distance from SoHO/SDO to center of the Sun meters
# RSUN_OBS : Observed angular radius of the Sun arcsec

library(scales)
par(mfrow=c(2,3))
for(feat in features_lap){
  smarp_lap_feat=smarp_lap[[feat]]
  sharp_lap_feat=sharp_lap[[feat]]
  ylim_upper=max(smarp_lap_feat,sharp_lap_feat)
  ylim_lower=min(smarp_lap_feat,sharp_lap_feat)
  plot(smarp_lap$T_REC_posix, smarp_lap_feat,
       ylim=c(ylim_lower,ylim_upper),type="l",main=feat,xlab="time",ylab="")
  lines(sharp_lap$T_REC_posix,sharp_lap_feat,type="l",col=alpha("red", 0.4))
}
par(mfrow=c(1,1))

sharp_from_smarp=setdiff(names(sharp_impute),"T_REC_posix")
Merged_SHMARP=data.frame( matrix(NA,nrow = nrow(smarp_lap),
                                ncol=length(sharp_from_smarp)+ncol(smarp_lap)) )
names(Merged_SHMARP)=c(paste0("SHARP_",sharp_from_smarp) ,
                      paste0("SMARP_",names(smarp_lap)) )

Predict_SHMARP=data.frame( matrix(NA,nrow = nrow(smarp_unlap),
                                 ncol=length(sharp_from_smarp)+ncol(smarp_unlap)))
names(Predict_SHMARP)=c(paste0("SHARP_",sharp_from_smarp) ,
                       paste0("SMARP_",names(smarp_unlap)) )
Predict_SHMARP[,paste0("SMARP_",names(smarp_unlap))]=smarp_unlap
summary(Predict_SHMARP)
# Match SMARP rows to SHARP in 96-min cadence windows (HMI standard interval)
window_starts=seq(time_start_sharp,time_end_smarp,by="96 min")
for(win_start in window_starts){
  win_start=as.POSIXct(win_start,format="%Y-%m-%d %H:%M:%S",tz="UTC")
  win_end=win_start+minutes(96)
  win_sharp=sharp_lap[which(sharp_lap$T_REC_posix >=win_start & sharp_lap$T_REC_posix < win_end), ]
  smarp_id=which(smarp_lap$T_REC_posix >=win_start & smarp_lap$T_REC_posix < win_end)
  win_smarp=smarp_lap[smarp_id, ]
  win_smarp_AR=setdiff( unique(win_smarp$NOAA_AR),0)
  win_sharp_AR=setdiff( unique(win_sharp$NOAA_AR),0)
  
  if(nrow(win_smarp)>0){
    Mapped_sharp=matrix(NA, nrow=nrow(win_smarp),ncol=length(sharp_from_smarp))
    for(smarp_i in 1:nrow(win_smarp)){
      smarp_i_AR=as.numeric(win_smarp[smarp_i,"NOAA_AR"])
      arpnum = win_smarp[smarp_i, "ARPNUM"] # Helpful for logging
      
      chosen_sharp = data.frame() 
      if(smarp_i_AR==0 | !smarp_i_AR %in% win_sharp_AR){
        if(nrow(win_sharp) == 0) {
          cat(sprintf("[Time: %s] ARPNUM %s failed: No SHARP data exists in
                       this 96-min window.\n", win_start, arpnum))
        }else{
          chosen_sharp_candidates=win_sharp[which(!win_sharp$NOAA_AR %in% win_smarp_AR),]
          
          if(nrow(chosen_sharp_candidates) == 0) {
            cat(sprintf("[Time: %s] ARPNUM %s failed: All SHARP records in 
                         window claimed by other ARs.\n", win_start, arpnum))
          }else{
            s_lat_FWT = as.numeric( win_smarp[smarp_i,"LAT_FWT"] )
            s_lon_FWT = as.numeric( win_smarp[smarp_i, "LON_FWT"])
            
            s_lat = as.numeric(win_smarp[smarp_i, "LAT_MIN"] + win_smarp[smarp_i, "LAT_MAX"]) / 2
            s_lon = as.numeric(win_smarp[smarp_i, "LON_MIN"] + win_smarp[smarp_i, "LON_MAX"]) / 2
            
            c_lat_FWT = chosen_sharp_candidates$LAT_FWT
            c_lon_FWT = chosen_sharp_candidates$LON_FWT
            
            c_lat = (chosen_sharp_candidates$LAT_MIN + chosen_sharp_candidates$LAT_MAX) / 2
            c_lon = (chosen_sharp_candidates$LON_MIN + chosen_sharp_candidates$LON_MAX) / 2
            
            distances_FWT = sqrt((c_lat_FWT - s_lat_FWT)^2 + (c_lon_FWT - s_lon_FWT)^2)
            distances = sqrt((c_lat - s_lat)^2 + (c_lon - s_lon)^2)
            
            chosen=which(distances_FWT<5 | distances<5 )
            if(length(chosen) > 0) {
              chosen_sharp = chosen_sharp_candidates[chosen, ]
            } else{
              cat(sprintf("[Time: %s] ARPNUM %s failed: Closest unassigned SHARP
                          region is > 5 degrees away.\n", win_start, arpnum))
            }
          }
        }
      }else{
        chosen_sharp=win_sharp[which(win_sharp$NOAA_AR ==smarp_i_AR),]
      }

      if(nrow(chosen_sharp) > 0) {
        Mapped_sharp[smarp_i, ] = colMeans(chosen_sharp[, sharp_from_smarp, with=FALSE], na.rm=TRUE)
      } else {
        Mapped_sharp[smarp_i, ] = NA
      }
      
    }
    Merged_SHMARP_i=cbind(Mapped_sharp,win_smarp)
    names(Merged_SHMARP_i)=c(paste0("SHARP_",sharp_from_smarp),paste0("SMARP_",names(smarp_lap)) )
  }
  
  Merged_SHMARP[smarp_id,]=Merged_SHMARP_i
  
}


summary(Merged_SHMARP)
Merged_SHMARP$SMARP_T_REC_posix=as.POSIXct(Merged_SHMARP$SMARP_T_REC_posix,format="%Y-%m-%d %H:%M:%S",tz="UTC")

Merged_SHMARP=na.omit(Merged_SHMARP)

plot(Merged_SHMARP$SHARP_USFLUXL~Merged_SHMARP$SMARP_USFLUXL)
cor(Merged_SHMARP$SMARP_USFLUXL,Merged_SHMARP$SHARP_USFLUXL,method = "pearson")

SHARP_features=names(Merged_SHMARP)[grep("SHARP_",names(Merged_SHMARP))]

SHARP_shared_features=c("SHARP_USFLUXL","SHARP_MEANGBL","SHARP_ARPNUM","SHARP_NPIX","SHARP_SIZE","SHARP_AREA","SHARP_NACR", 
                        "SHARP_SIZE_ACR","SHARP_AREA_ACR","SHARP_LAT_MIN","SHARP_LON_MIN","SHARP_LAT_MAX","SHARP_LON_MAX","SHARP_R_VALUE",
                        "SHARP_NOAA_AR","SHARP_CAR_ROT","SHARP_CMASKL","SHARP_LAT_FWT","SHARP_CRLT_OBS","SHARP_LON_FWT","SHARP_CRLN_OBS",
                        "SHARP_DSUN_OBS","SHARP_RSUN_OBS" )
SHARP_specific_features=c("SHARP_USFLUX","SHARP_MEANGAM","SHARP_MEANGBT","SHARP_MEANGBZ",
                          "SHARP_MEANGBH","SHARP_MEANJZD","SHARP_TOTUSJZ","SHARP_MEANALP",
                          "SHARP_MEANJZH","SHARP_SAVNCPP","SHARP_MEANPOT","SHARP_TOTPOT","SHARP_MEANSHR","SHARP_SHRGT45" )


SMARP_features = names(Merged_SHMARP)[grep("SMARP_", names(Merged_SHMARP))]
Merged_SHMARP2=Merged_SHMARP
SMARP_features = setdiff(SMARP_features,"SMARP_T_REC_posix")

# --- Stepwise models: predict SHARP shared then SHARP-only features from SMARP ---
library(MASS)
library(Metrics)
for(SHARP_feat in SHARP_shared_features){
  cat("SHARP_feat:",SHARP_feat,"\n")
  cols_to_keep = c(SHARP_feat, SMARP_features)
  data = as.data.frame(Merged_SHMARP)[, cols_to_keep]
  # 2. Convert the string to a proper formula
  form = as.formula(paste(SHARP_feat, "~ ."))
  LM = lm(form, data = data)
  # Run Stepwise selection
  stepwise_model <- stepAIC(LM, direction = "both", trace = 0)
  summary(stepwise_model)
  
  # Use the exact rows from the model to avoid NA dimension mismatches
  fit = predict(stepwise_model)
  actuals = stepwise_model$model[[SHARP_feat]] 
  SMARP_feat=paste0("SMARP_",sub("^SHARP_", "", SHARP_feat))
  
  par(mfrow=c(1,2))
  plot(Merged_SHMARP[[SMARP_feat]]~actuals,xlab = "SHARP", ylab = "SMARP",main=SHARP_feat )
  cat("raw r:", cor(Merged_SHMARP[[SMARP_feat]], actuals,method = "pearson" ) ,"\n")
  cat("raw rmse:",rmse(c(actuals),c(Merged_SHMARP[[SMARP_feat]])),"\n")
  plot(fit ~ actuals, xlab = "Actual SHARP", ylab = "Predicted SHARP from SMARP",main=SHARP_feat)
  cat("fit r:", cor(fit, actuals ,method = "pearson") ,"\n")
  cat("fit rmse:", rmse(c(actuals),c(fit)),"\n")
  Merged_SHMARP2[[SHARP_feat]]=fit
  
  Pred=predict(stepwise_model,newdata = as.data.frame(Predict_SHMARP)[, cols_to_keep] )
  Predict_SHMARP[[SHARP_feat]]=Pred
}

for(SHARP_feat in SHARP_specific_features){
  cat("SHARP_feat:",SHARP_feat,"\n")
  cols_to_keep = c(SHARP_feat,SHARP_shared_features, SMARP_features)
  data = as.data.frame(Merged_SHMARP2)[, cols_to_keep]
  # 2. Convert the string to a proper formula
  form = as.formula(paste(SHARP_feat, "~ ."))
  LM = lm(form, data = data)
  # Run Stepwise selection
  stepwise_model <- stepAIC(LM, direction = "both", trace = 0)
  summary(stepwise_model)
  
  # Use the exact rows from the model to avoid NA dimension mismatches
  fit = predict(stepwise_model)
  actuals = stepwise_model$model[[SHARP_feat]] 
  par(mfrow=c(1,1))
  plot(fit ~ actuals, xlab = "Actual SHARP", ylab = "Predicted SHARP from SMARP",main=SHARP_feat)
  cat("fit r:", cor(fit, actuals ,method = "pearson") ,"\n")
  cat("fit rmse:", rmse(c(actuals),c(fit)),"\n")

  Merged_SHMARP2[[SHARP_feat]]=fit
  
  Pred=predict(stepwise_model,newdata = as.data.frame(Predict_SHMARP)[, cols_to_keep] )
  Predict_SHMARP[[SHARP_feat]]=Pred
}


# --- Stack SMARP-predicted pre-SHARP era with native SHARP records ---
features_comb=c(setdiff(SHARP_features,"SHARP_NOAA_AR"),"SMARP_NOAA_AR","SMARP_T_REC_posix")
names_Predict_SHARP=sub("^SMARP_", "", sub("^SHARP_", "", features_comb))
Predict_SHARP=Predict_SHMARP[,features_comb]
names(Predict_SHARP)=names_Predict_SHARP

library(dplyr)
SMHARP=bind_rows(Predict_SHARP,sharp_impute)
SMHARP$From_SMARP=c(rep(1,nrow(Predict_SHARP)),rep(0,nrow(sharp_impute)))
fwrite(SMHARP, file = "Features-1986-2025/SMHARP.csv")

SMHARP=fread("Features-1986-2025/SMHARP.csv")
names(SMHARP)
summary(SMHARP$T_REC_posix)
table( is.na(SMHARP) )

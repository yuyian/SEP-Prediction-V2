# =============================================================================
# GOES-Sats_Fusion.R
# Stitch multi-satellite GOES integral proton flux and XRS 0.1–0.8 nm flux time series.
# Uses primary-instrument intervals from GOES_Primary_Secondary_Status.csv.
#
# Part 1 output: GOES-ProtonFlux-Kathryn/Merged_ProtonFlux10.csv
# Part 2 output: GOES-XRS/Merged_XRays.csv
# =============================================================================

rm(list = ls())
library(data.table)
library(stringr)
library(imputeTS)

###-----------------------------------------------------------------------------
### Part 1 — GOES >10 MeV integral proton flux (per-satellite files -> one series)
###-----------------------------------------------------------------------------
setwd("~/pphd-files/SEP-Prediction-V2/Features-1986-2025/GOES-ProtonFlux-Kathryn")
flux_files=list.files(pattern = "^fluxes_GOES-.*_integral.*\\.csv$", full.names = TRUE)

# Primary proton intervals from NOAA GOES status table
status=fread("GOES_Primary_Secondary_Status.csv")
status[, Start.Date_posix := as.POSIXct(status$`Start Date`, format = "%Y/%m/%d %H:%M", tz = "UTC")]
status[, End.Date_posix  := as.POSIXct(status$`End Date`,   format = "%Y/%m/%d %H:%M", tz = "UTC")]

primary_protons=status[Instrument == "Protons" & Status == "Primary"]
primary_protons[nrow(primary_protons),
                End.Date_posix := pmax(
                  as.POSIXct("2025-09-10 23:55:00", tz = "UTC"),
                  End.Date_posix
                )]

time_seq=seq( min(primary_protons$Start.Date_posix), max(primary_protons$End.Date_posix), by = "5 mins")

Merged_ProtonFlux2=data.table(time_posix=time_seq, ProtonFlux=NA_real_, goes=NA_character_)
setkey(Merged_ProtonFlux2, time_posix)

# Wide table: one column per GOES satellite before stitching primary intervals
Merged_ProtonFlux=data.table(time_posix=time_seq)
setkey(Merged_ProtonFlux, time_posix) 

for (file in flux_files) {
  m=str_match(file, "GOES-([0-9]{2}|RT)")[1, 2]
  if(m !="RT"){m=as.numeric(m)}
  ProtonFlux=fread(file)
  ProtonFlux[, time_posix := as.POSIXct(dates, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")]
  summary(ProtonFlux$time_posix)
  setkey(ProtonFlux, time_posix)
  
  # Resample to regular 5-min grid and linearly interpolate gaps
  time_seq=seq( min(ProtonFlux$time_posix), max(ProtonFlux$time_posix), by = "5 mins")
  ProtonFlux_Re=data.table(time_posix=time_seq, pf10=NA_real_)
  setkey(ProtonFlux_Re, time_posix) 
  ProtonFlux_Re[ProtonFlux, pf10 := `10.0--1`]
  ProtonFlux_Re$pf10=na_interpolation(ProtonFlux_Re$pf10,option="linear")
  
  Merged_ProtonFlux[[paste0("flux-goes",m)]]=NA_real_
  Merged_ProtonFlux[ProtonFlux_Re, paste0("flux-goes",m):= i.pf10]
}

# Select primary satellite flux for each operational interval
for (ri in 1:nrow(primary_protons)) {
  GOES_num=as.numeric( primary_protons[ri,"Number"] )
  if(GOES_num %in% c(14,16,18)){GOES_num="RT"}
  if(ri==nrow(primary_protons)){
    chosen=which(Merged_ProtonFlux$time_posix >= primary_protons[ri,]$Start.Date_posix & 
                   Merged_ProtonFlux$time_posix <= primary_protons[ri,]$End.Date_posix)
  }else{
    chosen=which(Merged_ProtonFlux$time_posix >= primary_protons[ri,]$Start.Date_posix & 
                   Merged_ProtonFlux$time_posix < primary_protons[ri,]$End.Date_posix)
  }
  col_name=c( "time_posix", paste0("flux-goes", GOES_num))
  Merged_chosen=Merged_ProtonFlux[chosen , ..col_name]
  setnames(Merged_chosen, paste0("flux-goes", GOES_num), "ProtonFlux")
  setkey(Merged_chosen, time_posix) 
  Merged_ProtonFlux2[Merged_chosen,`:=`(ProtonFlux = i.ProtonFlux, goes = GOES_num)]
}
summary( Merged_ProtonFlux2 )
fwrite(Merged_ProtonFlux2, file = "Merged_ProtonFlux10.csv")

###-----------------------------------------------------------------------------
### Part 2 — GOES XRS 0.1–0.8 nm (xrsb): 5-min binning then primary-satellite stitch
###-----------------------------------------------------------------------------
rm(list = ls())
library(data.table)
library(stringr)
library(imputeTS)
setwd("~/pphd-files/SEP-Prediction-V2/Features-1986-2025/GOES-XRS")
XRay_files=list.files(pattern = "^goes_xrs_sat.*.csv$", full.names = TRUE)

status=fread("GOES_Primary_Secondary_Status.csv")
status[, Start.Date_posix := as.POSIXct(status$`Start Date`, format = "%Y/%m/%d %H:%M", tz = "UTC")]
status[, End.Date_posix  := as.POSIXct(status$`End Date`,   format = "%Y/%m/%d %H:%M", tz = "UTC")]

primary_XRays=status[Instrument == "X-rays" & Status == "Primary"]
primary_XRays[nrow(primary_XRays), End.Date_posix := pmax(
  as.POSIXct("2025-09-10 23:55:00", tz = "UTC"),End.Date_posix)]

time_seq=seq( min(primary_XRays$Start.Date_posix), max(primary_XRays$End.Date_posix), by = "5 mins")

Merged_XRays2=data.table(time_posix=time_seq, xrsb=NA_real_, goes=NA_real_)
setkey(Merged_XRays2, time_posix)

Merged_XRays=data.table(time_posix=time_seq)
setkey(Merged_XRays, time_posix) 
for (file in XRay_files) {
  m=as.numeric(str_match(file, "goes_xrs_sat([0-9][0-9])")[1, 2])
  XRay=fread(file)
  XRay[, time_posix := as.POSIXct(time, format = "%Y-%m-%d %H:%M:%S", tz = "UTC")]
  summary(XRay$time_posix)
  # Bin native timestamps to 5-min means
  XRay[, bin5 := as.POSIXct((as.numeric(time_posix) %/% 300) * 300,
                            origin = "1970-01-01", tz = "UTC")]
  
  XRay_5min=XRay[
    !is.na(time_posix),
    .(xrsb = if (all(is.na(xrsb))) NA_real_ else mean(xrsb, na.rm = TRUE)),
    by = bin5 ]
  setnames(XRay_5min, "bin5", "time_posix")
  setkey(XRay_5min, time_posix)
  
  time_seq=seq( min(XRay_5min$time_posix), max(XRay_5min$time_posix), by = "5 mins")
  XRay=data.table(time_posix=time_seq,xrsb=NA_real_)
  setkey(XRay, time_posix) 
  XRay[XRay_5min, xrsb:= i.xrsb]
  XRay$xrsb=na_interpolation(XRay$xrsb,option="linear")
  
  Merged_XRays[[paste0("xrsb-goes",m)]]=NA_real_
  Merged_XRays[XRay, paste0("xrsb-goes",m):= i.xrsb]
}

for (ri in 1:nrow(primary_XRays)) {
  GOES_num=as.numeric( primary_XRays[ri,"Number"] )
  if(ri==nrow(primary_XRays)){
    chosen=which(Merged_XRays$time_posix >= primary_XRays[ri,]$Start.Date_posix & 
                   Merged_XRays$time_posix <= primary_XRays[ri,]$End.Date_posix)
  }else{
    chosen=which(Merged_XRays$time_posix >= primary_XRays[ri,]$Start.Date_posix & 
                   Merged_XRays$time_posix < primary_XRays[ri,]$End.Date_posix)
  }
  col_name=c( "time_posix", paste0("xrsb-goes", GOES_num))
  Merged_chosen=Merged_XRays[chosen , ..col_name]
  setnames(Merged_chosen, paste0("xrsb-goes", GOES_num), "xrsb")
  setkey(Merged_chosen, time_posix) 
  Merged_XRays2[Merged_chosen,`:=`(xrsb = i.xrsb, goes = GOES_num)]
}
summary(Merged_XRays2)

Merged_XRays2[which(is.na(Merged_XRays2$xrsb)),]
Merged_XRays2=na.omit(Merged_XRays2)
fwrite(Merged_XRays2, file = "Merged_XRays.csv")

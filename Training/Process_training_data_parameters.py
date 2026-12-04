import xarray as xr
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from scipy import spatial
import glob
import os
from tqdm import tqdm
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
import datetime as dt

# Get directories of data files that are from 2026
path = "/dtu/space/geo/g6/Sentinel-3/S3MPC/NT/LandIce/S3A/"
data = []

for root, dirs, files in os.walk(path):
    for n in range(len(files)):
        fp = os.path.join(root, files[n])
        if '2026' in fp and files[n].endswith(".nc"):
            data.append(fp)

# Crossing function to find the location of the gate equivalent to 0.1 or 0.9 of waveform peak amplitude
def crossing(x, y, threshold, direction="forward"):

    if direction == "forward":
        idx = np.flatnonzero(y >= threshold)

        if len(idx) == 0:
            return np.nan

        i = idx[0]

        if i == 0:
            return x[0]

        i1, i2 = i-1, i

    else:
        idx = np.flatnonzero(y >= threshold)

        if len(idx) == 0:
            return np.nan

        i = idx[-1]

        if i == len(y)-1:
            return x[-1]

        i1, i2 = i, i+1

    return x[i1] + (
        (threshold - y[i1]) *
        (x[i2] - x[i1]) /
        (y[i2] - y[i1])
    )

# Function to derive waveform proxy parameters
def calc_lew(wf):
    # Normalize waveform
    wmin = np.nanmin(wf)
    wmax = np.nanmax(wf)
    wfn = (wf - wmin) / (wmax - wmin)

    # Find the waveform peak and use only leading edge of waveform
    peak = np.nanargmax(wfn)
    LE = wfn[:peak+1]

    # Crossing linear interpolation to find LEW
    x = np.arange(len(wfn))
    x_LE = x[:peak+1]
    x10 = crossing(x_LE, LE, 0.1,direction="forward")
    x90 = crossing(x_LE, LE, 0.9,direction="forward")
    # Find LEW
    LEW = x90-x10
    # Find LE slope
    LE_slope = (0.9-0.1)/(x90-x10)
    # Estimate noise floor
    noise = np.nanmean(wf[:10])
    wf_above_noise = wf[wf > noise]
    # Find pulse peakiness
    PP = len(wf_above_noise) * np.max(wf_above_noise) / np.sum(wf_above_noise)
    # Apply Gaussian smoothing and find number of peaks
    wf_smoothed = gaussian_filter1d(wfn,sigma=1)
    n_peaks, prop = find_peaks(wf_smoothed,prominence=0.2*np.nanmax(wf_smoothed),height=0.2*np.nanmax(wf_smoothed))

    # Find trailing edge width and slope
    TE = wfn[peak:]
    # Crossing linear interpolation to find TEW
    x = np.arange(len(wfn))
    x_TE = x[peak:]
    
    TE_rev = TE[::-1]
    x_TE_rev = x_TE[::-1]
    
    x10 = crossing(x_TE, TE, 0.1,direction="backward")
    x90 = crossing(x_TE, TE, 0.9,direction="backward")
    # Find TEW
    TEW = x10-x90
    # Find LE slope
    TE_slope = (0.1-0.9)/(x10-x90)
    
    signal = np.nanmax(wf)-noise
    noise_std = np.nanstd(wf[:10])
    SNR = 20*np.log10(signal/noise_std)
    
    x_left = crossing(x[:peak+1], wfn[:peak+1], 0.5, direction="forward")
    x_right = crossing(x[peak:], wfn[peak:], 0.5,direction="backward")

    FWHM = x_right - x_left
    

    return LEW, LE_slope, PP, peak, wmax, len(n_peaks), TEW, TE_slope, SNR, FWHM

lat_min, lat_max = 66.5, 71.5
lon_min, lon_max = (360-49.5), (360-39)

time = []
lats = []
lons = []
rang = []
LEW = []
sig0 = []
PP = []
peak_idx = []
max_ampli = []
n_peaks = []
LE_slope = []
TEW = []
TE_slope = []
wf_class_r1 = []
wf_class_r1_prob = []
wf_class_r2 = []
wf_class_r2_prob = []
SNR = []
FWHM = []

for filename in tqdm(data):
    # Only utilize the "enhanced_measurement" files with waveform classification variable
    if not filename.endswith("enhanced_measurement.nc"):
        continue

    with xr.open_dataset(filename) as ds:
        # Filter away files from before March 2026, that don't feature waveform classification
        if ds.time_20_ku.values[0]<np.datetime64('2026-02-01'):
            continue

        lat = ds["lat_cor_20_ku"]
        lon = ds["lon_cor_20_ku"]

        # Check if datafile has data intersecting the study area
        intersects = (
            (lat.max() >= lat_min) &
            (lat.min() <= lat_max) &
            (lon.max() >= lon_min) &
            (lon.min() <= lon_max)
        )

        if not bool(intersects):
            continue

        # Find actual observations inside area
        mask = (
            (lat >= lat_min) &
            (lat <= lat_max) &
            (lon >= lon_min) &
            (lon <= lon_max)
        )
        # Create indice mask for valid values
        idx = np.flatnonzero(mask.values)

        if len(idx) == 0:
            continue

        # Subselect the data to the indices
        ds_sub = ds.isel(time_20_ku=idx)
        
        # Append existing parameters
        time.append(ds_sub['time_20_ku'].values)
        lats.append(ds_sub["lat_cor_20_ku"].values)
        lons.append(ds_sub["lon_cor_20_ku"].values)
        rang.append(ds_sub["elevation_ocog_20_ku"].values)
        sig0.append(ds_sub["sig0_ocog_20_ku"].values)
        wf_class_r1.append(ds_sub['waveform_class_rank1_20_ku'].values)
        wf_class_r1_prob.append(ds_sub['waveform_class_prob_rank1_20_ku'].values)
        wf_class_r2.append(ds_sub['waveform_class_rank2_20_ku'].values)
        wf_class_r2_prob.append(ds_sub['waveform_class_prob_rank2_20_ku'].values)

        # Apply calc_lew function to find derived parameters
        LE_widths, LES, pp, peak, wmax, n_peak, TE_widths, TES, SnR, fwhm = xr.apply_ufunc(
            calc_lew,
            ds_sub["waveform_20_ku"],
            input_core_dims=[["echo_sample_ind"]],
            output_core_dims=[[], [], [], [], [], [], [], [], [], []],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[float,float,float,float,float,float,float,float,float,float],
        )

        # Append derived parameters
        LEW.append(LE_widths.values)
        PP.append(pp.values)
        peak_idx.append(peak.values)
        max_ampli.append(wmax.values)
        n_peaks.append(n_peak.values)
        LE_slope.append(LES.values)
        TEW.append(TE_widths.values)
        TE_slope.append(TES.values)
        SNR.append(SnR.values)
        FWHM.append(fwhm.values)
        
        
time = np.concatenate(time)
lats = np.concatenate(lats)
lons = np.concatenate(lons)
rang = np.concatenate(rang)
LEW = np.concatenate(LEW)
sig0 = np.concatenate(sig0)
PP = np.concatenate(PP)
peak_idx = np.concatenate(peak_idx)
max_ampli = np.concatenate(max_ampli)
n_peaks = np.concatenate(n_peaks)
wf_class_r1 = np.concatenate(wf_class_r1)
wf_class_r1_prob = np.concatenate(wf_class_r1_prob)
wf_class_r2 = np.concatenate(wf_class_r2)
wf_class_r2_prob = np.concatenate(wf_class_r2_prob)
LE_slope = np.concatenate(LE_slope)
TEW = np.concatenate(TEW)
TE_slope = np.concatenate(TE_slope)
SNR = np.concatenate(SNR)
FWHM = np.concatenate(FWHM)

# Bin the data and create dataframe
res = 0.5
lon_bins = np.arange(lon_min,lon_max+res,res)
lat_bins = np.arange(lat_min,lat_max+res,res)
lon_binned = np.digitize(lons,lon_bins,right=False)-1
lat_binned = np.digitize(lats,lat_bins,right=False)-1

data_df = {'lats': lats, 'lons': lons, 'lat_bin': lat_binned, 'lon_bin': lon_binned, 'time': time, 'rang': rang, 'LEW': LEW, 'sig0': sig0, 'PP': PP, 'peak_idx': peak_idx, 'max_ampli': max_ampli, 'n_peaks': n_peaks, 'wf_class_r1': wf_class_r1, 'wf_class_prob_r1': wf_class_r1_prob, 'wf_class_r2': wf_class_r2, 'wf_class_prob_r2': wf_class_r2_prob, 'LES':LE_slope,'TEW':TEW,'TES':TE_slope,'SNR':SNR,'FWHM':FWHM}

df = pd.DataFrame(data_df)
df.to_pickle('/zhome/2a/8/186891/Documents/training_dataset/training_param_v2.pkl')

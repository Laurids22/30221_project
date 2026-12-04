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

# Get directories of data files
path = "/dtu/space/geo/g6/Sentinel-3/S3MPC/NT/LandIce/S3A/"
data = []

for root, dirs, files in os.walk(path):
    for n in range(len(files)):
        fp = os.path.join(root, files[n])
        if files[n].endswith(".nc"):
            data.append(fp)

# Set spatial extent of study area
lat_min, lat_max = 66.5, 71.5
lon_min, lon_max = (360-49.5), (360-39)


datasets = []

for filename in tqdm(data):
    try:
        # Only utilize the "enhanced_measurement" files with waveform classification variable
        if not filename.endswith("enhanced_measurement.nc"):
            continue
    
        with xr.open_dataset(filename) as ds:
            # Filter away files from after March 2026, as they are part of the training dataset
            if ds.time_20_ku.values[0]>np.datetime64('2026-02-01'):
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
    
            # Subselect the relevant variables of the dataset
            ds_sub = ds.isel(time_20_ku=idx)
            ds_sub = ds_sub[['time_20_ku','lon_cor_20_ku','lat_cor_20_ku','waveform_20_ku']]
            
            datasets.append(ds_sub.load())
    except:
        continue

# Combine and save datasets in a single netCDF file
ds_combined = xr.concat(datasets, dim='time_20_ku')
ds_combined.to_netcdf('/zhome/2a/8/186891/Documents/prediction_full_dataset/full_waveform_data.nc')


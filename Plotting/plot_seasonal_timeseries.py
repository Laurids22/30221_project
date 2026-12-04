
import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os
import pandas as pd
from matplotlib.colors import ListedColormap

#%%
# LOAD FULL DATASET
path = 'C:/Users/lauri/OneDrive - Danmarks Tekniske Universitet/Dokumenter/MSc/3 semester/Project/NEW_ML/predictions/'
dataset = pd.read_pickle(path+'full_waveform_FNN/full_waveform_predictions.pkl')
dataset = dataset.sort_values('time')
output_name= 'class_pred'

#%%
# Bin the data
lat_min, lat_max = 66.5, 71.5
lon_min, lon_max = (360-49.5), (360-39)

res = 0.5
lon_bins = np.arange(lon_min,lon_max+res,res)
lat_bins = np.arange(lat_min,lat_max+res,res)

dataset['lon_bin'] = np.digitize(dataset['lon'],lon_bins,right=False)-1
dataset['lat_bin'] = np.digitize(dataset['lat'],lat_bins,right=False)-1

#%%

# Plot full wf seasonal timeseries

data = [[dataset[dataset['time'].dt.month.isin([12,1,2])],'DJF'],
                [dataset[dataset['time'].dt.month.isin([6,7,8])], 'JJA'],
                [dataset[dataset['time'].dt.month.isin([3,4,5])], 'MAM'],
                [dataset[dataset['time'].dt.month.isin([9,10,11])], 'SON']]

y = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]
size = 15

fig = plt.figure(figsize=(10, 10))
for n in range(len(data)):
    ds = data[n][0]
    name = data[n][1]

    fracs = []
    for j in range(len(y)):
        year = ds[ds['time'].dt.year.isin([y[j]])]
        
        # waveforms = year.groupby(['lat_bin','lon_bin'])[output_name].median().reset_index()
        waveforms = (year.groupby(['lat_bin', 'lon_bin'])[output_name].agg(lambda x: x.mode().iloc[0]).reset_index())
        
        classes = np.unique(waveforms[output_name])
        waveforms['encoded'] = waveforms[output_name]
        
        lats = []
        lons= []
        for i in range(len(waveforms)):
            lat_idx = waveforms['lat_bin'][i]
            lon_idx = waveforms['lon_bin'][i]
            lat = lat_bins[lat_idx]
            lon = lon_bins[lon_idx]
            lats.append(lat)
            lons.append(lon)
            
        lats = np.array(lats)+res/2
        lons = np.array(lons)+res/2
        
        pred = waveforms.pivot(index='lat_bin',columns='lon_bin',values='encoded')
        pred = pred.reindex(index=range(len(lat_bins)-1),columns=range(len(lon_bins)-1)) #Handle missing bins
        
        # Find fraction of waveform per year and make a timeseries
        wf_present, wf_counts = np.unique(pred.values,return_counts=True)
        counts_dict = {int(k): float(v)
        for k, v in zip(wf_present, wf_counts / len(pred.values.ravel()))}
        counts_dict['year']=y[j]
        fracs.append(counts_dict)
    
    
    frac_ts=pd.DataFrame(fracs)
    
    ax = plt.subplot(2, 2, n+1)
    for i in frac_ts.columns:
        if i!='year':
            mask = ~np.isnan(frac_ts[i])
            plt.plot(frac_ts['year'][mask],frac_ts[i][mask],'-o',label=str(i),linewidth=1,markersize=3)
    

    plt.grid()
    plt.legend(loc='upper right')
    if n==2 or n==3:
        plt.xlabel('Year')
    plt.ylabel('Fraction of total waveforms')
    plt.title(name)

plt.savefig('C:/Users/lauri/OneDrive - Danmarks Tekniske Universitet/Dokumenter/MSc/3 semester/Project/plots/'+'full_wf_concatenated_seasons'+'_timeseries.png',dpi=300,bbox_inches='tight')
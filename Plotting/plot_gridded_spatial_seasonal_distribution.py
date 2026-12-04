import xarray as xr
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature
import os
import pandas as pd

from matplotlib.colors import ListedColormap

all_classes = np.arange(0,21)
class_colors = {
    "0":  "#1f77b4",  # Blue
    "1":  "#ff7f0e",  # Orange
    "2":  "#2ca02c",  # Green
    "3":  "#d62728",  # Red
    "4":  "#9467bd",  # Purple
    "5":  "#8c564b",  # Brown
    "6":  "#e377c2",  # Pink
    "7":  "#7f7f7f",  # Gray
    "8":  "#bcbd22",  # Olive
    "9": "#17becf",  # Cyan
    "10": "#393b79",  # Dark blue
    "11": "#637939",  # Dark olive green
    "12": "#8c6d31",  # Dark golden brown
    "13": "#843c39",  # Dark red
    "14": "#7b4173",  # Dark purple
    "15": "#3182bd",  # Steel blue
    "16": "#31a354",  # Medium green
    "17": "#756bb1",  # Lavender purple
    "18": "#e6550d",  # Dark orange
    "19": "#969696",  # Medium gray
    "20": "#6baed6",  # Light blue
}

#%%
# Load full dataset
path = 'C:/Users/lauri/OneDrive - Danmarks Tekniske Universitet/Dokumenter/MSc/3 semester/Project/NEW_ML/predictions/'
dataset = pd.read_pickle(path+'full_waveform_FNN/full_waveform_predictions.pkl')
dataset = dataset.sort_values('time')
output_name= 'class_pred'

#%%
# Bin the data on 0.5 degree resolution grid
lat_min, lat_max = 66.5, 71.5
lon_min, lon_max = (360-49.5), (360-39)

res = 0.5
lon_bins = np.arange(lon_min,lon_max+res,res)
lat_bins = np.arange(lat_min,lat_max+res,res)

dataset['lon_bin'] = np.digitize(dataset['lon'],lon_bins,right=False)-1
dataset['lat_bin'] = np.digitize(dataset['lat'],lat_bins,right=False)-1

#%%
# Define the season and name

dataset = dataset[dataset['time'].dt.year<2026]
data = [[dataset[dataset['time'].dt.month.isin([12,1,2])],'DJF'],
                [dataset[dataset['time'].dt.month.isin([6,7,8])], 'JJA'],
                [dataset[dataset['time'].dt.month.isin([3,4,5])], 'MAM'],
                [dataset[dataset['time'].dt.month.isin([9,10,11])], 'SON']]

#%%

fig = plt.figure(figsize=(15, 15))
projection = ccrs.Mercator()

for j in range(len(data)):
    ds = data[j][0]
    name = data[j][1]
    waveforms = (ds.groupby(['lat_bin', 'lon_bin'])[output_name].agg(lambda x: x.mode().iloc[0]).reset_index())
    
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
    frac = 0.0375
    size = 15
    
    ax = plt.subplot(2, 2, j+1, projection=projection)
    
    ax.set_extent([308, 323, 66, 72], ccrs.PlateCarree())
    # ax.margins(x=0)
    
    ax.add_feature(cfeature.OCEAN)
    ax.add_feature(cfeature.LAND, edgecolor='black')
    ax.add_feature(cfeature.BORDERS, linewidth=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=1)
    gl = ax.gridlines(draw_labels = True, crs = ccrs.PlateCarree(), rotate_labels = False, x_inline = False , color = 'black',linewidth=1)#,linewidth=10)
    gl.xlabel_style = {'size':size}
    gl.ylabel_style = {'size':size}
    gl.right_labels=False
    gl.top_labels=False
    
    if j==1 or j==3:
        gl.left_labels=False
        
    
    cmap = ListedColormap([class_colors[str(k)] for k in all_classes])
    
    sc = plt.pcolormesh(lon_bins, lat_bins, pred.values, cmap = cmap, transform = ccrs.PlateCarree(),vmin=-0.5, vmax=len(all_classes)-0.5)
    
    cbar = plt.colorbar(sc, fraction = frac, pad = 0.075, location = 'bottom')  
    cbar.set_label('Waveform class', size = size)
    cbar.ax.tick_params(labelsize = size)
    cbar.set_ticks(ticks=classes,labels=[str(int(x)) for x in classes])
    plt.title(name,fontsize=size)

fig.subplots_adjust(wspace=-0.3)

plt.savefig('C:/Users/lauri/OneDrive - Danmarks Tekniske Universitet/Dokumenter/MSc/3 semester/Project/plots/'+'full_wf_concatenated_seasons'+'_spatial.png',dpi=300,bbox_inches='tight')

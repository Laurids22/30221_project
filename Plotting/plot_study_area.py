import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

#%%

lat_min, lat_max = 66.5, 71.5
lon_min, lon_max = (360-49.5), (360-39)

lat_min_area, lat_max_area = 72.5, 77.5 

size = 20
fig1 = plt.figure(figsize=(10, 10))
projection = ccrs.Mercator()
ax = plt.subplot(1,1,1,projection=projection)
border = 15
ax.set_extent([lon_min-border-5, lon_max+border+5, lat_min-border+5, lat_max+border/2], ccrs.PlateCarree())
ax.add_feature(cfeature.OCEAN)
ax.add_feature(cfeature.LAND, edgecolor='black')
ax.add_feature(cfeature.BORDERS, linewidth=1)
ax.add_feature(cfeature.COASTLINE, linewidth=1)
gl = ax.gridlines(draw_labels = True, crs = ccrs.PlateCarree(), rotate_labels = False, x_inline = False , color = 'black',linewidth=1)
gl.xlabel_style = {'size':size}
gl.ylabel_style = {'size':size}

corners = np.array([[lon_min,lat_min_area],[lon_min,lat_max_area],[lon_max,lat_max_area],[lon_max,lat_min_area],[lon_min,lat_min_area]])
x = corners[:,0]
y = corners[:,1]
plt.plot(x,y,transform = ccrs.PlateCarree(),color = 'r',label = 'Domain of study')
plt.legend(fontsize=size)


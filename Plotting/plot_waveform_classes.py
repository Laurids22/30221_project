# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 17:00:44 2026

@author: lauri
"""

import xarray as xr
import numpy as np
import os
import matplotlib.pyplot as plt
import scipy.stats as stats
import netCDF4
import sys
import random
import numpy.ma as ma
import pandas as pd
import math
import matplotlib
import matplotlib.colors as colors
import matplotlib.patches as patches
import matplotlib.ticker as ticker
from matplotlib.path import Path
from mpl_toolkits.axes_grid1 import make_axes_locatable
import time
from scipy.signal import correlation_lags
from scipy.stats import pearsonr, linregress
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
import copy
import joblib
from tqdm import trange



#%%

# Set working directory
os.chdir(r'C:/Users/lauri/OneDrive - Danmarks Tekniske Universitet/Dokumenter/MSc/3 semester/Project/NEW_ML')

# Load training dataset
dataset = xr.open_dataset('training_dataset/training_full_waveforms.nc')

# Create plot of average waveform per class
plt.figure(figsize=(20,20),dpi=300)
for i in np.unique(dataset['waveform_class_rank1_20_ku']):
    test = dataset.where(dataset['waveform_class_rank1_20_ku']==i,drop=True)
    wf = test['waveform_20_ku'].mean(dim='time_20_ku')
    plt.subplot(5,4,int(i))
    wf.plot()
    plt.title(test.waveform_class_rank1_20_ku.flag_meanings.split()[int(i)])
    plt.ylabel('Amplitude')
    plt.xlabel('Gate')  
    plt.xticks([])
    plt.yticks([])

plt.savefig('average_waveforms.png',dpi=300,bbox_inches='tight')
    

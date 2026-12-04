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
os.chdir(r'C:/Users/lauri/OneDrive - Danmarks Tekniske Universitet/Dokumenter/MSc/3 semester/Project/NEW_ML/training_dataset/')

# Load training dataset
dataset = pd.read_pickle('training_param_v2.pkl')

#%%

# Apply data quality filtering
dataset = dataset.dropna()
dataset = dataset[(dataset['LEW']!=0) & (dataset['LEW']<=50) & (dataset['LEW']>0)]
dataset = dataset[(dataset['TEW']!=0) & (dataset['TEW']<=100) & (dataset['TEW']>0)]
dataset = dataset[(dataset!=np.inf).all(axis=1)]
dataset = dataset[(dataset!=-np.inf).all(axis=1)]
dataset = dataset[(dataset['FWHM']<=100) & (dataset['FWHM']>0)]
dataset = dataset[(dataset['n_peaks']<=20) & (dataset['n_peaks']>0)]
dataset = dataset[dataset['PP']>0]
dataset = dataset[dataset['SNR']>0]
dataset = dataset.reset_index(drop=True)

# Set mask to remove waveform classes with a frequency of less than 100
counts = dataset['wf_class_r1'].value_counts()
# Apply mask to dataset
dataset = dataset[dataset['wf_class_r1'].isin(counts[counts >= 100].index)].reset_index(drop=True)
final_counts = dataset['wf_class_r1'].value_counts()
final_counts = final_counts.reset_index()
CLASSES = dataset['wf_class_r1'].unique()

# Create bar plot of waveform class distribution
plt.bar(final_counts['wf_class_r1'],final_counts['count'],)
plt.xticks(final_counts['wf_class_r1'])
plt.ylabel('Number of samples in dataset')
plt.xlabel('Waveform class')
# Save figure
plt.savefig('wf_distribution.png',dpi=300)

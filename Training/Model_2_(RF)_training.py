import numpy as np
import os
import matplotlib.pyplot as plt
import scipy.stats as stats
import netCDF4
import seaborn as sns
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
import copy
import joblib

#%%

# Set working directory
os.chdir(r'C:/Users/lauri/OneDrive - Danmarks Tekniske Universitet/Dokumenter/MSc/3 semester/Project/NEW_ML/training_dataset/')

# Load data and preprocess
dataset = pd.read_pickle('training_param_v2.pkl')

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
CLASSES = dataset['wf_class_r1'].unique()

# Set data input and output variables
feature_name = ['LEW','PP','peak_idx','n_peaks','TEW','SNR','FWHM','sig0']
output_name = ['wf_class_r1']

#%%

# Find indices for training, validation and testing. 70% of data for training, 15% for validation during training,
# and 15% for testing the trained model 

n_data = len(dataset)

indices = np.arange(n_data)

# First split of dataset: 85% training and validation, 15% testing
idx_train_val, idx_test = train_test_split(
    indices,
    test_size=0.15,
    random_state=13, stratify=dataset['wf_class_r1']
)

# Second split: 70% training, 15% validation
idx_train, idx_val = train_test_split(
    idx_train_val,
    test_size=0.17647,
    random_state=13, stratify=dataset['wf_class_r1'].iloc[idx_train_val]
)

#%%

# Extract features and targets using the indices
train_dataset_nn_X = dataset[feature_name].iloc[idx_train]
val_dataset_nn_X = dataset[feature_name].iloc[idx_val]
test_dataset_nn_X = dataset[feature_name].iloc[idx_test]

train_dataset_nn_y = dataset[output_name].iloc[idx_train]
val_dataset_nn_y = dataset[output_name].iloc[idx_val]
test_dataset_nn_y = dataset[output_name].iloc[idx_test]

train_X = train_dataset_nn_X
val_X = val_dataset_nn_X
test_X = test_dataset_nn_X

train_y = train_dataset_nn_y['wf_class_r1']
val_y = val_dataset_nn_y['wf_class_r1']
test_y = test_dataset_nn_y['wf_class_r1']

#%%

# Define RF model architecture
rf_model = RandomForestClassifier(n_estimators=300,max_depth=None,min_samples_split=5,min_samples_leaf=2,max_features='sqrt',class_weight=None,random_state=13,n_jobs=-1)
# Train RF model
rf_model.fit(train_X, train_y)
# Predict using RF model
val_predictions = rf_model.predict(val_X)

#Calculate performance metrics validation data
val_accuracy = accuracy_score(val_y,val_predictions)
print('Validation Accuracy:', val_accuracy)

# Print classification report
print(classification_report(val_y,val_predictions,zero_division=0))

#%%

# Evaluate model performance on test dataset
test_predictions = rf_model.predict(test_X)

accuracy = accuracy_score(
    test_y,
    test_predictions
)

print('Test Accuracy:', accuracy)

# Print classification report
print(classification_report(test_y,test_predictions,zero_division=0))

# Find input parameter importance
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]

plt.bar(range(len(feature_name)),importances[indices])
plt.xticks(range(len(feature_name)),np.array(feature_name)[indices],rotation=45)

plt.ylabel('Feature importance')
plt.xlabel('Input parameter')

plt.tight_layout()
plt.show()
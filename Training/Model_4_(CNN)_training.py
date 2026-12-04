# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 16:08:31 2026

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

#%%

# Set data input and output variables 
feature_name = 'waveform_20_ku'
output_name = 'waveform_class_rank1_20_ku'

# Count the number of unique waveform classes and their frequency
unique, counts = np.unique(dataset[output_name].values,return_counts=True)

# Set mask to remove waveform classes with a frequency of less than 100
class_idx = counts>=100
classes = unique[class_idx]

# Apply mask to dataset
print(len(dataset[output_name]))
dataset = dataset.where(dataset['waveform_class_rank1_20_ku'].isin(classes),drop=True)
print(len(dataset[output_name]))
#%%

# Find indices for training, validation and testing. 70% of data for training, 15% for validation during training,
# and 15% for testing the trained model 

n_data = len(dataset[feature_name])

indices = np.arange(n_data)

# First split of dataset: 85% training and validation, 15% testing
idx_train_val, idx_test = train_test_split(
    indices,
    test_size=0.15,
    random_state=13, stratify=dataset[output_name]
)

# Second split: 70% training, 15% validation
idx_train, idx_val = train_test_split(
    idx_train_val,
    test_size=0.17647,
    random_state=13, stratify=dataset[output_name].isel(time_20_ku=idx_train_val)
)

#%%

# Extract features and targets using the indices
train_dataset_nn_X = dataset[feature_name].isel(time_20_ku=idx_train).values
val_dataset_nn_X = dataset[feature_name].isel(time_20_ku=idx_val).values
test_dataset_nn_X = dataset[feature_name].isel(time_20_ku=idx_test).values

train_dataset_nn_y = dataset[output_name].isel(time_20_ku=idx_train).values
val_dataset_nn_y = dataset[output_name].isel(time_20_ku=idx_val).values
test_dataset_nn_y = dataset[output_name].isel(time_20_ku=idx_test).values


#%%

# Normalize data

train_X = train_dataset_nn_X
val_X = val_dataset_nn_X
test_X = test_dataset_nn_X

# Initialize scaler
scaler = StandardScaler()

# Fit scaler on training data
train_X = scaler.fit_transform(train_X)
# Save scaler for future use of model
joblib.dump(scaler, 'scaler.pkl')

# Apply same normalization to validation and test data
val_X = scaler.transform(val_X)
test_X = scaler.transform(test_X)


#%%

# Encode target classes

# Convert target labels to integer classes starting at zero by fitting encoder
label_encoder = LabelEncoder()
all_y = dataset[output_name].to_numpy()
label_encoder.fit(all_y)

# Save encoding for future use of model
joblib.dump(label_encoder, 'label_encoder.pkl')

# Encode training targets
tr_y = label_encoder.transform(train_dataset_nn_y)
val_y = label_encoder.transform(val_dataset_nn_y)
test_y = label_encoder.transform(test_dataset_nn_y)

n_classes = len(label_encoder.classes_)

#%%

# Set seed
seed = 13

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

#%%
# Define Pytorch model architecture

# Convert input and targets to PyTorch tensors
train_X = torch.tensor(train_X, dtype=torch.float32)
val_X = torch.tensor(val_X, dtype=torch.float32)
test_X = torch.tensor(test_X, dtype=torch.float32)

tr_y_tensor = torch.tensor(tr_y, dtype=torch.long)
val_y_tensor = torch.tensor(val_y, dtype=torch.long)
test_y_tensor = torch.tensor(test_y, dtype=torch.long)

# Add channel dimension
tr_X_tensor = train_X.unsqueeze(1)
val_X_tensor = val_X.unsqueeze(1)
test_X_tensor = test_X.unsqueeze(1)

class CNN1D(nn.Module):

    def __init__(self, n_classes):
        super().__init__()

        self.features = nn.Sequential(

            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.AvgPool1d(2),

            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AvgPool1d(2),

            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )

        # Preserve coarse positional information
        self.pool = nn.AdaptiveAvgPool1d(16)

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(128 * 16, 256),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(128, n_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)

        return x

model = CNN1D(n_classes=n_classes)

#%%

# Define loss function (cross entropy)
criterion = nn.CrossEntropyLoss()

# Define optimizer (stochastic gradient descent)
optimizer = optim.SGD(
    model.parameters(),
    lr=0.005,
    momentum=0.9,
    weight_decay=1e-4
)



#%%

# Define model training function
def train(
    model,
    criterion,
    optimizer,
    train_inputs,
    train_targets,
    val_inputs,
    val_targets,
    batch_size=128,
    epochs=200,
    patience=15
):

    dataset_size = len(train_inputs)
    val_size = len(val_inputs)

    best_val_loss = float('inf')
    patience_counter = 0

    best_model_state = copy.deepcopy(model.state_dict())

    # Store losses for plotting
    train_losses = []
    val_losses = []

    for epoch in trange(epochs):

        # Training phase
        model.train()
        permutation = torch.randperm(dataset_size)
        running_train_loss = 0

        for i in range(0, dataset_size, batch_size):

            indices = permutation[i:i + batch_size]

            batch_inputs = train_inputs[indices]
            batch_targets = train_targets[indices]

            optimizer.zero_grad()

            outputs = model(batch_inputs)

            loss = criterion(outputs, batch_targets)
            loss.backward()

            optimizer.step()

            running_train_loss += loss.item() * len(indices)

        epoch_train_loss = running_train_loss / dataset_size
        train_losses.append(epoch_train_loss)


        # Validation phase
        model.eval()
        running_val_loss = 0

        with torch.no_grad():
            for i in range(0, val_size, batch_size):

                val_batch_inputs = val_inputs[i:i + batch_size]
                val_batch_targets = val_targets[i:i + batch_size]

                val_outputs = model(val_batch_inputs)

                val_loss = criterion(
                    val_outputs,
                    val_batch_targets
                )

                running_val_loss += val_loss.item() * len(val_batch_inputs)

        epoch_val_loss = running_val_loss / val_size
        val_losses.append(epoch_val_loss)

        # Print epoch results for tracking
        print(
            f'Epoch {epoch+1}/{epochs}, '
            f'Training Loss: {epoch_train_loss:.4f}, '
            f'Validation Loss: {epoch_val_loss:.4f}'
        )


        # Early stopping counter
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            best_model_state = copy.deepcopy(model.state_dict())

        else:
            patience_counter += 1

        if patience_counter >= patience:
            print('Early stopping')
            break


    # Return best model
    model.load_state_dict(best_model_state)
    return model, train_losses, val_losses


#%%

# Run model training
model, train_losses, val_losses = train(
    model,
    criterion,
    optimizer,
    tr_X_tensor,
    tr_y_tensor,
    val_X_tensor,
    val_y_tensor,
    batch_size=128,
    epochs=200,
    patience=15
)


#%%

# Visualize training and validation loss
plt.figure(figsize=(10, 6))

plt.plot(train_losses,label='Training loss',linewidth=2)

plt.plot(val_losses,label='Validation loss',linewidth=2)

plt.xlabel('Epoch')
plt.ylabel('Cross-entropy loss')

plt.legend()
plt.grid()

plt.tight_layout()
plt.show()


#%%

# Evaluate model

model.eval()
with torch.no_grad():
    predictions = model(test_X_tensor)

# Convert logits to predicted classes
predicted_classes = torch.argmax(
    predictions,
    dim=1
).numpy()

predictions_np = predictions.numpy()


#%%

# Calculate performance metrics
true_classes = test_y_tensor.numpy()

accuracy = accuracy_score(true_classes,predicted_classes)
print('Test Accuracy:', accuracy)


# Plot confusion matrix
cm = confusion_matrix(true_classes,predicted_classes)

plt.figure(figsize=(8, 6))

plt.imshow(cm, interpolation='nearest', cmap='Blues')
plt.colorbar()

tick_marks = np.arange(n_classes)

plt.xticks(tick_marks,label_encoder.classes_,rotation=45)

plt.yticks(tick_marks,label_encoder.classes_)

plt.xlabel('Predicted class')
plt.ylabel('True class')

plt.tight_layout()
plt.show()


# Print classification report

print(
    classification_report(
        true_classes,
        predicted_classes,
        labels=np.arange(n_classes),
        target_names=[str(c) for c in label_encoder.classes_],
        zero_division=0
    )
)

#%%

# Save best model weights
torch.save(model.state_dict(), 'CNN_weights.pth')

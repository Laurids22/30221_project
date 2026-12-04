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


#%%

# Normalize data
# Convert features to NumPy arrays
train_X = train_dataset_nn_X.to_numpy(dtype=np.float32)
val_X = val_dataset_nn_X.to_numpy(dtype=np.float32)
test_X = test_dataset_nn_X.to_numpy(dtype=np.float32)

# Initialize scaler
scaler = StandardScaler()

# Fit scaler on training data
train_X = scaler.fit_transform(train_X)
# Save scaler for future use of model
joblib.dump(scaler, 'param_FNN_scaler.pkl')

# Apply same normalization to validation and test data
val_X = scaler.transform(val_X)
test_X = scaler.transform(test_X)


#%%

# Encode target classes

# Convert target labels to integer classes starting at zero by fitting encoder
label_encoder = LabelEncoder()
all_y = dataset[output_name[0]].to_numpy()
label_encoder.fit(all_y)

# Save encoding for future use of model
joblib.dump(label_encoder, 'param_FNN_label_encoder.pkl')

# Encode training targets
tr_y = label_encoder.transform(train_dataset_nn_y[output_name[0]].to_numpy())
val_y = label_encoder.transform(val_dataset_nn_y[output_name[0]].to_numpy())
test_y = label_encoder.transform(test_dataset_nn_y[output_name[0]].to_numpy())

n_classes = len(label_encoder.classes_)


#%%

# Convert input and targets to PyTorch tensors
tr_X_tensor = torch.tensor(train_X, dtype=torch.float32)
val_X_tensor = torch.tensor(val_X, dtype=torch.float32)
test_X_tensor = torch.tensor(test_X, dtype=torch.float32)

tr_y_tensor = torch.tensor(tr_y, dtype=torch.long)
val_y_tensor = torch.tensor(val_y, dtype=torch.long)
test_y_tensor = torch.tensor(test_y, dtype=torch.long)


#%%

# Set seed
seed = 13

random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)

#%%

# Define Pytorch model architecture
class SimpleFFN(nn.Module):

    def __init__(self, input_size, output_size):

        super().__init__()

        self.input_seq = nn.Sequential(

            nn.Linear(input_size, 200),
            nn.ReLU(),
            
            nn.Dropout(p=0.1),

            nn.Linear(200, 200),
            nn.ReLU(),

            nn.Dropout(p=0.1),

            nn.Linear(200, 200),
            nn.ReLU(),
            
            nn.Dropout(p=0.1),

            nn.Linear(200, output_size)
        )

    def forward(self, x):

        return self.input_seq(x)

# Define model using input and output
model = SimpleFFN(
    input_size=len(feature_name),
    output_size=n_classes
).to('cpu')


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
    patience=5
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
    patience=5
)


#%%

# Visualize training and validation loss

plt.figure(figsize=(10, 6))

plt.plot(train_losses,label='Training loss',linewidth=2)

plt.plot(val_losses,label='Validation loss',linewidth=2)

plt.xlabel('Epoch')
plt.ylabel('Cross-entropy loss')

plt.title('Training and Validation Loss')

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
torch.save(model.state_dict(), 'param_FNN_weights.pth')

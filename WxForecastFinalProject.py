#!/usr/bin/env python
# coding: utf-8

# # CS549 Machine Learning
# # <b> Final Project: Code
# #**Student: Jorge Arellano**
## Weather Prediction: Will It Rain Tomorrow?
### Overview
This notebook implements and evaluates a machine learning model to predict whether it will rain the next day using historical weather data. The goal is to compare model performance and analyze prediction accuracy.

### Dataset
The model uses daily weather observations including temperature, humidity, wind speed, and pressure.

### Model
[logistic regression / neural network] trained with [BCEWithLogitsLoss], and evaluate it on a held-out test set.

### File Structure
- Training: model training and loss tracking
- Testing: evaluation on test data
- Results: predictions and analysis

### How to Run
Run cells from top to bottom. All preprocessing and training steps are included.

# # README:
# **Requirements**
# - Python 3.9+
# - numpy, pandas, scikit-learn, torch
# 
# **Data Files**
# This project uses two datasets:
# - `train_weather.csv`
# - `test_weather.csv`
# 
# **Running the Project**
# 1. Open `WxForecastFinalProject.ipynb`.
# 2. **Update the dataset paths** in the following cell:
# ```python
# train_path = r"PATH_TO_YOUR_FOLDER/train_weather.csv"
# test_path  = r"PATH_TO_YOUR_FOLDER/test_weather.csv"
# resource https://www.kaggle.com/competitions/weather-forecast/data?select=train_weather.csv 

# In[1]:


get_ipython().system('pip install numpy pandas scikit-learn torch')


# In[2]:


import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim


# ## Load training data 

# In[3]:


# Load training dataset
train_path = r"C:\Users\mascu\OneDrive\Desktop\ML project\ML project almos complete\train_weather\train_weather.csv" # add your training .csv here
df = pd.read_csv(train_path)  # assign to dataframe

# Established string of 11 weather features input for rain forecast
feature_cols = [
    "MinTemp", "MaxTemp",
    "Rainfall",
    "WindSpeed9am", "WindSpeed3pm",
    "Humidity9am", "Humidity3pm",
    "Pressure9am", "Pressure3pm",
    "Temp9am", "Temp3pm"
]
target_col = "RainTomorrow" # binary prediction (y)

# Retains only the columns we need, then drop any rows with NaNs in them and drops missing values in the data
df = df[feature_cols + [target_col]].dropna()

# Ensure target is numeric 0 or 1
df[target_col] = df[target_col].astype(int)

# Create and assign X total number of samples and features y column for the target outpu from the cleaned data
X = df[feature_cols].values
y = df[target_col].values

print("After dropna:")
print("X shape:", X.shape)
print("y shape:", y.shape)
print("Unique labels:", np.unique(y))



EXPECTED: for full training load data
X shape: (105032, 11)
y shape: (105032,)
Unique labels: [0 1]
# ## Train/test split + Scaling

# In[4]:


# Train- internal subset test split for overfitting and choosing thresholds
# using only 80% of training 20%internally for test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features standarizing mean = 0 with a standard deviation = 1 applied to both train/test
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Convert to PyTorch tensors using standard float32
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)

X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)



# ## Model with ReLU + BCE + Adam

# In[5]:


input_dim = X_train.shape[1]   # X_train is NumPy array should be 11 features per day
hidden_dim = 16  # 16 Internal neurons the model uses

class WeatherNet(nn.Module):
    def __init__(self, input_dim, hidden_dim): # initilize the model , 11 features, 16 hidden layers
        super().__init__()
        self.net = nn.Sequential( 
            nn.Linear(input_dim, hidden_dim), # Wx + b
            nn.ReLU(),                       # max(0,x)
            nn.Linear(hidden_dim, 1)        # < skippe Sigmoid, final conncted layer z = W_2+b_2
        )

    def forward(self, x):
        return self.net(x)  # logits(trianing, validation, inference)

model = WeatherNet(input_dim, hidden_dim) # creates instance of WeatherNet initalizez all layers

criterion = nn.BCEWithLogitsLoss() # Defines the loss combines Sigmoid activation+binay cross-entropy loss
optimizer = optim.Adam(model.parameters(), lr=0.001) # Accelerates training using learnable weights/biases

model # displays the achitecture

^Expected output the layer structure of the model.^
# ## Training Loop with (Loss)

# In[6]:


num_epochs = 50 # noticed low training loss plateaued at this amount
batch_size = 32 #foreward pass on total samples/32= epoch =loss, backpropagation, Adam weights

def get_batches(X, y, batch_size): # implementation of Mini-Batch Gradient Descent (MBGD)
    n = X.shape[0]
    indices = np.random.permutation(n) # random smaple indices
    for start in range(0, n, batch_size): 
        end = start + batch_size
        batch_idx = indices[start:end]
        yield X[batch_idx], y[batch_idx]

for epoch in range(1, num_epochs + 1): # iterataion
    model.train() # model in trianing mode
    epoch_loss = 0.0 # accumulation of all batches in epoch

    for xb, yb in get_batches(X_train_t, y_train_t, batch_size): # training loop xb(32,11), yb(32,1)
        optimizer.zero_grad()
        logits = model(xb)           # forward pass raw outputs 
        loss = criterion(logits, yb) # internal sigmoid
        loss.backward()              # backprop
        optimizer.step()             # Adam updates weights momentum and variance terms
        epoch_loss += loss.item() * xb.size(0) # convert batch loss to scalar

    avg_loss = epoch_loss / X_train_t.size(0)

    if epoch % 10 == 0 or epoch == 1:
        print(f"Epoch {epoch:3d} | Train loss: {avg_loss:.4f}")

Expected output 50 Epoch runs with Train loss for each 10 run.
# ## Evaluate on Train + Test Data

# In[7]:


from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

model.eval()
with torch.no_grad():
    # Get logits on the test set
    logits_test = model(X_test_t)
    probs_test = torch.sigmoid(logits_test)          # convert logits → probabilities in [0, 1]
    preds_test = (probs_test >= 0.5).float()         # threshold at 0.5 → 0 or 1

# Move to CPU + NumPy for sklearn
y_true = y_test_t.cpu().numpy()
y_pred = preds_test.cpu().numpy()

# Flatten (sklearn expects 1D arrays)
y_true = y_true.ravel()
y_pred = y_pred.ravel()

print("Test accuracy:", accuracy_score(y_true, y_pred))
print("\nConfusion matrix:\n", confusion_matrix(y_true, y_pred))
print("\nClassification report:\n", classification_report(y_true, y_pred, digits=4))


# ## Eval internal training

# In[8]:


model.eval()
with torch.no_grad():
    # Forward pass
    train_logits = model(X_train_t)
    test_logits = model(X_test_t)

    # Compute losses (criterion expects logits)
    train_loss = criterion(train_logits, y_train_t).item()
    test_loss = criterion(test_logits, y_test_t).item()

    # Convert logits → probabilities
    train_probs = torch.sigmoid(train_logits)
    test_probs = torch.sigmoid(test_logits)

    # Convert probabilities → class labels
    train_pred_labels = (train_probs >= 0.5).float()
    test_pred_labels = (test_probs >= 0.5).float()

    # Calculate accuracy
    train_acc = (train_pred_labels.eq(y_train_t).sum().item() / y_train_t.size(0))
    test_acc = (test_pred_labels.eq(y_test_t).sum().item() / y_test_t.size(0))

print(f"Final train loss: {train_loss:.4f}, accuracy: {train_acc:.3f}")
print(f"Final test  loss: {test_loss:.4f}, accuracy: {test_acc:.3f}")



# # Load Test data

# In[9]:


# Load the real test dataset
test_path = r"C:\Users\mascu\OneDrive\Desktop\ML project\ML project almos complete\test_weather\test_weather.csv"   
df_test = pd.read_csv(test_path)

# Select the same features as training
df_test = df_test[feature_cols].copy()

# Drop or fill missing values in test data
df_test = df_test.dropna()

# Convert to numpy
X_real_test = df_test.values

# IMPORTANT: Use the same scaler fitted on training data
X_real_test = scaler.transform(X_real_test)

# Fix any NaNs or infs created during scaling
X_real_test = np.nan_to_num(X_real_test, nan=0.0, posinf=0.0, neginf=0.0)

# Convert to tensor
X_real_test_t = torch.tensor(X_real_test, dtype=torch.float32)

# Make predictions
model.eval()
with torch.no_grad():
    logits = model(X_real_test_t)
    probs = torch.sigmoid(logits).numpy().ravel()
    preds = (probs >= 0.5).astype(int)

# Attach predictions to the dataframe
df_test["RainTomorrow_Pred"] = preds
df_test["RainTomorrow_Prob"] = probs

df_test.head()


# # Current weather is added from the website below (real weather data) to further test its accuracy:
# 
# Hyperlinks to the truth data. Random days were selected with confirmed rain the following day.
# - [BOM Weather Data – Sydney](https://www.bom.gov.au/climate/dwo/202511/html/IDCJDW2124.202511.shtml)
# - [Sydney Historic Weather – TimeAndDate](https://www.timeanddate.com/weather/australia/sydney/historic)
# 
# 
# 

# In[10]:


# Create a 2x11 matrix for the two days: Manual test case Location Sydney New South Wales, Australia 
# "MinTemp", "MaxTemp","Rainfall","WindSpeed9am", "WindSpeed3pm","Humidity9am", "Humidity3pm","Pressure9am", "Pressure3pm","Temp9am", "Temp3pm"]

manual_data = np.array([
    [15.9, 22.4, 4.8, 13, 20, 75, 77, 1019.2, 1016.2, 20.8, 21.4],   # Nov 22, 2025 (rain on 23rd → 1)
    [17.2, 28.9, 0.0, 43, 17, 69, 71, 1001.8, 997.6, 22.4, 24.2],    # Nov 25, 2025 (rain on 26th → 1)
    [15.0, 24.6, 0.0, 15, 30, 35, 28, 1006.6, 1002.8, 20.7, 22.8],   # Dec 1, 2025 (no rain on 2nd → 0)
    [14.0, 26.3, 0.0, 9, 26, 55, 48, 1020.2, 1016.6, 19.4, 25.4]     # Dec 3, 2025 (no rain on 4th → 0)
])

# Ground truth next-day rain labels for those dates
ground_truth = np.array([1, 1, 0, 0])

# Scale using the SAME scaler as training
manual_scaled = scaler.transform(manual_data)

# Convert to tensor
manual_tensor = torch.tensor(manual_scaled, dtype=torch.float32)

# Model prediction
model.eval()
with torch.no_grad():
    logits = model(manual_tensor)
    probs = torch.sigmoid(logits).numpy().ravel()
    preds = (probs >= 0.5).astype(int)

# Compare predictions to ground truth
correct = (preds == ground_truth).astype(int)
accuracy = correct.mean()

print("Ground Truth Labels:     ", ground_truth)
print("Model Predictions:       ", preds)
print("Model Probabilities:     ", probs)



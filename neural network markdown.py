# %% [markdown]
# # Import Libraries

# %%
# Import library

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader, TensorDataset

# %% [markdown]
# # Simulation - formulas

# %%
# Simulation

np.random.seed(0)

x1 = np.linspace(start = -3, stop = 3, num = 200) # from -3 to 3 with 200 datapoints

x2 = np.linspace(start = 1, stop = 4, num = 200) # from 1 to 4 with 200 datapoints

 

y1 = 3*x1 + 4*x2**2 + np.random.normal(loc = 0, scale = 3, size = x1.size) # y1 with random

y2 = -2*x2**2 - 10*x1 - np.random.normal(loc = 0, scale = 5, size = x2.size) # y2 with random

y3 = x2**3 + np.random.uniform(low = -3, high = 3, size = x1.size) # y3 with random

# %%

plt.plot(x2, y3) # plot data

plt.show()

# %% [markdown]
# # Generate new data

# %%
# design nn module

class MyModule(nn.Module): # use one model for 2 outputs

    def __init__(self, hidden_size): # module initialized by hidden_size
        super(MyModule, self).__init__() # initialize module, 2 hidden layers with different activation functions

        self.hidden_layer = nn.Sequential( # multiple steps with hidden layers (sequence of layers)
            nn.Linear(2, hidden_size), # x = (200, 2) * (2, hidden_size) -> (200, hidden_size)
            nn.Sigmoid(), # Sigmoid activation function
            nn.Linear(hidden_size, hidden_size), # (200, hidden_size) * (hidden_size, hidden_size) -> (200, hidden_size)
            nn.ReLU(), # ReLU activation function
            nn.Linear(hidden_size, 3) # (200, hidden_size) * (hidden_size, 3) -> (200, 3)
        )
    
    def forward(self, input): # forward step
        y_predicted = self.hidden_layer(input) # predicted value after running through hidden layers
        return y_predicted

# %% [markdown]
# # Train using epoch and batch

# %%
X = np.matrix([x1, x2]) # convert x into matrix
X.shape # must be transformed
X = X.T
X.shape

# %%
Y = np.matrix([y1, y2, y3]) # matrix of y values
Y = Y.T
Y.shape

# %%
x_torch = torch.from_numpy(X).float().reshape((-1, 2)) # convert to torch for X and Y
y_torch = torch.from_numpy(Y).float().reshape((-1, 3))

# %%
x_torch

# %%
y_torch

# %% [markdown]
# # Training

# %%
dataset = TensorDataset(x_torch, y_torch) # create dataset
Loader = DataLoader(dataset, batch_size = 100, shuffle = True)

 
# Training Setup
model = MyModule(5) # hidden_size = 5
criterion = nn.MSELoss() # mean squared error
optimizer = torch.optim.Adam(model.parameters(), lr=0.1) # Adam optimizer with learning rate of 0.1

# Training Loop

loss_history = []

for epoch in range(500): # 500 epochs
    for i, (x, y) in enumerate(Loader):
        optimizer.zero_grad() # reset to zero at each epoch

    # 1. Forward 
    y_pred = model(x) # execute mymodule on x values
    loss = criterion(y_pred, y) # mean squared error loss

    # 2. Backward
    loss.backward()

    # 3. Step
    optimizer.step()

    # Record loss
    loss_history.append(loss.item())

    if (i % 1 == 0):
        print(f"Epoch {epoch+1}, Batch {i+1}/{len(Loader)}, Loss = {loss.item():.4f}")

plt.plot(loss_history) # plot to ensure elbow shape

# %% [markdown]
# # Evaluation

# %%
model.eval()

y_predicted = model(x_torch)
y_predicted = y_predicted.detach().numpy() # convert to numpy - predicted values of y1, y2, and y3

y = y_torch.detach().numpy() # convert to numpy

y_predicted

# %% [markdown]
# # Graphs

# %%
plt.scatter(y1, y_predicted[:,0]) # compare predicted y values in 1st column to actual y1
plt.axline((0,0), slope = 1, c = "red")

# %%
plt.scatter(y2, y_predicted[:,1]) # compare predicted y values in 2nd column to actual y2
plt.axline((0,0), slope = 1, c = "red")

# %%
plt.scatter(y3, y_predicted[:,2]) # compare predicted y values in 3rd column to actual y3
plt.axline((0,0), slope = 1, c = "red")

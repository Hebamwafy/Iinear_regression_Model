import numpy as np
import matplotlib.pyplot as plt 
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import SGDRegressor , LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from mpl_toolkits.mplot3d import Axes3D

#PyTorch for optimizers comparison and differentiation

import torch
import torch.nn as nn
import torch.optim as optim
plt.style.use('dark_background')

#for reproducibility
np.random.seed(42)
torch.manual_seed(42)

print ("All libraries imported successfully")
print (f"PyTorch version:: {torch.__version__}")

# Load California housing dataset
california= fetch_california_housing()
X = california.data
y = california.target
feature_names = california.feature_names
print(f"Dataset loaded successfully and No.Samples:{X.shape[0]:,}")
print(f"No.Features:{X.shape[1]}")

#look at first 5 samples 
print("First 5 samples of the dataset:")
for i in range(5):
    print(f"House {i+1}:")
    for j ,name in enumerate(feature_names):
        print(f"  {name}: {X[i,j]:.2f}")
    print(f" price: ${y[i]*100000:,.0f}")
    print()
print ("Feature Statistics:\n")
print(f"{'features:':<15} {'mean':<12} {'std':<12}{'min':<12} {'max':<12}")
print ("="*63)
for i , name in enumerate (feature_names):
    print(f"{name:<15} {np.mean(X[:,i]):<12.2f} {np.std(X[:,i]):<12.2f} {np.min(X[:,i]):<12.2f} {np.max(X[:,i]):<12.2f}")
print(f"\n{'Target (price):':<15} {np.mean(y):<12.2f} {np.std(y):<12.2f} {np.min(y):<12.2f} {np.max(y):<12.2f}")

#Visualize the relationship between the features and target variable using correlation 

correlation=[]
for i in range (X.shape[1]):
    corr=np.corrcoef(X[:,i],y )[0,1]
    correlation.append(corr)

sorted_indices=np.argsort(np.abs(correlation))[::-1]
print("Features Ranked by Correlation with Price:\n")
print(f"{'Rank':<6} {'Features':<15}{'Correlation':<12}")
print ("="*35)

for rank,idx in enumerate(sorted_indices,1):
    print(f"{rank:<6} {feature_names[idx]:<15} {correlation[idx]:>+11.3f}")

print(f"\n Key Insights: {feature_names[sorted_indices[0]]} has the strongest correlation with the price!")

#visualize
fig , axes =plt.subplots(2,4, figsize=(20,10))
axes=axes.flatten()

for i,(ax , name) in enumerate(zip(axes, feature_names)):
    indices=np.random.choice(X.shape[0],1000 , replace=False)
    ax.scatter(X[indices,i],y[indices],alpha=0.3 , s=10,c='cyan')
    ax.set_xlabel(name,fontsize=12)
    ax.set_ylabel("Price (100k$)",fontsize=12)
    ax.set_title(f"{name} vs Price\nCorrelation: {correlation[i]:.3f}",fontsize=14)
    ax.grid(True,alpha=0.3)
plt.tight_layout()
plt.show()

import numpy as np
import matplotlib.pyplot as plt 
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import SGDRegressor , LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from mpl_toolkits.mplot3d import Axes3D

california = fetch_california_housing()
X = california.data
y = california.target
feature_names = california.feature_names

x_medinc = X[:,0]
y_price = y

np.random.seed(42)
w= np.random.rand()
b= np.random.rand()

# Hyperparameters
learning_rate = 0.01
epoches= 1000
n= len(x_medinc)

#Store Cost history
cost_history = []

print (f"initial weight: {w}, initial bias: {b}")
print (f"Learning rate:{learning_rate},Epoches:{epoches}")
print (f"initial cost: {np.mean((w*x_medinc + b - y_price)**2):.4f}")
print ("Starting training loop...")

for epoche in  range (epoches):
    y_pridect = w*x_medinc + b
    error = y_pridect - y_price
    grad_w = np.mean(error * x_medinc)
    grad_b = np.mean(error)
    w -= learning_rate * grad_w
    b -= learning_rate * grad_b
    cost = 0.5 *np.mean(error**2)
    cost_history.append(cost)

    #print progress every 100 epoches
    if (epoche+1) % 100 == 0 or (epoche==0):
        print (f"Epoch {epoche+1}/{epoches}, Cost: {cost:.4f}, w: {w:.4f}, b: {b:.4f}")

print ("Training completed!")
print (f"Final weight: {w:.4f}, Final bias: {b:.4f}")
print (f"Final cost: {cost_history[-1]:.4f}")

#plotting Data 
fig , axes= plt.subplots(1,2, figsize=(18,6))
#plot 1 : Data and regression line
ax1= axes[0] 
indices = np.random.choice(n, size= 2000 , replace=False)
ax1.scatter(x_medinc[indices], y_price[indices], alpha=0.3 ,s=10 , c='cyan', label='Actual Data Points')

#plot fitting line
x_line = np.linspace(x_medinc.min(), x_medinc.max(), 100)
y_line= w* x_line + b
ax1.plot(x_line, y_line, color='red', label='Fitted Line')
ax1.set_xlabel('MedInc (Median Income)')
ax1.set_ylabel('Price (in $100K)')
ax1.set_title('Linear Regression Fit Income Vs Price')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

#plot 2 Cost Convergence
ax2= axes[1]
ax2.plot(cost_history, color='lime',linewidth=2)
ax2.set_xlabel('Epochs',fontsize=12)
ax2.set_ylabel('Cost (MSE)', fontsize=12)
ax2.set_title('Cost Convergence over Epochs', fontsize=12)
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

#make predections on new Data 
test_income = np.array([2.0, 4.0, 6.0, 8.0])
test_predictions = w * test_income +b
print("predictions for new data:\n")
for income , pred in zip(test_income , test_predictions):
    print (f"MedInc:{income:.1f} -> Predicted Price :$ {pred*100000:.2f} ")

print (f"\n Interpretation: For Every $10,000 increase in median income , the predicted house price increases by approximately ${w*100000:.2f} on average according to our model!")





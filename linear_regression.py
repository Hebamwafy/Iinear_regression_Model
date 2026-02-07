import numpy as np 
import matplotlib.pyplot as plt
import time
plt.style.use('dark_background')
print("✓ Libraries imported successfully!")
print(f"NumPy version: {np.__version__}")
print(f"Matplotlib version: {plt.matplotlib.__version__}")

# pyhton_list = [1, 2, 3, 4, 5]
# numpy_array = np.array(pyhton_list)
# print (f"python_list ={pyhton_list}")
# print (f"type: {type(pyhton_list)}")
# print (f"numpy_array =", numpy_array)
# print (f"type:", type(numpy_array))
# print(f"Data type inside :{numpy_array.dtype}")

# wieghts=np.array([0.5, 0.3, 0.8, 0.1])
# zeros_array=np.zeros(5)
# ones_array=np.ones(3)
# range_array=np.arange(0,10,2)
# print(f"weights:{wieghts}")
# print(f"zeros_array:{zeros_array}")
# print(f"ones_array:{ones_array}")
# print(f"range_array:{range_array}")

#-------Excercise 1: Create a 3x3 numpy array with values ranging from 1 to 9-------
# data = np.array([
#     [10, 20, 30],
#     [40, 50, 60],
#     [70, 80, 90],
#     [100, 110, 120],
#     [130, 140, 150]
# ])
# first_sample=data[0]
# last_column=data[:,-1]
# middle_value=data[2,1]
# first_two_samples=data[0:2,:]
# print(f"First sample: {first_sample}")
# print(f"Last column: {last_column}")
# print(f"Middle value: {middle_value}")
# print(f"First two samples:\n{first_two_samples}")

#-------Excercise 2: Normalization data min-max technique-------
# data=np.array([10,20,30,40,50])
# data_min=data.min()
# data_max=data.max()
# normalized_data=(data-data_min)/(data_max-data_min)
# print(f"original data:{data}")
# print(f"data min:{data_min}")
# print(f"data max:{data_max}")
# print(f"normalized data:{normalized_data}")
# #-------Excercise 3: Standardization technique-------
# mean=data.mean()
# std=data.std()
# standardized_data=(data-mean)/std
# print(f"mean:{mean}")
# print(f"std:{std}")
# print(f"standardized data:{standardized_data}")
# print (f"new mean:{standardized_data.mean()}")
# print (f"new std:{standardized_data.std()}")
#-------Mean Squared Error (MSE) Calculation-------
# def mean_squared_error(y_true, y_pred):
#     mean_squared_error=np.mean((y_true - y_pred) **2)
#     return mean_squared_error

# true_values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
# predictions = np.array([1.1, 2.2, 2.9, 4.3, 4.8])
# mse = mean_squared_error(true_values, predictions)

# print(f"True values: {true_values}")
# print(f"Predictions: {predictions}")
# print(f"MSE: {mse:.4f}")
# mse1 = mean_squared_error(np.array([1, 2, 3]), np.array([1, 2, 3]))
# assert abs(mse1 - 0) < 0.01, "MSE of perfect predictions should be 0"
# print (f"MSE test 1 passed: {mse1}")
# mse2 = mean_squared_error(np.array([0, 0, 0]), np.array([1, 1, 1]))
# assert abs(mse2 - 1.0) < 0.01, "MSE incorrect"
# print (f"MSE test 2 passed: {mse2}")
# mse3 = mean_squared_error(np.array([1, 2, 3, 4]), np.array([2, 3, 4, 5]))
# assert abs(mse3 - 1.0) < 0.01, "MSE incorrect"
# print (f"MSE test 3 passed: {mse3}")
# print("✓ Exercise 3.2 passed!")
#-------Excersice 3.3: min_max_normalize function-------
# 
#---------------Excercise 3.4: Linear Regression-------
plt.style.use('dark_background')
x=np.arange(1,11)
y=np.arange(1,11)

plt.figure(figsize=(20,9),dpi=100)
plt.subplot(1,2,1),
plt.plot(x, y,'oy', markersize=8, label='Data Points')
plt.title('Data Points', fontsize=16)

np.random.seed(2)
w= np.random.rand(1)[0]
b= np.random.rand(1)[0]

eta=0.01
epoches=1000
costVal=np.zeros(epoches)

for i in range(epoches):
    yhat= (w*x) + b
    w = w - eta *(yhat - y)@ x / len(x)
    b = b - eta * (np.mean(yhat - y))

    costVal[i]=0.5 *(np.mean((yhat - y) **2))
    if costVal[i]<0.001:
        
        break
xvals=np.arange(-10,11)
yvals= (w*xvals) + b
plt.plot(xvals, yvals, '-r', label='Fitted line')
plt.xlabel('X-axis')
plt.ylabel('Y-axis')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1,2,2)
plt.plot(range(1,i+2) , costVal[:i+1])
plt.xlabel('Epochs')
plt.ylabel('Cost Value')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"Final weights: {w:.4f}")
print(f"Final bias: {b:.4f}")
print(f"Final cost value: {costVal[i]:.4f}")
print(f"training stopped at epoches: {i+1}")

import numpy as np
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d as Axes3D

from dense import Dense
from act_functions import tanh
from losses import mse, mse_prime
from network import train, predict

from noisy_xor_inputs import noisy_xor_input_generator

'''
xor_input_values = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
])

xor_output_values = np.array([
    [0],
    [1],
    [1],
    [0]
])

'''
#here we implement Noisy XOR
total_samples = 100
xor_input_values, xor_output_values = noisy_xor_input_generator(total_samples)


X = np.reshape(xor_input_values,(total_samples,2,1)) 
Y = np.reshape (xor_output_values, (total_samples,1,1))

for z in range(0, total_samples-1):
    print(f"Sam ple {z + 1}:{X[z]}, {Y[z]}")

network = [
    Dense(2,3), #Two inputs (x1 and x2) and three output nodes
    tanh(),     #Activation Layer, using tanh() 
    Dense(3,1), #Hidden Layer, with three inputs, one output
    tanh()      # Activation Layer
]

#train
train(network, mse, mse_prime, X, Y, epochs=1000, lr=0.01)

# decision boundary plot
points = []
for x in np.linspace(0, 1, 20):
    for y in np.linspace(0, 1, 20):
        z = predict(network, [[x], [y]])
        points.append([x, y, z[0,0]])

points = np.array(points)

fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")
ax.scatter(points[:, 0], points[:, 1], points[:, 2], c=points[:, 2], cmap="winter")
plt.show()








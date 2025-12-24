import numpy as np
from layer import Layer

class Dense(Layer):
    def __init__(self, input_size, output_size):
        self.weights = np.random.randn(output_size, input_size)
        self.bias = np.random.randn(output_size, 1)

    def forward(self, input):
        self.input = input
        output = np.dot(self.weights, self.input) +self.bias
        return output
    
    def backward(self, out_grad, lr):
        weight_grad = np.dot(out_grad, self.input.T)
        input_grad = np.dot(self.weights.T, out_grad)
        self.weights -= lr*weight_grad 
        self.bias -= lr*out_grad
        return input_grad
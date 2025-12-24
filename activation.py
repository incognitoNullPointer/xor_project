import numpy as np
from layer import Layer

class Activation(Layer):
    def __init__(self, act, act_prime):
        self.act = act
        self.act_prime = act_prime
    
    def forward(self, input):
        self.input = input
        return self.act(self.input)
    
    def backward(self, out_grad, lr):
        func_grad = np.multiply(out_grad, self.act_prime(self.input))
        return func_grad
    
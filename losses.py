import numpy as np

def mse(y_true, y_pred):
    diff = y_true - y_pred
    diff_sq = np.power(diff, 2)
    loss = np.mean(diff_sq)
    return loss

def mse_prime(y_true, y_pred):
    diff = y_pred - y_true
    size = np.size(y_true)
    loss_prime = 2*diff/size
    return loss_prime
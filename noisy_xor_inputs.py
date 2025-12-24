import numpy as np

def y_label(X_val):
    x1 = X_val[0]
    x2 = X_val[1]
    x1_bool = x1 > 0.5 #True if x1 greater than 0.5
    x2_bool = x2 > 0.5 #True if x2 greater than 0.5
    #NOTE the "^" operator performs XOR 
    y_xor_output = x1_bool ^ x2_bool
    #the "int" casting converts the boolean value into an int 1 or 0
    return int(y_xor_output)

def noisy_xor_input_generator(num_samples):

    xor_midpoints =[
        [0.0,0.0],
        [0.0,1.0],
        [1.0,0.0],
        [1.0,1.0]
    ]

    X = np.zeros((num_samples, 2))
    Y = np.zeros(num_samples, dtype=int)

    for num in range(num_samples):
        rand_val = np.random.randint(0,4)
        cntr = xor_midpoints[rand_val] 

        #create code to generate random gaussian noise
        avg = 0
        sig = 0.1
        size = 2
        #here we generate the random variables
        noise_val = np.random.normal(avg, sig, size)

        X[num] = cntr + noise_val
        Y[num] = y_label(X[num])

    return X, Y
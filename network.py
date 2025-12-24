def predict(network, input):
    #since the output of the previous layer is the input
    #we set the input equal to the ouutput
    output = input 
    for layer in network:
        output = layer.forward(output)
    return output

'''
***
train: 
trains the neural network
*************************
network: contains all layers of the network, comprised of "layer" objects
loss: loss function that calculates the error
loss_prime: the derivative of the loss function
            used in updating weights during back prop
x_train/y_train: training set
epoch: number of iterations to train network
lr: learning rate
'''
def train(network, loss, loss_prime, x_train, y_train, epochs, lr, verbose = True):
    err_hist = [] 
    for itr in range(epochs):
        error = 0
        for x, y, in zip(x_train, y_train):
            #forward propogation
            output = predict(network, x)
            #error loss calculation
            error += loss(y, output)
            #backward propogation 
            grad = loss_prime(y, output)
            for layer in reversed(network):
                grad = layer.backward(grad, lr)

        error /= len(x_train) #error = error / len(x_train)
        err_hist.append(error)

        #the if statement below prints out the error during that epoch
        '''
        if verbose:
            print(f"{itr + 1}/{epochs}, error={error}")
            '''       
    #here we train the network
    return err_hist
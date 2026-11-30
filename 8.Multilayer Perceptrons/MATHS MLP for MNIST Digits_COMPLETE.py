# This code implements a mulitlayer perceptron from scratch (no machine learning libraries) with the goal of classifying
# handwritten digits using the MNIST dataset.

# --- CORE CONCEPTS --- #
# Training images are 28x28 pixels in size, giving 784 pixel values.
# Each of the 784 pixel values can be represented by a number from 0-255, with 0 being completely black and 255 being completely white.

# Given that there are 'm' training images, the dataset of images can be represented by a matrix with number of rows 'm' where each row represents
# one training image with 784 columns.

# For this example, the matrix will be transposed so that 'm' columns represent each training image in the dataset, and each column has 784 rows 
# corresponding to the different pixel values in an image.

# These values will be passed into a neural network that will learn to predict which handwritten digit 784 values represent.


# --- THE NEURAL NETWORK --- #

# The neural network being used is a multi-layer perceptron, with two fully connected layers.
# The input layer will have 784 nodes, one for each pixel value.
# The hidden layer will consist of 10 nodes.
# The final output layer will also consist of 10 nodes, each one representing one of the 10 digits the network can predict.

# After passing a column of numbers through the network, the neuron in the output layer with the highest value is the model's prediction.


# --- IMPORTING LIBRARIES --- #

import numpy as np
# Allows the use of more complex maths functions such as matrices.

import pandas as pd
# Used for reading the dataset contained in the same folder as this code.

from matplotlib import pyplot as plt
# Used for plotting graphs.


# --- IMPORTING AND SPLITTING DATASETS --- #

# Both training and testing datasets contain 'm' rows of 784 numbers from 0-255 representing the pixels, and 1 row of 
# 784 numbers from 0-9, representing the digit that was drawn.

training_data_csv = pd.read_csv("mnist_train.csv")
# Imports the training data as a csv file.

training_data_raw = np.array(training_data_csv)
# Converts the csv file into a numpy array that allows for linear algerbra to be performed on it.

m, n = training_data_raw.shape
# m = number of training examples (number of rows)
# n = number of features (784) + 1 for the label (number of columns)

np.random.shuffle(training_data_raw)
# Randomly shuffles the data

training_data = training_data_raw.T
# Transposes the numpy array so that each column is a training example, rather than each row.

X_train = training_data[1:n] /255
# Creates a numpy array containing only the values for each example and not the labels.

Y_train= training_data[0]
# Creates a numpy array containing only the labels of the dataset - a list of numbers from 0-9


# PERFORMS THE SAME STEPS AS WITH THE TRAINING DATA BUT WITH MNIST_TEST.CSV 
testing_data_csv = pd.read_csv("mnist_test.csv")
testing_data_raw = np.array(testing_data_csv)

a, b = testing_data_raw.shape

np.random.shuffle(testing_data_raw)

testing_data = testing_data_raw.T

X_test = testing_data[1:b] / 255
Y_test = testing_data[0]



# --- FORWARD PROPOGATION --- #

def init_parameters():
    # Initialises the weights and biases that will be used in the feed-forward layer of the neural network.

    W1 = (np.random.rand(10,784) -0.5)
    # W1 represents all the weights that the 784 inputs will be multiplied by.
    # As the hidden layer has 10 nodes, and every input value connects to every hidden node, the array W1 
    # consists of 7,840 randomly initialised values between 0 and 1.

    b1 = np.random.rand(10,1) - 0.5
    # b1 represents the 10 bias terms that will be added to each of the 10 values in the hidden layer.
    # Each pixel value in the input layer will first be multiplied by the weight using dot-product multiplication,
    # before being added to the bias to give each neuron its value.
    # Biases are also randomly initialised to be between 0 and 1.

    W2 = np.random.rand(10,10) - 0.5
    # W2 is the array that contains the weights that all 10 values in the hidden layer will be multiplied by.
    # It is an array of 100 values.
    # These values are the initial values from the input layer, multiplied by W1 and added to b1 which have been passed
    # through the ReLU activation function.

    b2 = np.random.rand(10,1) - 0.5
    # b2 is the 10 biases that will be added to the 10 values in the output layer.

    return W1, b1, W2, b2

def ReLu(Z):
    # Defines the ReLU activation function that introduces non-linearity into the neural network.
    # Takes in Z, the values of the previous layer, as an input.
    return np.maximum(0,Z)
    # For every value in the array of Z, the function returns whichever is larger; Z (the value) or 0.
    # This ensures that negative values of Z do not cause the neuron to activate.

def SoftMax(Z):
    # Defines the SoftMax activation function that converts an array of values into an array of probabilities that
    # sum to 1.
    expZ = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return expZ / np.sum(expZ, axis=0, keepdims=True)
    # np.exp(x) will raise the constant 'e' to the power of 'x'. In this case, it is raising e to the power of the 
    # value of the activated neuron from the previous layer.
    # np.sum(np.exp(Z)) raises 'e' to the power of each neuron in the previous layer and adds them all together.


def forward_propagation(W1,b1,W2,b2,X):
    # Defines the function that takes the 784 values and passes them through the network.
    # A0 can be thought of as being equal to X, where X is the input layer containing the original pixel values.

    Z1 = W1.dot(X) + b1
    # Z1 is the unactivated first hidden layer.
    # The 10 values are calculated by multiplying each X (A0) value with a matrix containing randomly initialised weights.
    # A constant bias term is then added to the dot product of X and the weight matrix.

    A1 = ReLu(Z1)
    # A1 is the array that will be passed onto the output layer.
    # The values in Z1 are passed through the activation function ReLu. Without an activation function,
    # all steps in the hidden layer can be reduced to a single linear combination of the inputs, and the model will
    # therefore never learn interesting patterns.
    # ReLu returns the value if the value is greater than zero, if it is negative it returns zero.
    # X > 0 = X
    # X <= 0 - 0 

    Z2 = W2.dot(A1) + b2
    # Z2 is the unactivated second layer, or output layer.
    # A1 represents the values that are passed from the hidden layer to the output layer, and so are
    # multiplied by a weight and added to a bias in the same way as the hidden layer.

    A2 = SoftMax(Z2)
    # Each of the ten values in A2 are meant to correspond to a digit from 0-9.
    # The softmax function takes in each node's value and raises e to the power of that value, before 
    # dividing it by the sum of all e to the power of the node values.
    # This converts each value into a probability, where all the probabilities combined will add up to 1.

    return Z1, A1, Z2, A2


# --- BACKPROPOGATION --- #

def one_hot(Y):
    # One-hot encoding turns a list of prediction labels into vectors that the model can use to compare its answers.
    # If a training example represents a 4, one-hot encoding transforms the value into the vector:
    # [0 ,0 ,0 ,0 ,1 ,0 ,0 ,0 ,0 ,0 ]
    # The model outputs a similar vector of 10 probabilities between 0 and 1:
    # [ 0.05, 0.05, 0.05, 0.3, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1 ]
    # The model can then easily compare the two vectors to measure its loss.

    one_hot_Y = np.zeros((Y.size, Y.max() + 1))
    # Creates an array of zero values.
    # Y.size sets the number of rows of the array to the number of examples.
    # Y.max() + 1 sets the number of columns to the number of output classes required (0-9), which makes 10

    one_hot_Y[np.arange(Y.size), Y] = 1
    # For every training example, Y.size finds the correct row, and Y finds the correct column, to convert the
    # 0 in the array to 1.
    # This one-hot encodes every training example.

    one_hot_Y = one_hot_Y.T
    # Transposes the numpy array so that each column is a training example, rather than each row.
    # This matches the output from the neural network, which outputs 1 row with 10 values.

    return one_hot_Y

def derivative_ReLu(Z):
    # Defines the gradient of the ReLU function.
    # The gradient is 1 where z > 0, and 0 everywhere else.
    # The statement "Z>0" returns true or false - 1 or 0
    # Errors will therefore only flow back through neurons that were activated.
    return Z > 0


def back_prop(Z1 ,A1 ,Z2 ,A2 ,W2 ,X, Y):
    # Works out how much each weight and bias contributed to the error in the prediction by applying
    # the chain rule.
    # The result is  the gradient, the direction to nudge each parameter to reduce the error.

    m = Y.size
    # The number of training examples.
    # This is used to take an average of the gradients over all examples.

    one_hot_Y = one_hot(Y)
    # Converts all the labels into one-hot vectors with shape (10,m)

    dZ2 = A2 - one_hot_Y
    # dZ2 is the error in the prediction. It is the predicted probability vector minus the 
    # correct probability vector.

    dW2 = 1/m * dZ2.dot(A1.T)
    # The gradient of the loss with respect to W2, with the shape (10,10)
    # Each weight's gradient is the output error times the hidden activation it was multiplied by,
    # summed across all examples and then divided by m, to give the average.

    db2 = 1/m * np.sum(dZ2, axis=1, keepdims=True)
    # The gradient for b2 with shape (10,10).
    # As the bias is added directly, its gradient is just the average error.
    # axis=1 sums across the examples (the columns).
    # keepdims=True keeps the shape (10,1) to match b2


    dZ1 = W2.T.dot(dZ2) * derivative_ReLu(Z1)
    # The error in the hidden layer with shape (10,m)
    # W2.dot(dZ2) sends the output error backwards through the network, blaming each hidden 
    # neuron in proportion to how strongly it connects to the wrong outputs.
    # Multiplying by derivative_ReLu(Z1) zeros the error for neurons that were not activated

    dW1 = 1/m * dZ1.dot(X.T)
    # The gradient for W1 with a shape of (10,784).
    # It calculates the hidden error times the input pixel each weight was connected to,
    # averaged over the m samples.

    db1 = 1/m * np.sum(dZ1, axis=1, keepdims=True)
    # The gradient for b1, shape (10,1)

    return dW1, db1, dW2, db2


def update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha):
    # Takes one step of gradient descent by slightly moving every parameter in the direction
    # that reduces the error.
    # alpha is the learning rate, which controls how large each step is.

    W1 = W1 - alpha * dW1
    b1 = b1 - alpha * db1

    W2 = W2 - alpha * dW2
    b2 = b2 - alpha * db2
    # As gradient points in the direction of steepest ascent (which increases the error) the 
    # gradient * alpha is subtracted from the original value.
    return W1, b1, W2, b2


def get_predictions(A2):
    # Turns the outputted probability vector into an actual guess.

    return np.argmax(A2, 0)
    # np.argmax finds the index of the largest value. 0 means it looks down each column.
    # The index of the largest probability (from 0-9) is the predicted digit.
    # Returns one prediction per image of shape (m,)


def get_accuracy(predictions, Y):
    # Measures what proportion of the predictions were correct.

    return np.sum(predictions == Y) / Y.size
    # predictions== Y gives true where the prediction matches the label.
    # np.sum counts every true.
    # Dividing this sum by the total number of examples gives a fraction of correct predictions to
    # all predictions.

# --- MODEL TRAINING --- #

def gradient_descent(X, Y, iterations, alpha):
    # The main training loop that repeats the steps:
    # Predict -> Measure the Error -> Adjust the parameters

    W1, b1, W2, b2 = init_parameters()
    # Initialises the parameters with random values.

    for i in range(iterations):
        # One iteration is one pass over the whole training set.
        # This is known as batch gradient descent.

        Z1, A1, Z2, A2 = forward_propagation(W1, b1, W2, b2 ,X) 
        # Makes a prediction with the current parameter values.

        dW1, db1, dW2, db2 = back_prop(Z1, A1, Z2, A2, W2, X, Y)
        # Works out how to change each parameter to reduce error.

        W1, b1, W2, b2 = update_parameters(W1, b1, W2, b2, dW1, db1, dW2, db2, alpha)
        # Applies the found gradient vectors to the parameters.

        if (i % 10 == 0):
             print ("Iteration:", i)
             print ("Accuracy:", get_accuracy(get_predictions(A2), Y))
        # Every 10 iterations the accuracy of the model is printed.
        # This is used to monitor how the network is improving.

    return W1, b1, W2, b2

W1, b1, W2, b2 = gradient_descent(X_train, Y_train, 500, 0.1)
# Trains the model for 500 iterations with a learning rate of 0.1

np.savez("mlp_weights.npz", W1=W1, b1=b1, W2=W2, b2=b2)
# Saves the trained parameters to a file so that other programs can load them without 
# retraining.
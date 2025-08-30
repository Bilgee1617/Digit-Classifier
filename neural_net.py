import numpy as np
#I actually understand how the neural network is set up and works
class SimpleNeuralNetwork:
    def __init__ (self, input_size,hidden_size, output_size):
        #Initializing weights with random values
        self.W1 = np.random.randn(input_size, hidden_size)*0.01
        #Starting biases with 0
        self.b1 = np.zeros((1,hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
    #sigmoid function to normalize
    def sigmoid(self, z):
        return 1/(1+np.exp(-z))
    #softmax to classify for output layer
    def softmax(self, z):
        exp_z = np.exp(z-np.max(z,axis=1,keepdims=True))
        return exp_z / np.sum(exp_z, axis = 1, keepdims= True)
    #using vals from constructor and sigmoid and softmax functions to 
    #pass the values across the layers
    def forward(self, X):
        self.Z1 = np.dot(X, self.W1) + self.b1
        self.A1 = self.sigmoid(self.Z1)
        self.Z2 = np.dot(self.A1, self.W2) + self.b2
        self.A2 = self.softmax(self.Z2)
        return self.A2
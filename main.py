from neural_net import SimpleNeuralNetwork
from mnist_loader import X_train, y_train, X_test, y_test
from train import train

# Initialize the model
model = SimpleNeuralNetwork(input_size=784, hidden_size=64, output_size=10)

# Train the model
train(model, X_train, y_train, X_test, y_test, epochs=10, learning_rate=1.0)

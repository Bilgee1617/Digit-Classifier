import numpy as np
from tensorflow.keras.datasets import mnist
from sklearn.model_selection import train_test_split

# Load data
(X, y), (X_test, y_test) = mnist.load_data()

# Normalize and flatten
X = X.reshape(-1, 28 * 28).astype('float32') / 255.0
X_test = X_test.reshape(-1, 28 * 28).astype('float32') / 255.0
y = y.astype('int64')
y_test = y_test.astype('int64')

# Optionally split train data for validation (we'll just use it all here)
X_train, y_train = X, y

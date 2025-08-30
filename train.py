import numpy as np
from neural_net import SimpleNeuralNetwork
from mnist_loader import X_test, X_train, y_test, y_train
from performance import compute_accuracy, compute_loss

def train(model, X_train, y_train, X_test, y_test, epochs=10,learning_rate = 0.1, batch_size=64):
    m = X_train.shape[0]
    for epoch in range(epochs):
        permutation = np.random.permutation(m)
        X_train_shuffled = X_train[permutation]
        y_train_shuffled = y_train[permutation]
        
        for i in range(0,m,batch_size):
            X_batch = X_train_shuffled[i:i+batch_size]
            y_batch = y_train_shuffled[i:i+batch_size]
            
            A2 = model.forward(X_batch)
            
            Y_one_hot = np.zeros((y_batch.size,10))
            Y_one_hot [np.arange(y_batch.size),y_batch] = 1
            dZ2 = A2 - Y_one_hot
            dW2 = np.dot(model.A1.T, dZ2) / batch_size
            db2 = np.sum(dZ2, axis=0, keepdims=True) / batch_size
            
            dA1 = np.dot(dZ2, model.W2.T)            
            dZ1 = dA1 * model.A1 * (1 - model.A1)     
            dW1 = np.dot(X_batch.T, dZ1) / batch_size   
            db1 = np.sum(dZ1, axis=0, keepdims=True) / batch_size
            
            
            model.W1 -= learning_rate*dW1
            model.b1 -= learning_rate*db1
            model.W2 -= learning_rate*dW2
            model.b2 -= learning_rate*db2
            
            train_preds = model.forward(X_train)
            test_preds = model.forward(X_test)
            train_loss = compute_loss(y_train, train_preds)
            test_loss = compute_loss(y_test, test_preds)
            train_acc = compute_accuracy(y_train, train_preds)
            test_acc = compute_accuracy(y_test, test_preds)
            
            print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
            #print("Accuracy: " + str(test_acc * 100) + "%")

            


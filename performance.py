import numpy as np


def compute_loss(y_true, y_pred):
    #cross-entropy loss
    m = y_true.shape[0]#getting number of samples/images
    #adding 1e-8 to account for log(0) with a very small amount
    #y_true*log(y_pred) finds the log prob of correct class for each sample
    #and then finds the average of all 
    y_one_hot = np.zeros_like(y_pred)
    y_one_hot[np.arange(m),y_true] = 1
    result = -np.sum(y_one_hot*np.log(y_pred+1e-8))/m
    return result
def compute_accuracy(y_true, y_pred):
    predicted_labels = np.argmax(y_pred, axis=1)
    return np.mean(predicted_labels == y_true)

#compute_loss gives how wrong predictions are on average
#compute_accuracy tells how many are exactly right
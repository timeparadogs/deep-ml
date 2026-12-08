import numpy as np
def train_neuron(features: np.ndarray, labels: np.ndarray, initial_weights: np.ndarray, initial_bias: float, learning_rate: float, epochs: int) -> (np.ndarray, float, list[float]):
    # Your code here
    mse_values = []
    for i in range(epochs):
        # initial_weights = initial_weights.reshape(-1,1)
        # initial_bias = initial_bias.reshape(-1,1)
        # labels = labels.reshape(-1,1)
        n = len(labels)
        logit = features @ initial_weights + initial_bias
        prob = 1 / (1 + np.exp(-logit))
        loss = np.mean((prob - labels)**2)
        mse_values.append(loss)
        dz = (2 / n)*(prob - labels) * prob * (1 - prob)
        # print(logit.shape,labels.shape,dz.shape,features.shape,initial_weights.shape)

        dw =  (features.T @ dz)
        db = dz
        initial_weights -= learning_rate*dw
        initial_bias -= learning_rate*np.sum(dz)

    return initial_weights, initial_bias, mse_values
import numpy as np
def rotation_layer(X, angle):
    
    matrix = np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    dx =  X @ matrix.T
    return dx

    pass
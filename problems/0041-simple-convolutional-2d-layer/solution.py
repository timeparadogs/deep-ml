import numpy as np

def simple_conv2d(input_matrix: np.ndarray, kernel: np.ndarray, padding: int, stride: int):
    input_height, input_width = input_matrix.shape
    kernel_height, kernel_width = kernel.shape

    # Your code here
    pad_input = np.pad(input_matrix,padding, mode='constant',constant_values=0)
    H, W = input_matrix.shape
    kh,kw = kernel.shape
    out_H = (H + 2 * padding - kh) // stride + 1
    out_W = (W + 2 * padding - kw) // stride + 1
    output = np.zeros((out_H,out_W))
    for i in range(out_H):
        for j in range(out_W):
            row_start = i * stride
            col_start = j * stride
            # sinput = pad_input[row_start:(row_start+kh),col_start:(col_start+kw)]
            # print(sinput.shape)
            output[i][j] = np.sum(pad_input[row_start:(row_start+kh),col_start:(col_start+kw)] * kernel)
    return output




    
    return output_matrix

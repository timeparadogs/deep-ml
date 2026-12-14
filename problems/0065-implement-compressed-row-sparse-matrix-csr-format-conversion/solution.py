import numpy as np

def compressed_row_sparse_matrix(dense_matrix):
    """
    Convert a dense matrix to its Compressed Row Sparse (CSR) representation.

    :param dense_matrix: 2D list representing a dense matrix
    :return: A tuple containing (values array, column indices array, row pointer array)
    """
    val = []
    col_i = []
    row_i = []
    num = 0
    for i in range(len(dense_matrix)):
        row_i.append(num)
        for j in range(len(dense_matrix[i])):
            if dense_matrix[i][j] != 0:
                val.append(dense_matrix[i][j])

                col_i.append(j)
                num+=1
    row_i.append(num)
    return val,col_i,row_i

    pass

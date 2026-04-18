def add_matrices(a, b):
    if len(a) != len(b) or len(a[0]) != len(b[0]):
        raise ValueError("Матрицы должны быть одинакового размера")
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]

def multiply_matrices(a, b):
    if len(a[0]) != len(b):
        raise ValueError("Число столбцов первой матрицы должно равняться числу строк второй")
    result = [[0 for _ in range(len(b[0]))] for _ in range(len(a))]
    for i in range(len(a)):
        for j in range(len(b[0])):
            for k in range(len(b)):
                result[i][j] += a[i][k] * b[k][j]
    return result

def transpose(matrix):
    return [[matrix[j][i] for j in range(len(matrix))] for i in range(len(matrix[0]))]

def copy_matrix(matrix):
    return [row[:] for row in matrix]

def get_minor(matrix, row, col):
    return [[matrix[i][j] for j in range(len(matrix[0])) if j != col] 
            for i in range(len(matrix)) if i != row]

def is_square(matrix):
    return len(matrix) == len(matrix[0]) if matrix else False
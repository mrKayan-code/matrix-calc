from .matrix_ops import get_minor, transpose
from .determinant import determinant
from .matrix_ops import is_square

def cofactor_matrix(matrix):
    n = len(matrix)
    cof = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            sign = (-1) ** (i + j)
            cof[i][j] = sign * determinant(get_minor(matrix, i, j))
    return cof

def adjugate(matrix):
    if not is_square(matrix):
        raise ValueError("Союзная матрица только для квадратных")
    return transpose(cofactor_matrix(matrix))
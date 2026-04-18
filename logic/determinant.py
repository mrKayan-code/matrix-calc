from .matrix_ops import get_minor, is_square

def determinant(matrix):
    if not is_square(matrix):
        raise ValueError("Детерминант только для квадратных матриц")
    n = len(matrix)
    if n == 1:
        return matrix[0][0]
    if n == 2:
        return matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    det = 0
    for col in range(n):
        sign = (-1) ** col
        det += sign * matrix[0][col] * determinant(get_minor(matrix, 0, col))
    return det
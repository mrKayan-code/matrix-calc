from .determinant import determinant
from .adjugate import adjugate
from .matrix_ops import is_square

def inverse(matrix):
    if not is_square(matrix):
        raise ValueError("Обратная матрица только для квадратных")
    det = determinant(matrix)
    if abs(det) < 1e-10:
        raise ValueError("Матрица вырожденная")
    n = len(matrix)
    adj = adjugate(matrix)
    return [[adj[i][j] / det for j in range(n)] for i in range(n)]
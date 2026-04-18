from .determinant import determinant
from .inverse import inverse
from .matrix_ops import copy_matrix

def solve_cramer(matrix, constants):
    n = len(matrix)
    det = determinant(matrix)
    if abs(det) < 1e-10:
        raise ValueError("Детерминант == 0")
    solution = []
    for i in range(n):
        temp = copy_matrix(matrix)
        for row in range(n):
            temp[row][i] = constants[row]
        solution.append(determinant(temp) / det)
    return solution

def solve_gaussian(matrix, constants):
    n = len(matrix)
    aug = [matrix[i] + [constants[i]] for i in range(n)]
    rows, cols = len(aug), len(aug[0])
    row = 0
    for col in range(cols - 1):
        if row >= rows:
            break
        pivot = row
        while pivot < rows and abs(aug[pivot][col]) < 1e-10:
            pivot += 1
        if pivot == rows:
            continue
        aug[row], aug[pivot] = aug[pivot], aug[row]
        for i in range(row + 1, rows):
            if abs(aug[row][col]) > 1e-10:
                factor = aug[i][col] / aug[row][col]
                for j in range(col, cols):
                    aug[i][j] -= factor * aug[row][j]
        row += 1
    solution = [0] * n
    for i in range(n - 1, -1, -1):
        solution[i] = aug[i][-1]
        for j in range(i + 1, n):
            solution[i] -= aug[i][j] * solution[j]
        if abs(aug[i][i]) > 1e-10:
            solution[i] /= aug[i][i]
    return solution

def solve_inverse(matrix, constants):
    inv = inverse(matrix)
    return [sum(inv[i][j] * constants[j] for j in range(len(constants))) for i in range(len(constants))]
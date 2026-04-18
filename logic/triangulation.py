from .matrix_ops import copy_matrix

def to_row_echelon(matrix):
    m = copy_matrix(matrix)
    rows, cols = len(m), len(m[0])
    row = 0
    for col in range(cols):
        if row >= rows:
            break
        pivot = row
        while pivot < rows and abs(m[pivot][col]) < 1e-10:
            pivot += 1
        if pivot == rows:
            continue
        m[row], m[pivot] = m[pivot], m[row]
        for i in range(row + 1, rows):
            if abs(m[row][col]) > 1e-10:
                factor = m[i][col] / m[row][col]
                for j in range(col, cols):
                    m[i][j] -= factor * m[row][j]
        row += 1
    return m
from .triangulation import to_row_echelon

def rank(matrix):
    echelon = to_row_echelon(matrix)
    r = 0
    for row in echelon:
        if any(abs(x) > 1e-10 for x in row):
            r += 1
    return r
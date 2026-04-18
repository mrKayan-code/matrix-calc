# logic/vector_algebra.py

def add_vectors(v1, v2):
    """Сложение векторов"""
    if len(v1) != len(v2):
        raise ValueError("Векторы должны быть одинаковой размерности")
    return [v1[i] + v2[i] for i in range(len(v1))]

def subtract_vectors(v1, v2):
    """Вычитание векторов"""
    if len(v1) != len(v2):
        raise ValueError("Векторы должны быть одинаковой размерности")
    return [v1[i] - v2[i] for i in range(len(v1))]

def multiply_vector_scalar(v, scalar):
    """Умножение вектора на скаляр"""
    return [x * scalar for x in v]

def dot_product(v1, v2):
    """Скалярное произведение"""
    if len(v1) != len(v2):
        raise ValueError("Векторы должны быть одинаковой размерности")
    return sum(v1[i] * v2[i] for i in range(len(v1)))

def cross_product(v1, v2):
    """Векторное произведение (только для 3D)"""
    if len(v1) != 3 or len(v2) != 3:
        raise ValueError("Векторное произведение определено только для 3D векторов")
    return [
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0]
    ]

def mixed_product(v1, v2, v3):
    """Смешанное произведение (скалярное произведение v1 на векторное произведение v2 и v3)"""
    if len(v1) != 3 or len(v2) != 3 or len(v3) != 3:
        raise ValueError("Смешанное произведение определено только для 3D векторов")
    cp = cross_product(v2, v3)
    return dot_product(v1, cp)

def vector_length(v):
    """Длина вектора (норма)"""
    return sum(x ** 2 for x in v) ** 0.5

def normalize_vector(v):
    """Нормализация вектора"""
    length = vector_length(v)
    if length < 1e-10:
        raise ValueError("Нулевой вектор нельзя нормализовать")
    return [x / length for x in v]

def angle_between_vectors(v1, v2):
    """Угол между векторами (в радианах)"""
    import math
    dot = dot_product(v1, v2)
    norm1 = vector_length(v1)
    norm2 = vector_length(v2)
    if norm1 < 1e-10 or norm2 < 1e-10:
        raise ValueError("Нулевой вектор")
    cos_angle = dot / (norm1 * norm2)
    # Защита от ошибок округления
    cos_angle = max(-1, min(1, cos_angle))
    return math.acos(cos_angle)

# ============================================================
# Смена базиса
# ============================================================

def change_basis(vector, old_basis, new_basis):
    """
    Перевод вектора из одного базиса в другой.
    
    vector - координаты вектора в старом базисе
    old_basis - матрица старого базиса (столбцы - векторы базиса)
    new_basis - матрица нового базиса (столбцы - векторы базиса)
    
    Возвращает координаты вектора в новом базисе
    """
    from .inverse import inverse
    from .matrix_ops import transpose
    
    # Матрица перехода от нового базиса к старому
    # P = new_basis^(-1) * old_basis
    # Но если old_basis - стандартный (единичный), то просто new_basis^(-1) * vector
    
    # Координаты в новом базисе = new_basis^(-1) * vector
    inv_new = inverse(new_basis)
    
    # Умножение матрицы на вектор
    result = []
    for i in range(len(inv_new)):
        val = sum(inv_new[i][j] * vector[j] for j in range(len(vector)))
        result.append(val)
    
    return result

def basis_transition_matrix(basis1, basis2):
    """
    Матрица перехода от базиса 1 к базису 2.
    Столбцы матрицы - координаты векторов basis1 в базисе basis2.
    """
    from .inverse import inverse
    
    inv_basis2 = inverse(basis2)
    n = len(basis1)
    result = [[0] * n for _ in range(n)]
    
    for j in range(n):
        # j-й вектор первого базиса
        vec = [basis1[i][j] for i in range(n)]
        # Его координаты во втором базисе
        coords = []
        for i in range(n):
            val = sum(inv_basis2[i][k] * vec[k] for k in range(n))
            coords.append(val)
        # Записываем как столбец
        for i in range(n):
            result[i][j] = coords[i]
    
    return result

# ============================================================
# Собственные значения и векторы
# ============================================================

def characteristic_polynomial_2x2(matrix):
    """Характеристический полином для 2x2: λ² - tr(A)λ + det(A)"""
    from .determinant import determinant
    trace = matrix[0][0] + matrix[1][1]
    det = determinant(matrix)
    # λ² - trace*λ + det = 0
    return (1, -trace, det)  # коэффициенты a, b, c для aλ² + bλ + c

def characteristic_polynomial_3x3(matrix):
    """Характеристический полином для 3x3: λ³ - tr(A)λ² + ... - det(A)"""
    from .determinant import determinant
    
    # tr(A)
    trace = matrix[0][0] + matrix[1][1] + matrix[2][2]
    
    # Сумма главных миноров 2x2
    m1 = matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1]
    m2 = matrix[0][0] * matrix[2][2] - matrix[0][2] * matrix[2][0]
    m3 = matrix[0][0] * matrix[1][1] - matrix[0][1] * matrix[1][0]
    sum_minors = m1 + m2 + m3
    
    # det(A)
    det = determinant(matrix)
    
    # λ³ - trace*λ² + sum_minors*λ - det = 0
    return (1, -trace, sum_minors, -det)

def solve_quadratic(a, b, c):
    """Решение квадратного уравнения"""
    import math
    if abs(a) < 1e-10:
        if abs(b) < 1e-10:
            return []
        return [-c / b]
    
    discriminant = b ** 2 - 4 * a * c
    if discriminant < 0:
        # Комплексные корни (возвращаем только вещественную часть)
        return [-b / (2 * a)]
    elif discriminant < 1e-10:
        return [-b / (2 * a)]
    else:
        sqrt_d = math.sqrt(discriminant)
        return [(-b + sqrt_d) / (2 * a), (-b - sqrt_d) / (2 * a)]

def solve_cubic(a, b, c, d):
    """Решение кубического уравнения (упрощённо, через численный метод)"""
    import math
    
    # Метод Ньютона для поиска корней
    def f(x):
        return a * x**3 + b * x**2 + c * x + d
    
    def df(x):
        return 3 * a * x**2 + 2 * b * x + c
    
    roots = []
    # Поиск в диапазоне
    for start in range(-100, 101, 1):
        x = float(start)
        for _ in range(100):  # Итерации Ньютона
            fx = f(x)
            dfx = df(x)
            if abs(dfx) < 1e-10:
                break
            x_new = x - fx / dfx
            if abs(x_new - x) < 1e-8:
                break
            x = x_new
        
        # Проверка, что это корень
        if abs(f(x)) < 1e-6:
            # Проверка на дубликат
            if not any(abs(x - r) < 1e-5 for r in roots):
                roots.append(x)
    
    return roots

def find_eigenvalues(matrix):
    """Нахождение собственных значений"""
    from .matrix_ops import is_square
    
    if not is_square(matrix):
        raise ValueError("Собственные значения только для квадратных матриц")
    
    n = len(matrix)
    
    if n == 1:
        return [matrix[0][0]]
    elif n == 2:
        a, b, c = characteristic_polynomial_2x2(matrix)
        return solve_quadratic(a, b, c)
    elif n == 3:
        a, b, c, d = characteristic_polynomial_3x3(matrix)
        return solve_cubic(a, b, c, d)
    else:
        # Для больших матриц - степенной метод (находит максимальное по модулю)
        return power_iteration_eigenvalue(matrix)

def power_iteration_eigenvalue(matrix, max_iter=1000, tol=1e-8):
    """Степенной метод для нахождения наибольшего собственного значения"""
    n = len(matrix)
    # Начальный вектор
    v = [1.0] + [0.0] * (n - 1)
    eigenvalue = 0
    
    for _ in range(max_iter):
        # Умножение матрицы на вектор
        Av = []
        for i in range(n):
            val = sum(matrix[i][j] * v[j] for j in range(n))
            Av.append(val)
        
        # Новое собственное значение (отношение компонент)
        new_eigenvalue = 0
        for i in range(n):
            if abs(v[i]) > 1e-10:
                new_eigenvalue = Av[i] / v[i]
                break
        
        # Нормализация
        norm = sum(x ** 2 for x in Av) ** 0.5
        if norm < 1e-10:
            break
        v = [x / norm for x in Av]
        
        if abs(new_eigenvalue - eigenvalue) < tol:
            break
        eigenvalue = new_eigenvalue
    
    return [eigenvalue]

def find_eigenvector(matrix, eigenvalue):
    """Нахождение собственного вектора для данного собственного значения"""
    from .triangulation import to_row_echelon
    from .matrix_ops import copy_matrix
    
    n = len(matrix)
    
    # Строим матрицу (A - λI)
    m = copy_matrix(matrix)
    for i in range(n):
        m[i][i] -= eigenvalue
    
    # Приводим к ступенчатому виду
    echelon = to_row_echelon(m)
    
    # Метод обратного хода для нахождения нетривиального решения
    # Предполагаем, что последняя переменная = 1 (если возможно)
    eigenvector = [0] * n
    eigenvector[-1] = 1.0
    
    for i in range(n - 2, -1, -1):
        if abs(echelon[i][i]) > 1e-10:
            val = 0
            for j in range(i + 1, n):
                val += echelon[i][j] * eigenvector[j]
            eigenvector[i] = -val / echelon[i][i]
    
    # Нормализация
    norm = sum(x ** 2 for x in eigenvector) ** 0.5
    if norm > 1e-10:
        eigenvector = [x / norm for x in eigenvector]
    
    return eigenvector

def find_all_eigenpairs(matrix):
    """Нахождение всех пар (собственное значение, собственный вектор)"""
    eigenvalues = find_eigenvalues(matrix)
    eigenpairs = []
    
    for ev in eigenvalues:
        try:
            evec = find_eigenvector(matrix, ev)
            eigenpairs.append((ev, evec))
        except:
            eigenpairs.append((ev, None))
    
    return eigenpairs
import streamlit as st
from logic.matrix_ops import add_matrices, multiply_matrices
from logic.determinant import determinant
from logic.inverse import inverse
from logic.adjugate import adjugate
from logic.rank import rank
from logic.triangulation import to_row_echelon
from logic.slae import solve_cramer, solve_gaussian, solve_inverse
import pandas as pd

from logic.vector_algebra import (
    add_vectors, subtract_vectors, dot_product, cross_product,
    mixed_product, vector_length, normalize_vector, angle_between_vectors,
    change_basis, find_all_eigenpairs
)
import math

st.set_page_config(page_title="Mishgano matrix", layout="wide")
st.title("матрицы мишгена")

tabs = st.tabs(["Калькулятор", "Детерминант", "Обратная матрица", "Союзная матрица", "Решение СЛАУ", "Векторная алгебра",
    "Собственные значения"])

def get_matrix_from_df(df):
    return df.values.tolist()

def display_matrix(matrix, caption=""):
    st.write(pd.DataFrame(matrix).round(4))
    if caption:
        st.caption(caption)

# Вкладка 1: Калькулятор
with tabs[0]:
    st.header("Базовые операции")
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Матрица A")
        rows_a = st.number_input("Строки A", 1, 10, 2, key="ra")
        cols_a = st.number_input("Столбцы A", 1, 10, 2, key="ca")
        data_a = pd.DataFrame(0.0, index=range(rows_a), columns=range(cols_a))
        matrix_a = get_matrix_from_df(st.data_editor(data_a, key="edit_a"))
    with col2:
        st.subheader("Матрица B")
        rows_b = st.number_input("Строки B", 1, 10, 2, key="rb")
        cols_b = st.number_input("Столбцы B", 1, 10, 2, key="cb")
        data_b = pd.DataFrame(0.0, index=range(rows_b), columns=range(cols_b))
        matrix_b = get_matrix_from_df(st.data_editor(data_b, key="edit_b"))
    op = st.selectbox("Операция", ["Сложение", "Умножение", "Транспонирование (A)"])
    if st.button("Вычислить"):
        try:
            if op == "Сложение":
                res = add_matrices(matrix_a, matrix_b)
                display_matrix(res, "Результат: A + B")
            elif op == "Умножение":
                res = multiply_matrices(matrix_a, matrix_b)
                display_matrix(res, "Результат: A × B")
            elif op == "Транспонирование A":
                from logic.matrix_ops import transpose
                res = transpose(matrix_a)
                display_matrix(res, "Результат: Aᵀ")
        except Exception as e:
            st.error(f"Ошибка: {e}")

# Детерминант
with tabs[1]:
    st.header("Детерминант матрицы")
    n = st.number_input("Размер квадратной матрицы", 1, 10, 3, key="det_n")
    data_det = pd.DataFrame(0.0, index=range(n), columns=range(n))
    matrix_det = get_matrix_from_df(st.data_editor(data_det, key="edit_det"))
    if st.button("Вычислить детерминант"):
        try:
            det = determinant(matrix_det)
            st.success(f"Детерминант = {det:.6f}")
            st.metric("Ранг", rank(matrix_det))
        except Exception as e:
            st.error(f"Ошибка: {e}")

# Обратная матрица
with tabs[2]:
    st.header("Обратная матрица")
    n_inv = st.number_input("Размер матрицы", 1, 10, 3, key="inv_n")
    data_inv = pd.DataFrame(0.0, index=range(n_inv), columns=range(n_inv))
    matrix_inv = get_matrix_from_df(st.data_editor(data_inv, key="edit_inv"))
    if st.button("Найти обратную"):
        try:
            inv = inverse(matrix_inv)
            display_matrix(inv, "Обратная матрица")
        except Exception as e:
            st.error(f"Ошибка: {e}")

# Союзная матрица
with tabs[3]:
    st.header("Союзная матрица")
    n_adj = st.number_input("Размер матрицы", 1, 10, 3, key="adj_n")
    data_adj = pd.DataFrame(0.0, index=range(n_adj), columns=range(n_adj))
    matrix_adj = get_matrix_from_df(st.data_editor(data_adj, key="edit_adj"))
    if st.button("Найти союзную"):
        try:
            adj = adjugate(matrix_adj)
            display_matrix(adj, "Союзная матрица")
        except Exception as e:
            st.error(f"Ошибка: {e}")

# СЛАУ
with tabs[4]:
    st.header("Решение системы линейных уравнений")
    n_slae = st.number_input("Количество уравнений", 1, 10, 3, key="slae_n")
    col_m, col_c = st.columns([3, 1])
    with col_m:
        st.subheader("Матрица коэффициентов")
        data_m = pd.DataFrame(0.0, index=range(n_slae), columns=range(n_slae))
        matrix_slae = get_matrix_from_df(st.data_editor(data_m, key="edit_slae_m"))
    with col_c:
        st.subheader("Свободные члены")
        data_c = pd.DataFrame(0.0, index=range(n_slae), columns=["b"])
        constants = get_matrix_from_df(st.data_editor(data_c, key="edit_slae_c"))
        constants = [row[0] for row in constants]
    method = st.selectbox("Метод решения", ["Гаусса", "Крамера", "Обратной матрицы"])
    if st.button("Решить СЛАУ"):
        try:
            if method == "Гаусса":
                sol = solve_gaussian(matrix_slae, constants)
            elif method == "Крамера":
                sol = solve_cramer(matrix_slae, constants)
            elif method == "Обратной матрицы":
                sol = solve_inverse(matrix_slae, constants)
            st.success("Решение:")
            for i, x in enumerate(sol):
                st.write(f"x{i+1} = {x:.6f}")
        except Exception as e:
            st.error(f"Ошибка: {e}")

with tabs[5]:
    st.header("Векторная алгебра")
    
    vec_tab1, vec_tab2, vec_tab3, vec_tab4 = st.tabs([
        "Операции", "Скалярное", "Векторное", "Смена базиса"
    ])
    
    with vec_tab1:
        st.subheader("Сложение и вычитание векторов")
        col1, col2 = st.columns(2)
        with col1:
            n1 = st.number_input("Размерность вектора 1", 2, 10, 3, key="v1_dim")
            v1 = [st.number_input(f"v1[{i}]", value=0.0, key=f"v1_{i}") for i in range(n1)]
        with col2:
            n2 = st.number_input("Размерность вектора 2", 2, 10, 3, key="v2_dim")
            v2 = [st.number_input(f"v2[{i}]", value=0.0, key=f"v2_{i}") for i in range(n2)]
        
        op = st.selectbox("Операция", ["Сложение", "Вычитание", "Длина v1", "Нормализация v1"])
        if st.button("Вычислить1"):
            try:
                if op == "Сложение":
                    res = add_vectors(v1, v2)
                    st.success(f"Результат: {res}")
                elif op == "Вычитание":
                    res = subtract_vectors(v1, v2)
                    st.success(f"Результат: {res}")
                elif op == "Длина v1":
                    length = vector_length(v1)
                    st.success(f"Длина: {length:.4f}")
                elif op == "Нормализация v1":
                    norm = normalize_vector(v1)
                    st.success(f"Нормированный: {norm}")
            except Exception as e:
                st.error(f"Ошибка: {e}")
    
    with vec_tab2:
        st.subheader("Скалярное произведение")
        n_dot = st.number_input("Размерность", 2, 10, 3, key="dot_dim")
        col1, col2 = st.columns(2)
        with col1:
            va = [st.number_input(f"a[{i}]", value=0.0, key=f"da_{i}") for i in range(n_dot)]
        with col2:
            vb = [st.number_input(f"b[{i}]", value=0.0, key=f"db_{i}") for i in range(n_dot)]
        
        if st.button("Вычислить2"):
            try:
                dot = dot_product(va, vb)
                angle = angle_between_vectors(va, vb)
                st.success(f"Скалярное произведение: {dot:.4f}")
                st.info(f"Угол между векторами: {math.degrees(angle):.2f}° ({angle:.4f} рад)")
            except Exception as e:
                st.error(f"Ошибка: {e}")
    
    with vec_tab3:
        st.subheader("Векторное и смешанное произведение (3D)")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.write("Вектор 1")
            v3_1 = [st.number_input(f"v1[{i}]", value=0.0, key=f"v3_1_{i}") for i in range(3)]
        with col2:
            st.write("Вектор 2")
            v3_2 = [st.number_input(f"v2[{i}]", value=0.0, key=f"v3_2_{i}") for i in range(3)]
        with col3:
            st.write("Вектор 3 (для смешанного)")
            v3_3 = [st.number_input(f"v3[{i}]", value=0.0, key=f"v3_3_{i}") for i in range(3)]
        
        if st.button("Вычислить3"):
            try:
                cp = cross_product(v3_1, v3_2)
                mp = mixed_product(v3_1, v3_2, v3_3)
                st.success(f"Векторное произведение: {cp}")
                st.info(f"Смешанное произведение: {mp:.4f}")
                st.caption("Объём параллелепипеда = |смешанное произведение|")
            except Exception as e:
                st.error(f"Ошибка: {e}")
    
    with vec_tab4:
        st.subheader("Смена базиса")
        st.markdown("""
        **Как работает:**
        - Введите координаты вектора в текущем базисе
        - Введите новый базис (векторы базиса по столбцам)
        - Получите координаты в новом базисе
        """)
        
        n_basis = st.number_input("Размерность пространства", 2, 4, 3, key="basis_dim")
        
        col_v, col_b = st.columns([1, 2])
        with col_v:
            st.write("Вектор (координаты)")
            vector = [st.number_input(f"v[{i}]", value=0.0, key=f"bv_{i}") for i in range(n_basis)]
        
        with col_b:
            st.write("Новый базис (матрица n×n)")
            basis_data = pd.DataFrame(0.0, index=range(n_basis), columns=range(n_basis))
            basis = get_matrix_from_df(st.data_editor(basis_data, key="edit_basis"))
        
        if st.button("Перевести в новый базис"):
            try:
                new_coords = change_basis(vector, None, basis)
                st.success(f"Координаты в новом базисе: {new_coords}")
            except Exception as e:
                st.error(f"Ошибка: {e}")

with tabs[6]:
    st.header("Собственные значения и векторы")
    
    n_eigen = st.number_input("Размер квадратной матрицы", 1, 4, 3, key="eigen_n")
    eigen_data = pd.DataFrame(0.0, index=range(n_eigen), columns=range(n_eigen))
    eigen_matrix = get_matrix_from_df(st.data_editor(eigen_data, key="edit_eigen"))
    
    if st.button("Найти собственные значения и векторы"):
        try:
            pairs = find_all_eigenpairs(eigen_matrix)
            
            for i, (ev, evec) in enumerate(pairs):
                st.subheader(f"Собственная пара #{i+1}")
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Собственное значение (λ)", f"{ev:.6f}")
                with col2:
                    if evec:
                        st.write("Собственный вектор:")
                        st.write(pd.DataFrame(evec).round(4))
                    else:
                        st.warning("Не удалось найти вектор")
            
            # Проверка: A*v = λ*v
            st.divider()
            st.subheader("✅ Проверка")
            for i, (ev, evec) in enumerate(pairs):
                if evec:
                    from logic.matrix_ops import multiply_matrices
                    Av = [sum(eigen_matrix[r][c] * evec[c] for c in range(n_eigen)) for r in range(n_eigen)]
                    lv = [ev * evec[r] for r in range(n_eigen)]
                    error = sum((Av[r] - lv[r])**2 for r in range(n_eigen)) ** 0.5
                    st.caption(f"Пара #{i+1}: ошибка проверки A·v = λ·v → {error:.2e}")
        except Exception as e:
            st.error(f"Ошибка: {e}")
            st.exception(e)
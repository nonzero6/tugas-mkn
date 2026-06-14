import numpy as np
import pandas as pd

# 1. Definisi Fungsi f(x, y) = dy/dx
def f(x, y):
    return 1 + y**2

# 2. Solusi Eksak/Analitik untuk y(0) = 0 -> y = tan(x)
def exact_sol(x):
    return np.tan(x)

# --- IMPLEMENTASI METODE NUMERIK ---

def euler_method(f, x0, y0, h, steps):
    x = np.zeros(steps + 1)
    y = np.zeros(steps + 1)
    x[0], y[0] = x0, y0
    for i in range(steps):
        y[i+1] = y[i] + h * f(x[i], y[i])
        x[i+1] = x[i] + h
    return x, y

def heun_method(f, x0, y0, h, steps):
    x = np.zeros(steps + 1)
    y = np.zeros(steps + 1)
    x[0], y[0] = x0, y0
    for i in range(steps):
        # Predictor
        k1 = f(x[i], y[i])
        y_predict = y[i] + h * k1
        # Corrector
        k2 = f(x[i] + h, y_predict)
        y[i+1] = y[i] + (h / 2.0) * (k1 + k2)
        x[i+1] = x[i] + h
    return x, y

def rk3_method(f, x0, y0, h, steps):
    x = np.zeros(steps + 1)
    y = np.zeros(steps + 1)
    x[0], y[0] = x0, y0
    for i in range(steps):
        k1 = f(x[i], y[i])
        k2 = f(x[i] + h/2, y[i] + (h/2)*k1)
        k3 = f(x[i] + h, y[i] - h*k1 + 2*h*k2)
        y[i+1] = y[i] + (h / 6.0) * (k1 + 4*k2 + k3)
        x[i+1] = x[i] + h
    return x, y

def rk4_method(f, x0, y0, h, steps):
    x = np.zeros(steps + 1)
    y = np.zeros(steps + 1)
    x[0], y[0] = x0, y0
    for i in range(steps):
        k1 = f(x[i], y[i])
        k2 = f(x[i] + h/2, y[i] + (h/2)*k1)
        k3 = f(x[i] + h/2, y[i] + (h/2)*k2)
        k4 = f(x[i] + h, y[i] + h*k3)
        y[i+1] = y[i] + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        x[i+1] = x[i] + h
    return x, y

# --- PARAMETER SOAL ---
x0 = 0.0
y0 = 0.0
target_x = 0.20
h = 0.10
steps = int((target_x - x0) / h)

# Eksekusi Metode
x_val, y_euler = euler_method(f, x0, y0, h, steps)
_, y_heun = heun_method(f, x0, y0, h, steps)
_, y_rk3 = rk3_method(f, x0, y0, h, steps)
_, y_rk4 = rk4_method(f, x0, y0, h, steps)
y_exact = exact_sol(x_val)

# Hitung Galat Mutlak (Absolute Error)
err_euler = np.abs(y_exact - y_euler)
err_heun = np.abs(y_exact - y_heun)
err_rk3 = np.abs(y_exact - y_rk3)
err_rk4 = np.abs(y_exact - y_rk4)

# Tampilkan Hasil dalam Tabel Berformat
df_hasil = pd.DataFrame({
    'x': x_val,
    'Solusi Eksak': y_exact,
    'Euler': y_euler,
    'Heun': y_heun,
    'RK Orde 3': y_rk3,
    'RK Orde 4': y_rk4
})

df_err = pd.DataFrame({
    'x': x_val,
    'Error Euler': err_euler,
    'Error Heun': err_heun,
    'Error RK3': err_rk3,
    'Error RK4': err_rk4
})

print("=== TABEL PERBANDINGAN NILAI y ===")
print(df_hasil.to_string(index=False, formatters={
    'x': '{:,.2f}'.format, 'Solusi Eksak': '{:,.6f}'.format,
    'Euler': '{:,.6f}'.format, 'Heun': '{:,.6f}'.format,
    'RK Orde 3': '{:,.6f}'.format, 'RK Orde 4': '{:,.6f}'.format
}))

print("\n=== TABEL GALAT MUTLAK (ERROR) ===")
print(df_err.to_string(index=False, formatters={
    'x': '{:,.2f}'.format, 'Error Euler': '{:,.3e}'.format,
    'Error Heun': '{:,.3e}'.format, 'Error RK3': '{:,.3e}'.format,
    'Error RK4': '{:,.3e}'.format
}))
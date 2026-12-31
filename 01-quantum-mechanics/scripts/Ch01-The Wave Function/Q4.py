import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from numpy.fft import fft, fftfreq, ifft
from scipy import integrate

x, t = sp.symbols("x t ", real=True)
m, hbar = sp.symbols("m hbar", positive=True)
V_s = sp.Function("V", real=True)(x)
u = sp.Function("u", real=True)(x, t)
v = sp.Function("v", real=True)(x, t)

Psi = u + sp.I * v
Psi_star = sp.conjugate(Psi)
print(Psi_star)
Psi_t = (sp.I * hbar / (2 * m)) * sp.diff(Psi, x, 2) - (sp.I / hbar) * V_s * Psi
Psi_t_star = (-sp.I * hbar / (2 * m)) * sp.diff(Psi_star, x, 2) + (sp.I / hbar) * V_s * Psi_star

dp_dens_dt = -sp.I * hbar * (Psi_t_star * sp.diff(Psi, x) + Psi_star * sp.diff(Psi_t, x))
print(dp_dens_dt)
print("-" * 100)
force_dens = -sp.diff(V_s, x) * Psi_star * Psi
# Boundary values:
B1 = -sp.I * hbar * Psi_star * Psi_t
B2 = -(hbar**2 / (2 * m)) * sp.diff(Psi_star, x) * sp.diff(Psi, x)
B3 = V_s * Psi_star * Psi
B_compact = (hbar**2 / (2 * m)) * (
    Psi_star * sp.diff(Psi, x, 2) - sp.diff(Psi_star, x) * sp.diff(Psi, x)
)
print(B_compact)
assert sp.simplify((B1 + B2 + B3) - B_compact) == 0
assert sp.simplify(dp_dens_dt - force_dens - sp.diff(B_compact, x)) == 0  # ehrenfest theorem in 1D

xbar, dx_s, sig2, mu3 = sp.symbols("xbar Delta_x sigma_x^2 mu_3", real=True)
x3_expanded = sp.expand((xbar + dx_s) ** 3).subs(dx_s**3, mu3).subs(dx_s**2, sig2).subs(dx_s, 0)
print(x3_expanded)
# -------
print("-" * 100)
hbar_val = 1.0
m_val = 1.0
L = 16.0
N = 1024
x_grid = np.linspace(-L / 2, L / 2, N, endpoint=False)
dx = x_grid[1] - x_grid[0]
k_grid = 2.0 * np.pi * fftfreq(N, d=dx)
# init state:
x_init, p_init, sig0 = 1.5, 0.0, 0.5
psi0 = (
    (2.0 * np.pi * sig0**2) ** (-0.25) * np.exp(-((x_grid - x_init) ** 2) / (4.0 * sig0**2))
).astype(np.complex128)
# potentials and corresponding forces
k_A, x0_A, C_A = 1.0, 0.5, 2.0
V_A = 0.5 * k_A * (x_grid - x0_A) ** 2 + C_A
F_A = -k_A * (x_grid - x0_A)
lam_B = 0.5
V_B = 0.25 * lam_B * x_grid**4
F_B = -lam_B * x_grid**3


def run_ehrenfest_sim(
    V_arr: np.ndarray, F_arr: np.ndarray, dt: float = 0.002, n_steps: int = 4000, stride: int = 10
):
    """Evolve TDSE and record <x>, <p>, sigma_x^2, <(Delta_x)^3>, and <F(x)> over time."""
    half_V = np.exp(-1j * V_arr * dt / (2.0 * hbar_val))
    kin_prop = np.exp(-1j * (hbar_val * k_grid**2 / (2.0 * m_val)) * dt)

    n_rec = n_steps // stride + 1
    t_rec = np.empty(n_rec)
    mean_x = np.empty(n_rec)
    mean_p = np.empty(n_rec)
    var_x = np.empty(n_rec)
    skew_x = np.empty(n_rec)
    mean_F = np.empty(n_rec)

    psi = psi0.copy()
    rec_i = 0
    for step in range(n_steps + 1):
        if step % stride == 0:
            rho = np.abs(psi) ** 2
            mx = np.trapezoid(x_grid * rho, x_grid)
            dx_rel = x_grid - mx
            dpsi_dx = ifft(1j * k_grid * fft(psi))
            t_rec[rec_i] = step * dt
            mean_x[rec_i] = mx
            mean_p[rec_i] = np.real(np.trapezoid(np.conj(psi) * (-1j * hbar_val * dpsi_dx), x_grid))
            var_x[rec_i] = np.trapezoid(dx_rel**2 * rho, x_grid)
            skew_x[rec_i] = np.trapezoid(dx_rel**3 * rho, x_grid)
            mean_F[rec_i] = np.trapezoid(F_arr * rho, x_grid)
            rec_i += 1
        if step < n_steps:
            psi = half_V * psi
            psi = ifft(kin_prop * fft(psi))
            psi = half_V * psi

    return t_rec, mean_x, mean_p, var_x, skew_x, mean_F


t4, x_qm_A, p_qm_A, var_A, skew_A, F_A_qm = run_ehrenfest_sim(V_A, F_A)
t4, x_qm_B, p_qm_B, var_B, skew_B, F_B_qm = run_ehrenfest_sim(V_B, F_B)

print(x_qm_A[0], p_qm_A[0], var_A[0], skew_A[0], F_A_qm[0])
print(x_qm_B[0], p_qm_B[0], var_B[0], skew_B[0], F_B_qm[0])
print(-lam_B * x_qm_B[0] ** 3)
sol_cl_A = integrate.solve_ivp(
    lambda t, y: [y[1], -k_A * (y[0] - x0_A) / m_val],
    (t4[0], t4[-1]),
    [x_init, p_init / m_val],
    t_eval=t4,
    method="DOP853",
    rtol=1e-11,
    atol=1e-13,
)
sol_cl_B = integrate.solve_ivp(
    lambda t, y: [y[1], -lam_B * (y[0] ** 3) / m_val],
    (t4[0], t4[-1]),
    [x_init, p_init / m_val],
    t_eval=t4,
    method="DOP853",
    rtol=1e-11,
    atol=1e-13,
)
# Verify Ehrenfest d<p>/dt = <F> and force decomposition for V_B
dp_dt_A = np.gradient(p_qm_A, t4)
dp_dt_B = np.gradient(p_qm_B, t4)
F_cl_at_mean_B = -lam_B * x_qm_B**3
F_var_corr_B = -3.0 * lam_B * x_qm_B * var_B
F_skew_corr_B = -lam_B * skew_B

print(f"max |x_qm_A - sol_cl_A.y[0]| = {np.max(np.abs(x_qm_A - sol_cl_A.y[0])):.3e}")
print(f"max |x_qm_B - sol_cl_B.y[0]| = {np.max(np.abs(x_qm_B - sol_cl_B.y[0])):.3e}")
print(
    f"max |F_B_qm - (F_cl_at_mean_B + F_var_corr_B + F_skew_corr_B)| ={np.max(np.abs(F_B_qm - (F_cl_at_mean_B + F_var_corr_B + F_skew_corr_B))):.3e}"
)
fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6))

# Figure 4a: Harmonic potential V_A -> <x>(t) matches x_cl(t)
axes[0].plot(t4, x_qm_A, color="#2563eb", lw=2.3, label=r"Quantum $\langle x\rangle(t)$")
axes[0].plot(
    t4[::12],
    sol_cl_A.y[0][::12],
    "o",
    color="#dc2626",
    ms=4.0,
    label=r"Classical $x_{\mathrm{cl}}(t)$",
)
axes[0].set_title(r"Problem 4a: Harmonic $V_A = \frac{1}{2}k(x-x_0)^2 + C$")
axes[0].set_xlabel("Time $t$")
axes[0].set_ylabel("Position")
axes[0].legend(fontsize=8.8)

# Figure 4b: Quartic potential V_B -> <x>(t) diverges from x_cl(t)
axes[1].plot(t4, x_qm_B, color="#2563eb", lw=2.3, label=r"Quantum $\langle x\rangle(t)$")
axes[1].plot(
    t4, sol_cl_B.y[0], "--", color="#dc2626", lw=2.0, label=r"Classical $x_{\mathrm{cl}}(t)$"
)
axes[1].set_title(r"Problem 4b: Quartic $V_B = \frac{1}{4}\lambda x^4$ (Divergence)")
axes[1].set_xlabel("Time $t$")
axes[1].set_ylabel("Position")
axes[1].legend(fontsize=8.8)

# Figure 4c: Ehrenfest force decomposition in V_B
axes[2].plot(
    t4,
    F_B_qm,
    color="#111827",
    lw=2.2,
    label=r"Ehrenfest force $\langle F_B\rangle = -\lambda\langle x^3\rangle$",
)
axes[2].plot(
    t4,
    F_cl_at_mean_B,
    "--",
    color="#2563eb",
    lw=1.8,
    label=r"Classical force $-\lambda\langle x\rangle^3$",
)
axes[2].plot(
    t4,
    F_var_corr_B,
    color="#dc2626",
    lw=1.8,
    label=r"Variance term $-3\lambda\langle x\rangle\sigma_x^2$",
)
axes[2].plot(
    t4,
    F_skew_corr_B,
    ":",
    color="#059669",
    lw=1.9,
    label=r"Skewness term $-\lambda\langle(\Delta x)^3\rangle$",
)
axes[2].axhline(0, color="#64748b", lw=0.8)
axes[2].set_title("Problem 4c: Quantum Force Corrections in $V_B$")
axes[2].set_xlabel("Time $t$")
axes[2].set_ylabel("Force")
axes[2].legend(fontsize=7.9, loc="upper right")

plt.tight_layout()
plt.show()

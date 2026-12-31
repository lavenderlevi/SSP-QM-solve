import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.fft import fft, fftfreq, ifft

x, x0 = sp.symbols("x x_0", real=True)
hbar, m, beta, alpha = sp.symbols("hbar m beta alpha", positive=True)
f = sp.Function("f", real=True)(x)

Psi = f * sp.exp(sp.I * beta * x**2)
Psi_star = sp.conjugate(Psi)  # Complex conjugate

rho = sp.simplify(Psi * Psi_star)
print("rho:", rho)
integrand_p = sp.expand(sp.simplify(-sp.I * hbar * Psi_star * sp.diff(Psi, x)))
print("integrand_p:", integrand_p)

J = sp.simplify(sp.I * hbar / (2 * m) * (Psi * sp.diff(Psi_star, x) - Psi_star * sp.diff(Psi, x)))
print("J:", J)  # Probability current
# ---
f_shift = (2 * alpha / sp.pi) ** sp.Rational(1, 4) * sp.exp(-alpha * (x - x0) ** 2)
Psi_shift = f_shift * sp.exp(sp.I * beta * x**2)
Psi_shift_Star = sp.conjugate(Psi_shift)
rho_shift = sp.expand(sp.simplify(Psi_shift * Psi_shift_Star))
print(rho_shift)
norm_shift = sp.integrate(rho_shift, (x, -sp.oo, sp.oo))
print(norm_shift)

exp_x = sp.integrate(x * rho_shift, (x, -sp.oo, sp.oo))  # Expectation value <x>
exp_x_square = sp.integrate(x**2 * rho_shift, (x, -sp.oo, sp.oo))  # Expectation value <x^2>
exp_p = sp.integrate(
    Psi_shift_Star * (-sp.I * hbar * sp.diff(Psi_shift, x)), (x, -sp.oo, sp.oo)
)  # Expectation value <p>
print(exp_x)
print(exp_x_square)
print(exp_p)
assert sp.simplify(exp_p - 2 * beta * hbar * x0) == 0
# ---
hbar_val = 1.0
m_val = 1.0
alpha_val = 1.0
beta_val = 1.5
L = 32.0
N = 2048

x_grid = np.linspace(-L / 2, L / 2, N, endpoint=False)
dx = x_grid[1] - x_grid[0]
k_grid = 2 * np.pi * fftfreq(N, d=dx)  # Wavenumber k (Fourier dual of x)

f_even = (2 * alpha_val / np.pi) ** 0.25 * np.exp(-alpha_val * x_grid**2)
psi_chirp0 = f_even * np.exp(1j * beta_val * x_grid**2)
dpsi_dx0 = ifft(1j * k_grid * fft(psi_chirp0))

exp_x_num = np.trapezoid(x_grid * np.abs(psi_chirp0) ** 2, x_grid)  # Numerical integration
exp_p_num = np.real(np.trapezoid(np.conj(psi_chirp0) * (-1j * hbar_val * dpsi_dx0), x_grid))
J0_num = (hbar_val / m_val) * np.imag(np.conj(psi_chirp0) * dpsi_dx0)
J0_exact = (2.0 * hbar_val * beta_val / m_val) * x_grid * (f_even) ** 2
print("J0_exact", J0_exact)
print("J0_num", J0_num)
print("exp_x_num", exp_x_num)
print("exp_p_num", exp_p_num)
print(np.max(np.abs(J0_num - J0_exact)))
# ---------------------------
psi_plain0 = f_even.astype(np.complex128)
t_grid = np.linspace(0.0, 0.5, 51)  # 51 time points from t = 0 to t = 0.5
psi_chirp0_k0 = fft(psi_chirp0)
psi_plain_k0 = fft(psi_plain0)

sigma_x_chirp = np.empty_like(t_grid)
sigma_x_plain = np.empty_like(t_grid)
for idx, t_val in enumerate(t_grid):
    free_prop = np.exp(-1j * (hbar_val * k_grid**2 / (2 * m_val)) * t_val)
    psi_c = ifft(free_prop * psi_chirp0_k0)
    psi_p = ifft(free_prop * psi_plain_k0)
    rho_c = np.abs(psi_c) ** 2
    rho_p = np.abs(psi_p) ** 2
    mx = np.trapezoid(x_grid * rho_c, x_grid)
    sigma_x_chirp[idx] = np.sqrt(np.trapezoid(x_grid**2 * rho_c, x_grid) - mx**2)
    sigma_x_plain[idx] = np.sqrt(np.trapezoid(x_grid**2 * rho_p, x_grid))
print("-" * 40)
print(sigma_x_chirp[0], sigma_x_chirp[-1])
print(sigma_x_plain[0], sigma_x_plain[-1])
sig0_sq = 1.0 / (4.0 * alpha_val)
exp_p2_chirp = np.trapezoid(hbar_val**2 * np.abs(dpsi_dx0) ** 2, x_grid)
sigma_x_chirp_exact = np.sqrt(
    sig0_sq
    + (4.0 * hbar_val * beta_val / m_val) * sig0_sq * t_grid
    + (exp_p2_chirp / m_val**2) * t_grid**2
)

# -------------------------------------
print("-" * 40)
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.5))
axes[0].plot(  # Quadratic-phase wave packet
    x_grid, np.abs(psi_chirp0) ** 2, color="#1d4ed8", lw=2.5, label=r"$|\Psi(x,0)|^2 = f(x)^2$"
)
axes[0].plot(
    x_grid,
    np.real(psi_chirp0),
    color="#f97316",
    lw=2.0,
    ls="--",
    alpha=0.9,
    label=r"$\mathrm{Re}[\Psi(x,0)] = f(x)\cos(\beta x^2)$",
)
axes[0].set_xlim(-3.2, 3.2)
axes[0].set_title(r"Problem 2a: Quadratic-Phase Wave Function $f(x)e^{i\beta x^2}$")
axes[0].set_xlabel("Position $x$")
axes[0].set_ylabel("Amplitude / Density")
axes[0].legend(fontsize=8.5)

# Figure 2b: Opposite-sign probability current J(x,0) even though <p> = 0
axes[1].plot(
    x_grid, J0_exact, color="#111827", lw=2.0, label=r"$J(x,0) = \frac{2\hbar\beta}{m}x f(x)^2$"
)
axes[1].fill_between(
    x_grid,
    0,
    J0_exact,
    where=(x_grid < 0),
    color="#3b82f6",
    alpha=0.35,
    label=r"$x<0$: $J<0$ (flows toward $-\infty$)",
)
axes[1].fill_between(
    x_grid,
    0,
    J0_exact,
    where=(x_grid > 0),
    color="#ef4444",
    alpha=0.35,
    label=r"$x>0$: $J>0$ (flows toward $+\infty$)",
)
axes[1].axhline(0, color="#64748b", lw=0.9)
axes[1].axvline(0, color="#64748b", lw=0.9, ls="--")
axes[1].set_xlim(-3.2, 3.2)
axes[1].set_title(r"Problem 2b: Probability Current $J(x,0)$ When $\langle p\rangle = 0$")
axes[1].set_xlabel("Position $x$")
axes[1].set_ylabel(r"$J(x,0)$")
axes[1].legend(fontsize=8.3, loc="upper left")

# Figure 2c: Wave-packet spreading sigma_x(t) for beta > 0 vs beta = 0
axes[2].plot(
    t_grid,
    sigma_x_chirp,
    color="#dc2626",
    lw=2.2,
    label=r"$\beta = 1.5 > 0$ (expands immediately at $t=0$)",
)
axes[2].plot(
    t_grid[::5],
    sigma_x_chirp_exact[::5],
    "o",
    color="#991b1b",
    ms=4.2,
    label=r"Analytical $\sigma_x(t)$",
)
axes[2].plot(
    t_grid,
    sigma_x_plain,
    "--",
    color="#2563eb",
    lw=2.0,
    label=r"$\beta = 0$ ($J(x,0)=0$, $\dot{\sigma}_x(0)=0$)",
)
axes[2].set_title("Problem 2c: Physical Consequence — Symmetric Outward Expansion")
axes[2].set_xlabel("Time $t$ (free particle $V = 0$)")
axes[2].set_ylabel(r"Wave-packet width $\sigma_x(t)$")
axes[2].legend(fontsize=8.5, loc="upper left")

plt.tight_layout()
plt.show()

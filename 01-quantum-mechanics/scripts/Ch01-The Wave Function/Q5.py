import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.fft import fft, fftfreq, ifft

x, t, V0_shift = sp.symbols("x t V_0", real=True)
m, hbar = sp.symbols("m hbar", positive=True)

V = sp.Function("V", real=True)(x, t)

u1 = sp.Function("u1", real=True)(x, t)
u2 = sp.Function("u2", real=True)(x, t)
v1 = sp.Function("v1", real=True)(x, t)
v2 = sp.Function("v2", real=True)(x, t)

Psi1 = u1 + sp.I * v1  # psi = u(x,t) + i*v(x,t)
Psi1_star = u1 - sp.I * v1
Psi2 = u2 + sp.I * v2
Psi2_star = u2 - sp.I * v2
# Time derivatives of psi from the TDSE
Psi1_star_t = (-sp.I * hbar / (2 * m)) * sp.diff(Psi1_star, x, 2) + (sp.I / hbar) * V * Psi1_star
Psi2_t = (sp.I * hbar / (2 * m)) * sp.diff(Psi2, x, 2) - (sp.I / hbar) * V * Psi2
# Overlap current flux12(x, t)
flux12 = (sp.I * hbar / (2 * m)) * (Psi1_star * sp.diff(Psi2, x) - sp.diff(Psi1_star, x) * Psi2)
assert sp.simplify(Psi1_star_t * Psi2 + Psi1_star * Psi2_t - sp.diff(flux12, x)) == 0
# Shifted potential V_tilde = V + V_0
phase = sp.exp(-sp.I * V0_shift * t / hbar)
Psi2_tilde = Psi2 * phase
lhs_tilde = sp.I * hbar * (Psi2_t * phase + Psi2 * sp.diff(phase, t))
rhs_tilde = -(hbar**2 / (2 * m)) * sp.diff(Psi2_tilde, x, 2) + (V + V0_shift) * Psi2_tilde
assert sp.simplify(lhs_tilde - rhs_tilde) == 0
print(Psi2_tilde)
# 3. Broken cancellation step...
Psi2_tilde_t = (sp.I * hbar / (2 * m)) * sp.diff(Psi2_tilde, x, 2) - (sp.I / hbar) * (
    V + V0_shift
) * Psi2_tilde
flux12_tilde = (sp.I * hbar / (2 * m)) * (
    Psi1_star * sp.diff(Psi2_tilde, x) - sp.diff(Psi1_star, x) * Psi2_tilde
)
broken_term = sp.simplify(
    Psi1_star_t * Psi2_tilde + Psi1_star * Psi2_tilde_t - sp.diff(flux12_tilde, x)
)

assert sp.simplify(broken_term - (-sp.I * V0_shift / hbar) * Psi1_star * Psi2_tilde) == 0
print("All 3 symbolic proofs passed!")
# -------
hbar_val = 1.0
m_val = 1.0
L = 20.0
N = 1024
x_grid = np.linspace(-L / 2, L / 2, N, endpoint=False)
dx = x_grid[1] - x_grid[0]
k_grid = 2.0 * np.pi * fftfreq(N, d=dx)
V_num = 0.5 * x_grid**2
V0_val = 2.5
V_tilde = V_num + V0_val
psi1_0 = (1.0 / np.pi**0.25) * np.exp(-0.5 * x_grid**2).astype(np.complex128)
psi_orth_0 = (
    (1.0 / np.pi**0.25) * np.sqrt(2.0) * x_grid * np.exp(-0.5 * x_grid**2).astype(np.complex128)
)
psi2_0 = (1.0 / np.pi**0.25) * np.exp(-0.5 * (x_grid - 1.0) ** 2).astype(np.complex128)

phi_grid = np.linspace(0.0, 2.0 * np.pi, 200)
c1 = 1.0 / np.sqrt(2.0)
norm_sup_orth = np.array(
    [
        np.trapezoid(
            np.abs(c1 * psi1_0 + (np.exp(1j * phi) / np.sqrt(2.0)) * psi_orth_0) ** 2, x_grid
        )
        for phi in phi_grid
    ]
)
norm_sup_nonorth = np.array(
    [
        np.trapezoid(np.abs(c1 * psi1_0 + (np.exp(1j * phi) / np.sqrt(2.0)) * psi2_0) ** 2, x_grid)
        for phi in phi_grid
    ]
)
print("-" * 100)
print("Min norm (orthogonal, non-orthogonal):", np.min(norm_sup_orth), np.min(norm_sup_nonorth))
print("Max norm (orthogonal, non-orthogonal):", np.max(norm_sup_orth), np.max(norm_sup_nonorth))
print("-" * 100)
# --------------------------
dt = 0.005
n_steps = 800
t_arr = np.arange(n_steps + 1) * dt
I12_0_exact = np.exp(-0.25)
half_V = np.exp(-1j * V_num * dt / (2.0 * hbar_val))
half_V_tilde = np.exp(-1j * V_tilde * dt / (2.0 * hbar_val))
kin = np.exp(-1j * (hbar_val * k_grid**2 / (2.0 * m_val)) * dt)


def step_ssf(psi: np.ndarray, half_V_prop: np.ndarray) -> np.ndarray:
    psi = half_V_prop * psi
    psi = ifft(kin * fft(psi))
    return half_V_prop * psi


p1, po, p2, p2t = psi1_0.copy(), psi_orth_0.copy(), psi2_0.copy(), psi2_0.copy()
I_orth_t = np.empty(n_steps + 1, dtype=np.complex128)
I12_t = np.empty(n_steps + 1, dtype=np.complex128)
I12_tilde_t = np.empty(n_steps + 1, dtype=np.complex128)

for step in range(n_steps + 1):
    I_orth_t[step] = np.trapezoid(np.conj(p1) * po, x_grid)
    I12_t[step] = np.trapezoid(np.conj(p1) * p2, x_grid)
    I12_tilde_t[step] = np.trapezoid(np.conj(p1) * p2t, x_grid)
    if step < n_steps:
        p1 = step_ssf(p1, half_V)
        po = step_ssf(po, half_V)
        p2 = step_ssf(p2, half_V)
        p2t = step_ssf(p2t, half_V_tilde)
I12_tilde_exact = I12_0_exact * np.exp(-1j * V0_val * t_arr / hbar_val)
print("max |I_orth(t)|:", np.max(np.abs(I_orth_t)))
print("max |I_12(t) - I_12(0)|:", np.max(np.abs(I12_t - I12_0_exact)))
print("max |I_tilde(t) - I_12(0)e^{-iV0*t/hbar}|:", np.max(np.abs(I12_tilde_t - I12_tilde_exact)))

# --- PART 4: VISUALIZATION ---
fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.6))

# Figure 5a: Superposition norm with |c1|^2 + |c2|^2 = 1 vs. relative phase phi
axes[0].plot(
    phi_grid / np.pi,
    norm_sup_orth,
    color="#059669",
    lw=2.3,
    label=r"Orthogonal ($I_{12}=0$): $\|\Psi\|^2 \equiv 1$",
)
axes[0].plot(
    phi_grid / np.pi,
    norm_sup_nonorth,
    color="#dc2626",
    lw=2.2,
    label=r"Non-orthogonal ($I_{12}=e^{-1/4}$): $1 + |I_{12}|\cos\phi$",
)
axes[0].axhline(1.0, color="#64748b", ls=":", lw=1.0)
axes[0].set_title(r"Problem 5a: Norm $\|\Psi\|^2$ When $|c_1|^2+|c_2|^2=1$")
axes[0].set_xlabel(r"Relative phase $\phi / \pi$")
axes[0].set_ylabel(r"$\int |c_1\Psi_1 + c_2\Psi_2|^2 dx$")
axes[0].grid(True, alpha=0.3)
axes[0].legend(fontsize=8.3, loc="lower center")

# Figure 5b: Real & imaginary parts of I_12(t) (constant) vs. I_tilde_12(t) (oscillating)
axes[1].plot(
    t_arr,
    np.real(I12_t),
    color="#2563eb",
    lw=2.3,
    label=r"Same $V$: $\mathrm{Re}[I_{12}(t)] = \mathrm{const}$",
)
axes[1].plot(
    t_arr,
    np.real(I12_tilde_t),
    color="#dc2626",
    lw=2.0,
    label=r"$V+V_0$: $\mathrm{Re}[\tilde{I}_{12}(t)]$",
)
axes[1].plot(
    t_arr,
    np.imag(I12_tilde_t),
    "--",
    color="#f59e0b",
    lw=1.9,
    label=r"$V+V_0$: $\mathrm{Im}[\tilde{I}_{12}(t)]$",
)
axes[1].plot(
    t_arr,
    np.abs(I12_tilde_t),
    ":",
    color="#111827",
    lw=2.0,
    label=r"Modulus $|\tilde{I}_{12}(t)| = |I_{12}(0)|$",
)
axes[1].set_title(r"Problem 5b: Evolution of $I_{12}(t)$ vs. $\tilde{I}_{12}(t)$ ($V_0 = 2.5$)")
axes[1].set_xlabel("Time $t$")
axes[1].set_ylabel("Inner product value")
axes[1].grid(True, alpha=0.3)
axes[1].legend(fontsize=8.0, loc="lower left")

# Figure 5c: Complex-plane trajectory of I_tilde_12(t) rotating around a circle vs. stationary I_12(t)
axes[2].plot(
    np.real(I12_tilde_t),
    np.imag(I12_tilde_t),
    color="#dc2626",
    lw=2.0,
    label=r"$\tilde{I}_{12}(t) = I_{12}(0)e^{-iV_0 t/\hbar}$",
)
axes[2].plot(
    np.real(I12_t[0]),
    np.imag(I12_t[0]),
    "o",
    color="#2563eb",
    ms=9,
    zorder=5,
    label=r"$I_{12}(t) \equiv I_{12}(0)$ (stationary)",
)
axes[2].annotate(
    "",
    xy=(np.real(I12_tilde_t[40]), np.imag(I12_tilde_t[40])),
    xytext=(np.real(I12_tilde_t[20]), np.imag(I12_tilde_t[20])),
    arrowprops={"arrowstyle": "->", "color": "#991b1b", "lw": 2.0},
)
axes[2].set_aspect("equal", adjustable="box")
axes[2].set_xlim(-1.05, 1.05)
axes[2].set_ylim(-1.05, 1.05)
axes[2].axhline(0, color="#94a3b8", lw=0.8)
axes[2].axvline(0, color="#94a3b8", lw=0.8)
axes[2].set_title(r"Problem 5c: Complex Plane of $I_{12}$ and $\tilde{I}_{12}$")
axes[2].set_xlabel(r"$\mathrm{Re}(I)$")
axes[2].set_ylabel(r"$\mathrm{Im}(I)$")
axes[2].grid(True, alpha=0.3)
axes[2].legend(fontsize=8.2, loc="upper left")

plt.tight_layout()
plt.show()

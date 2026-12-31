import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy.fft import fft, fftfreq, ifft

x, t = sp.symbols("x t", real=True)
m, hbar, gamma, P0 = sp.symbols("m hbar gamma P0", positive=True)

V0 = sp.Function("V_0", real=True)(x)
u = sp.Function("u", real=True)(x, t)
v = sp.Function("v", real=True)(x, t)

Psi = u + sp.I * v  # Real and imaginary parts
Psi_star = u - sp.I * v  # Complex conjugate

print(sp.expand(Psi * Psi_star))
# ----
Psi_t = (sp.I * hbar / (2 * m)) * sp.diff(Psi, x, 2) - (sp.I / hbar) * (V0 + sp.I * gamma) * Psi
Psi_t_star = (-sp.I * hbar / (2 * m)) * sp.diff(Psi_star, x, 2) + (sp.I / hbar) * (
    V0 - sp.I * gamma
) * Psi_star

d_rho_dt = sp.expand(Psi * Psi_t_star + Psi_star * Psi_t)
J = (sp.I * hbar / (2 * m)) * (Psi * sp.diff(Psi_star, x, 1) - Psi_star * sp.diff(Psi, x, 1))

residual = sp.simplify(d_rho_dt + sp.diff(J, x, 1) - (2 * gamma / hbar) * (Psi_star * Psi))
print(residual)
# ---

P = sp.Function("P")
# Ordinary differential equation (ODE) for total probability P(t)
ode_P = sp.Eq(sp.diff(P(t), t), (2 * gamma / hbar) * P(t))
sol_P = sp.dsolve(ode_P, P(t), ics={P(0): P0})
print(sol_P)
# ---
hbar_val = 1.0
m_val = 1.0
omega_val = 1.0
L = 24.0
N = 1024
x_grid = np.linspace(
    -L / 2, L / 2, N, endpoint=False
)  # Grid of N points in [-L/2, L/2); endpoint=False avoids duplicating the periodic boundary
dx = x_grid[1] - x_grid[0]  # Spatial step delta_x = L / N between adjacent grid points
k_grid = 2 * np.pi * fftfreq(N, d=dx)  # Angular wavenumber k = 2 * pi * f
# fftfreq returns discrete spatial frequencies matching FFT output order (0, positive, then negative)
V0_num = 1 / 2 * m_val * omega_val**2 * x_grid**2  # Harmonic real potential V0(x)
psi0 = (np.pi**-0.25) * np.exp(-0.5 * (x_grid - 1) ** 2).astype(np.complex128)
P0_num = np.trapezoid(np.abs(psi0) ** 2, x_grid)
print("P0_num", P0_num)
psi0_left = np.abs(psi0[0]) ** 2  # Probability density at left boundary
print(psi0_left)
# -----


def evolve_tdse(
    V_complex: np.ndarray, psi_init: np.ndarray, dt: float, n_steps: int, snap_steps: set[int]
):
    kin_prop = np.exp(-1j * (hbar_val * k_grid**2 / (2 * m_val)) * dt)
    half_V = np.exp(-1j * V_complex * dt / (2 * hbar_val))  # Half-step potential propagator
    times = np.arange(n_steps + 1) * dt
    probs = np.empty(n_steps + 1)
    probs[0] = np.trapezoid(np.abs(psi_init) ** 2, x_grid)
    psi = psi_init.copy()

    snapshot = {}
    if 0 in snap_steps:
        snapshot[0.0] = np.abs(psi) ** 2

    for step in range(1, n_steps + 1):
        psi = half_V * psi
        psi = ifft(kin_prop * fft(psi))
        psi = half_V * psi
        probs[step] = np.trapezoid(np.abs(psi) ** 2, x_grid)
        if step in snap_steps:
            snapshot[step * dt] = np.abs(psi) ** 2
    return times, probs, snapshot


# Real potential:
gamma_val = 0.2
times, P_real, snap_real = evolve_tdse(
    V_complex=V0_num + 0j, psi_init=psi0, dt=0.005, n_steps=600, snap_steps={0, 200, 400, 600}
)
# Source complex potential (V0 + i*gamma):
_, P_source, snap_source = evolve_tdse(
    V_complex=V0_num + 1j * gamma_val,
    psi_init=psi0,
    dt=0.005,
    n_steps=600,
    snap_steps={0, 200, 400, 600},
)

# Absorbing complex potential (V0 - i*Gamma):
_, P_absorb, _ = evolve_tdse(
    V_complex=V0_num - 1j * gamma_val,
    psi_init=psi0,
    dt=0.005,
    n_steps=600,
    snap_steps={0, 200, 400, 600},
)

P_source_exact = P_source[0] * np.exp(+2 * gamma_val * times / hbar_val)
P_absorb_exact = P_absorb[0] * np.exp(-2 * gamma_val * times / hbar_val)
rel_err = np.max(np.abs(P_source - P_source_exact) / P_source_exact)
print("Relative error:", rel_err)

# ----
# Compare P(t) for the 3 potential types
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
axes[0].plot(times, P_source, color="#dc2626", lw=2.2, label=r"$V_0 + i\gamma$ (TDSE, source)")
axes[0].plot(
    times[::30],
    P_source_exact[::30],
    "o",
    color="#991b1b",
    ms=4,
    label=r"Analytical $e^{+2\gamma t/\hbar}$",
)
axes[0].plot(
    times, P_real, color="#2563eb", lw=2.2, label=r"Real $V_0$ ($\gamma = 0$, conserved $P=1$)"
)
axes[0].plot(
    times, P_absorb, color="#059669", lw=2.2, label=r"$V_0 - i\Gamma$ (Prob. 1.17, absorbing)"
)
axes[0].plot(
    times[::30],
    P_absorb_exact[::30],
    "s",
    color="#065f46",
    ms=4.0,
    label=r"Analytical $e^{-2\Gamma t/\hbar}$",
)
axes[0].set_title(r"Problem 1a: Evolution of Total Probability $P(t) = \int |\Psi(x,t)|^2 dx$")
axes[0].set_xlabel("Time $t$ (natural units)")
axes[0].set_ylabel("Total probability $P(t)$")
axes[0].legend(fontsize=8.8, loc="upper left")

# Figure 1b: Exponential growth of |Psi(x,t)|^2 under V_0 + i*gamma
colors_snap = ["#64748b", "#f59e0b", "#ea580c", "#dc2626"]
for (t_snap, rho_snap), col in zip(snap_source.items(), colors_snap):
    axes[1].plot(
        x_grid,
        rho_snap,
        color=col,
        lw=2.0,
        label=f"$V_0+i\\gamma$: $t={t_snap:.1f}$ ($P={np.trapezoid(rho_snap, x_grid):.2f}$)",
    )
axes[1].plot(
    x_grid, snap_real[3.0], "--", color="#2563eb", lw=1.8, label="Real $V_0$: $t=3.0$ ($P=1.00$)"
)
axes[1].set_xlim(-5.0, 5.0)
axes[1].set_title(r"Problem 1b: Probability Density $|\Psi(x,t)|^2$ in $V_0(x) + i\gamma$")
axes[1].set_xlabel("Position $x$")
axes[1].set_ylabel(r"$|\Psi(x,t)|^2$")
axes[1].legend(fontsize=8.8, loc="upper right")

plt.tight_layout()
plt.show()

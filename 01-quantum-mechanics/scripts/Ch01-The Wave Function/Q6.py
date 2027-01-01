import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy import special

# =============================================================================
# PROBLEM 6: CLASSICAL HARMONIC OSCILLATOR VS. BORN DENSITY & HEISENBERG BOUND
# =============================================================================

# --- PART 1: EXACT SYMBOLIC CALCULATION WITH SYMPY ---
x, p = sp.symbols("x p", real=True)
A, pmax, E, m, omega, hbar = sp.symbols("A p_max E m omega hbar", positive=True)

rho_x = 1 / (sp.pi * sp.sqrt(A**2 - x**2))
rho_p = 1 / (sp.pi * sp.sqrt(pmax**2 - p**2))

# Position normalization and moments
norm_x = sp.simplify(sp.integrate(rho_x, (x, -A, A)))
exp_x = sp.simplify(sp.integrate(x * rho_x, (x, -A, A)))
exp_x2 = sp.simplify(
    sp.integrate(x**2 * rho_x, (x, -A, A)).subs(A, sp.sqrt(2 * E / (m * omega**2)))
)
sigma_x = sp.simplify(sp.sqrt(exp_x2 - exp_x**2))

# Momentum normalization and moments
norm_p = sp.simplify(sp.integrate(rho_p, (p, -pmax, pmax)))
exp_p = sp.simplify(sp.integrate(p * rho_p, (p, -pmax, pmax)))
exp_p2 = sp.simplify(sp.integrate(p**2 * rho_p, (p, -pmax, pmax)).subs(pmax, sp.sqrt(2 * m * E)))
sigma_p = sp.simplify(sp.sqrt(exp_p2 - exp_p**2))

assert norm_x == 1 and norm_p == 1
prod_xp = sp.simplify(sigma_x * sigma_p)
E_min = sp.solve(sp.Eq(prod_xp, hbar / 2), E)[0]

print("=== PROBLEM 6 — EXACT SYMBOLIC RESULTS (SymPy) ===")
print(
    f"Position:  int rho(x)dx = {norm_x} | <x> = {exp_x} | <x^2> = {exp_x2} | sigma_x = {sigma_x}"
)
print(
    f"Momentum:  int rho(p)dp = {norm_p} | <p> = {exp_p} | <p^2> = {exp_p2} | sigma_p = {sigma_p}"
)
print(f"Classical uncertainty product: sigma_x * sigma_p = {prod_xp}")
print(
    f"Heisenberg condition sigma_x * sigma_p >= hbar/2  <=>  E >= {E_min} (zero-point energy E_0)\n"
)

# --- PART 2: MONTE CARLO RANDOM-SNAPSHOT SIMULATION (Griffiths Prob. 1.13) ---
rng = np.random.default_rng(42)
m_val, omega_val, hbar_val, E_val = 1.0, 1.0, 1.0, 2.0
A_val = np.sqrt(2.0 * E_val / (m_val * omega_val**2))
pmax_val = np.sqrt(2.0 * m_val * E_val)
T_period = 2.0 * np.pi / omega_val

N_mc = 200_000
t_samples = rng.uniform(0.0, T_period, size=N_mc)
x_samples = A_val * np.cos(omega_val * t_samples)
p_samples = -m_val * omega_val * A_val * np.sin(omega_val * t_samples)

sig_x_mc, sig_p_mc = np.std(x_samples), np.std(p_samples)
sig_x_th = np.sqrt(E_val / m_val) / omega_val
sig_p_th = np.sqrt(m_val * E_val)

print("=== PROBLEM 6 — MONTE CARLO CHECK (N = 200,000 snapshots, E = 2, m = omega = hbar = 1) ===")
print(
    f"<x>_MC = {np.mean(x_samples):+.4f} (exact 0) | sigma_x_MC = {sig_x_mc:.5f} (exact {sig_x_th:.5f})"
)
print(
    f"<p>_MC = {np.mean(p_samples):+.4f} (exact 0) | sigma_p_MC = {sig_p_mc:.5f} (exact {sig_p_th:.5f})"
)
print(
    f"(sigma_x * sigma_p)_MC = {sig_x_mc * sig_p_mc:.5f} (exact E/omega = {E_val / omega_val:.5f})"
)


# --- PART 3: QUANTUM BORN DENSITY |psi_n(x)|^2 VS. CLASSICAL rho_cl(x) ---
def sho_density(n: int, x_arr: np.ndarray) -> np.ndarray:
    """Quantum harmonic oscillator Born probability density |psi_n(x)|^2 (m = omega = hbar = 1)."""
    # Log-gamma normalization avoids factorial overflow for large quantum numbers n
    log_norm = -0.25 * np.log(np.pi) - 0.5 * (n * np.log(2.0) + special.gammaln(n + 1))
    psi_n = np.exp(log_norm - 0.5 * x_arr**2) * special.eval_hermite(n, x_arr)
    return psi_n**2


u_grid = np.linspace(-1.6, 1.6, 1500)  # Normalized coordinate u = x / A_n
u_inside = np.linspace(-0.992, 0.992, 800)
rho_cl_u = 1.0 / (np.pi * np.sqrt(1.0 - u_inside**2))

# Scaled densities A_n * |psi_n(A_n * u)|^2 integrate to 1 over u
A_q0 = np.sqrt(2.0 * (0 + 0.5))  # E_0 = 0.5 -> A_0 = 1.0
A_q25 = np.sqrt(2.0 * (25 + 0.5))  # E_25 = 25.5 -> A_25 = sqrt(51)
rho_q0_u = A_q0 * sho_density(0, A_q0 * u_grid)
rho_q25_u = A_q25 * sho_density(25, A_q25 * u_grid)

# Tunneling probability into the classically forbidden region |x| > A_n (|u| > 1)
# Integrate on a wide tail grid [1, 5] so the Gaussian tail is not truncated at u = 1.6
u_tail = np.linspace(1.0, 5.0, 4000)
mask_forb = np.abs(u_grid) > 1.0
P_forb_0 = 2.0 * np.trapezoid(A_q0 * sho_density(0, A_q0 * u_tail), u_tail)
P_forb_25 = 2.0 * np.trapezoid(A_q25 * sho_density(25, A_q25 * u_tail), u_tail)

print("\nTunneling probability into classically forbidden region |x| > A_n:")
print(
    f"  Ground state  n = 0  (E_0 = 0.5*hbar*w):   P(|x| > A_0)  = {100 * P_forb_0:.2f}% (classical: 0%)"
)
print(
    f"  Excited state n = 25 (E_25 = 25.5*hbar*w): P(|x| > A_25) = {100 * P_forb_25:.2f}% (classical: 0%)"
)

# --- PART 4: VISUALIZATION (2x2 SUBPLOTS) ---
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))

# Figure 6a: Monte Carlo histogram of x(t) vs. classical rho(x)
x_plot = np.linspace(-0.992 * A_val, 0.992 * A_val, 600)
axes[0, 0].hist(
    x_samples,
    bins=90,
    density=True,
    color="#93c5fd",
    edgecolor="#3b82f6",
    alpha=0.65,
    label=r"Monte Carlo ($N=2\times 10^5$)",
)
axes[0, 0].plot(
    x_plot,
    1.0 / (np.pi * np.sqrt(A_val**2 - x_plot**2)),
    color="#dc2626",
    lw=2.2,
    label=r"$\rho(x) = \frac{1}{\pi\sqrt{A^2-x^2}}$",
)
axes[0, 0].axvline(-A_val, color="#475569", ls=":", lw=1.2)
axes[0, 0].axvline(+A_val, color="#475569", ls=":", lw=1.2, label=r"Turning points $x = \pm A$")
axes[0, 0].set_ylim(0, 1.6)
axes[0, 0].set_title(
    r"Problem 6a: Classical Position Density $\rho(x)$ (Diverges at $\pm A$, $\int\rho=1$)"
)
axes[0, 0].set_xlabel("Position $x$")
axes[0, 0].set_ylabel(r"$\rho(x)$")
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].legend(fontsize=8.6)

# Figure 6b: Monte Carlo histogram of p(t) vs. classical rho(p)
p_plot = np.linspace(-0.992 * pmax_val, 0.992 * pmax_val, 600)
axes[0, 1].hist(
    p_samples,
    bins=90,
    density=True,
    color="#a7f3d0",
    edgecolor="#059669",
    alpha=0.65,
    label=r"Monte Carlo ($N=2\times 10^5$)",
)
axes[0, 1].plot(
    p_plot,
    1.0 / (np.pi * np.sqrt(pmax_val**2 - p_plot**2)),
    color="#b91c1c",
    lw=2.2,
    label=r"$\rho(p) = \frac{1}{\pi\sqrt{2mE-p^2}}$",
)
axes[0, 1].set_ylim(0, 1.6)
axes[0, 1].set_title(r"Problem 6b: Classical Momentum Density $\rho(p)$")
axes[0, 1].set_xlabel("Momentum $p$")
axes[0, 1].set_ylabel(r"$\rho(p)$")
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].legend(fontsize=8.6)

# Figure 6c: Classical sigma_x*sigma_p vs. Heisenberg lower bound hbar/2
E_over_hw = np.linspace(0.0, 4.0, 200)
n_levels = np.arange(0, 4)
E_qm_levels = n_levels + 0.5
axes[1, 0].plot(
    E_over_hw,
    E_over_hw,
    color="#2563eb",
    lw=2.2,
    label=r"Classical: $\sigma_x\sigma_p/\hbar = E/(\hbar\omega)$",
)
axes[1, 0].axhspan(
    0,
    0.5,
    color="#fecaca",
    alpha=0.55,
    label=r"Heisenberg-forbidden zone ($\sigma_x\sigma_p < \hbar/2$)",
)
axes[1, 0].axhline(0.5, color="#dc2626", ls="--", lw=1.6)
axes[1, 0].axvline(
    0.5, color="#059669", ls=":", lw=1.6, label=r"Threshold $E_0 = \frac{1}{2}\hbar\omega$"
)
axes[1, 0].scatter(
    E_qm_levels,
    E_qm_levels,
    color="#111827",
    s=55,
    zorder=5,
    label=r"Quantum eigenstates $n=0,1,2,3$",
)
axes[1, 0].set_xlim(0, 4.0)
axes[1, 0].set_ylim(0, 4.0)
axes[1, 0].set_title(r"Problem 6c: Classical $\sigma_x\sigma_p$ vs. Heisenberg Bound $\hbar/2$")
axes[1, 0].set_xlabel(r"Energy $E / (\hbar\omega)$")
axes[1, 0].set_ylabel(r"$\sigma_x\sigma_p / \hbar$")
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].legend(fontsize=8.3, loc="upper left")

# Figure 6d: Quantum Born density (n=0 and n=25) vs. classical density on u = x / A_n
axes[1, 1].plot(
    u_inside,
    rho_cl_u,
    color="#111827",
    lw=2.2,
    ls="--",
    label=r"Classical $\tilde{\rho}_{\mathrm{cl}}(u) = \frac{1}{\pi\sqrt{1-u^2}}$",
)
axes[1, 1].plot(
    u_grid,
    rho_q0_u,
    color="#2563eb",
    lw=2.1,
    label=r"Quantum Born $n=0$ ($E_0 = \frac{1}{2}\hbar\omega$)",
)
axes[1, 1].plot(
    u_grid,
    rho_q25_u,
    color="#ea580c",
    lw=1.4,
    alpha=0.85,
    label=r"Quantum Born $n=25$ (Correspondence Principle)",
)
axes[1, 1].fill_between(
    u_grid,
    0,
    rho_q0_u,
    where=mask_forb,
    color="#3b82f6",
    alpha=0.25,
    label="Classically forbidden $|x|>A_n$ (tunneling)",
)
axes[1, 1].set_xlim(-1.6, 1.6)
axes[1, 1].set_ylim(0, 1.8)
axes[1, 1].set_title(r"Problem 6d: Classical $\rho(x)$ vs. Quantum Born $|\psi_n(x)|^2$")
axes[1, 1].set_xlabel(r"Normalized coordinate $u = x / A_n$")
axes[1, 1].set_ylabel(r"Scaled density $A_n\rho$")
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].legend(fontsize=8.1, loc="upper right")

plt.tight_layout()
plt.show()

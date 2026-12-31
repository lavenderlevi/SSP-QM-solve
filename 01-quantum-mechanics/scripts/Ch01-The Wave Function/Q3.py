import matplotlib.pyplot as plt
import numpy as np
import sympy as sp
from scipy import integrate
from scipy.fft import fft, fftfreq

x = sp.symbols("x", real=True)
a, A, hbar = sp.symbols("a A hbar", positive=True)
psi_L = A * (1 + x / a)  # Left branch: -a <= x <= 0
psi_R = A * (1 - x / a)  # Right branch: 0 <= x <= a
norm_eq = sp.Eq(sp.integrate(psi_L**2, (x, -a, 0)) + sp.integrate(psi_R**2, (x, 0, a)), 1)
A_exact = sp.solve(norm_eq, A)[0]
psi_L_exact = psi_L.subs(A, A_exact)
psi_R_exact = psi_R.subs(A, A_exact)
exp_x = sp.integrate(x * psi_L_exact**2, (x, -a, 0)) + sp.integrate(x * psi_R_exact**2, (x, 0, a))
exp_x2 = sp.integrate(x**2 * psi_L_exact**2, (x, -a, 0)) + sp.integrate(
    x**2 * psi_R_exact**2, (x, 0, a)
)
sigma_x = sp.simplify(sp.sqrt(exp_x2 - exp_x**2))
exp_p = sp.simplify(
    -sp.I
    * hbar
    * (
        sp.integrate(psi_L_exact * sp.diff(psi_L_exact, x), (x, -a, 0))
        + sp.integrate(psi_R_exact * sp.diff(psi_R_exact, x), (x, 0, a))
    )
)
print(f"exp_x = {exp_x}")
print(f"exp_x2 = {exp_x2}")
print(f"sigma_x = {sigma_x}")
print(f"exp_p = {exp_p}")
print("-" * 80)
# ---------
p2_naive = -(hbar**2) * (
    sp.integrate(psi_L_exact * sp.diff(psi_L_exact, x, 2), (x, -a, 0))
    + sp.integrate(psi_R_exact * sp.diff(psi_R_exact, x, 2), (x, 0, a))
)
print(sp.simplify(p2_naive))
p2_ibp = sp.simplify(
    hbar**2
    * (
        sp.integrate(sp.diff(psi_L_exact, x) ** 2, (x, -a, 0))
        + sp.integrate(sp.diff(psi_R_exact, x) ** 2, (x, 0, a))
    )
)
print(p2_ibp)
p2_delta = sp.simplify(
    -(hbar**2)
    * (
        (A_exact / a) * (psi_L_exact.subs(x, -a))
        - (2 * A_exact / a) * psi_R_exact.subs(x, 0)
        + (A_exact / a) * (psi_R_exact.subs(x, a))
    )
)
print(p2_delta)
assert sp.simplify(p2_ibp - p2_delta) == 0
sigma_p = sp.simplify(sp.sqrt(p2_ibp - exp_p**2))
heisenberg_prod = sp.simplify(sigma_x * sigma_p)
ratio = sp.simplify(heisenberg_prod / (hbar / 2))
print(f"sigma_p = {sigma_p}")
print(f"Heisenberg product = {heisenberg_prod}")
print(f"Ratio = {ratio}")
print(float(ratio))
print("-" * 80)
# -------
a_val = 1.0
hbar_val = 1.0
A_num = np.sqrt(3.0 / (2.0 * a_val))
p2_exact_num = 3.0 * hbar_val**2 / a_val**2


def smoothed_p2(eps: float) -> tuple[float, float]:
    """Smooth |x| ≈ sqrt(x^2 + eps^2) with Psi_eps(±a) = 0; verify -hbar^2 int Psi_eps Psi_eps'' dx -> 3*hbar^2/a^2."""

    def g(x: float) -> float:
        return float(np.sqrt(a_val**2 + eps**2) - np.sqrt(x**2 + eps**2))

    def g_pp(x: float) -> float:
        return float(-(eps**2) / (x**2 + eps**2) ** 1.5)

    norm_sq, _ = integrate.quad(
        lambda x: g(x) ** 2, -a_val, a_val, points=[0.0], epsabs=1e-12, epsrel=1e-12
    )
    C_sq = 1.0 / norm_sq

    # Split around the sharp peak [-5*eps, 5*eps] so adaptive quadrature never misses the delta spike
    def integrand(x: float) -> float:
        return -(hbar_val**2) * C_sq * g(x) * g_pp(x)
    delta_cut = min(5.0 * eps, 0.5 * a_val)
    p2_core, _ = integrate.quad(integrand, -delta_cut, delta_cut, epsabs=1e-12, epsrel=1e-12)
    p2_wing_L, _ = integrate.quad(integrand, -a_val, -delta_cut, epsabs=1e-12, epsrel=1e-12)
    p2_wing_R, _ = integrate.quad(integrand, delta_cut, a_val, epsabs=1e-12, epsrel=1e-12)
    p2_total = p2_wing_L + p2_core + p2_wing_R
    # Contribution outside the kink region (|x| > 0.1*a) vanishes as eps -> 0
    p2_outside, _ = integrate.quad(integrand, 0.1 * a_val, a_val, epsabs=1e-12, epsrel=1e-12)
    return p2_total, 2.0 * p2_outside


eps_list = np.logspace(-1, -5, 17)
p2_total_list = []
p2_outside_list = []
for eps in eps_list:
    tot, out = smoothed_p2(eps)
    p2_total_list.append(tot)
    p2_outside_list.append(out)
print(p2_outside_list[-1])
print(p2_total_list[-1])
print("-" * 80)
# -------------------------
L3 = 20.0 * a_val
N3 = 32768
x3_fft = np.linspace(-L3 / 2, L3 / 2, N3, endpoint=False)
dx3 = x3_fft[1] - x3_fft[0]
psi3_grid = np.where(np.abs(x3_fft) <= a_val, A_num * (1.0 - np.abs(x3_fft) / a_val), 0.0)
p_fft = hbar_val * 2.0 * np.pi * fftfreq(N3, d=dx3)
dp_fft = p_fft[1] - p_fft[0]
Phi_fft = (dx3 / np.sqrt(2.0 * np.pi * hbar_val)) * fft(psi3_grid)
rho_p_fft = np.abs(Phi_fft) ** 2

norm_p_fft = np.sum(rho_p_fft) * dp_fft
print(norm_p_fft)
print(np.sum(p_fft**2 * rho_p_fft) * dp_fft)
print("-" * 80)
# -----------------------
fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
# Figure 3a: Tent Wave Function & Probability Density:
x_plot = np.linspace(-1.4 * a_val, 1.4 * a_val, 201)
psi_plot = np.where(np.abs(x_plot) <= a_val, A_num * (1.0 - np.abs(x_plot) / a_val), 0.0)
sig_x_num = a_val / np.sqrt(10.0)
axes[0].plot(x_plot, psi_plot, color="#2563eb", lw=2.5, label=r"$\Psi(x,0) = A(1-|x|/a)$")
axes[0].plot(x_plot, psi_plot**2, color="#dc2626", lw=2.0, ls="--", label=r"$|\Psi(x,0)|^2$")
axes[0].axvspan(
    -sig_x_num, sig_x_num, color="#93c5fd", alpha=0.20, label=r"$[-\sigma_x, +\sigma_x]$"
)
axes[0].annotate(
    "Kink at $x=0$: \n$\\Psi(0) = A\\neq 0$",
    xy=(0, A_num),
    xytext=(0.35, 1.25),
    arrowprops={"arrowstyle": "->", "color": "black", "lw": 2.0},
    fontsize=8.8,
    fontweight="bold",
)
axes[0].set_title("Problem 3a: Tent Wave Function and Probability density")
axes[0].set_xlabel("$x/a$")
axes[0].set_ylabel("Amplitude / Density")
axes[0].legend(fontsize=8.3, loc="upper left")
# -----------figure 3b: smoothed second derivative Psi_eps '' (x) forming -2A/a *delta (x) spike
x_kink = np.linspace(-0.6 * a_val, 0.6 * a_val, 800)
for eps_show, col in zip([0.15, 0.06, 0.025], ["#f59e0b", "#ea580c", "#b91c1c"], strict=True):
    norm_s, _ = integrate.quad(
        lambda u, eps=eps_show: (np.sqrt(a_val**2 + eps**2) - np.sqrt(u**2 + eps**2)) ** 2,
        -a_val,
        a_val,
    )
    C_s = 1.0 / np.sqrt(norm_s)
    psi_pp_s = -C_s * (eps_show**2) / (x_kink**2 + eps_show**2) ** 1.5
    axes[1].plot(
        x_kink, psi_pp_s, color=col, lw=1.9, label=rf"$\Psi_\epsilon''(x)$, $\epsilon={eps_show}$"
    )
axes[1].axhline(0, color="#64748b", lw=0.9)
axes[1].set_title(r"Problem 3b: Emerging $-\frac{2A}{a}\delta(x)$ Spike at $x=0$")
axes[1].set_xlabel("$x / a$")
axes[1].set_ylabel(r"$\Psi_\epsilon''(x)$")
axes[1].legend(fontsize=8.5, loc="lower right")

# Figure 3c: Convergence of <p^2> as eps -> 0+ (full integral -> 3*hbar^2/a^2, omitting kink -> 0)
axes[2].semilogx(
    eps_list,
    p2_total_list,
    "o-",
    color="#059669",
    lw=2.0,
    ms=4.5,
    label=r"Full $-\hbar^2\int \Psi_\epsilon \Psi_\epsilon'' dx$",
)
axes[2].semilogx(
    eps_list,
    p2_outside_list,
    "s--",
    color="#dc2626",
    lw=1.8,
    ms=4.2,
    label=r"Omitting kink ($|x|>0.1a$, wrong!)",
)
axes[2].axhline(
    p2_exact_num,
    color="#1d4ed8",
    ls=":",
    lw=2.0,
    label=r"Exact $\langle p^2\rangle = 3\hbar^2/a^2$",
)
axes[2].invert_xaxis()
axes[2].set_title(r"Problem 3c: Convergence of $\langle p^2\rangle$ as $\epsilon \to 0^+$")
axes[2].set_xlabel(r"Smoothing parameter $\epsilon$ (decreasing right)")
axes[2].set_ylabel(r"$\langle p^2\rangle / (\hbar^2/a^2)$")
axes[2].legend(fontsize=8.3, loc="center left")

plt.tight_layout()

plt.show()

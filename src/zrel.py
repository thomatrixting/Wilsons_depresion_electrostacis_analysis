"""De profundidad óptica a altura geométrica: z_rel(x, y, τ) para las inversiones MODEST.

El método de Löptien et al. (2018) escribe la altura de cada capa como

    z(x, y, τ) = z_rel(x, y, τ) + z_W(x, y)

donde z_rel es la altura de la capa τ sobre la capa τ = 1 *del mismo píxel* y z_W es el
desplazamiento de toda la columna (lo que se ajusta). Löptien toma z_rel de SPINOR, pero
MODEST no guardó la presión ni la escala z (`FAANS='N'`). Aquí se recalcula igual que lo
hace SPINOR: equilibrio hidrostático sobre la T(τ) invertida.

Física (unidades cgs adentro, km afuera)
----------------------------------------
1. T(log τ): lineal a trozos entre los nodos (−2, −0.8, 0) y extrapolada lineal fuera
   de ellos, con un piso de 2800 K (el límite inferior de TEMPE en SPINOR).
2. Ecuación de estado: gas ideal de núcleos + electrones. P_e sale de Saha para H y los
   metales que donan electrones (Na, K, Ca, Al, Mg, Fe, Si, C), con el H repartido en
   H I, H II y H2 (disociación de Tsuji 1973). El H2 importa en la umbra: sin él las
   alturas del modelo M de Maltby salen ~15 % más altas; con él, dentro del 7 %.
   Validación: Sol tranquilo y umbra M de Maltby (1986) → P(τ=1) dentro del 2 %, alturas
   de log τ = −1.3…−0.5 dentro de 4–9 km (ver tests_simulacion/test_zrel.py).
3. Opacidad del continuo a 5000 Å por átomo de H neutro (Gray, *Observation and Analysis
   of Stellar Photospheres*, cap. 8): H⁻ ligado-libre y libre-libre, H ligado-libre y
   dispersión Thomson. Es la escala τ_5000 que usa SPINOR (`KRANS '5'`).
4. Hidrostática: dP_g/d ln τ = g τ / κ_m (κ_m opacidad por gramo). Se integra desde el
   tope (log τ = −6) hacia abajo con RK2.
5. Altura: dz/d ln τ = −τ / (κ_m ρ). Se integra desde log τ = 0 (z = 0) hacia arriba.
"""

from __future__ import annotations

import numpy as np

# ── constantes cgs ──────────────────────────────────────────────────────────
K_B = 1.380649e-16      # erg/K
M_E = 9.1093837e-28     # g
H_P = 6.62607015e-27    # erg s
M_U = 1.66053907e-24    # g (unidad de masa atómica)
SIGMA_T = 6.6524587e-25  # cm²
G_SOL = 2.7398e4        # cm/s²
EV_K = 11604.518        # K por eV

#: log τ de los nodos de MODEST.
NODOS = np.array([-2.0, -0.8, 0.0])

# Elementos: (abundancia log ε con H = 12 [Asplund et al. 2009], masa [u],
#             χ_ion [eV], U_I, U_II  [funciones de partición ~5000 K, Gray tabla D.2])
ELEMENTOS = {
    'H':  (12.00, 1.008, 13.598, 2.0, 1.0),
    'He': (10.93, 4.003, 24.587, 1.0, 2.0),
    'C':  (8.43, 12.011, 11.260, 9.3, 5.9),
    'Na': (6.24, 22.990, 5.139, 2.0, 1.0),
    'Mg': (7.60, 24.305, 7.646, 1.0, 2.0),
    'Al': (6.45, 26.982, 5.986, 5.8, 1.0),
    'Si': (7.51, 28.086, 8.152, 9.3, 5.6),
    'K':  (5.03, 39.098, 4.341, 2.1, 1.0),
    'Ca': (6.34, 40.078, 6.113, 1.2, 2.2),
    'Fe': (7.50, 55.845, 7.902, 27.0, 43.0),
}
_EPS = {k: 10 ** (v[0] - 12) for k, v in ELEMENTOS.items()}
_SUMA_EPS = sum(_EPS.values())                                     # núcleos por H
_MASA_POR_H = sum(_EPS[k] * ELEMENTOS[k][1] for k in ELEMENTOS) * M_U  # g por núcleo de H


def _phi_saha(T, chi, U0, U1):
    """Φ(T) = P_e N⁺/N⁰ [dyn/cm²] (ecuación de Saha en presión de electrones)."""
    return 2 * (U1 / U0) * (2 * np.pi * M_E * K_B * T / H_P ** 2) ** 1.5 * K_B * T * np.exp(-chi * EV_K / T)


def K_H2(T):
    """Constante de disociación de H2, K = p(H)²/p(H2) [dyn/cm²] (Tsuji 1973)."""
    th = 5040.0 / np.asarray(T, dtype=float)
    return 10 ** (12.739 - 5.1172 * th + 0.12572 * th ** 2 - 0.014149 * th ** 3 + 6.3021e-4 * th ** 4)


def _hidrogeno(Pg, Pe, phiH, K, s):
    """Dado P_e: presión parcial de H neutro y presión-equivalente de núcleos de H (P_Ht).

    Partículas: H I (p), H II (p r), H2 (p²/K), los demás núcleos (s P_Ht) y electrones.
        P_Ht   = p (1 + r) + 2 p²/K
        P_g − P_e = p (1 + r)(1 + s) + p² (1 + 2 s)/K      → cuadrática en p
    """
    r = phiH / Pe
    a = (1 + 2 * s) / K
    b = (1 + r) * (1 + s)
    c = -(Pg - Pe)
    p = 2 * (-c) / (b + np.sqrt(b * b - 4 * a * c))          # raíz positiva, estable
    return p, p * (1 + r) + 2 * p * p / K


def presion_electrones(T, Pg, n_iter=60):
    """(P_e, p_HI, P_Ht) [dyn/cm²] dada T [K] y P_gas [dyn/cm²], bisección en log P_e.

    Conservación de carga: P_e = p_HI Φ_H/P_e + P_Ht Σ_metales ε_j f_j, con
    f_j = Φ_j/(Φ_j + P_e). El H se reparte en H I, H II y H2 (`_hidrogeno`).
    """
    T = np.asarray(T, dtype=float)
    Pg = np.asarray(Pg, dtype=float)
    phis = {k: _phi_saha(T, v[2], v[3], v[4]) for k, v in ELEMENTOS.items() if k not in ('H', 'He')}
    phiH = _phi_saha(T, *ELEMENTOS['H'][2:])
    K = K_H2(T)
    s = _SUMA_EPS - 1.0                                       # núcleos que no son H, por H

    def resto(lpe):
        pe = np.exp(lpe)
        pHI, PHt = _hidrogeno(Pg, pe, phiH, K, s)
        don = sum(_EPS[k] * phi / (phi + pe) for k, phi in phis.items())
        return pHI * phiH / pe + PHt * don - pe

    lo = np.full(np.broadcast(T, Pg).shape, np.log(1e-12))
    hi = np.log(Pg) + 0.0 * lo
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        pos = resto(mid) > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    pe = np.exp(0.5 * (lo + hi))
    pHI, PHt = _hidrogeno(Pg, pe, phiH, K, s)
    return pe, pHI, PHt


def opacidad(T, Pg, lam=5000.0):
    """(κ por gramo [cm²/g], ρ [g/cm³], P_e) del continuo a `lam` Å."""
    T = np.asarray(T, dtype=float)
    Pe, pHI, PHt = presion_electrones(T, Pg)
    theta = 5040.0 / T
    lth = np.log10(theta)
    chi_lam = 1.2398e4 / lam                         # eV del fotón
    estim = 1 - 10 ** (-chi_lam * theta)             # emisión estimulada

    # H⁻ ligado-libre (Gray ec. 8.12), α en 1e-18 cm².
    a = (1.99654, -1.18267e-5, 2.64243e-6, -4.40524e-10, 3.23992e-14, -1.39568e-18, 2.78701e-23)
    alpha = sum(c * lam ** i for i, c in enumerate(a)) * 1e-18
    k_hm_bf = 4.158e-10 * alpha * Pe * theta ** 2.5 * 10 ** (0.754 * theta) * estim
    # H⁻ libre-libre (Gray ec. 8.13).
    ll = np.log10(lam)
    f0 = -2.2763 - 1.6850 * ll + 0.76661 * ll ** 2 - 0.053346 * ll ** 3
    f1 = 15.2827 - 9.2846 * ll + 1.99381 * ll ** 2 - 0.142631 * ll ** 3
    f2 = -197.789 + 190.266 * ll - 67.9775 * ll ** 2 + 10.6913 * ll ** 3 - 0.625151 * ll ** 4
    k_hm_ff = 1e-26 * Pe * 10 ** (f0 + f1 * lth + f2 * lth ** 2)
    # H neutro ligado-libre (Gray ec. 8.8): niveles n ≥ 3 a 5000 Å, más la cola integrada.
    n0 = int(np.ceil(np.sqrt(13.598 / chi_lam)))
    k_h = sum(1.0 / n ** 3 * 10 ** (-theta * 13.598 * (1 - 1 / n ** 2)) for n in range(n0, n0 + 3))
    k_h = 1.0449e-26 * lam ** 3 * (k_h + np.log10(np.e) / (2 * theta * 13.598)
                                   * (10 ** (-theta * 13.598 * (1 - 1 / (n0 + 3) ** 2)) - 10 ** (-theta * 13.598)))
    k_h = k_h * estim

    # Por átomo de H neutro (atómico; el H2 no aporta a estas opacidades) → por gramo.
    nH = PHt / (K_B * T)                             # núcleos de H por cm³
    nHI = pHI / (K_B * T)
    ne = Pe / (K_B * T)
    rho = nH * _MASA_POR_H
    kappa = (nHI * (k_hm_bf + k_hm_ff + k_h) + ne * SIGMA_T) / rho
    return kappa, rho, Pe


def T_de_logtau(T_nodos, logtau, nodos=NODOS, T_min=2800.0):
    """T en la malla `logtau` desde T en los nodos (eje 0 = nodos). Lineal + extrapolación."""
    T_nodos = np.asarray(T_nodos, dtype=float)
    lt = np.asarray(logtau, dtype=float)
    forma = (len(lt),) + T_nodos.shape[1:]
    out = np.empty(forma)
    for i, x in enumerate(lt):
        j = int(np.clip(np.searchsorted(nodos, x) - 1, 0, len(nodos) - 2))
        w = (x - nodos[j]) / (nodos[j + 1] - nodos[j])
        out[i] = T_nodos[j] + w * (T_nodos[j + 1] - T_nodos[j])
    return np.maximum(out, T_min)


def estratificar(T_nodos, logtau_top=-6.0, paso=0.05, nodos=NODOS, g=G_SOL, T_perfil=None,
                 logtau_perfil=None):
    """Integra la hidrostática en cada columna.

    Parameters
    ----------
    T_nodos : array (n_nodos, ...) con T [K] en `nodos` (p. ej. los planos 6-8 de MODEST).
    T_perfil, logtau_perfil : en vez de nodos, una T(log τ) completa (para validar con
        atmósferas tabuladas). Se interpola lineal en log τ.

    Returns
    -------
    dict con `logtau` (malla), `T`, `Pg` [dyn/cm²], `rho`, `kappa`, `z` [km] (z = 0 en
    log τ = 0, positiva hacia arriba), cada uno con forma (n_tau, ...).
    """
    lt = np.round(np.arange(logtau_top, nodos.max() + paso / 2, paso), 6)
    if T_perfil is not None:
        T = np.interp(lt, logtau_perfil, T_perfil)
    else:
        T = T_de_logtau(T_nodos, lt, nodos)
    tau = 10.0 ** lt
    ln10 = np.log(10.0)

    # Condición de tope: P_g = g τ / κ(T, P_g), iterada (el error decae hacia abajo).
    Pg = np.full(T.shape[1:], 1.0e2)
    for _ in range(30):
        k, _, _ = opacidad(T[0], Pg)
        Pg = g * tau[0] / k
    P = np.empty(T.shape)
    P[0] = Pg

    def dP(lp, Ti, ti):                      # d ln P / d log τ
        p = np.exp(lp)
        k, _, _ = opacidad(Ti, p)
        return g * ti / (k * p) * ln10

    for i in range(len(lt) - 1):
        h = lt[i + 1] - lt[i]
        lp = np.log(P[i])
        k1 = dP(lp, T[i], tau[i])
        k2 = dP(lp + h * k1, T[i + 1], tau[i + 1])
        P[i + 1] = np.exp(lp + 0.5 * h * (k1 + k2))

    kappa, rho, _ = opacidad(T, P)
    # dz/d log τ = −ln10 τ / (κ ρ) [cm]; z = 0 en log τ = 0 → integra hacia arriba.
    f = -ln10 * tau.reshape((-1,) + (1,) * (T.ndim - 1)) / (kappa * rho)
    dz = 0.5 * (f[1:] + f[:-1]) * np.diff(lt).reshape((-1,) + (1,) * (T.ndim - 1))
    z = np.zeros(T.shape)
    z[:-1] = -np.cumsum(dz[::-1], axis=0)[::-1]
    i0 = int(np.argmin(np.abs(lt)))
    z = (z - z[i0]) * 1e-5                   # cm → km, z = 0 en log τ = 0
    return dict(logtau=lt, T=T, Pg=P, rho=rho, kappa=kappa, z=z)


def z_rel_nodos(T_nodos, nodos=NODOS, **kw):
    """z_rel [km] en cada nodo (eje 0), relativo a log τ = 0 del mismo píxel.

    Es lo que necesita Löptien: la altura de las capas −2 y −0.8 sobre la capa 0.
    """
    e = estratificar(T_nodos, nodos=nodos, **kw)
    idx = [int(np.argmin(np.abs(e['logtau'] - x))) for x in nodos]
    return e['z'][idx]

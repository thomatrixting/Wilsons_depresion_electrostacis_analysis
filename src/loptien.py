"""Depresión de Wilson con ∇·B = 0 (Löptien et al. 2018, 2020) sobre capas en τ.

Datos: B = (Bx, By, Bz) en el marco local en N nodos de profundidad óptica (MODEST:
log τ = −2, −0.8, 0) y la altura de cada nodo sobre el τ = 1 de su propia columna,
z_rel (`src/zrel.py`). La incógnita es el corrimiento de la columna entera, z_W(x, y):

    z_k(x, y) = z_rel,k(x, y) + z_W(x, y)

Divergencia sobre superficies τ (regla de la cadena)
---------------------------------------------------
Una derivada horizontal a z constante, desde la superficie del nodo k:

    ∂f/∂x|_z = ∂f/∂x|_k − (∂z_k/∂x) ∂f/∂z

así que

    ∇·B_k = [∂x Bx + ∂y By]_k + ∂z Bz − ∇z_rel,k · ∂z B_h  −  ∇z_W · ∂z B_h
          = d_k(x, y)                                     −  G_k(x, y) · ∇z_W

con ∂z por diferencias entre nodos de la misma columna (centradas en los nodos interiores,
laterales en los extremos). ∂z no depende de z_W (es una diferencia dentro de la columna),
así que ∇·B es **lineal** en z_W.

Mérito (Löptien 2018, ecs. 3-5)
-------------------------------
    χ² = Σ_k Σ_{|kx|≤K, |ky|≤K} |F[∇·B_k]|²

Solo los modos de Fourier bajos: lo que se busca es la forma de gran escala de la
depresión, y los modos altos están dominados por ruido. z_W se expande en los mismos
modos (K = 3 como Löptien). Como ∇·B es lineal en los coeficientes de z_W, χ² es
cuadrático y el mínimo sale de mínimos cuadrados lineales (Löptien usa un algoritmo
genético porque interpola B a planos de z constante, lo que no es lineal; a primer orden
es lo mismo).

Referencia: z_W = 0 en promedio sobre el Sol tranquilo lejos de la mancha (≥ 7 Mm,
Löptien 2018). La depresión de Wilson es Z_W = −z_W (positiva hacia adentro).

Unidades: B en G, longitudes en km.
"""

from __future__ import annotations

import numpy as np


# ── derivadas ───────────────────────────────────────────────────────────────

def derivada_z(F, z):
    """∂F/∂z en cada nodo (eje 0): derivada de la parábola de Lagrange por 3 nodos vecinos.

    Con nodos desiguales (MODEST: ~180 y ~110 km) las diferencias simples son de primer
    orden y su error (~1-3 % de ∂z Bz) es tan grande como la señal ∇z_W·∂z B_h que se
    busca. La parábola da segundo orden en todos los nodos, extremos incluidos.
    """
    F = np.asarray(F, dtype=float)
    z = np.asarray(z, dtype=float)
    n = F.shape[0]
    if n == 2:
        d = (F[1] - F[0]) / (z[1] - z[0])
        return np.stack([d, d])
    out = np.empty_like(F)
    for k in range(n):
        j = min(max(k - 1, 0), n - 3)            # ventana de 3 nodos que contiene a k
        z0, z1, z2 = z[j], z[j + 1], z[j + 2]
        x = z[k]
        out[k] = (F[j] * (2 * x - z1 - z2) / ((z0 - z1) * (z0 - z2))
                  + F[j + 1] * (2 * x - z0 - z2) / ((z1 - z0) * (z1 - z2))
                  + F[j + 2] * (2 * x - z0 - z1) / ((z2 - z0) * (z2 - z1)))
    return out


def termino_fijo(Bx, By, Bz, z_rel, dx, dy):
    """(d_k, Gx_k, Gy_k): ∇·B_k = d_k − Gx_k ∂x z_W − Gy_k ∂y z_W. Ejes (nodo, y, x)."""
    dBx_dz = derivada_z(Bx, z_rel)
    dBy_dz = derivada_z(By, z_rel)
    dBz_dz = derivada_z(Bz, z_rel)
    dzx = np.gradient(z_rel, dx, axis=2)
    dzy = np.gradient(z_rel, dy, axis=1)
    d = (np.gradient(Bx, dx, axis=2) + np.gradient(By, dy, axis=1) + dBz_dz
         - dzx * dBx_dz - dzy * dBy_dz)
    return d, dBx_dz, dBy_dz


def divergencia(Bx, By, Bz, z_rel, z_W, dx, dy):
    """∇·B [G/km] en cada nodo para un z_W(x, y) dado."""
    d, gx, gy = termino_fijo(Bx, By, Bz, z_rel, dx, dy)
    return d - gx * np.gradient(z_W, dx, axis=1) - gy * np.gradient(z_W, dy, axis=0)


# ── base de Fourier para z_W ────────────────────────────────────────────────

def modos(K):
    """Pares (kx, ky) de medio plano con |kx|, |ky| ≤ K, sin (0, 0)."""
    return [(kx, ky) for ky in range(0, K + 1) for kx in range(-K, K + 1)
            if ky > 0 or kx > 0]


def base(shape, dx, dy, K):
    """Funciones base de z_W y sus gradientes analíticos: listas (φ, ∂xφ, ∂yφ).

    cos y sin de 2π(kx x/Lx + ky y/Ly) para cada modo de `modos(K)`. La constante no
    entra: ∇·B solo ve ∇z_W, y el cero se fija después con el Sol tranquilo.
    """
    ny, nx = shape
    x = np.arange(nx) * dx
    y = np.arange(ny) * dy
    X, Y = np.meshgrid(x, y)
    Lx, Ly = nx * dx, ny * dy
    fs, fx, fy = [], [], []
    for kx, ky in modos(K):
        a = 2 * np.pi * kx / Lx
        b = 2 * np.pi * ky / Ly
        ph = a * X + b * Y
        c, s = np.cos(ph), np.sin(ph)
        fs += [c, s]
        fx += [-a * s, a * c]
        fy += [-b * s, b * c]
    return fs, fx, fy


def _filtro(campo, K):
    """Modos de Fourier |kx|, |ky| ≤ K de un mapa 2D (parte real e imaginaria apiladas)."""
    F = np.fft.fft2(np.nan_to_num(campo)) / campo.size
    ky = np.r_[0:K + 1, -K:0]
    sel = F[np.ix_(ky, ky)]
    return np.concatenate([sel.real.ravel(), sel.imag.ravel()])


# ── ajuste ──────────────────────────────────────────────────────────────────

def ajustar(Bx, By, Bz, z_rel, dx, dy, K=3, K_div=None, mascara_qs=None, peso=None,
            regul=0.0, peso_qs=0.01, nodos_chi2=None):
    """z_W(x, y) que minimiza los modos bajos de ∇·B. Mínimos cuadrados lineales.

    Parameters
    ----------
    Bx, By, Bz, z_rel : arrays (n_nodos, ny, nx). B en G, z_rel en km.
    dx, dy : tamaño de píxel [km].
    K : modos de z_W (|kx|, |ky| ≤ K). Löptien usa 3.
    K_div : modos de ∇·B en el χ² (por defecto = K).
    mascara_qs : bool (ny, nx), Sol tranquilo de referencia: z_W = 0 en promedio ahí.
    peso : (ny, nx) opcional; multiplica ∇·B antes del Fourier (p. ej. para apagar píxeles
        malos o los bordes). Por defecto, todo 1.
    regul : Tikhonov sobre los coeficientes (0 = sin regularizar, como Löptien).
    peso_qs : peso relativo de la condición z_W ≈ 0 en `mascara_qs` (0 la apaga).
    nodos_chi2 : índices de los nodos cuya divergencia entra en χ² (por defecto, todos).
        El nodo del medio tiene la derivada vertical menos ruidosa.

    Returns
    -------
    dict: z_W [km] (cero en el Sol tranquilo), Z_W = −z_W, coeficientes, χ² antes y
    después, y la divergencia final por nodo.
    """
    Bx, By, Bz, z_rel = (np.asarray(a, dtype=float) for a in (Bx, By, Bz, z_rel))
    K_div = K if K_div is None else K_div
    shape = Bx.shape[1:]
    w = np.ones(shape) if peso is None else np.nan_to_num(np.asarray(peso, dtype=float))
    d, gx, gy = termino_fijo(Bx, By, Bz, z_rel, dx, dy)
    d, gx, gy = (np.nan_to_num(a) for a in (d, gx, gy))
    fs, fx, fy = base(shape, dx, dy, K)

    ks = list(range(d.shape[0])) if nodos_chi2 is None else list(nodos_chi2)
    b = np.concatenate([_filtro(w * d[k], K_div) for k in ks])
    A = np.stack([np.concatenate([_filtro(w * (gx[k] * fx[j] + gy[k] * fy[j]), K_div)
                                  for k in ks])
                  for j in range(len(fs))], axis=1)
    # ∇·B = d − A c  →  min |b − A c|²
    filas, lados = [A], [b]
    if mascara_qs is not None and peso_qs:
        # Ancla: z_W ≈ 0 en el Sol tranquilo. Ahí B ≈ 0 y ∇·B no fija z_W; sin esto z_W
        # oscila libremente fuera de la mancha y la referencia arrastra todo el mapa.
        Phi = np.stack([f[mascara_qs] for f in fs], axis=1)
        esc = np.linalg.norm(A) / np.linalg.norm(Phi)
        filas.append(np.sqrt(peso_qs) * esc * Phi)
        lados.append(np.zeros(Phi.shape[0]))
    if regul:
        filas.append(np.sqrt(regul) * np.eye(A.shape[1]))
        lados.append(np.zeros(A.shape[1]))
    c, *_ = np.linalg.lstsq(np.vstack(filas), np.concatenate(lados), rcond=None)

    z_W = sum(ci * f for ci, f in zip(c, fs))
    ref = np.nanmean(z_W[mascara_qs]) if mascara_qs is not None else 0.0
    z_W = z_W - ref
    div = d - gx * np.gradient(z_W, dx, axis=1) - gy * np.gradient(z_W, dy, axis=0)
    return dict(z_W=z_W, Z_W=-z_W, coef=c, chi2_0=float(b @ b), chi2=float(np.sum((b - A @ c) ** 2)),
                div=div, K=K)


def resumen(Z_W, umbra, penumbra=None):
    """Z_W máximo (Löptien 2020), promedio en la umbra y en la penumbra [km]."""
    out = dict(Z_max=float(np.nanmax(np.where(umbra, Z_W, np.nan))),
               Z_umbra=float(np.nanmean(Z_W[umbra])))
    if penumbra is not None and np.any(penumbra):
        out['Z_penumbra'] = float(np.nanmean(Z_W[penumbra]))
    return out

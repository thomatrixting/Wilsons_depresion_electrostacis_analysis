"""S5 y S6 con los barridos de Hinode (MODEST) y el ajuste de HMI de las mismas manchas.

Corre solo con las tablas de `resultados/hinode/` (no necesita los datos crudos):

    python analisis_s5s6/s5s6_hinode.py

Escribe:
    resultados/s5s6/s5_descomposicion.csv   Z_W por mancha: presión, atmósfera, curvatura (n = -1, -2, exp)
    resultados/s5s6/s6_n_hinode.csv         L'(z) y n medidos con la divergencia de Hinode en 3 alturas
    resultados/s5s6/s6_prediccion.csv       Z_W con el n de Hinode, con el n de Löptien y su comparación
    resultados/s5s6/s5_C_directa.csv        C integrada con dB_r/dz de la inversión (diagnóstico)
    docs/figuras/s6_G_vs_altura.png         G(z) medido contra lo que pide cada n
    docs/figuras/s5_descomposicion.png      Z_W: presión sola y con curvatura (n = ∞, -1 y el de Löptien)

La física está en docs/teoria_s5s6.md. Resumen de la idea de S6:

    En el modelo autosimilar, C/P_mag = -(R/L)² (1 + 2 L') / 8,   L = -B0/B0',   L' = dL/dz.
    Para la familia B0 = B0(0)(1 + z/nL)^-n, L' = 1/n.
    HMI da L (una capa). Hinode da G = -dB_z/dz = ∇_h·B_h en 3 alturas, y con
        L' = -1 - L · d ln G / dz
    se mide L' (y n = 1/L') sin calibrar con Löptien.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src import atmosferas as at  # noqa: E402
from src import autosimilar as au  # noqa: E402
from src import modelo_wilson as mw  # noqa: E402

ENTRADA = RAIZ / 'resultados' / 'hinode'
SALIDA = RAIZ / 'resultados' / 's5s6'
FIGURAS = RAIZ / 'docs' / 'figuras'

#: Radios máximos [Mm] del promedio de área alrededor del centro de la umbra. El original usa 3 Mm;
#: los otros miden cuánto depende el resultado de esa elección.
RADIOS = (2.0, 3.0, 4.0)
#: Combinaciones de nodos para la pendiente d ln G/dz. El nodo -2 es el menos confiable.
NODOS = {'todos': ('0', 'm08', 'm2'), '0 y -0.8': ('0', 'm08'), '-0.8 y -2': ('m08', 'm2')}
#: n de Löptien calibrado en las 5 fechas comunes (docs/simulacion.md §8.1, mediana).
N_LOPTIEN = -0.24
#: Paso de G a Pa: 1 G² / μ0 en Pa.
G2_A_PA = (1e-4) ** 2 / (4e-7 * np.pi)


def promedio_area(p, col, rmax):
    """Promedio pesado por área (anillos de peso r) para r < rmax."""
    m = (p['r'] < rmax) & p[col].notna()
    w = p.loc[m, 'r']
    return float(np.sum(p.loc[m, col] * w) / np.sum(w))


def alturas_y_G(p, rmax):
    """z [km] y G [G/Mm] de cada nodo, promediados en r < rmax. z = 0 en log τ = 0."""
    z = {'0': 0.0, 'm08': promedio_area(p, 'z_rel_m08', rmax), 'm2': promedio_area(p, 'z_rel_m2', rmax)}
    G = {k: promedio_area(p, f'G_div_{k}', rmax) for k in z}
    Bz = {k: abs(promedio_area(p, f'Bz_{k}', rmax)) for k in z}
    return z, G, Bz


def pendiente(x, y):
    """Pendiente de la recta por mínimos cuadrados (con 2 puntos, la secante)."""
    return float(np.polyfit(np.asarray(x), np.asarray(y), 1)[0])


def L_prima_desde_G(dlnG_dz_km, L_km):
    """L' = -1 - L d ln G/dz (sale de L = B0/G y B0' = -G)."""
    return -1.0 - L_km * dlnG_dz_km


def factor_g(Lp):
    """g = C / [(R/L)² P_mag] = -(1 + 2L')/8, válido para cualquier B0(z) en el modelo gaussiano."""
    return -(1.0 + 2.0 * np.asarray(Lp, dtype=float)) / 8.0


def Z_nivel2(B0, R, L, g):
    """Z_W [km] nivel 2 (Maltby M + Sol tranquilo) para un factor de curvatura g."""
    pm = float(au.presion_magnetica(B0))
    return float(at.Z_W_maltby(pm * (1.0 + g * (R / L) ** 2)))


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    resumen = pd.read_csv(ENTRADA / 'resumen.csv')

    filas_s5, filas_n, filas_pred, filas_C = [], [], [], []
    datos_fig = {}
    for _, s in resumen.iterrows():
        sid = s['id']
        p = pd.read_csv(ENTRADA / f'perfiles_{sid}.csv')
        B0, R, L = abs(s['HMI_B0']), s['HMI_R'], s['HMI_L_inc']  # Mm
        L_km = L * 1e3
        pm = float(au.presion_magnetica(B0))

        # ── S5: descomposición con los parámetros de HMI ───────────────────
        d1 = mw.descomponer(B0, R, L)                                   # nivel 1 (isoterma)
        d2 = mw.descomponer(B0, R, L, conversor=at.Z_W_maltby)          # nivel 2 (Maltby + Modelo S)
        fila = dict(id=sid, B0_G=B0, R_Mm=R, L_Mm=L, R_sobre_L=R / L, P_mag_Pa=pm,
                    Z_presion_nivel1=d1['Z_presion'], Z_presion_nivel2=d2['Z_presion'],
                    efecto_atmosfera=d2['Z_presion'] - d1['Z_presion'])
        for tag in ('-1', '-2', 'exp'):
            fila[f'C_sobre_Pmag[n={tag}]'] = d2[f'C/P_mag[n={tag}]']
            fila[f'Z_nivel2[n={tag}]'] = d2[f'Z[n={tag}]']
            fila[f'dZ_curvatura[n={tag}]'] = d2[f'dZ_curvatura[n={tag}]']
        fila['Z_presion_umbra_E'] = at.Z_W_maltby(pm, 'E')
        fila['Z_presion_umbra_L'] = at.Z_W_maltby(pm, 'L')
        filas_s5.append(fila)

        # ── S6: L' y n desde la divergencia horizontal de Hinode en 3 alturas ──
        Lps = []
        for rmax in RADIOS:
            z, G, Bz = alturas_y_G(p, rmax)
            for nombre, nodos in NODOS.items():
                zz = [z[k] for k in nodos]
                lnG = [np.log(G[k]) for k in nodos]
                dlnG = pendiente(zz, lnG)
                Lp = L_prima_desde_G(dlnG, L_km)
                # Estimador alternativo (diagnóstico): L de cada nodo como |B_z|/G.
                L_nodo = [Bz[k] / G[k] * 1e3 for k in nodos]  # km
                Lp_nodo = pendiente(zz, L_nodo)
                filas_n.append(dict(id=sid, r_max_Mm=rmax, nodos=nombre,
                                    **{f'z_{k}_km': z[k] for k in nodos},
                                    **{f'G_{k}': G[k] for k in nodos},
                                    dlnG_dz_por_km=dlnG, L_prima=Lp,
                                    n=1.0 / Lp if Lp != 0 else np.inf,
                                    C_sobre_Pmag=float(factor_g(Lp)) * (R / L) ** 2,
                                    L_prima_por_nodo_BzG=Lp_nodo))
                Lps.append(Lp)
            if rmax == 3.0:
                datos_fig[sid] = (z, G, L_km)

        Lps = np.array(Lps)
        q25, Lp_med, q75 = np.percentile(Lps, [25, 50, 75])
        Lp_lop = 1.0 / N_LOPTIEN
        cambio = lambda Lp: 100 * np.expm1(-(1.0 + Lp) / L_km * 100)  # % que cambia G en 100 km hacia arriba
        filas_pred.append(dict(
            id=sid, R_sobre_L=R / L, variantes=len(Lps),
            L_prima_q25=q25, L_prima_mediana=Lp_med, L_prima_q75=q75,
            L_prima_min=Lps.min(), L_prima_max=Lps.max(),
            cambio_G_100km_medido_q25_pct=cambio(q75), cambio_G_100km_medido_q75_pct=cambio(q25),
            cambio_G_100km_exp_pct=cambio(0.0), cambio_G_100km_lineal_pct=cambio(-1.0),
            cambio_G_100km_loptien_pct=cambio(Lp_lop),
            Z_presion=Z_nivel2(B0, R, L, 0.0),
            Z_n_menos1=Z_nivel2(B0, R, L, float(factor_g(-1.0))),
            Z_exp=Z_nivel2(B0, R, L, float(factor_g(0.0))),
            Z_n_loptien=Z_nivel2(B0, R, L, float(factor_g(Lp_lop))),
            Z_hinode_mediana=Z_nivel2(B0, R, L, float(factor_g(Lp_med))),
            Z_hinode_q25=Z_nivel2(B0, R, L, float(factor_g(q75))),
            Z_hinode_q75=Z_nivel2(B0, R, L, float(factor_g(q25))),
        ))

        # ── Diagnóstico: C integrada con dB_r/dz de la inversión (entre nodos) ──
        m = p['dBr_dz_m08'].notna() & p['Bz_m08'].notna() & (p['r'] <= s['r_penumbra'])
        Cdir = G2_A_PA * np.trapezoid(np.abs(p.loc[m, 'Bz_m08']) * p.loc[m, 'dBr_dz_m08'] *
                                      np.sign(p.loc[m, 'Bz_m08']), p.loc[m, 'r'])
        filas_C.append(dict(id=sid, C_directa_Pa=Cdir, C_directa_sobre_Pmag=Cdir / pm,
                            C_modelo_n1_sobre_Pmag=d2['C/P_mag[n=-1]'],
                            C_modelo_exp_sobre_Pmag=d2['C/P_mag[n=exp]']))

    s5, sn, pr, cd = (pd.DataFrame(x) for x in (filas_s5, filas_n, filas_pred, filas_C))
    s5.to_csv(SALIDA / 's5_descomposicion.csv', index=False)
    sn.to_csv(SALIDA / 's6_n_hinode.csv', index=False)
    pr.to_csv(SALIDA / 's6_prediccion.csv', index=False)
    cd.to_csv(SALIDA / 's5_C_directa.csv', index=False)

    pd.set_option('display.width', 200)
    print('S5 · descomposición (nivel 2, km):')
    print(s5[['id', 'R_sobre_L', 'Z_presion_nivel1', 'Z_presion_nivel2', 'Z_nivel2[n=-1]',
              'Z_nivel2[n=-2]', 'Z_nivel2[n=exp]']].round(1).to_string(index=False))
    print("\nS6 · L' y n medidos con Hinode (9 variantes: 3 radios × 3 pares de nodos):")
    print(pr.round(2).T.to_string())
    print('\nDiagnóstico · C con dB_r/dz de la inversión:')
    print(cd.round(2).to_string(index=False))

    figuras(datos_fig, s5, pr)


def figuras(datos_fig, s5, pr):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    FIGURAS.mkdir(parents=True, exist_ok=True)
    tinta, tinta2, rejilla = '#191919', '#666666', '#e5e5e5'
    azul, naranja, aqua, amarillo = '#257de0', '#f47230', '#00b894', '#f2a600'
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': tinta2, 'axes.labelcolor': tinta,
                         'xtick.color': tinta2, 'ytick.color': tinta2, 'axes.spines.top': False,
                         'axes.spines.right': False})

    # Figura 1: G(z) medido contra las pendientes que pide cada n.
    fig, axs = plt.subplots(1, len(datos_fig), figsize=(4.2 * len(datos_fig), 4.3), sharey=False)
    for ax, (sid, (z, G, L_km)) in zip(np.atleast_1d(axs), datos_fig.items()):
        zz = np.array([z['0'], z['m08'], z['m2']])
        gg = np.array([G['0'], G['m08'], G['m2']])
        zr = np.linspace(0, zz.max() * 1.05, 50)
        G0 = G['m08']
        for Lp, col, nom in ((0.0, azul, 'exponencial (n = ∞)'), (-1.0, aqua, 'lineal (n = −1)'),
                             (1 / N_LOPTIEN, naranja, f'Löptien (n = {N_LOPTIEN})')):
            ax.plot(G0 * np.exp(-(1 + Lp) / L_km * (zr - z['m08'])), zr, color=col, lw=2, label=nom)
        ax.plot(gg, zz, 'o', ms=8, color=tinta, mec='white', mew=2, label='Hinode, ∇ₕ·Bₕ', zorder=5)
        for zi, gi, et in zip(zz, gg, ('log τ = 0', '−0.8', '−2')):
            ax.annotate(et, (gi, zi), xytext=(6, -3), textcoords='offset points', color=tinta2, fontsize=9)
        ax.set_title(sid.replace('_', ' '), color=tinta)
        ax.set_xlabel('G = −∂B_z/∂z  [G/Mm], r < 3 Mm')
        ax.grid(color=rejilla, lw=0.8)
    np.atleast_1d(axs)[0].set_ylabel('altura sobre log τ = 0 [km]')
    h, l = np.atleast_1d(axs)[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, loc='lower center', ncol=4)
    fig.suptitle('La caída del campo con la altura medida por Hinode, contra lo que pide cada n',
                 color=tinta, fontsize=11)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(FIGURAS / 's6_G_vs_altura.png', dpi=150)
    plt.close(fig)

    # Figura 2: Z_W por barrido, puntos con barra para el rango del n de Hinode.
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ids = list(pr['id'])
    x = np.arange(len(ids))
    series = ((s5['Z_presion_nivel2'], tinta2, 'presión sola'),
              (s5['Z_nivel2[n=exp]'], azul, 'curvatura, n = ∞'),
              (s5['Z_nivel2[n=-1]'], aqua, 'curvatura, n = −1'),
              (pr['Z_n_loptien'], naranja, f'curvatura, n de Löptien ({N_LOPTIEN})'))
    for k, (vals, col, nom) in enumerate(series):
        ax.plot(x + (k - 1.5) * 0.14, vals, 'o', ms=8, color=col, mec='white', mew=2, label=nom)
    ax.set_xticks(x, [i.replace('_', ' ') for i in ids])
    ax.set_ylabel('Z_W, nivel 2 [km]')
    ax.grid(axis='y', color=rejilla, lw=0.8)
    ax.legend(frameon=False, fontsize=8.5, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.set_title('S5 · Z_W de los barridos de Hinode según cómo cae el campo con la altura', color=tinta, fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURAS / 's5_descomposicion.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()

"""Nuestros resultados autosimilares frente a la tabla 1 de Löptien et al. (2020).

La tabla (24 barridos de Hinode/SP de 12 manchas, `data/loptien/loptien2020_tabla1.csv`) da para cada
mancha el campo umbral medio en log τ = −0.9 (B_av), z_div (método ∇·B = 0) y z_press (balance de
presión con F_c = 0). Se usa como punto de comparación, sin datos crudos nuevos:

1. Curvas del modelo: Z_W(B) con presión sola (nivel 2, umbras E–M–L de Maltby) y con curvatura del
   modelo autosimilar para R/L = 1.9 (mediana de HMI) con caída lineal (n = −1) y exponencial.
2. Nuestros puntos: 10 ventanas de HMI (`resultados/modelo_zw_nivel2.csv`) y 3 barridos de Hinode
   (`resultados/s5s6/s5_descomposicion.csv`).
3. Para cada una de las 24 observaciones: la curvatura que haría falta para llegar a su z_div con
   nuestra atmósfera, C_req/P_mag, y el L' (y n = 1/L') que pediría el modelo con R/L = 1.9.
4. Pendientes dZ/dB de z_div, z_press y del modelo.

    python analisis_s5s6/comparacion_loptien.py

Escribe resultados/s5s6/comparacion_loptien.csv, resultados/s5s6/comparacion_loptien_resumen.csv y
docs/figuras/comparacion_loptien.png.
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

SALIDA = RAIZ / 'resultados' / 's5s6'
FIGURAS = RAIZ / 'docs' / 'figuras'
R_SOBRE_L = 1.9  # mediana de las 10 ventanas de HMI (simulacion.md §7.1)


def Z_modelo(B, g=0.0, R_L=R_SOBRE_L, modelo='M'):
    """Z_W nivel 2 [km] para un campo B [G] y un factor g = C/[(R/L)² P_mag]."""
    pm = au.presion_magnetica(np.asarray(B, dtype=float))
    return at.Z_W_maltby(pm * (1 + g * R_L ** 2), modelo=modelo)


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    lop = pd.read_csv(RAIZ / 'data' / 'loptien' / 'loptien2020_tabla1.csv')
    hmi = pd.read_csv(RAIZ / 'resultados' / 'modelo_zw_nivel2.csv')
    hin = pd.read_csv(SALIDA / 's5_descomposicion.csv')

    # 3. Curvatura requerida por cada observación de Löptien.
    pm = au.presion_magnetica(lop['B_av_G'])
    dp_req = at.delta_p_desde_Z(lop['z_div_km'])
    lop['Z_presion_nuestro_km'] = Z_modelo(lop['B_av_G'])
    lop['Z_n-1_nuestro_km'] = Z_modelo(lop['B_av_G'], au.factor_curvatura(-1))
    lop['dif_presion_km'] = lop['Z_presion_nuestro_km'] - lop['z_press_km']
    lop['C_req_sobre_Pmag'] = (dp_req - pm) / pm
    g_req = lop['C_req_sobre_Pmag'] / R_SOBRE_L ** 2
    lop['L_prima_req'] = (-8 * g_req - 1) / 2
    lop['n_req'] = 1 / lop['L_prima_req']
    lop['fraccion_explicada_n-1'] = ((lop['Z_n-1_nuestro_km'] - lop['Z_presion_nuestro_km'])
                                     / (lop['z_div_km'] - lop['Z_presion_nuestro_km']))
    lop.to_csv(SALIDA / 'comparacion_loptien.csv', index=False)

    # 4. Pendientes dZ/dB [km/kG].
    def pend(x, y):
        return float(np.polyfit(np.asarray(x) / 1e3, np.asarray(y), 1)[0])

    Bs = np.linspace(lop['B_av_G'].min(), lop['B_av_G'].max(), 50)
    resumen = pd.DataFrame([
        dict(cantidad='z_div Löptien', pendiente_km_por_kG=pend(lop['B_av_G'], lop['z_div_km']),
             media_km=lop['z_div_km'].mean(), min_km=lop['z_div_km'].min(), max_km=lop['z_div_km'].max()),
        dict(cantidad='z_press Löptien', pendiente_km_por_kG=pend(lop['B_av_G'], lop['z_press_km']),
             media_km=lop['z_press_km'].mean(), min_km=lop['z_press_km'].min(), max_km=lop['z_press_km'].max()),
        dict(cantidad='modelo presión sola (nivel 2)', pendiente_km_por_kG=pend(Bs, Z_modelo(Bs)),
             media_km=lop['Z_presion_nuestro_km'].mean(), min_km=lop['Z_presion_nuestro_km'].min(),
             max_km=lop['Z_presion_nuestro_km'].max()),
        dict(cantidad='modelo n = -1, R/L = 1.9', pendiente_km_por_kG=pend(Bs, Z_modelo(Bs, au.factor_curvatura(-1))),
             media_km=lop['Z_n-1_nuestro_km'].mean(), min_km=lop['Z_n-1_nuestro_km'].min(),
             max_km=lop['Z_n-1_nuestro_km'].max()),
        dict(cantidad='C_req/P_mag (24 obs.)', media_km=lop['C_req_sobre_Pmag'].mean(),
             min_km=lop['C_req_sobre_Pmag'].min(), max_km=lop['C_req_sobre_Pmag'].max()),
        dict(cantidad="L' requerido (24 obs.)", media_km=lop['L_prima_req'].mean(),
             min_km=lop['L_prima_req'].min(), max_km=lop['L_prima_req'].max()),
        dict(cantidad='fracción explicada con n = -1', media_km=lop['fraccion_explicada_n-1'].mean(),
             min_km=lop['fraccion_explicada_n-1'].min(), max_km=lop['fraccion_explicada_n-1'].max()),
    ])
    resumen.to_csv(SALIDA / 'comparacion_loptien_resumen.csv', index=False)
    pd.set_option('display.width', 200)
    print(resumen.round(3).to_string(index=False))
    print(lop[['noaa', 'fecha', 'B_av_G', 'z_div_km', 'z_press_km', 'Z_presion_nuestro_km', 'dif_presion_km',
               'C_req_sobre_Pmag', 'L_prima_req', 'n_req']].round(2).to_string(index=False))
    figura(lop, hmi, hin)


def figura(lop, hmi, hin):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    tinta, tinta2, rejilla = '#191919', '#666666', '#e5e5e5'
    azul, naranja, aqua, amarillo, magenta = '#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac'
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': tinta2, 'xtick.color': tinta2, 'ytick.color': tinta2})
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 6.6), gridspec_kw=dict(width_ratios=(1.35, 1)))

    # Panel a: Z_W contra B.
    B = np.linspace(1700, 3100, 100)
    a.fill_between(B, Z_modelo(B, modelo='L'), Z_modelo(B, modelo='E'), color=tinta2, alpha=0.12, lw=0)
    a.plot(B, Z_modelo(B), color=tinta2, lw=2, label='modelo: presión sola (umbra M, banda E–L)')
    a.plot(B, Z_modelo(B, au.factor_curvatura(-1)), color=aqua, lw=2, label='modelo: + curvatura n = −1 (R/L = 1.9)')
    a.plot(B, Z_modelo(B, au.factor_curvatura(np.inf)), color=azul, lw=2, label='modelo: + curvatura n = ∞')
    g_req = -(1 + 2 * lop['L_prima_req'].mean()) / 8
    a.plot(B, Z_modelo(B, g_req), color=naranja, lw=1.5, ls='--',
           label=f"modelo con el L' que pide z_div (L' = {lop['L_prima_req'].mean():.1f}, n ≈ {1 / lop['L_prima_req'].mean():.2f})")
    a.plot(lop['B_av_G'], lop['z_div_km'], 'o', ms=8, color=naranja, mec='white', mew=1.5,
           label='Löptien 2020: z_div (24 obs.)')
    a.plot(lop['B_av_G'], lop['z_press_km'], 's', ms=7, color=amarillo, mec='white', mew=1.5,
           label='Löptien 2020: z_press (24 obs.)')
    a.plot(hmi['B0'], hmi['Z_presion'], 'D', ms=7, color=tinta, mec='white', mew=1.5,
           label='este trabajo, HMI (10): presión sola')
    a.plot(hin['B0_G'], hin['Z_presion_nivel2'], '^', ms=8, color=magenta, mec='white', mew=1.5,
           label='este trabajo, barridos Hinode (3): presión sola')
    a.set_xlabel('B [G]  (Löptien: ⟨B⟩ umbral en log τ = −0.9; este trabajo: B0 del ajuste)')
    a.set_ylabel('Z_W [km]')
    a.grid(color=rejilla, lw=0.8)
    a.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2)
    a.set_title('Z_W contra el campo: el modelo frente a la tabla de Löptien', color=tinta, fontsize=11)

    # Panel b: las 5 fechas comunes.
    com = hmi.dropna(subset=['z_div']).reset_index(drop=True)
    y = np.arange(len(com))[::-1]
    etiquetas = [f"{i.split('_')[0][1:]} {i.split('_')[1][:4]}-{i.split('_')[1][4:6]}-{i.split('_')[1][6:]}"
                 for i in com['id']]
    for yi, (_, f) in zip(y, com.iterrows()):
        a_, b_ = sorted([f['Z_presion'], f['z_div']])
        b.plot([a_, b_], [yi, yi], color=rejilla, lw=6, solid_capstyle='round', zorder=0)
    series = (('z_press', amarillo, 's', 'Löptien: z_press'), ('z_div', naranja, 'o', 'Löptien: z_div'),
              ('Z_presion', tinta, 'D', 'HMI: presión sola'), ('Z[n=-1]', aqua, 'D', 'HMI: + curvatura n = −1'),
              ('Z[n=exp]', azul, 'D', 'HMI: + curvatura n = ∞'))
    for col, c, m, nom in series:
        b.plot(com[col], y, m, ms=8, color=c, mec='white', mew=1.5, label=nom)
    b.set_yticks(y, etiquetas)
    b.set_xlabel('Z_W [km]')
    b.grid(axis='x', color=rejilla, lw=0.8)
    b.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=2)
    b.set_title('Las 5 fechas comunes', color=tinta, fontsize=11)
    fig.tight_layout()
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / 'comparacion_loptien.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main()

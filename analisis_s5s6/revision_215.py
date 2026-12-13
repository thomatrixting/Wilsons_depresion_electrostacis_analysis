"""Revisión del barrido 215 (NOAA 11309, 2011-10-07) con los perfiles invertidos de MODEST.

Lo único que hay de ese barrido es `inverted_profs.1.fits`: los perfiles de Stokes (I, Q, U, V)
que ajustó la inversión SPINOR-2D, en 250 longitudes de onda alrededor de Fe I 6301.5 y 6302.5 Å.
No trae la atmósfera invertida (`inverted_atmos.fits`), así que no hay B por nodo ni temperatura.
Con los perfiles sí se puede, sin inversión:

1. Continuo → máscaras de umbra (I < 0.5 I_qs) y penumbra (I < 0.9 I_qs), radio equivalente.
2. Campo en la visual por el método del centro de gravedad (Rees & Semel 1979) en las dos líneas:
       B_LOS = (λ₊ − λ₋) / (2 · 4.6686e-13 · g · λ0²)    [G, λ en Å]
   con λ± el centro de gravedad de I_c − (I ± V).
3. B_z ≈ B_LOS / μ (en la umbra el campo es casi vertical) → perfil radial → ajuste gaussiano
   B_z(r) = B0 exp(−r²/R²), la primera mitad del modelo autosimilar. L necesita el campo
   transversal y no sale de aquí.
4. Comparación con HMI (B0, R) y con el nodo −0.8 de la tabla `resultados/hinode/resumen.csv`.

Uso:
    python analisis_s5s6/revision_215.py data/raw/hinode/descarga_gwdg/215/inverted_profs.1.fits
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy import ndimage as ndi
from scipy.optimize import curve_fit

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from src import atmosferas as at  # noqa: E402
from src import modelo_wilson as mw  # noqa: E402
SALIDA = RAIZ / 'resultados' / 's5s6'
FIGURAS = RAIZ / 'docs' / 'figuras'

#: Escala del modo fast map de Hinode/SP [arcsec/px] (hinode.md §1). El archivo no la trae; se usa
#: el promedio de los dos ejes y la diferencia (±4 %) entra como incertidumbre de R.
ESCALA_ARCSEC = (0.297, 0.320)
#: 1 arcsec en el Sol el 2011-10-07 (distancia Tierra–Sol 0.9990 UA) [Mm].
MM_POR_ARCSEC = 0.7246
MU = 0.927  # resumen.csv, barrido 215
LINEAS = {'Fe I 6302.5 (g=2.5)': (6302.4936, 0.0, 2.5, 0.45),
          'Fe I 6301.5 (g=1.67)': (6301.5008, -0.9928, 1.667, 0.45)}
C_ZEEMAN = 4.6686e-13  # Å⁻¹ G⁻¹


def cargar(ruta):
    d = fits.getdata(ruta).astype(float)
    h = fits.getheader(ruta)
    lam = np.linspace(h['WLMIN'], h['WLMAX'], h['NWL'])
    return d, lam


def indice_V(d, lam):
    """Índice de Stokes V: el único antisimétrico alrededor de 6302.5 Å.

    El orden de los Stokes en `inverted_profs` no viene en el header. En el barrido 215 resulta
    I, V, Q, U (la convención de SPINOR), no I, Q, U, V.
    """
    m = np.abs(lam) < 0.45
    corr = []
    for k in (1, 2, 3):
        p = d[::7, ::7, k, :][..., m].reshape(-1, m.sum())
        p = p[np.abs(p).max(-1) > 0.01]
        corr.append(np.mean([np.corrcoef(x, x[::-1])[0, 1] for x in p]))
    return (1, 2, 3)[int(np.argmin(corr))]


def b_cog(I, V, lam, centro, ancho, lam0, g, Ic):
    """B_LOS [G] por centro de gravedad en la ventana centro ± ancho [Å]."""
    m = np.abs(lam - centro) < ancho
    l = lam[m]
    out = []
    for s in (+1, -1):
        prof = Ic[..., None] - (I[..., m] + s * V[..., m])
        out.append(np.sum(prof * l, -1) / np.sum(prof, -1))
    return (out[0] - out[1]) / 2 / (C_ZEEMAN * g * lam0 ** 2)


def gauss(r, B0, R):
    return B0 * np.exp(-(r / R) ** 2)


def main(ruta):
    d, lam = cargar(ruta)
    kV = indice_V(d, lam)
    print(f'Stokes V en el índice {kV}')
    I, V = d[:, :, 0, :], d[:, :, kV, :]
    Ic = np.mean(I[..., -5:], -1)
    # Sol tranquilo: píxeles con |V| < 1 % del continuo.
    I_qs = np.median(Ic[np.abs(V).max(-1) < 0.01 * Ic])
    cont = Ic / I_qs
    escala = np.mean(ESCALA_ARCSEC) * MM_POR_ARCSEC  # Mm/px en el plano del cielo
    area_px_sol = escala ** 2 / MU  # Mm² sobre la superficie (corrige el acortamiento)

    # Umbra: núcleos oscuros (I < 0.5) dentro de la penumbra de la mancha, de más de 100 px. 11309 tiene
    # un puente de luz que parte la umbra en dos; un pequeño poro dentro de la penumbra queda fuera.
    oscuro = cont < 0.5
    lab, n = ndi.label(oscuro)
    tam = np.bincount(lab.ravel())
    semilla = lab == (np.argmax(tam[1:]) + 1)
    penumbra = ndi.gaussian_filter(cont, 7 * 0.16 / np.mean(ESCALA_ARCSEC)) < 0.9
    lab_p, _ = ndi.label(penumbra)
    penumbra = lab_p == lab_p[tuple(np.round(ndi.center_of_mass(semilla)).astype(int))]
    grandes = [k for k in range(1, n + 1) if tam[k] > 100 and penumbra[lab == k].all()]
    umbra = np.isin(lab, grandes)

    filas, perfiles = [], {}
    for nombre, (lam0, centro, g, ancho) in LINEAS.items():
        B = b_cog(I, V, lam, centro, ancho, lam0, g, Ic)
        signo = np.sign(np.median(B[umbra]))
        Bz = signo * B / MU
        jc, ic = ndi.center_of_mass(np.where(umbra, Bz, 0))
        yy, xx = np.indices(Bz.shape)
        r = np.hypot((yy - jc), (xx - ic)) * escala / np.sqrt(MU)  # Mm, aprox. isótropo
        r_pen = np.sqrt(penumbra.sum() * area_px_sol / np.pi)
        bordes = np.arange(0, r_pen + 0.5, 0.5)
        rc, bc = [], []
        for a, b in zip(bordes[:-1], bordes[1:]):
            m = (r >= a) & (r < b) & np.isfinite(Bz)
            if m.sum() > 3:
                rc.append(r[m].mean()); bc.append(np.median(Bz[m]))
        rc, bc = np.array(rc), np.array(bc)
        (B0, R), cov = curve_fit(gauss, rc, bc, p0=(2500, 6))
        eB0, eR = np.sqrt(np.diag(cov))
        perfiles[nombre] = (rc, bc, B0, R)
        filas.append(dict(linea=nombre, B0_G=B0, err_B0_G=eB0, R_Mm=R, err_R_Mm=eR,
                          err_R_escala_Mm=R * 0.04,
                          Bz_umbra_media_G=float(np.nanmean(Bz[umbra])),
                          Bz_r_menor_3Mm_G=float(np.nanmean(Bz[r < 3])),
                          r_umbra_Mm=np.sqrt(umbra.sum() * area_px_sol / np.pi), r_penumbra_Mm=r_pen,
                          I_umbra_min=float(cont[umbra].min()), I_umbra_media=float(cont[umbra].mean())))

    tab = pd.DataFrame(filas)
    res = pd.read_csv(RAIZ / 'resultados' / 'hinode' / 'resumen.csv').set_index('id').loc['H11309_0215']
    tab['HMI_B0_G'] = res['HMI_B0']
    tab['HMI_R_Mm'] = res['HMI_R']
    tab['inversion_Bz_m08_r3_G'] = res['Bz_m08']
    tab['SHARP_Bz_r3_G'] = res['Bz_sharp']
    tab['r_umbra_resumen_Mm'] = res['r_umbra']
    tab['r_penumbra_resumen_Mm'] = res['r_penumbra']
    # S5 con el B0 y el R de los perfiles de Hinode y la L de HMI (L necesita el campo transversal).
    for k, fila in tab.iterrows():
        dz = mw.descomponer(fila['B0_G'], fila['R_Mm'], res['HMI_L_inc'], conversor=at.Z_W_maltby)
        tab.loc[k, 'L_HMI_Mm'] = res['HMI_L_inc']
        tab.loc[k, 'Z_presion_km'] = dz['Z_presion']
        tab.loc[k, 'Z_n-1_km'] = dz['Z[n=-1]']
        tab.loc[k, 'Z_exp_km'] = dz['Z[n=exp]']
    tab['Z_presion_HMI_km'] = res['Z_HMI_presion']
    tab['Z_n-1_HMI_km'] = res['Z_HMI_n1']
    SALIDA.mkdir(parents=True, exist_ok=True)
    tab.to_csv(SALIDA / 'revision_215.csv', index=False)
    pd.set_option('display.width', 200)
    print(tab.round(2).T.to_string())
    figura(perfiles, res, cont, umbra, penumbra)


def figura(perfiles, res, cont, umbra, penumbra):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    tinta, tinta2, rejilla = '#191919', '#666666', '#e5e5e5'
    colores = ['#257de0', '#f47230']
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw=dict(width_ratios=(1, 1.5)))
    a0.imshow(cont, cmap='gray', origin='lower')
    a0.contour(umbra, [0.5], colors='#00b894', linewidths=1.5)
    a0.contour(penumbra, [0.5], colors='#f2a600', linewidths=1.5)
    a0.set_title('Continuo de los perfiles invertidos\nverde: umbra, amarillo: penumbra', fontsize=10, color=tinta)
    a0.set_xticks([]); a0.set_yticks([])
    for (nom, (rc, bc, B0, R)), col in zip(perfiles.items(), colores):
        a1.plot(rc, bc, 'o', ms=6, color=col, mec='white', mew=1.5, label=f'{nom}')
        rr = np.linspace(0, rc.max(), 200)
        a1.plot(rr, gauss(rr, B0, R), color=col, lw=2)
    rr = np.linspace(0, max(p[0].max() for p in perfiles.values()), 200)
    a1.plot(rr, gauss(rr, res['HMI_B0'], res['HMI_R']), color=tinta2, lw=2, ls='--', label='ajuste de HMI')
    a1.axvline(res['r_umbra'], color=rejilla, lw=1)
    a1.set_xlabel('r [Mm]'); a1.set_ylabel('B_z ≈ B_LOS/μ [G]')
    a1.grid(color=rejilla, lw=0.8)
    for s in ('top', 'right'):
        a1.spines[s].set_visible(False)
    a1.legend(frameon=False, fontsize=9)
    a1.set_title('Perfil radial y ajuste gaussiano (centro de gravedad)', fontsize=10, color=tinta)
    fig.tight_layout()
    FIGURAS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURAS / 'revision_215.png', dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         RAIZ / 'data' / 'raw' / 'hinode' / 'descarga_gwdg' / '215' / 'inverted_profs.1.fits')

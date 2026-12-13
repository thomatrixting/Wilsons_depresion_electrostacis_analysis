"""Paso 4: Hinode (MODEST) contra HMI y el método de Löptien, para docs/hinode.md.

    python scripts/hinode/comparar.py

Lee data/processed/hinode/<id>.npz (de preparar_hinode.py) y
resultados/hinode/series/ajuste_<id>.csv (de pipeline_hmi.py). Escribe:

    resultados/hinode/perfiles_<id>.csv   anillos: G_div, G_inv, G_HMI, B_z Hinode y SHARP, pendiente
    resultados/hinode/resumen.csv         una fila por barrido (r < 3 Mm, HMI, Z_W HMI, Löptien)
    resultados/hinode/loptien_ajustes.csv z_div con varios K y nodos
    docs/figuras/hinode_*.png

Convención: G = cuánto cae |B_z| al subir 1 Mm [G/Mm], positivo si el campo se debilita
hacia arriba. Con s = signo de la polaridad:
    G_div = s ∇h·B_h          (solo derivadas horizontales; = −s ∂z B_z por ∇·B = 0)
    G_inv = −s ∂z B_z         (derivada vertical directa de la inversión, entre nodos)
    G_HMI = |B0|/L e^{−ζ²}(1−ζ²), ζ = r/R   (modelo autosimilar ajustado a HMI)
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import warnings  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from src import atmosferas as at  # noqa: E402
from src import config  # noqa: E402
from src import loptien as lp  # noqa: E402
from src import modelo_wilson as mw  # noqa: E402

warnings.filterwarnings('ignore')

NODOS = np.array([-2.0, -0.8, 0.0])
FWHM_HMI_KM = 725.0          # ~1": para degradar Hinode a la resolución de HMI
R_CENTRO = 3.0               # Mm: "centro de la umbra" para la tabla resumen
BORDES = np.arange(0.0, 15.01, 0.5)
OUT = ROOT / 'resultados' / 'hinode'
FIG = ROOT / 'docs' / 'figuras'


# ── cálculo ─────────────────────────────────────────────────────────────────

def cargar(i):
    d = dict(np.load(ROOT / 'data' / 'processed' / 'hinode' / f'{i}.npz', allow_pickle=True))
    for k, v in list(d.items()):
        if isinstance(v, np.ndarray) and v.ndim == 0:
            d[k] = v.item()
    return d


def anillos(campo, r, valido, bordes=BORDES, n_min=10):
    """Promedio de `campo` en anillos de r [Mm]. NaN si hay menos de n_min píxeles."""
    out = np.full(len(bordes) - 1, np.nan)
    for j in range(len(bordes) - 1):
        m = valido & (r >= bordes[j]) & (r < bordes[j + 1]) & np.isfinite(campo)
        if m.sum() >= n_min:
            out[j] = campo[m].mean()
    return out


def analizar(i):
    d = cargar(i)
    Bx, By, Bz, zr = d['Bx'], d['By'], d['Bz'], d['z_rel']
    dx = d['dx_km']
    valido = np.all(np.isfinite(np.stack([Bx, By, Bz, zr])), axis=(0,)).all(axis=0)
    valido = ndi.binary_erosion(valido, iterations=3)     # sin el borde (derivadas)
    s = float(np.sign(np.nanmedian(Bz[1][d['umbra']])))

    # centro: centroide de |B_z| (−0.8) en la umbra
    w = np.where(d['umbra'] & valido, np.abs(np.nan_to_num(Bz[1])), 0.0)
    yy, xx = np.indices(w.shape)
    xc, yc = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
    X, Y = (xx - xc) * dx, (yy - yc) * dx          # km
    r = np.hypot(X, Y) / 1e3                        # Mm

    # G_div por nodo: divergencia horizontal sobre la superficie τ (G/km → G/Mm)
    f = lambda a: np.nan_to_num(a)
    div_h = np.array([np.gradient(f(Bx[k]), dx, axis=1) + np.gradient(f(By[k]), dx, axis=0)
                      for k in range(3)]) * 1e3
    G_div = s * div_h
    # G_inv: Lagrange en cada nodo y diferencias simples entre pares de nodos
    zr0 = np.where(valido, zr, np.array([290.0, 110.0, 0.0])[:, None, None])
    G_inv = -s * lp.derivada_z(f(Bz), zr0) * 1e3
    G_sup = -s * (f(Bz[0]) - f(Bz[1])) / (zr0[0] - zr0[1]) * 1e3      # −2 ↔ −0.8
    G_inf = -s * (f(Bz[1]) - f(Bz[2])) / (zr0[1] - zr0[2]) * 1e3      # −0.8 ↔ 0

    # Pendiente de z_W que cerraría ∇·B = 0 si la depresión fuera radial: ∂r z_W = d/∂z B_r
    dd, gx, gy = lp.termino_fijo(f(Bx), f(By), f(Bz), zr0, dx, dx)
    with np.errstate(invalid='ignore', divide='ignore'):
        dBr_dz = (gx * X + gy * Y) / (r * 1e3)                          # G/km
    # Degradar Hinode a ~1" y comparar con SHARP (B_r → B_z local)
    sig = FWHM_HMI_KM / 2.3548 / dx
    Bz_deg = np.array([ndi.gaussian_filter(f(Bz[k]), sig) for k in range(3)])

    # HMI: mediana de la serie
    serie = pd.read_csv(OUT / 'series' / f'ajuste_{i}.csv')
    m = serie.median(numeric_only=True)
    B0, R, Li, Ld = abs(m.B0), m.R, m.L_inc, m.L_div

    rc = 0.5 * (BORDES[1:] + BORDES[:-1])
    zeta = rc / R
    G_HMI = B0 / Li * np.exp(-zeta ** 2) * (1 - zeta ** 2)
    G_HMI_div = B0 / Ld * np.exp(-zeta ** 2) * (1 - zeta ** 2)

    prof = pd.DataFrame(dict(
        r=rc,
        G_div_m2=anillos(G_div[0], r, valido), G_div_m08=anillos(G_div[1], r, valido),
        G_div_0=anillos(G_div[2], r, valido),
        G_inv_m2=anillos(G_inv[0], r, valido), G_inv_m08=anillos(G_inv[1], r, valido),
        G_inv_0=anillos(G_inv[2], r, valido),
        G_sup=anillos(G_sup, r, valido), G_inf=anillos(G_inf, r, valido),
        G_HMI=G_HMI, G_HMI_Ldiv=G_HMI_div,
        Bz_m2=anillos(s * Bz[0], r, valido), Bz_m08=anillos(s * Bz[1], r, valido),
        Bz_0=anillos(s * Bz[2], r, valido),
        Bz_m08_deg=anillos(s * Bz_deg[1], r, valido),
        Bz_sharp=anillos(s * d['Bz_sharp'], r, valido),
        Bz_HMI_modelo=B0 * np.exp(-zeta ** 2),
        z_rel_m2=anillos(zr[0], r, valido), z_rel_m08=anillos(zr[1], r, valido),
        d_m08=anillos(s * dd[1] * 1e3, r, valido),
        dBr_dz_m08=anillos(s * dBr_dz[1] * 1e3, r, valido),
    ))
    prof['pendiente_req'] = prof.d_m08 / prof.dBr_dz_m08
    prof.to_csv(OUT / f'perfiles_{i}.csv', index=False)

    # Resumen r < 3 Mm (promedio de área)
    c = valido & (r < R_CENTRO)
    rr = r[c]
    zz = rr / R
    gh = B0 / Li * np.exp(-zz ** 2) * (1 - zz ** 2)
    sharp_ok = valido & np.isfinite(d['Bz_sharp']) & (d['umbra'] | d['penumbra'])
    a, b = s * Bz_deg[1][sharp_ok], s * d['Bz_sharp'][sharp_ok]
    res = dict(
        id=i, t0=d['t0'], t1=d['t1'], mu=d['mu'], corr_alineacion=d['corr_alineacion'],
        angulo_sharp=d['angulo_sharp'], angulo_sharp_2=d['angulo_sharp_2'],
        r_umbra=np.sqrt(d['umbra'].sum() / np.pi) * dx / 1e3,
        r_penumbra=np.sqrt((d['umbra'] | d['penumbra']).sum() / np.pi) * dx / 1e3,
        Bz_m2=np.mean(s * Bz[0][c]), Bz_m08=np.mean(s * Bz[1][c]), Bz_0=np.mean(s * Bz[2][c]),
        z_rel_m2=np.mean(zr[0][c]), z_rel_m08=np.mean(zr[1][c]),
        Bz_m08_deg=np.mean(s * Bz_deg[1][c]), Bz_sharp=np.nanmean(s * d['Bz_sharp'][c]),
        pendiente_Bz_hinode_sharp=float((a * b).sum() / (b * b).sum()),
        G_div_m2=G_div[0][c].mean(), G_div_m08=G_div[1][c].mean(), G_div_0=G_div[2][c].mean(),
        G_inv_m2=G_inv[0][c].mean(), G_inv_m08=G_inv[1][c].mean(), G_inv_0=G_inv[2][c].mean(),
        G_sup=G_sup[c].mean(), G_inf=G_inf[c].mean(), G_HMI=gh.mean(),
        HMI_B0=B0, HMI_B0_std=serie.B0.std(), HMI_R=R, HMI_L_inc=Li, HMI_L_div=Ld,
        HMI_B0_sobre_Ldiv=B0 / Ld, n_frames=len(serie),
    )
    res['L_inv_m08'] = res['Bz_m08'] / res['G_inv_m08']      # Mm (G / (G/Mm)), escala implícita
    res['L_div_hinode'] = res['Bz_m08'] / res['G_div_m08']
    # Z_W de HMI, nivel 2 (Maltby + Modelo S), como notebook 04 §9
    zp = np.array([mw.Z_W(bb, conversor=at.Z_W_maltby) for bb in serie.B0])
    z1 = np.array([mw.Z_W(bb, rr_, ll, -1, conversor=at.Z_W_maltby)
                   for bb, rr_, ll in zip(serie.B0, serie.R, serie.L_inc)])
    res.update(Z_HMI_presion=np.median(zp), Z_HMI_presion_std=zp.std(ddof=1),
               Z_HMI_n1=np.median(z1), Z_HMI_n1_std=z1.std(ddof=1))

    # Pendiente requerida en la penumbra (r_umbra < r < r_penumbra), donde ∂z B_r es grande;
    # en la umbra ∂z B_r → 0 en el eje y el cociente es solo ruido.
    sel = (prof.r > res['r_umbra']) & (prof.r < res['r_penumbra'])
    res['pendiente_req_penumbra'] = float(np.nanmedian(prof.pendiente_req[sel]))
    # La que tendría una depresión real: Z_W(HMI, n=-1) que se apaga en el ancho de la penumbra
    res['pendiente_esperada'] = res['Z_HMI_n1'] / 1e3 / (res['r_penumbra'] - res['r_umbra'])

    # Penumbra del lado del limbo contra la del lado del centro del disco. En la malla
    # tangente +x = oeste, +y = norte; el centro del disco está hacia (−lon0, −lat0).
    u = -np.array([np.sin(d['lon0']), np.sin(d['lat0'])])
    u /= np.hypot(*u)
    lado = X * u[0] + Y * u[1]                 # > 0: hacia el centro del disco
    pen = d['penumbra'] & valido
    for nombre, m_ in (('centro', pen & (lado > 0)), ('limbo', pen & (lado < 0))):
        res[f'G_inf_pen_{nombre}'] = G_inf[m_].mean()
        res[f'G_sup_pen_{nombre}'] = G_sup[m_].mean()
        res[f'G_div_pen_{nombre}'] = G_div[1][m_].mean()

    # Löptien: z_div con varios K y nodos
    qs = d['qs'] & valido
    ajustes, mapas = [], {}
    for K in (2, 3, 4):
        for nombre, nod in (('todos', None), ('-0.8', [1])):
            a_ = lp.ajustar(f(Bx), f(By), f(Bz), zr0, dx, dx, K=K, mascara_qs=qs,
                            peso=valido.astype(float), nodos_chi2=nod)
            rs = lp.resumen(a_['Z_W'], d['umbra'] & valido, d['penumbra'] & valido)
            ajustes.append(dict(id=i, K=K, nodos=nombre, **rs,
                                chi2_rel=a_['chi2'] / a_['chi2_0']))
            mapas[(K, nombre)] = np.where(valido, a_['Z_W'], np.nan)
    aj = pd.DataFrame(ajustes)
    res['Z_div_umbra_K3'] = aj.query("K == 3 and nodos == 'todos'").Z_umbra.item()
    res['Z_div_umbra_min'] = aj.Z_umbra.min()
    res['Z_div_umbra_max'] = aj.Z_umbra.max()

    extra = dict(d=d, r=r, valido=valido, s=s, G_div=G_div, G_inv=G_inv, mapas=mapas,
                 xc=xc, yc=yc, sharp=(a, b))
    return res, prof, aj, extra


# ── figuras ─────────────────────────────────────────────────────────────────

def estilo():
    import matplotlib as mpl
    from cycler import cycler
    mpl.rcParams.update({
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'xtick.major.size': 6, 'ytick.major.size': 6, 'xtick.minor.size': 3, 'ytick.minor.size': 3,
        'xtick.minor.visible': True, 'ytick.minor.visible': True, 'axes.linewidth': 1.2,
        'legend.frameon': False, 'savefig.bbox': 'tight', 'errorbar.capsize': 5,
        'figure.dpi': 110, 'savefig.dpi': 160, 'font.family': 'serif', 'mathtext.fontset': 'stix',
        'axes.labelsize': 17, 'xtick.labelsize': 14, 'ytick.labelsize': 14,
        'legend.fontsize': 12.5, 'axes.titlesize': 16, 'lines.linewidth': 2.0, 'lines.markersize': 6,
        'axes.prop_cycle': cycler(color=['#000000', '#D00000', '#0353A4', '#2A7221']),
    })


NEGRO, ROJO, AZUL, VERDE = '#000000', '#D00000', '#0353A4', '#2A7221'
NOMBRE = {'H11692_0411': 'NOAA 11692 · 0411', 'H11692_0412': 'NOAA 11692 · 0412',
          'H11309_0215': 'NOAA 11309 · 0215'}


def fig_perfiles_G(perfiles, resumen):
    """Figura principal: las tres estimaciones de G(r) por barrido."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.2), sharey=True, layout='constrained')
    for ax, (i, p) in zip(axs, perfiles.items()):
        rs = resumen.set_index('id').loc[i]
        ax.axhline(0, color='0.6', lw=0.8)
        ax.axvspan(0, rs.r_umbra, color='0.92', zorder=0)
        ax.plot(p.r, p.G_sup, '-', color=ROJO, label=r'inversión: $-\partial_zB_z$, nodos $-2\leftrightarrow-0.8$')
        ax.plot(p.r, p.G_inf, '--', color=ROJO, label=r'inversión: $-\partial_zB_z$, nodos $-0.8\leftrightarrow0$')
        ax.plot(p.r, p.G_div_m08, 'o-', color=NEGRO, ms=4, label=r'Hinode: $\nabla_h\!\cdot\!\mathbf{B}_h$ en $-0.8$')
        ax.plot(p.r, p.G_HMI, '-', color=AZUL, lw=2.5, label=r'HMI: $|B_0|/L\;e^{-\zeta^2}(1-\zeta^2)$')
        ax.set_title(NOMBRE[i])
        ax.set_xlabel(r'$r$ [Mm]')
        ax.set_xlim(0, 13)
    axs[0].set_ylabel(r'caída de $|B_z|$ con la altura, $G$ [G/Mm]')
    axs[0].set_ylim(-4000, 14000)
    axs[0].legend(loc='upper right', fontsize=11)
    fig.savefig(FIG / 'hinode_perfiles_G.png')
    plt.close(fig)


def fig_mapas(extras):
    """Mapas: continuo, B_z(−0.8), G_div y G_inv (−0.8) con la misma escala."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(3, 4, figsize=(17, 12), layout='constrained')
    for fila, (i, e) in zip(axs, extras.items()):
        d, v = e['d'], e['valido']
        ext = [d['x_km'][0] / 1e3, d['x_km'][-1] / 1e3, d['y_km'][0] / 1e3, d['y_km'][-1] / 1e3]
        mask = lambda a: np.where(v, a, np.nan)
        sm = lambda a: ndi.gaussian_filter(np.nan_to_num(a), 1.5)
        kw = dict(origin='lower', extent=ext)
        fila[0].imshow(mask(d['cont']), cmap='gray', vmin=0.1, vmax=1.15, **kw)
        im1 = fila[1].imshow(mask(e['s'] * d['Bz'][1]), cmap='magma', vmin=0, vmax=3200, **kw)
        im2 = fila[2].imshow(mask(sm(e['G_div'][1])), cmap='RdBu_r', vmin=-3000, vmax=3000, **kw)
        fila[3].imshow(mask(sm(e['G_inv'][1])), cmap='RdBu_r', vmin=-3000, vmax=3000, **kw)
        for ax in fila:
            ax.contour(np.linspace(ext[0], ext[1], v.shape[1]), np.linspace(ext[2], ext[3], v.shape[0]),
                       d['umbra'].astype(float), [0.5], colors='lime', linewidths=0.8)
            ax.set_xticks([]); ax.set_yticks([])
        fila[0].set_ylabel(NOMBRE[i], fontsize=15)
    axs[0, 0].set_title('continuo')
    axs[0, 1].set_title(r'$|B_z|$ en $\log\tau=-0.8$')
    axs[0, 2].set_title(r'$G_{div}=s\,\nabla_h\!\cdot\!\mathbf{B}_h$')
    axs[0, 3].set_title(r'$G_{inv}=-s\,\partial_zB_z$ (inversión)')
    fig.colorbar(im1, ax=axs[:, 1], shrink=0.5, location='bottom', label='G')
    fig.colorbar(im2, ax=axs[:, 2:], shrink=0.5, location='bottom', label='G/Mm')
    for ax in axs[:, 0]:                       # barra de 10 Mm (los ejes están en Mm)
        x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
        xa, ya = x0 + 0.05 * (x1 - x0), y0 + 0.06 * (y1 - y0)
        ax.plot([xa, xa + 10], [ya, ya], color='black', lw=3)
        ax.text(xa + 5, ya + 0.025 * (y1 - y0), '10 Mm', ha='center', va='bottom', fontsize=12)
    fig.savefig(FIG / 'hinode_mapas_gradientes.png')
    plt.close(fig)


def fig_B(perfiles, extras):
    """B_z de Hinode (tres nodos y degradado a 1") contra SHARP y el ajuste de HMI."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(17, 5), sharey=True, layout='constrained')
    for ax, (i, p) in zip(axs, perfiles.items()):
        ax.plot(p.r, p.Bz_m2, ':', color=ROJO, label=r'Hinode $\log\tau=-2$')
        ax.plot(p.r, p.Bz_m08, '-', color=NEGRO, label=r'Hinode $\log\tau=-0.8$')
        ax.plot(p.r, p.Bz_0, '--', color=ROJO, label=r'Hinode $\log\tau=0$')
        ax.plot(p.r, p.Bz_sharp, 's', color=AZUL, ms=5, mec='white', mew=0.6, label='HMI (SHARP)')
        ax.plot(p.r, p.Bz_HMI_modelo, '-', color=AZUL, lw=1.2, label=r'HMI: $|B_0|e^{-r^2/R^2}$')
        ax.set_title(NOMBRE[i]); ax.set_xlabel(r'$r$ [Mm]'); ax.set_xlim(0, 15)
    axs[0].set_ylabel(r'$|B_z|$ [G]')
    axs[0].legend(loc='upper right')
    fig.savefig(FIG / 'hinode_B_vs_hmi.png')
    plt.close(fig)


def fig_pendiente(perfiles, resumen, extras):
    """Pendiente radial de z_W que cerraría ∇·B = 0, y mapas Z_W de Löptien (K = 3)."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 4, figsize=(19, 4.6), layout='constrained',
                            gridspec_kw=dict(width_ratios=[1.3, 1, 1, 1]))
    ax = axs[0]
    rs = resumen.set_index('id')
    for (i, p), c, mk in zip(perfiles.items(), (NEGRO, ROJO, AZUL), ('o', 's', '^')):
        ru, rp = rs.loc[i].r_umbra, rs.loc[i].r_penumbra
        sel = (p.r > ru) & (p.r < rp)
        x = (p.r[sel] - ru) / (rp - ru)
        ax.plot(x, p.pendiente_req[sel], mk + '-', color=c, ms=5, mec='white', mew=0.6, label=NOMBRE[i])
    ax.axhline(0, color='0.6', lw=0.8)
    ax.axhline(rs.pendiente_esperada.mean(), color=VERDE, lw=3)
    ax.text(0.03, 0.12, r'esperada para $Z_W^{HMI}$ ($\approx +0.05$)', color=VERDE, fontsize=12,
            va='bottom')
    ax.set_ylim(-3, 1.8)
    ax.set_xlabel(r'$(r-r_u)/(r_p-r_u)$  (penumbra)')
    ax.set_ylabel(r'$\partial_r z_W$ que cierra $\nabla\!\cdot\!\mathbf{B}=0$')
    ax.legend(loc='upper right', fontsize=11)
    for ax, (i, e) in zip(axs[1:], extras.items()):
        d = e['d']
        ext = [d['x_km'][0] / 1e3, d['x_km'][-1] / 1e3, d['y_km'][0] / 1e3, d['y_km'][-1] / 1e3]
        im = ax.imshow(e['mapas'][(3, 'todos')], origin='lower', extent=ext, cmap='RdBu_r',
                       vmin=-5000, vmax=5000)
        ax.contour(np.linspace(ext[0], ext[1], d['umbra'].shape[1]),
                   np.linspace(ext[2], ext[3], d['umbra'].shape[0]),
                   (d['umbra'] | d['penumbra']).astype(float), [0.5], colors='k', linewidths=0.8)
        ax.set_title(NOMBRE[i] + r', $K=3$', fontsize=14); ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=axs[1:], shrink=0.8, label=r'$Z_W$ de Löptien [km]')
    fig.savefig(FIG / 'hinode_loptien.png')
    plt.close(fig)


if __name__ == '__main__':
    estilo()
    resumen, perfiles, ajustes, extras = [], {}, [], {}
    for s in config.HINODE_SPOTS:
        res, prof, aj, ex = analizar(s['id'])
        resumen.append(res); perfiles[s['id']] = prof; ajustes.append(aj); extras[s['id']] = ex
        print(s['id'], 'listo')
    resumen = pd.DataFrame(resumen)
    ajustes = pd.concat(ajustes, ignore_index=True)
    resumen.to_csv(OUT / 'resumen.csv', index=False)
    ajustes.to_csv(OUT / 'loptien_ajustes.csv', index=False)
    fig_perfiles_G(perfiles, resumen)
    fig_mapas(extras)
    fig_B(perfiles, extras)
    fig_pendiente(perfiles, resumen, extras)
    pd.set_option('display.width', 200)
    print(resumen.T.to_string())
    print(ajustes.to_string())

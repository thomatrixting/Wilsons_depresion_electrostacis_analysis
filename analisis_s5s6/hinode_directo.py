"""Ajuste autosimilar directo con las inversiones MODEST de Hinode (sin HMI).

Para cada barrido con `inverted_atmos.fits` ajusta B0, R y L en los 3 nodos
(log τ = -2, -0.8, 0), calcula Z_W (S5) y la variación de L con la altura (S6), y
compara con los valores que el pipeline original sacó de HMI.

Sin los datos crudos de HMI no hay coalineado ni SHARP, así que:

* Posición: el centro de la mancha se pone a r = R_sol sen θ (θ de la inversión, plano 22)
  en la dirección de XCEN/YCEN del header de nivel 1. Ejes del barrido: x oeste, y norte.
* Convención de φ y ambigüedad de 180°: método radial. Se elige la convención (signo,
  desfase) que deja el campo de la penumbra más radial en el cielo, y luego en cada píxel
  y nodo la solución cuyo B_h apunta hacia afuera (polaridad +) o hacia adentro (−). A
  menos de 3 Mm del centro, donde lo radial no está definido, la solución más vertical.
* Variante "cielo": sin proyección (B_z = B cos γ), como cota del error sistemático.

Uso:
    python analisis_s5s6/hinode_directo.py --datos data/hinode_modest
con data/hinode_modest/<id>/{inverted_atmos.fits, continuum.fits o inverted_obs.1.fits,
hinode4d.*.4d.fits (opcional)}.
"""
from __future__ import annotations

import argparse
import glob
import pathlib
import sys

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy import ndimage as ndi

RAIZ = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

from src import atmosferas as at  # noqa: E402
from src import hinode as hn  # noqa: E402
from src import modelo_wilson as mw  # noqa: E402
from src import perfiles as pf  # noqa: E402
from src import zrel  # noqa: E402

R_SOL_ARCSEC = 959.6
NODOS = np.array([-2.0, -0.8, 0.0])
BARRIDOS = {
    # id: (inicio, fin, XCEN, YCEN, XSCALE, YSCALE) del header de nivel 1. 0411 no trae
    # hinode4d: se usan las escalas del 0412 (mismo programa, mismo día) y la misma latitud.
    'H11692_0411': ('2013-03-14 12:01', '2013-03-14 12:36', None, None, 0.29714, 0.31998),
    'H11692_0412': ('2013-03-14 21:00', '2013-03-14 21:35', -308.24, 260.45, 0.29714, 0.31998),
}
SALIDA = RAIZ / 'resultados' / 's5s6'


def continuo(d):
    f = d / 'continuum.fits'
    if f.exists():
        return fits.getdata(f, 0).astype(float)
    o = fits.getdata(d / 'inverted_obs.1.fits').astype(float)
    c = o[:, :, 0, :5].mean(-1)                      # Stokes I, primeros puntos del continuo
    qs = ndi.gaussian_filter(c, 8) > np.nanpercentile(c, 60)
    return c / np.nanmedian(c[qs])


def centro_px(cont):
    u = ndi.gaussian_filter(cont, 3) < 0.5
    lab, n = ndi.label(u)
    k = 1 + int(np.argmax(ndi.sum(u, lab, range(1, n + 1))))
    jj, ii = np.nonzero(lab == k)
    return ii.mean(), jj.mean()


def posicion(spot, theta, t):
    """(Xc, Yc) HPC del centro de la mancha."""
    from sunpy.coordinates import sun
    t0, t1, xc, yc, *_ = BARRIDOS[spot]
    if xc is None:                                   # 0411: misma latitud que 0412, otra longitud
        t12 = '2013-03-14T21:17:30'                  # θ = 19.77° (plano 22 de la inversión del 0412)
        X12, Y12 = posicion('H11692_0412', 19.77, t12)
        lon12, lat12, _ = hn.heliograficas(np.array(X12), np.array(Y12), t12)
        B0 = sun.B0(t).to_value('rad')
        # θ fijo y latitud fija ⇒ cos θ = cos B0 cos lat cos lon + sen B0 sen lat
        cl = (np.cos(np.radians(theta)) - np.sin(B0) * np.sin(lat12)) / (np.cos(B0) * np.cos(lat12))
        lon = -np.arccos(np.clip(cl, -1, 1))          # al este del meridiano central, como 0412
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from sunpy.coordinates import frames
        c = SkyCoord(lon * u.rad, lat12 * u.rad, frame=frames.HeliographicStonyhurst(obstime=t))
        h = c.transform_to(frames.Helioprojective(observer='earth', obstime=t))
        return float(h.Tx.to_value(u.arcsec)), float(h.Ty.to_value(u.arcsec))
    r = R_SOL_ARCSEC * np.sin(np.radians(theta))
    a = np.arctan2(yc, xc)
    return r * np.cos(a), r * np.sin(a)



def convencion(B, gamma, phi, cont, ic, jc, xs, ys):
    """(signo, desfase) que deja más radial el campo de la penumbra en el plano del cielo."""
    ny, nx = cont.shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    alfa = np.arctan2((jj - jc) * ys, (ii - ic) * xs)
    pen = (cont > 0.6) & (cont < 0.85) & (B > 800)
    filas = []
    for s in (1, -1):
        for dfs in (0.0, 90.0):
            p = np.radians(s * phi + dfs)
            filas.append((float(np.median(np.abs(np.cos(p - alfa))[pen])), s, dfs))
    filas.sort(reverse=True)
    return filas


def desambiguar_radial(h, lon, lat, B0, xt, yt, xc, yc, pol, s, dfs, r_nucleo_km=3000.0):
    """(Bx, By, Bz) de los 3 nodos con el campo horizontal hacia afuera (pol +) o adentro."""
    rx, ry = xt - xc, yt - yc
    out = []
    for k in range(3):
        a = hn.a_local(h['B'][k], h['gamma'][k], h['phi'][k], lon, lat, B0, s, dfs)
        b = hn.a_local(h['B'][k], h['gamma'][k], h['phi'][k] + 180.0, lon, lat, B0, s, dfs)
        usa_a = pol * (a[0] * rx + a[1] * ry) >= pol * (b[0] * rx + b[1] * ry)
        # Núcleo de la umbra: la dirección radial no está definida; se elige el vector más
        # vertical (menor campo horizontal), como en el método de mínima energía.
        nucleo = np.hypot(rx, ry) < r_nucleo_km
        usa_a = np.where(nucleo, np.abs(a[2]) >= np.abs(b[2]), usa_a)
        out.append([np.where(usa_a, x, y) for x, y in zip(a, b)])
    return tuple(np.stack([o[c] for o in out]) for c in range(3))


def limpiar(h, dgamma=20.0, dB=500.0, caja=5):
    """Descarta píxeles ruidosos (sobre todo en el núcleo oscuro de la umbra, en el nodo −2).

    Un píxel queda fuera (NaN) en un nodo si su γ o su B se aparta del mediano de una caja
    de 5×5 por más de 20° o 500 G. `ajustar_mancha` ignora los NaN.
    """
    out = {k: v.copy() for k, v in h.items()}
    for k in range(3):
        mg = ndi.median_filter(h['gamma'][k], caja)
        mb = ndi.median_filter(h['B'][k], caja)
        malo = (np.abs(h['gamma'][k] - mg) > dgamma) | (np.abs(h['B'][k] - mb) > dB)
        for c in ('B', 'gamma', 'phi'):
            out[c][k] = np.where(malo, np.nan, h[c][k])
    out['frac_descartada'] = np.array([np.isnan(out['B'][k]).mean() for k in range(3)])
    return out


def procesar(spot, d, dx_km=200.0):
    a = fits.getdata(d / 'inverted_atmos.fits').astype(float)
    h = dict(T=a[5:8], B=a[8:11], gamma=a[11:14], phi=a[14:17])
    h = limpiar(h)
    theta = float(np.nanmedian(a[21]))
    t0, t1, _, _, xs, ys = BARRIDOS[spot]
    tm = (pd.Timestamp(t0) + (pd.Timestamp(t1) - pd.Timestamp(t0)) / 2).isoformat()
    cont = continuo(d)
    ic, jc = centro_px(cont)
    Xc, Yc = posicion(spot, theta, tm)
    al = dict(x0=Xc - ic * xs, y0=Yc - jc * ys, sx=1, sy=1)
    hh = dict(cont=cont, xs=xs, ys=ys)
    X, Y = hn.coordenadas(hh, al)
    lon, lat, B0 = hn.heliograficas(X, Y, tm)
    lon0, lat0, _ = hn.heliograficas(np.array(Xc), np.array(Yc), tm)
    lon0, lat0 = float(lon0), float(lat0)
    xt = hn.R_SOL_KM * np.cos(lat) * np.sin(lon - lon0)
    yt = hn.R_SOL_KM * (np.sin(lat) * np.cos(lat0) - np.cos(lat) * np.sin(lat0) * np.cos(lon - lon0))

    conv = convencion(h['B'][1], h['gamma'][1], h['phi'][1], cont, ic, jc, xs, ys)
    _, s, dfs = conv[0]
    pol = float(np.sign(np.nanmedian(np.cos(np.radians(h['gamma'][1]))[cont < 0.4])))
    Bx, By, Bz = desambiguar_radial(h, lon, lat, B0, xt, yt, 0.0, 0.0, pol, s, dfs)

    r, xg, yg = hn.remapear(dict(Bx=Bx, By=By, Bz=Bz, T=h['T'], cont=cont, B=h['B']),
                            X, Y, al, hh, tm, lon0, lat0, dx_km)
    umbra, penumbra, _, _ = hn.mascaras(r['cont'], r['B'][1], dx_km)
    masc = np.where(umbra, 1, np.where(penumbra, 2, 0))
    dx = dx_km / 1000.0

    # z_rel con la T mediana de la umbra en cada nodo
    Tu = np.array([np.nanmedian(r['T'][k][umbra]) for k in range(3)])
    z = np.asarray(zrel.z_rel_nodos(Tu.reshape(3, 1))).ravel()
    B_av = float(np.nanmean(r['B'][1][umbra]))       # como Löptien: |B| medio umbral en log τ ≈ −0.9

    filas = []
    for k in range(3):
        f = pf.ajustar_mancha(r['Bx'][k], r['By'][k], r['Bz'][k], dx, mascara=masc)
        filas.append(dict(id=spot, variante='local', nodo=NODOS[k], z_rel_km=z[k], T_umbra=Tu[k],
                          B0=f['B0'], err_B0=f['err_B0'], R=f['R'], err_R=f['err_R'],
                          L_inc=f['L_inc'], err_L_inc=f['err_L_inc'], L_div=f['L_div'],
                          err_L_div=f['err_L_div'], r_umbra=f['r_umbra'], frac_descartada=h['frac_descartada'][k],
                          r_penumbra=float(np.sqrt(np.sum(masc > 0) * dx * dx / np.pi)),
                          B_av=B_av, theta=theta, signo=s, desfase=dfs, radialidad=conv[0][0],
                          radialidad_2a=conv[1][0], polaridad=pol))
    # Variante "cielo": sin proyección ni remapeo (píxel ≈ xs·725 km)
    ml = np.where(ndi.gaussian_filter(cont, 1) < 0.5, 1, 0)
    smooth = ndi.gaussian_filter(cont, 1100 / (xs * 725))
    ml = np.where((ml == 0) & (smooth < 0.9), 2, ml)
    jjj, iii = np.mgrid[0:cont.shape[0], 0:cont.shape[1]]
    for k in range(3):
        g, p = np.radians(h['gamma'][k]), np.radians(s * h['phi'][k] + dfs)
        bz, bt = h['B'][k] * np.cos(g), h['B'][k] * np.sin(g)
        bx, by = bt * np.cos(p), bt * np.sin(p)
        fuera = pol * (bx * (iii - ic) * xs + by * (jjj - jc) * ys) < 0
        bx, by = np.where(fuera, -bx, bx), np.where(fuera, -by, by)
        # malla del cielo re-muestreada a píxel cuadrado (xs) para el ajuste
        zf = (ys / xs, 1.0)
        rs = [ndi.zoom(v, zf, order=1) for v in (bx, by, bz)]
        mm = ndi.zoom(ml, zf, order=0)
        f = pf.ajustar_mancha(*rs, xs * 0.7253, mascara=mm)
        filas.append(dict(id=spot, variante='cielo', nodo=NODOS[k], z_rel_km=z[k], T_umbra=Tu[k],
                          B0=f['B0'], err_B0=f['err_B0'], R=f['R'], err_R=f['err_R'],
                          L_inc=f['L_inc'], err_L_inc=f['err_L_inc'], L_div=f['L_div'],
                          err_L_div=f['err_L_div'], r_umbra=f['r_umbra'],
                          r_penumbra=float(np.sqrt(np.sum(mm > 0) * (xs * 0.7253) ** 2 / np.pi)),
                          B_av=B_av, theta=theta, signo=s, desfase=dfs, radialidad=conv[0][0],
                          radialidad_2a=conv[1][0], polaridad=pol))
    return pd.DataFrame(filas)


def recta(x, y, sy):
    """Pendiente por mínimos cuadrados con pesos 1/σ² y su error (sin reescalar por χ²)."""
    w = 1.0 / np.asarray(sy, float) ** 2
    xm = np.sum(w * x) / np.sum(w)
    sxx = np.sum(w * (x - xm) ** 2)
    m = np.sum(w * (x - xm) * y) / sxx
    return float(m), float(np.sqrt(1.0 / sxx))


def s5_s6(tab):
    """S5 (Z_W en cada nodo) y S6 (L', dlnB0/dz) por barrido y variante."""
    s5, s6 = [], []
    for (spot, var), g in tab.groupby(['id', 'variante']):
        g = g.sort_values('z_rel_km')
        for _, f in g.iterrows():
            d1 = mw.descomponer(f.B0, f.R, f.L_inc)
            d2 = mw.descomponer(f.B0, f.R, f.L_inc, conversor=at.Z_W_maltby)
            s5.append(dict(id=spot, variante=var, nodo=f.nodo, B0=f.B0, R=f.R, L=f.L_inc,
                           R_sobre_L=f.R / f.L_inc, Z_presion_nivel1=d1['Z_presion'],
                           Z_presion_nivel2=d2['Z_presion'], **{f'C_sobre_Pmag[n={n}]': d2[f'C/P_mag[n={n}]'] for n in ('-1', 'exp')},
                           **{f'Z_nivel2[n={n}]': d2[f'Z[n={n}]'] for n in ('-1', 'exp')}))
        zk = g.z_rel_km.to_numpy()                   # km
        for col in ('L_inc', 'L_div'):
            m, em = recta(zk, g[col].to_numpy() * 1000.0, g['err_' + col].to_numpy() * 1000.0)
            s6.append(dict(id=spot, variante=var, cantidad=f"L'({col})", valor=m, error=em,
                           n=1 / m if m else np.inf, sigmas_desde_n_menos_1=(m + 1) / em,
                           sigmas_desde_Loptien=(m + 4.09) / em))
        # L desde el gradiente vertical de B0: L_B = -B0/(dB0/dz) [Mm]
        m, em = recta(zk, g.B0.to_numpy(), g.err_B0.to_numpy())
        b0 = float(g.B0.iloc[0])
        s6.append(dict(id=spot, variante=var, cantidad='dB0/dz [G/km]', valor=m, error=em,
                       n=np.nan, sigmas_desde_n_menos_1=np.nan, sigmas_desde_Loptien=np.nan))
        s6.append(dict(id=spot, variante=var, cantidad='dB0/dz esperado = -B0/L [G/km]',
                       valor=-b0 / (g.L_inc.mean() * 1000.0), error=np.nan, n=np.nan,
                       sigmas_desde_n_menos_1=np.nan, sigmas_desde_Loptien=np.nan))
    return pd.DataFrame(s5), pd.DataFrame(s6)


HMI = {'H11692_0411': dict(B0=2756.8, R=9.416, L=4.316, Z_presion=381.7, Z_n1=470.0),
       'H11692_0412': dict(B0=3006.9, R=8.970, L=4.287, Z_presion=412.1, Z_n1=503.5)}


def comparar(tab, s5, lop_csv=RAIZ / 'data' / 'loptien' / 'loptien2020_tabla1.csv'):
    """Hinode (nodo 0 y −0.8, marco local) frente a HMI y a la recta z(B_av) de Löptien 2020."""
    lop = pd.read_csv(lop_csv)
    pd_ = np.polyfit(lop.B_av_G, lop.z_div_km, 1)
    pp = np.polyfit(lop.B_av_G, lop.z_press_km, 1)
    filas = []
    for spot, hmi in HMI.items():
        g = tab[(tab.id == spot) & (tab.variante == 'local')]
        if g.empty:
            continue
        b_av = float(g.B_av.iloc[0])
        f = dict(id=spot, B_av_hinode=b_av, z_press_Loptien_recta=np.polyval(pp, b_av),
                 z_div_Loptien_recta=np.polyval(pd_, b_av), HMI_B0=hmi['B0'], HMI_R=hmi['R'],
                 HMI_L=hmi['L'], HMI_Z_presion=hmi['Z_presion'], HMI_Z_n1=hmi['Z_n1'])
        for nodo, tag in ((0.0, '0'), (-0.8, 'm08')):
            a = s5[(s5.id == spot) & (s5.variante == 'local') & (s5.nodo == nodo)].iloc[0]
            f.update({f'Hinode{tag}_B0': a.B0, f'Hinode{tag}_R': a.R, f'Hinode{tag}_L': a.L,
                      f'Hinode{tag}_Z_presion': a.Z_presion_nivel2, f'Hinode{tag}_Z_n1': a['Z_nivel2[n=-1]']})
        filas.append(f)
    return pd.DataFrame(filas)


def figura(comp, ruta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    filas = [('HMI (pipeline original)', 'HMI_Z_presion', 'HMI_Z_n1'),
             ('Hinode, nodo log τ = 0', 'Hinode0_Z_presion', 'Hinode0_Z_n1'),
             ('Hinode, nodo log τ = −0.8', 'Hinodem08_Z_presion', 'Hinodem08_Z_n1'),
             ('Löptien 2020 (recta en B_av)', 'z_press_Loptien_recta', 'z_div_Loptien_recta')]
    gris, azul, naranja = '#6b6b6b', '#2a6fdb', '#e07a1f'
    fig, axs = plt.subplots(1, len(comp), figsize=(5.2 * len(comp), 3.6), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    for a, (_, c) in zip(axs, comp.iterrows()):
        for k, (et, cp, cd) in enumerate(filas):
            y = len(filas) - 1 - k
            a.plot([c[cp], c[cd]], [y, y], color='#c8c8c8', lw=2, zorder=1)
            a.plot(c[cp], y, 'o', ms=9, color=azul, mec='white', mew=1.5, zorder=2)
            a.plot(c[cd], y, 'o', ms=9, color=naranja, mec='white', mew=1.5, zorder=2)
        a.set_yticks(range(len(filas)))
        a.set_yticklabels([f[0] for f in filas][::-1])
        a.set_title(c['id'].replace('H', 'NOAA ').replace('_', ', barrido '), fontsize=10)
        a.set_xlabel('Depresión de Wilson [km]')
        a.grid(axis='x', color='#eeeeee')
        for s_ in ('top', 'right'):
            a.spines[s_].set_visible(False)
    axs[0].plot([], [], 'o', color=azul, label='presión sola (Löptien: z_press)')
    axs[0].plot([], [], 'o', color=naranja, label='presión + curvatura n = −1 (Löptien: z_div)')
    fig.legend(loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(ruta, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datos', default=str(RAIZ / 'data' / 'hinode_modest'))
    args = ap.parse_args()
    tabs = []
    for spot in ('H11692_0412', 'H11692_0411'):
        d = pathlib.Path(args.datos) / spot
        if not (d / 'inverted_atmos.fits').exists():
            print(f'{spot}: falta inverted_atmos.fits en {d}')
            continue
        tabs.append(procesar(spot, d))
    tab = pd.concat(tabs, ignore_index=True)
    s5, s6 = s5_s6(tab)
    SALIDA.mkdir(parents=True, exist_ok=True)
    tab.to_csv(SALIDA / 'hinode_directo_ajustes.csv', index=False)
    s5.to_csv(SALIDA / 'hinode_directo_s5.csv', index=False)
    s6.to_csv(SALIDA / 'hinode_directo_s6.csv', index=False)
    comp = comparar(tab, s5)
    comp.to_csv(SALIDA / 'hinode_directo_comparacion.csv', index=False)
    figura(comp, RAIZ / 'docs' / 'figuras' / 'hinode_directo.png')
    pd.set_option('display.width', 250)
    print(tab.round(3).to_string())
    print(s5.round(3).to_string())
    print(s6.round(4).to_string())
    print(comp.round(1).T.to_string())


if __name__ == '__main__':
    main()

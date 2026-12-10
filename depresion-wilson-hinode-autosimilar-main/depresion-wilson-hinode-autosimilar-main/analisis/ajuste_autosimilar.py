"""Ajuste del modelo autosimilar a las inversiones MODEST de Hinode/SP (sin HMI).

Para cada mancha usable ajusta B0, R y L en los tres nodos de la inversión
(log τ = −2, −0.8, 0), calcula la depresión de Wilson Z_W que predice el modelo
(presión magnética sola y presión + curvatura) y la variación de L con la altura.

Manchas (`MANCHAS`):

* NOAA 11692, barridos 0411 y 0412 (2013-03-14).
* NOAA 11309, barrido 0215 (2011-10-07).
* 2011-05-06, barridos 0139 y 0140: el campo de 204″ × 67″ trae dos manchas. La del
  oeste (lado derecho del campo, NOAA 11203 según el catálogo del proyecto) es una
  umbra única casi redonda, cortada por el borde oeste. La del este (lado izquierdo) es
  compleja: varios núcleos y puentes de luz. `evaluar_campo` mide ambas y decide.

Geometría (no hay coalineado con HMI):

* Ejes del barrido: columnas hacia el oeste (0.297″), filas hacia el norte (0.320″).
  Se comprueba con la asimetría de la penumbra (`lado_centro`): el lado que mira al
  centro del disco tiene |cos γ| mayor, y su dirección coincide con la que da el
  apuntado (XCEN, YCEN) dentro de 15–25° en 0139, 0215 y 0412.
* Distancia al centro del disco: θ del archivo de la inversión (plano 22), que es un
  único valor por barrido y se asigna al centro del campo (0139/0140) o al centro de
  la mancha (0411, 0412, 0215, campos chicos).
* Dirección: XCEN/YCEN para 0412 y 0215; 0411 a la misma latitud que 0412 (su cabecera
  es de otro recorte). Para 0139/0140 el XCEN de 0140 no es coherente con el de 0139
  (151″ de diferencia con las manchas en los mismos píxeles), así que la dirección del
  centro del campo se ajusta para que las dos manchas tengan el lado-centro medido.
* Ambigüedad de 180°: método radial (campo horizontal hacia afuera para polaridad +,
  hacia adentro para −); a < 3 Mm del centro, el vector más vertical.
* Variante "cielo": sin proyección (B_z = B cos γ), como cota del error sistemático.

Uso:
    python analisis/ajuste_autosimilar.py --datos data/hinode_modest
con data/hinode_modest/<id>/{inverted_atmos.fits, continuum.fits o inverted_obs.1.fits,
hinode4d.*.4d.fits}. Ver data/hinode_modest/LEEME.md.
"""
from __future__ import annotations

import argparse
import glob
import pathlib
import re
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
XS, YS = 0.29714, 0.31998          # ″/píxel (XSCALE, YSCALE de los cubos hinode4d)

#: id → carpeta, mitad del campo ('oeste' | 'este' | None = todo), modo de posición, NOAA.
MANCHAS = {
    'H11692_0411': dict(carpeta='H11692_0411', mitad=None, posicion='lat_0412', noaa='11692'),
    'H11692_0412': dict(carpeta='H11692_0412', mitad=None, posicion='xcen', noaa='11692'),
    'H11309_0215': dict(carpeta='H11309_0215', mitad=None, posicion='xcen', noaa='11309'),
    'H11203_0139': dict(carpeta='H20110506_0139', mitad='oeste', posicion='campo', noaa='11203'),
    'H11203_0140': dict(carpeta='H20110506_0140', mitad='oeste', posicion='campo', noaa='11203'),
    'E20110506_0139': dict(carpeta='H20110506_0139', mitad='este', posicion='campo', noaa='¿?'),
    'E20110506_0140': dict(carpeta='H20110506_0140', mitad='este', posicion='campo', noaa='¿?'),
}
SALIDA = RAIZ / 'resultados'
FIGURAS = RAIZ / 'docs' / 'figuras'


# ── lectura ─────────────────────────────────────────────────────────────────

def leer(d):
    """dict con la atmósfera, el continuo normalizado, θ, tiempos y apuntado del barrido."""
    d = pathlib.Path(d)
    a = fits.getdata(d / 'inverted_atmos.fits').astype(float)
    f4 = sorted(glob.glob(str(d / 'hinode4d.*.4d.fits')))
    if not f4:
        raise FileNotFoundError(f'falta hinode4d.*.4d.fits en {d}')
    h4 = fits.getheader(f4[0], 0)
    m = re.search(r'hinode4d\.(\d{8})_(\d{4})-(\d{4})', f4[0])
    dia = pd.Timestamp(m.group(1))
    t0 = dia + pd.Timedelta(hours=int(m.group(2)[:2]), minutes=int(m.group(2)[2:]))
    t1 = dia + pd.Timedelta(hours=int(m.group(3)[:2]), minutes=int(m.group(3)[2:]))
    return dict(T=a[5:8], B=a[8:11], gamma=a[11:14], phi=a[14:17], theta=float(np.nanmedian(a[21])),
                cont=continuo(d), t_mid=(t0 + (t1 - t0) / 2).isoformat(),
                xcen=float(h4['XCEN']), ycen=float(h4['YCEN']), hinode4d=pathlib.Path(f4[0]).name)


def continuo(d):
    f = d / 'continuum.fits'
    if f.exists():
        return fits.getdata(f, 0).astype(float)
    o = fits.getdata(d / 'inverted_obs.1.fits', memmap=True)[:, :, 0, :5].astype(float).mean(-1)
    qs = ndi.gaussian_filter(o, 8) > np.nanpercentile(o, 60)
    return o / np.nanmedian(o[qs])


def recortar(h, mitad):
    """Mitad este/oeste del campo (columnas). Devuelve (h recortado, columna inicial)."""
    if mitad is None:
        return h, 0
    nx = h['cont'].shape[1]
    sl = slice(nx // 2, nx) if mitad == 'oeste' else slice(0, nx // 2)
    out = dict(h)
    for k in ('T', 'B', 'gamma', 'phi'):
        out[k] = h[k][:, :, sl]
    out['cont'] = h['cont'][:, sl]
    return out, sl.start


# ── la mancha en el campo ────────────────────────────────────────────────────

def nucleos(cont, min_px=50, cierre_px=3):
    """Componentes de umbra de más de `min_px`, de mayor a menor.

    Umbra: I < 0.5 con el continuo suavizado 2 px y un cierre morfológico de radio
    `cierre_px` (~1″), para que un puente de luz angosto no parta una umbra en dos.
    """
    u = ndi.gaussian_filter(np.nan_to_num(cont, nan=1.0), 2) < 0.5
    if cierre_px:
        yy, xx = np.ogrid[-cierre_px:cierre_px + 1, -cierre_px:cierre_px + 1]
        u = ndi.binary_closing(u, xx * xx + yy * yy <= cierre_px * cierre_px)
    lab, n = ndi.label(u)
    if not n:
        return lab, []
    tam = ndi.sum(u, lab, range(1, n + 1))
    orden = [int(k) + 1 for k in np.argsort(tam)[::-1] if tam[k] >= min_px]
    return lab, [(k, int(tam[k - 1])) for k in orden]


def centro_px(cont):
    lab, nuc = nucleos(cont)
    jj, ii = np.nonzero(lab == nuc[0][0])
    return ii.mean(), jj.mean()


def lado_centro(cont, gamma, B, ic, jc):
    """Dirección [°, desde +x antihorario] del lado de la penumbra con |cos γ| mayor.

    Ese lado mira al centro del disco: allí el campo de la penumbra, inclinado hacia
    afuera, queda más cerca de la visual. Ajuste |cos γ| = a + b cos(α − α0).
    """
    ny, nx = cont.shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    al = np.arctan2((jj - jc) * YS, (ii - ic) * XS)
    pen = (cont > 0.6) & (cont < 0.88) & (B > 700) & np.isfinite(gamma)
    y = np.abs(np.cos(np.radians(gamma)))[pen]
    A = np.c_[np.ones(pen.sum()), np.cos(al[pen]), np.sin(al[pen])]
    p = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(np.degrees(np.arctan2(p[2], p[1]))), float(np.hypot(p[1], p[2]))


def evaluar_campo(cont, ic, jc, mitad=None, nx_total=None, col0=0):
    """¿Cabe la mancha en el campo y se parece a una mancha redonda de un solo núcleo?

    Devuelve distancia del centro de la umbra a cada borde del campo COMPLETO [″],
    radio equivalente de la penumbra [″], fracción del disco de ese radio que cae fuera
    del campo, número de núcleos de umbra y área del segundo relativa al primero.
    """
    lab, nuc = nucleos(cont)
    suave = ndi.gaussian_filter(cont, 3) < 0.9
    lb, n = ndi.label(suave)
    k = lb[int(round(jc)), int(round(ic))]
    mancha = lb == k if k else suave
    r_pen = float(np.sqrt(mancha.sum() * XS * YS / np.pi))
    ny, nxl = cont.shape
    nx_total = nx_total or nxl
    icg = ic + col0
    bordes = dict(oeste=(nx_total - 1 - icg) * XS, este=icg * XS, norte=(ny - 1 - jc) * YS, sur=jc * YS)
    # fracción del disco de radio r_pen fuera del campo completo
    t = np.linspace(0, 2 * np.pi, 721)[:, None]
    r = np.linspace(0, r_pen, 200)[None, :]
    xx, yy = icg + r * np.cos(t) / XS, jc + r * np.sin(t) / YS
    w = np.broadcast_to(r, xx.shape)
    fuera = (xx < 0) | (xx > nx_total - 1) | (yy < 0) | (yy > ny - 1)
    frac_fuera = float(np.sum(w * fuera) / np.sum(w))
    # núcleos dentro de la penumbra de esta mancha
    nuc_m = [(kk, s) for kk, s in nuc if np.any(mancha[lab == kk])]
    segundo = nuc_m[1][1] / nuc_m[0][1] if len(nuc_m) > 1 else 0.0
    return dict(dist_borde_min=float(min(bordes.values())), borde_cercano=min(bordes, key=bordes.get),
                **{f'dist_{k}': float(v) for k, v in bordes.items()}, r_penumbra_arcsec=r_pen,
                frac_disco_fuera=frac_fuera, n_nucleos=len(nuc_m), area_2o_nucleo=float(segundo),
                area_umbra_px=int(nuc_m[0][1]) if nuc_m else 0)


def veredicto(ev):
    """Usable / usable con reservas / no usable, con el motivo."""
    motivos = []
    if ev['n_nucleos'] > 2 or ev['area_2o_nucleo'] > 0.25:
        motivos.append(f"{ev['n_nucleos']} núcleos de umbra (el 2.º es el {100 * ev['area_2o_nucleo']:.0f} % del 1.º): "
                       'no es una mancha redonda de un solo tubo')
    if ev['frac_disco_fuera'] > 0.20:
        motivos.append(f"{100 * ev['frac_disco_fuera']:.0f} % del disco de la penumbra fuera del campo")
    if motivos:
        return 'no usable', '; '.join(motivos)
    if ev['frac_disco_fuera'] > 0.02:
        return 'usable con reservas', (f"{100 * ev['frac_disco_fuera']:.0f} % del disco de la penumbra fuera del campo "
                                       f"(borde {ev['borde_cercano']} a {ev['dist_borde_min']:.1f}″ del centro)")
    return 'usable', 'mancha completa, un núcleo dominante'


# ── posición en el disco ─────────────────────────────────────────────────────

def _desde_r_y_angulo(theta, ang):
    r = R_SOL_ARCSEC * np.sin(np.radians(theta))
    return r * np.cos(ang), r * np.sin(ang)


def posicion_lat_0412(theta, t, ref):
    """0411: misma latitud que 0412, longitud al este del meridiano que da su θ."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from sunpy.coordinates import frames, sun
    X12, Y12, t12 = ref
    _, lat12, _ = hn.heliograficas(np.array(X12), np.array(Y12), t12)
    B0 = sun.B0(t).to_value('rad')
    cl = (np.cos(np.radians(theta)) - np.sin(B0) * np.sin(lat12)) / (np.cos(B0) * np.cos(lat12))
    lon = -np.arccos(np.clip(cl, -1, 1))
    c = SkyCoord(lon * u.rad, lat12 * u.rad, frame=frames.HeliographicStonyhurst(obstime=t))
    p = c.transform_to(frames.Helioprojective(observer='earth', obstime=t))
    return float(p.Tx.to_value(u.arcsec)), float(p.Ty.to_value(u.arcsec))


def angulo_campo(theta, offsets, medidos):
    """Dirección ψ del centro del campo (a r = R sen θ) que mejor reproduce el lado-centro
    medido de cada mancha. offsets: [(dx″, dy″)] de cada mancha respecto del centro."""
    psi = np.radians(np.arange(-180, 180, 0.25))
    Xc, Yc = _desde_r_y_angulo(theta, psi)
    err = 0.0
    for (dx, dy), a in zip(offsets, medidos):
        pred = np.degrees(np.arctan2(-(Yc + dy), -(Xc + dx)))
        err = err + ((pred - a + 180) % 360 - 180) ** 2
    k = int(np.argmin(err))
    return float(psi[k]), float(np.sqrt(err[k] / len(medidos)))


# ── campo en el marco local ──────────────────────────────────────────────────

def convencion(B, gamma, phi, cont, ic, jc, xs=XS, ys=YS):
    """(signo, desfase) que deja más radial el campo de la penumbra en el plano del cielo."""
    ny, nx = cont.shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    alfa = np.arctan2((jj - jc) * ys, (ii - ic) * xs)
    pen = (cont > 0.6) & (cont < 0.85) & (B > 800) & np.isfinite(phi)
    filas = []
    for s in (1, -1):
        for dfs in (0.0, 90.0):
            p = np.radians(s * phi + dfs)
            filas.append((float(np.median(np.abs(np.cos(p - alfa))[pen])), s, dfs))
    filas.sort(reverse=True)
    return filas


def desambiguar_radial(h, lon, lat, B0, xt, yt, pol, s, dfs, r_nucleo_km=3000.0):
    """(Bx, By, Bz) de los 3 nodos con el campo horizontal hacia afuera (pol +) o adentro."""
    out = []
    nucleo = np.hypot(xt, yt) < r_nucleo_km
    for k in range(3):
        a = hn.a_local(h['B'][k], h['gamma'][k], h['phi'][k], lon, lat, B0, s, dfs)
        b = hn.a_local(h['B'][k], h['gamma'][k], h['phi'][k] + 180.0, lon, lat, B0, s, dfs)
        usa_a = pol * (a[0] * xt + a[1] * yt) >= pol * (b[0] * xt + b[1] * yt)
        usa_a = np.where(nucleo, np.abs(a[2]) >= np.abs(b[2]), usa_a)
        out.append([np.where(usa_a, x, y) for x, y in zip(a, b)])
    return tuple(np.stack([o[c] for o in out]) for c in range(3))


def limpiar(h, dgamma=20.0, dB=500.0, caja=5):
    """Píxeles ruidosos → NaN: γ o B a más de 20° o 500 G del mediano de una caja de 5×5."""
    out = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in h.items()}
    for k in range(3):
        mg = ndi.median_filter(np.nan_to_num(h['gamma'][k]), caja)
        mb = ndi.median_filter(np.nan_to_num(h['B'][k]), caja)
        malo = (np.abs(h['gamma'][k] - mg) > dgamma) | (np.abs(h['B'][k] - mb) > dB)
        for c in ('B', 'gamma', 'phi'):
            out[c][k] = np.where(malo, np.nan, h[c][k])
    out['frac_descartada'] = np.array([np.isnan(out['B'][k]).mean() for k in range(3)])
    return out


def _fila(spot, var, k, z, Tu, f, extra):
    return dict(id=spot, variante=var, nodo=NODOS[k], z_rel_km=z[k], T_umbra=Tu[k],
                B0=f['B0'], err_B0=f['err_B0'], R=f['R'], err_R=f['err_R'], L_inc=f['L_inc'],
                err_L_inc=f['err_L_inc'], L_div=f['L_div'], err_L_div=f['err_L_div'],
                r_umbra=f['r_umbra'], **extra)


def procesar(spot, h, Xc, Yc, dx_km=200.0, cortar_oeste_km=None):
    """Ajusta la mancha con centro de umbra en (Xc, Yc) HPC. Devuelve (tabla, mapas)."""
    h = limpiar(h)
    cont, theta, tm = h['cont'], h['theta'], h['t_mid']
    ic, jc = centro_px(cont)
    al = dict(x0=Xc - ic * XS, y0=Yc - jc * YS, sx=1, sy=1)
    X, Y = hn.coordenadas(dict(cont=cont, xs=XS, ys=YS), al)
    lon, lat, B0 = hn.heliograficas(X, Y, tm)
    lon0, lat0, _ = hn.heliograficas(np.array(Xc), np.array(Yc), tm)
    lon0, lat0 = float(lon0), float(lat0)
    xt = hn.R_SOL_KM * np.cos(lat) * np.sin(lon - lon0)
    yt = hn.R_SOL_KM * (np.sin(lat) * np.cos(lat0) - np.cos(lat) * np.sin(lat0) * np.cos(lon - lon0))

    conv = convencion(h['B'][1], h['gamma'][1], h['phi'][1], cont, ic, jc)
    _, s, dfs = conv[0]
    pol = float(np.sign(np.nanmedian(np.cos(np.radians(h['gamma'][1]))[cont < 0.4])))
    Bx, By, Bz = desambiguar_radial(h, lon, lat, B0, xt, yt, pol, s, dfs)

    r, xg, yg = hn.remapear(dict(Bx=Bx, By=By, Bz=Bz, T=h['T'], cont=cont, B=h['B']),
                            X, Y, al, dict(xs=XS, ys=YS), tm, lon0, lat0, dx_km)
    if cortar_oeste_km is not None:                  # prueba: recortar como el borde de 11203
        XG = np.broadcast_to(xg[None, :], r['cont'].shape)
        for k in r:
            r[k][..., XG > cortar_oeste_km] = np.nan
    umbra, penumbra, _, _ = hn.mascaras(r['cont'], r['B'][1], dx_km)
    masc = np.where(umbra, 1, np.where(penumbra, 2, 0))
    dx = dx_km / 1000.0

    Tu = np.array([np.nanmedian(r['T'][k][umbra]) for k in range(3)])
    z = np.asarray(zrel.z_rel_nodos(Tu.reshape(3, 1))).ravel()
    B_av = float(np.nanmean(r['B'][1][umbra]))
    extra = dict(theta=theta, signo=s, desfase=dfs, radialidad=conv[0][0], radialidad_2a=conv[1][0],
                 polaridad=pol, B_av=B_av, Xc=Xc, Yc=Yc, lat_deg=np.degrees(lat0), lon_deg=np.degrees(lon0),
                 mu=float(np.cos(lat0) * np.cos(lon0) * np.cos(B0) + np.sin(lat0) * np.sin(B0)))
    filas, perfiles = [], {}
    for k in range(3):
        f = pf.ajustar_mancha(r['Bx'][k], r['By'][k], r['Bz'][k], dx, mascara=masc)
        perfiles[k] = f
        filas.append(_fila(spot, 'local', k, z, Tu, f, dict(
            extra, frac_descartada=h['frac_descartada'][k],
            r_penumbra=float(np.sqrt(np.sum(masc > 0) * dx * dx / np.pi)))))

    # Variante "cielo": sin proyección ni remapeo
    ml = np.where(ndi.gaussian_filter(np.nan_to_num(cont, nan=1.0), 1) < 0.5, 1, 0)
    smooth = ndi.gaussian_filter(np.nan_to_num(cont, nan=1.0), 1100 / (XS * 725))
    ml = np.where((ml == 0) & (smooth < 0.9), 2, ml)
    jjj, iii = np.mgrid[0:cont.shape[0], 0:cont.shape[1]]
    for k in range(3):
        g, p = np.radians(h['gamma'][k]), np.radians(s * h['phi'][k] + dfs)
        bz, bt = h['B'][k] * np.cos(g), h['B'][k] * np.sin(g)
        bx, by = bt * np.cos(p), bt * np.sin(p)
        fuera = pol * (bx * (iii - ic) * XS + by * (jjj - jc) * YS) < 0
        bx, by = np.where(fuera, -bx, bx), np.where(fuera, -by, by)
        zf = (YS / XS, 1.0)
        rs = [ndi.zoom(np.nan_to_num(v, nan=np.nan), zf, order=1) for v in (bx, by, bz)]
        mm = ndi.zoom(ml, zf, order=0)
        f = pf.ajustar_mancha(*rs, XS * 0.7253, mascara=mm)
        filas.append(_fila(spot, 'cielo', k, z, Tu, f, dict(
            extra, frac_descartada=h['frac_descartada'][k],
            r_penumbra=float(np.sqrt(np.sum(mm > 0) * (XS * 0.7253) ** 2 / np.pi)))))
    mapas = dict(cont=r['cont'], Bz=r['Bz'][1], masc=masc, xg=xg, yg=yg, perfiles=perfiles)
    return pd.DataFrame(filas), mapas


# ── Z_W y variación con la altura ────────────────────────────────────────────

def recta(x, y, sy):
    """Pendiente por mínimos cuadrados con pesos 1/σ² y su error (sin reescalar por χ²)."""
    w = 1.0 / np.asarray(sy, float) ** 2
    xm = np.sum(w * x) / np.sum(w)
    sxx = np.sum(w * (x - xm) ** 2)
    m = np.sum(w * (x - xm) * y) / sxx
    return float(m), float(np.sqrt(1.0 / sxx))


def profundidad_y_gradiente(tab):
    """Z_W en cada nodo (presión sola y con curvatura) y L' = dL/dz por mancha y variante."""
    zw, grad = [], []
    for (spot, var), g in tab.groupby(['id', 'variante']):
        g = g.sort_values('z_rel_km')
        for _, f in g.iterrows():
            d1 = mw.descomponer(f.B0, f.R, f.L_inc)
            d2 = mw.descomponer(f.B0, f.R, f.L_inc, conversor=at.Z_W_maltby)
            zw.append(dict(id=spot, variante=var, nodo=f.nodo, B0=f.B0, R=f.R, L=f.L_inc,
                           R_sobre_L=f.R / f.L_inc, Z_presion_nivel1=d1['Z_presion'],
                           Z_presion_nivel2=d2['Z_presion'],
                           **{f'C_sobre_Pmag[n={n}]': d2[f'C/P_mag[n={n}]'] for n in ('-1', 'exp')},
                           **{f'Z_nivel2[n={n}]': d2[f'Z[n={n}]'] for n in ('-1', 'exp')}))
        zk = g.z_rel_km.to_numpy()
        for col in ('L_inc', 'L_div'):
            m, em = recta(zk, g[col].to_numpy() * 1000.0, g['err_' + col].to_numpy() * 1000.0)
            grad.append(dict(id=spot, variante=var, cantidad=f"L'({col})", valor=m, error=em,
                             n=1 / m if m else np.inf, sigmas_desde_n_menos_1=(m + 1) / em,
                             sigmas_desde_Loptien=(m + 4.09) / em))
    return pd.DataFrame(zw), pd.DataFrame(grad)


#: Ajuste con HMI (pipeline del proyecto principal, mediana entre frames; docs/hinode.md §3).
HMI = {'H11692_0411': dict(B0=2756.8, R=9.416, L=4.316, Z_presion=381.7, Z_n1=470.0),
       'H11692_0412': dict(B0=3006.9, R=8.970, L=4.287, Z_presion=412.1, Z_n1=503.5),
       'H11309_0215': dict(B0=2392.0, R=6.75, L=3.43, Z_presion=338.0, Z_n1=401.0)}


def comparar(tab, zw, lop_csv=RAIZ / 'data' / 'loptien' / 'loptien2020_tabla1.csv'):
    """Hinode (nodos 0 y −0.8, marco local) frente a HMI y a la recta z(B_av) de Löptien 2020."""
    lop = pd.read_csv(lop_csv)
    pd_ = np.polyfit(lop.B_av_G, lop.z_div_km, 1)
    pp = np.polyfit(lop.B_av_G, lop.z_press_km, 1)
    filas = []
    for spot in tab.id.unique():
        g = tab[(tab.id == spot) & (tab.variante == 'local')]
        b_av = float(g.B_av.iloc[0])
        hmi = HMI.get(spot, {})
        f = dict(id=spot, B_av_hinode=b_av, z_press_Loptien_recta=np.polyval(pp, b_av),
                 z_div_Loptien_recta=np.polyval(pd_, b_av),
                 **{f'HMI_{k}': v for k, v in hmi.items()})
        for nodo, tag in ((0.0, '0'), (-0.8, 'm08')):
            a = zw[(zw.id == spot) & (zw.variante == 'local') & (zw.nodo == nodo)].iloc[0]
            f.update({f'Hinode{tag}_B0': a.B0, f'Hinode{tag}_R': a.R, f'Hinode{tag}_L': a.L,
                      f'Hinode{tag}_Z_presion': a.Z_presion_nivel2, f'Hinode{tag}_Z_n1': a['Z_nivel2[n=-1]']})
        filas.append(f)
    return pd.DataFrame(filas)


# ── figuras ─────────────────────────────────────────────────────────────────

def figura_campo(h_completo, evs, ruta, titulo):
    """Continuo del campo completo con el veredicto de cada mancha."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    c = h_completo['cont']
    ny, nx = c.shape
    fig, ax = plt.subplots(figsize=(12, 12 * ny * YS / (nx * XS) + 0.9))
    ax.imshow(c, origin='lower', cmap='gray', vmin=0.2, vmax=1.2,
              extent=(0, nx * XS, 0, ny * YS))
    colores = {'usable': '#1a9850', 'usable con reservas': '#e08214', 'no usable': '#c0392b'}
    for (nombre, ev, ic, jc) in evs:
        col = colores[ev['veredicto']]
        circ = plt.Circle((ic * XS, jc * YS), ev['r_penumbra_arcsec'], fill=False, color=col, lw=1.8, ls='--')
        ax.add_patch(circ)
        ax.text(ic * XS, min(jc * YS + ev['r_penumbra_arcsec'] + 2, ny * YS - 2), f"{nombre}: {ev['veredicto']}",
                color=col, ha='center', va='top', fontsize=10, fontweight='bold',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=2))
    ax.set_xlim(0, nx * XS)
    ax.set_ylim(0, ny * YS)
    ax.set_xlabel('x [″] (oeste →)')
    ax.set_ylabel('y [″] (norte ↑)')
    ax.set_title(titulo, fontsize=11)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def figura_perfiles(todos, ruta):
    """B_z(r) y tan γ(r) en el nodo −0.8 con el ajuste autosimilar, una columna por mancha."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(todos)
    fig, axs = plt.subplots(2, n, figsize=(3.3 * n, 6), squeeze=False)
    for j, (spot, mp) in enumerate(todos.items()):
        f = mp['perfiles'][1]
        r = f['r']
        a = axs[0, j]
        a.errorbar(r, f['Bz'], f['sBz'], fmt='o', ms=3, color='#2a6fdb', elinewidth=0.6)
        rr = np.linspace(0, r.max(), 200)
        a.plot(rr, f['B0'] * np.exp(-(rr / f['R']) ** 2), color='#333333', lw=1.2)
        a.axvline(f['r_umbra'], color='#aaaaaa', ls=':', lw=1)
        a.set_title(spot.replace('H1', 'NOAA 1').replace('_', ', barrido '), fontsize=9)
        a.set_xlabel('r [Mm]')
        if j == 0:
            a.set_ylabel('|B_z| [G], log τ = −0.8')
        b = axs[1, j]
        ok = f['r'] <= f['r_umbra']
        b.plot(r[ok], f['Br'][ok] / f['Bz'][ok], 'o', ms=3, color='#e07a1f')
        b.plot(rr[rr <= f['r_umbra']], rr[rr <= f['r_umbra']] / (2 * f['L_inc']), color='#333333', lw=1.2)
        b.set_xlabel('r [Mm]')
        b.text(0.04, 0.92, f"L = {f['L_inc']:.2f} Mm", transform=b.transAxes, fontsize=9)
        a.text(0.45, 0.85, f"B0 = {f['B0']:.0f} G\nR = {f['R']:.2f} Mm", transform=a.transAxes, fontsize=9)
        if j == 0:
            b.set_ylabel('tan γ = B_r/B_z (umbra)')
        for ax in (a, b):
            for s_ in ('top', 'right'):
                ax.spines[s_].set_visible(False)
    fig.tight_layout()
    fig.savefig(ruta, dpi=130)
    plt.close(fig)


def figura_zw(comp, ruta):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    filas = [('HMI (proyecto principal)', 'HMI_Z_presion', 'HMI_Z_n1'),
             ('Hinode, nodo log τ = 0', 'Hinode0_Z_presion', 'Hinode0_Z_n1'),
             ('Hinode, nodo log τ = −0.8', 'Hinodem08_Z_presion', 'Hinodem08_Z_n1'),
             ('Löptien 2020 (recta en B_av)', 'z_press_Loptien_recta', 'z_div_Loptien_recta')]
    azul, naranja = '#2a6fdb', '#e07a1f'
    fig, axs = plt.subplots(1, len(comp), figsize=(3.6 * len(comp), 3.6), sharex=True, sharey=True)
    axs = np.atleast_1d(axs)
    for a, (_, c) in zip(axs, comp.iterrows()):
        for k, (et, cp, cd) in enumerate(filas):
            if cp not in c or not np.isfinite(c.get(cp, np.nan)):
                continue
            y = len(filas) - 1 - k
            a.plot([c[cp], c[cd]], [y, y], color='#c8c8c8', lw=2, zorder=1)
            a.plot(c[cp], y, 'o', ms=8, color=azul, mec='white', mew=1.5, zorder=2)
            a.plot(c[cd], y, 'o', ms=8, color=naranja, mec='white', mew=1.5, zorder=2)
        a.set_yticks(range(len(filas)))
        a.set_yticklabels([f[0] for f in filas][::-1], fontsize=8)
        a.set_title(c['id'].replace('_', ', barrido ').replace('H1', 'NOAA 1'), fontsize=9)
        a.set_xlabel('Z_W [km]')
        a.grid(axis='x', color='#eeeeee')
        for s_ in ('top', 'right'):
            a.spines[s_].set_visible(False)
    axs[0].plot([], [], 'o', color=azul, label='presión sola')
    axs[0].plot([], [], 'o', color=naranja, label='presión + curvatura (n = −1)')
    fig.legend(loc='lower center', ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(ruta, dpi=150)
    plt.close(fig)


# ── todo junto ──────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--datos', default=str(RAIZ / 'data' / 'hinode_modest'))
    args = ap.parse_args()
    datos = pathlib.Path(args.datos)
    SALIDA.mkdir(parents=True, exist_ok=True)
    FIGURAS.mkdir(parents=True, exist_ok=True)

    cache, evaluacion, posiciones = {}, [], {}
    for carpeta in sorted({m['carpeta'] for m in MANCHAS.values()}):
        if (datos / carpeta / 'inverted_atmos.fits').exists():
            cache[carpeta] = leer(datos / carpeta)
        else:
            print(f'{carpeta}: falta inverted_atmos.fits')

    # 1) evaluación de cada mancha en su campo y lado-centro
    for spot, m in MANCHAS.items():
        if m['carpeta'] not in cache:
            continue
        h0 = cache[m['carpeta']]
        h, col0 = recortar(h0, m['mitad'])
        ic, jc = centro_px(h['cont'])
        ev = evaluar_campo(h['cont'], ic, jc, nx_total=h0['cont'].shape[1], col0=col0)
        a0, amp = lado_centro(h['cont'], h['gamma'][1], h['B'][1], ic, jc)
        ver, motivo = veredicto(ev)
        evaluacion.append(dict(id=spot, carpeta=m['carpeta'], noaa=m['noaa'], hinode4d=h0['hinode4d'],
                               t_mid=h0['t_mid'], theta_inversion=h0['theta'], ic_px=ic + col0, jc_px=jc,
                               lado_centro_deg=a0, amplitud_asimetria=amp,
                               lado_centro_xcen_deg=float(np.degrees(np.arctan2(-h0['ycen'], -h0['xcen']))),
                               **ev, veredicto=ver, motivo=motivo))
    ev = pd.DataFrame(evaluacion)

    # 2) posición de cada mancha
    for carpeta in ('H20110506_0139', 'H20110506_0140'):
        g = ev[ev.carpeta == carpeta]
        if g.empty:
            continue
        h0 = cache[carpeta]
        ny, nx = h0['cont'].shape
        offs = [((r.ic_px - (nx - 1) / 2) * XS, (r.jc_px - (ny - 1) / 2) * YS) for r in g.itertuples()]
        psi, rms = angulo_campo(h0['theta'], offs, g.lado_centro_deg.to_numpy())
        Xc0, Yc0 = _desde_r_y_angulo(h0['theta'], psi)
        for r, (dx, dy) in zip(g.itertuples(), offs):
            posiciones[r.id] = (Xc0 + dx, Yc0 + dy, f'campo: ψ = {np.degrees(psi):.1f}°, rms {rms:.1f}°')
    for spot in ('H11692_0412', 'H11309_0215'):
        if spot in ev.id.values:
            h0 = cache[MANCHAS[spot]['carpeta']]
            ang = np.arctan2(h0['ycen'], h0['xcen'])
            posiciones[spot] = (*_desde_r_y_angulo(h0['theta'], ang), 'θ + dirección XCEN/YCEN')
    if 'H11692_0411' in ev.id.values and 'H11692_0412' in posiciones:
        h11, h12 = cache['H11692_0411'], cache['H11692_0412']
        X12, Y12, _ = posiciones['H11692_0412']
        posiciones['H11692_0411'] = (*posicion_lat_0412(h11['theta'], h11['t_mid'], (X12, Y12, h12['t_mid'])),
                                     'θ + latitud de 0412')
    ev['Xc'] = ev.id.map(lambda s: posiciones.get(s, (np.nan,) * 3)[0])
    ev['Yc'] = ev.id.map(lambda s: posiciones.get(s, (np.nan,) * 3)[1])
    ev['posicion'] = ev.id.map(lambda s: posiciones.get(s, (None, None, ''))[2])
    ev['lado_centro_geom_deg'] = np.degrees(np.arctan2(-ev.Yc, -ev.Xc))
    ev.to_csv(SALIDA / 'evaluacion_manchas.csv', index=False)

    # figura de los campos de 2011-05-06
    for carpeta, et in (('H20110506_0139', '0139, 2011-05-06 03:00–03:46 UT'),
                        ('H20110506_0140', '0140, 2011-05-06 09:01–09:44 UT')):
        g = ev[ev.carpeta == carpeta]
        if g.empty:
            continue
        evs = [('oeste (11203)' if r.id.startswith('H') else 'este', r._asdict(), r.ic_px, r.jc_px)
               for r in g.itertuples()]
        figura_campo(cache[carpeta], evs, FIGURAS / f'campo_{carpeta[-4:]}.png', f'Barrido {et}')

    # 3) ajuste en las manchas usables
    tabs, mapas = [], {}
    for r in ev.itertuples():
        if r.veredicto == 'no usable':
            print(f'{r.id}: no usable — {r.motivo}')
            continue
        h, _ = recortar(cache[r.carpeta], MANCHAS[r.id]['mitad'])
        t, mp = procesar(r.id, h, r.Xc, r.Yc)
        tabs.append(t)
        mapas[r.id] = mp
    tab = pd.concat(tabs, ignore_index=True)

    # 4) prueba de recorte: 0412 cortado al oeste como 11203 (misma fracción del disco)
    if 'H11692_0412' in mapas and 'H11203_0139' in ev.id.values:
        e39 = ev[ev.id == 'H11203_0139'].iloc[0]
        d_rel = e39.dist_oeste / e39.r_penumbra_arcsec             # borde / radio penumbra
        f12 = tab[(tab.id == 'H11692_0412') & (tab.variante == 'local')].iloc[1]
        corte_km = d_rel * f12.r_penumbra * 1000.0
        t, _ = procesar('H11692_0412_recortada', recortar(cache['H11692_0412'], None)[0],
                        *posiciones['H11692_0412'][:2], cortar_oeste_km=corte_km)
        tab = pd.concat([tab, t[t.variante == 'local']], ignore_index=True)

    zw, grad = profundidad_y_gradiente(tab)
    tab.to_csv(SALIDA / 'ajustes.csv', index=False)
    zw.to_csv(SALIDA / 'depresion_wilson.csv', index=False)
    grad.to_csv(SALIDA / 'variacion_L_con_altura.csv', index=False)
    comp = comparar(tab[~tab.id.str.endswith('recortada')], zw)
    comp.to_csv(SALIDA / 'comparacion_hmi_loptien.csv', index=False)
    figura_zw(comp, FIGURAS / 'depresion_wilson.png')
    figura_perfiles(mapas, FIGURAS / 'perfiles_autosimilar.png')

    pd.set_option('display.width', 250)
    print(ev.drop(columns=['motivo']).round(2).to_string())
    print(tab.round(3).to_string())
    print(zw.round(3).to_string())
    print(grad.round(4).to_string())
    print(comp.round(1).T.to_string())


if __name__ == '__main__':
    main()

"""Inversiones MODEST (Hinode SOT/SP, SPINOR-2D): lectura, alineación con HMI, marco local.

Cada barrido vive en `config.HINODE_DIR/<inv>/`:

* `inverted_atmos.fits`: 23 planos (ny, nx). 1-2 LTTOP/LTINC (malla en log τ), 3-5 los
  nodos (−2, −0.8, 0), 6-8 T, 9-11 B, 12-14 γ, 15-17 φ, 18-20 v_LOS, 21 vmic, 22 θ,
  23 χ². Cada terna va del nodo de arriba (−2) al de abajo (0). φ ∈ [−90°, 90°]: la
  ambigüedad de 180° NO está resuelta.
* `continuum.fits`: continuo normalizado al Sol tranquilo.
* `hinode4d.<fecha>_<HHMM-HHMM>.4d.fits`: perfiles de nivel 1; de aquí salen el intervalo
  real del barrido (nombre) y la escala de píxel (XSCALE, YSCALE).

Pasos (`preparar`):

1. `coalinear`: continuo de Hinode suavizado a ~1" contra el continuo de HMI, primero con
   emparejamiento de plantilla (las 4 orientaciones posibles del barrido) y luego subpíxel.
   El apuntado del header no sirve: el cubo es un recorte del barrido original.
2. `a_local`: (B, γ, φ) del marco de la visual → (Bx, By, Bz) local (oeste, norte, arriba)
   con la posición heliográfica de cada píxel. La convención de φ se elige con los datos
   (`elegir_convencion`): la que mejor coincide con SHARP en la penumbra.
3. `desambiguar`: en el nodo −0.8, entre φ y φ+180° se queda con el vector más parecido a
   SHARP; los nodos −2 y 0 eligen el más parecido al −0.8 del mismo píxel (Löptien 2018).
4. `remapear`: todo a una malla cartesiana tangente a la superficie [km], para que las
   derivadas horizontales sean sobre el Sol y no sobre el plano del cielo. Se ignora el
   paralaje de altura (z_rel tanθ ≲ 120 km ≈ 0.5 px).
"""

from __future__ import annotations

import glob
import pathlib
import re

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from astropy.io import fits
from scipy import ndimage as ndi
from scipy.optimize import minimize

from . import config

R_SOL_KM = 695700.0
NODOS = np.array([-2.0, -0.8, 0.0])


# ── lectura ─────────────────────────────────────────────────────────────────

def cargar(inv):
    """dict con T, B, gamma, phi, v (3, ny, nx), vmic, theta, chi2, cont, escalas y tiempos."""
    d = pathlib.Path(config.HINODE_DIR) / str(inv)
    a = fits.getdata(d / 'inverted_atmos.fits').astype(float)
    f4 = glob.glob(str(d / 'hinode4d.*.4d.fits'))[0]
    h = fits.getheader(f4, 0)
    m = re.search(r'hinode4d\.(\d{8})_(\d{4})-(\d{4})', f4)
    dia = pd.Timestamp(m.group(1))
    t0 = dia + pd.Timedelta(hours=int(m.group(2)[:2]), minutes=int(m.group(2)[2:]))
    t1 = dia + pd.Timedelta(hours=int(m.group(3)[:2]), minutes=int(m.group(3)[2:]))
    return dict(inv=str(inv), T=a[5:8], B=a[8:11], gamma=a[11:14], phi=a[14:17], v=a[17:20],
                vmic=a[20], theta=float(np.nanmedian(a[21])), chi2=a[22],
                cont=fits.getdata(d / 'continuum.fits', 0).astype(float),
                xs=float(h['XSCALE']), ys=float(h['YSCALE']), t0=t0, t1=t1,
                t_mid=t0 + (t1 - t0) / 2, xcen=float(h['XCEN']), ycen=float(h['YCEN']))


# ── alineación con HMI ─────────────────────────────────────────────────────

def _orientar(img, k):
    """k = 0..3: identidad, voltear x, voltear y, ambas."""
    return img[:, ::-1] if k == 1 else img[::-1, :] if k == 2 else img[::-1, ::-1] if k == 3 else img


def _afin_hmi(hmi_map):
    """(a, b, c, d): px = a + b X, py = c + d Y para un mapa HPC con el norte arriba."""
    p = hmi_map.world_to_pixel(SkyCoord([0, 100] * u.arcsec, [0, 100] * u.arcsec,
                                        frame=hmi_map.coordinate_frame))
    px, py = np.asarray(p.x.value), np.asarray(p.y.value)
    b, d = (px[1] - px[0]) / 100, (py[1] - py[0]) / 100
    return px[0], b, py[0], d


def coalinear(h, hmi_map, sigma_hmi=0.9):
    """Ubica el barrido en el mapa de continuo de HMI.

    Returns
    -------
    dict con x0, y0 (HPC ["] del píxel [0, 0] de Hinode), orientación k, sx, sy (signo
    de cada eje: X = x0 + sx i xs) y la correlación final.
    """
    from skimage.feature import match_template

    hmi = np.nan_to_num(np.asarray(hmi_map.data, dtype=float))
    hmi = hmi / np.median(hmi[hmi > 0])
    esc = float(hmi_map.scale.axis1.to_value(u.arcsec / u.pix))
    a, b, c, d = _afin_hmi(hmi_map)

    cont = np.nan_to_num(h['cont'], nan=1.0)
    suave = ndi.gaussian_filter(cont, (sigma_hmi / h['ys'], sigma_hmi / h['xs']))
    tmpl = ndi.zoom(suave, (h['ys'] / esc, h['xs'] / esc), order=1)

    mejor = None
    for k in range(4):
        t = _orientar(tmpl, k)
        cc = match_template(hmi, t)
        j, i = np.unravel_index(np.argmax(cc), cc.shape)
        if mejor is None or cc[j, i] > mejor[0]:
            mejor = (cc[j, i], k, i, j)
    _, k, i, j = mejor
    sx = -1 if k in (1, 3) else 1
    sy = -1 if k in (2, 3) else 1
    ny, nx = cont.shape
    # Esquina del template (en píxeles HMI) → HPC del píxel de Hinode [0, 0].
    X_borde = (i - a) / b
    Y_borde = (j - c) / d
    ancho_x, ancho_y = (nx - 1) * h['xs'], (ny - 1) * h['ys']
    x0 = X_borde if sx > 0 else X_borde + ancho_x
    y0 = Y_borde if sy > 0 else Y_borde + ancho_y

    jj, ii = np.mgrid[0:ny:2, 0:nx:2]
    obs = suave[::2, ::2].ravel()
    obs = (obs - obs.mean()) / obs.std()

    def menos_corr(p):
        X = p[0] + sx * ii * h['xs']
        Y = p[1] + sy * jj * h['ys']
        m = ndi.map_coordinates(hmi, [c + d * Y.ravel(), a + b * X.ravel()], order=1)
        m = (m - m.mean()) / (m.std() + 1e-12)
        return -np.mean(m * obs)

    r = minimize(menos_corr, [x0, y0], method='Nelder-Mead',
                 options=dict(xatol=0.02, fatol=1e-6, initial_simplex=[[x0, y0], [x0 + 1, y0], [x0, y0 + 1]]))
    return dict(x0=float(r.x[0]), y0=float(r.x[1]), k=k, sx=sx, sy=sy, corr=float(-r.fun))


def coordenadas(h, al):
    """X, Y helioproyectivas ["] de cada píxel de Hinode."""
    ny, nx = h['cont'].shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    return al['x0'] + al['sx'] * ii * h['xs'], al['y0'] + al['sy'] * jj * h['ys']


# ── marco local ─────────────────────────────────────────────────────────────

def heliograficas(X, Y, t):
    """(lon, lat) Stonyhurst [rad] y B0 [rad] para coordenadas HPC vistas desde la Tierra."""
    from sunpy.coordinates import frames, sun

    hpc = SkyCoord(X * u.arcsec, Y * u.arcsec, frame=frames.Helioprojective(observer='earth', obstime=t))
    hgs = hpc.transform_to(frames.HeliographicStonyhurst(obstime=t))
    return hgs.lon.to_value(u.rad), hgs.lat.to_value(u.rad), sun.B0(t).to_value(u.rad)


def a_local(B, gamma, phi, lon, lat, B0, signo=1, desfase=0.0):
    """(Bx oeste, By norte, Bz arriba) desde (B, γ, φ) del marco de la visual.

    Ejes del cielo en coordenadas Stonyhurst cartesianas (x hacia el observador en el
    ecuador, z al polo norte): visual o = (cos B0, 0, sin B0), oeste w = (0, 1, 0),
    norte n = (−sin B0, 0, cos B0). γ se mide desde la visual (γ < 90°: hacia el
    observador) y φ en el plano del cielo, φ_cielo = signo·φ + desfase desde el oeste
    (+x de la imagen).
    """
    g = np.radians(gamma)
    p = np.radians(signo * np.asarray(phi) + desfase)
    Bl, Bt = B * np.cos(g), B * np.sin(g)
    bw, bn = Bt * np.cos(p), Bt * np.sin(p)
    sB, cB = np.sin(B0), np.cos(B0)
    vx = Bl * cB - bn * sB
    vy = bw
    vz = Bl * sB + bn * cB
    sl, cl, sf, cf = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    Bx = -sf * vx + cf * vy
    By = -sl * cf * vx - sl * sf * vy + cl * vz
    Bz = cl * cf * vx + cl * sf * vy + sl * vz
    return Bx, By, Bz


def sharp_en(X, Y, t, sharp):
    """SHARP (Bx, By, Bz) interpolado en las posiciones HPC (X, Y). `sharp`: dict de Maps."""
    from sunpy.coordinates import frames

    m = sharp['Br']
    hpc = SkyCoord(X.ravel() * u.arcsec, Y.ravel() * u.arcsec,
                   frame=frames.Helioprojective(observer='earth', obstime=t))
    p = m.world_to_pixel(hpc.transform_to(m.coordinate_frame))
    idx = [np.asarray(p.y.value), np.asarray(p.x.value)]
    out = []
    for seg, s in (('Bp', 1), ('Bt', -1), ('Br', 1)):
        out.append(s * ndi.map_coordinates(np.nan_to_num(np.asarray(sharp[seg].data, float)), idx,
                                           order=1, cval=np.nan).reshape(X.shape))
    return tuple(out)


def elegir_convencion(h, lon, lat, B0, ref, mascara, nodo=1):
    """Prueba las convenciones de φ y devuelve la de menor ángulo con SHARP en `mascara`.

    Para cada convención se resuelve la ambigüedad píxel a píxel (contra `ref`) y se mide
    la mediana del ángulo entre los campos horizontales. Con la convención correcta es
    pequeño (~10-20°); con una equivocada, ~45°.
    """
    filas = []
    for signo in (1, -1):
        for desfase in (0.0, 90.0):
            bx, by, bz = desambiguar_nodo(h, lon, lat, B0, ref, nodo, signo, desfase)
            ang = np.degrees(np.abs(np.angle((bx + 1j * by) * np.conj(ref[0] + 1j * ref[1]))))
            filas.append(dict(signo=signo, desfase=desfase, angulo_mediano=float(np.nanmedian(ang[mascara]))))
    tabla = pd.DataFrame(filas).sort_values('angulo_mediano').reset_index(drop=True)
    return tabla


def desambiguar_nodo(h, lon, lat, B0, ref, nodo, signo, desfase):
    """Vector local de un nodo con la ambigüedad resuelta contra `ref` = (Bx, By, Bz)."""
    a = a_local(h['B'][nodo], h['gamma'][nodo], h['phi'][nodo], lon, lat, B0, signo, desfase)
    b = a_local(h['B'][nodo], h['gamma'][nodo], h['phi'][nodo] + 180.0, lon, lat, B0, signo, desfase)
    pa = sum(x * y for x, y in zip(a, ref))
    pb = sum(x * y for x, y in zip(b, ref))
    usa_a = ~(pb > pa)
    return tuple(np.where(usa_a, x, y) for x, y in zip(a, b))


def desambiguar(h, lon, lat, B0, ref, signo, desfase):
    """(Bx, By, Bz) de los 3 nodos, (3, ny, nx). −0.8 contra SHARP, los demás contra −0.8."""
    medio = desambiguar_nodo(h, lon, lat, B0, ref, 1, signo, desfase)
    arriba = desambiguar_nodo(h, lon, lat, B0, medio, 0, signo, desfase)
    abajo = desambiguar_nodo(h, lon, lat, B0, medio, 2, signo, desfase)
    return tuple(np.stack([u_, m_, d_]) for u_, m_, d_ in zip(arriba, medio, abajo))


# ── malla local ─────────────────────────────────────────────────────────────

def remapear(campos, X, Y, al, h, t, lon0, lat0, dx_km=200.0):
    """Lleva mapas en la malla de Hinode a una malla cartesiana tangente en (lon0, lat0).

    `campos`: dict nombre → array (..., ny, nx). Devuelve (dict remapeado, x_km, y_km).
    """
    from sunpy.coordinates import frames

    # Extensión: proyectar las esquinas del barrido al plano tangente.
    lon, lat, _ = heliograficas(X, Y, t)
    xt = R_SOL_KM * np.cos(lat) * np.sin(lon - lon0)
    yt = R_SOL_KM * (np.sin(lat) * np.cos(lat0) - np.cos(lat) * np.sin(lat0) * np.cos(lon - lon0))
    xg = np.arange(np.nanmin(xt), np.nanmax(xt), dx_km)
    yg = np.arange(np.nanmin(yt), np.nanmax(yt), dx_km)
    XG, YG = np.meshgrid(xg, yg)
    # Inversa de la proyección ortográfica tangente.
    rho = np.hypot(XG, YG) / R_SOL_KM
    cc = np.sqrt(np.clip(1 - rho ** 2, 0, 1))
    lat_g = np.arcsin(cc * np.sin(lat0) + YG / R_SOL_KM * np.cos(lat0))
    lon_g = lon0 + np.arctan2(XG / R_SOL_KM, cc * np.cos(lat0) - YG / R_SOL_KM * np.sin(lat0))
    hgs = SkyCoord(lon_g * u.rad, lat_g * u.rad, frame=frames.HeliographicStonyhurst(obstime=t))
    hpc = hgs.transform_to(frames.Helioprojective(observer='earth', obstime=t))
    Xg = hpc.Tx.to_value(u.arcsec)
    Yg = hpc.Ty.to_value(u.arcsec)
    ii = (Xg - al['x0']) / (al['sx'] * h['xs'])
    jj = (Yg - al['y0']) / (al['sy'] * h['ys'])
    ny, nx = X.shape
    fuera = (ii < 0) | (ii > nx - 1) | (jj < 0) | (jj > ny - 1)
    out = {}
    for k, v in campos.items():
        v = np.asarray(v, dtype=float)
        planos = v.reshape((-1, ny, nx))
        r = np.stack([ndi.map_coordinates(p, [jj, ii], order=1, cval=np.nan) for p in planos])
        r[:, fuera] = np.nan
        out[k] = r.reshape(v.shape[:-2] + XG.shape)
    return out, xg, yg


# ── todo junto ──────────────────────────────────────────────────────────────

def _frame_hmi_cercano(raw_dir, producto, t):
    from .utilities import parse_frame_timestamp

    fs = sorted(glob.glob(str(pathlib.Path(raw_dir) / producto / '*.fits')))
    ts = [parse_frame_timestamp(f) for f in fs]
    i = int(np.argmin([abs((x - t.to_pydatetime()).total_seconds()) for x in ts]))
    return fs[i], ts[i]


def mascaras(cont, Bmod, dx_km, qs_dist_km=7000.0, qs_min_frac=0.05, sigma_pen_km=1100.0):
    """Umbra (I < 0.5), penumbra (I suavizado < 0.9, Löptien 2020) y Sol tranquilo de referencia.

    El Sol tranquilo es lo que queda a ≥ `qs_dist_km` del borde de la penumbra (Löptien
    2018), sin campo fuerte (|B| < 500 G). Si eso es menos del `qs_min_frac` del campo de
    visión, se baja la distancia de a 1 Mm. Devuelve también la distancia usada.
    """
    valido = np.isfinite(cont)
    c = np.where(valido, cont, 1.0)
    umbra = (c < 0.5) & valido
    suave = ndi.gaussian_filter(c, sigma_pen_km / dx_km)
    mancha = suave < 0.9
    lab, n = ndi.label(mancha)
    if n:
        tam = ndi.sum(mancha, lab, range(1, n + 1))
        mancha = lab == (1 + int(np.argmax(tam)))
    penumbra = mancha & ~umbra & valido
    dist = ndi.distance_transform_edt(~mancha) * dx_km
    d = qs_dist_km
    while True:
        qs = (dist >= d) & valido & (np.nan_to_num(Bmod) < 500)
        if qs.mean() >= qs_min_frac or d <= 1000:
            break
        d -= 1000.0
    return umbra & mancha, penumbra, qs, d


def preparar(spot, dx_km=200.0, verbose=True):
    """Barrido MODEST listo para `loptien.ajustar`. Devuelve un dict (y no escribe nada)."""
    import sunpy.map

    from . import zrel

    h = cargar(spot['inv'])
    raw = config.RAW_DIR / spot['raw_id']
    f_ic, t_hmi = _frame_hmi_cercano(raw, 'continuum', h['t_mid'])
    al = coalinear(h, sunpy.map.Map(f_ic))
    X, Y = coordenadas(h, al)
    tm = h['t_mid'].isoformat()
    lon, lat, B0 = heliograficas(X, Y, tm)

    sello = t_hmi.strftime('%Y%m%d_%H%M%S')
    sh = {s: sunpy.map.Map(glob.glob(str(raw / 'sharp' / f'*{sello}_TAI.{s}.fits'))[0]) for s in ('Bp', 'Bt', 'Br')}
    ref = sharp_en(X, Y, tm, sh)
    pen0 = (h['cont'] > 0.6) & (h['cont'] < 0.85) & (h['B'][1] > 800)
    conv = elegir_convencion(h, lon, lat, B0, ref, pen0)
    signo, desfase = int(conv.loc[0, 'signo']), float(conv.loc[0, 'desfase'])
    Bx, By, Bz = desambiguar(h, lon, lat, B0, ref, signo, desfase)
    zr = zrel.z_rel_nodos(h['T'])

    umb = h['cont'] < 0.5
    jc, ic = ndi.center_of_mass(umb)
    lon0 = float(ndi.map_coordinates(lon, [[jc], [ic]], order=1)[0])
    lat0 = float(ndi.map_coordinates(lat, [[jc], [ic]], order=1)[0])
    campos = dict(Bx=Bx, By=By, Bz=Bz, z_rel=zr, T=h['T'], cont=h['cont'], Bmod=h['B'],
                  Bx_sharp=ref[0], By_sharp=ref[1], Bz_sharp=ref[2])
    g, xg, yg = remapear(campos, X, Y, al, h, tm, lon0, lat0, dx_km)
    umbra, penumbra, qs, d_qs = mascaras(g['cont'], g['Bmod'][1], dx_km)
    out = dict(g, x_km=xg, y_km=yg, dx_km=dx_km, umbra=umbra, penumbra=penumbra, qs=qs, qs_dist_km=d_qs,
               lon0=lon0, lat0=lat0, mu=float(np.cos(np.radians(h['theta']))), t0=str(h['t0']),
               t1=str(h['t1']), hmi=sello, x0=al['x0'], y0=al['y0'], corr_alineacion=al['corr'],
               signo_phi=signo, desfase_phi=desfase, angulo_sharp=float(conv.loc[0, 'angulo_mediano']),
               angulo_sharp_2=float(conv.loc[1, 'angulo_mediano']))
    if verbose:
        print(f"{spot['id']}: HMI {sello}, corr {al['corr']:.3f}, φ signo {signo} desfase {desfase:.0f} "
              f"(ángulo con SHARP {out['angulo_sharp']:.1f}° vs {out['angulo_sharp_2']:.1f}°), "
              f"malla {len(yg)}×{len(xg)}, QS a ≥ {d_qs / 1000:.0f} Mm ({qs.mean():.0%} del FOV)")
    return out

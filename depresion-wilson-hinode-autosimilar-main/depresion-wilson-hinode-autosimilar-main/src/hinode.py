"""Inversiones MODEST (Hinode SOT/SP, SPINOR-2D): marco local, remapeo y máscaras.

Recorte de `src/hinode.py` del proyecto Electrodinamica-Depresion-de-Wilson: solo lo
que usa el ajuste directo sin HMI (no hay coalineado con HMI ni desambiguación con SHARP).

`inverted_atmos.fits`: 23 planos (ny, nx). 1-2 LTTOP/LTINC, 3-5 los nodos (−2, −0.8, 0),
6-8 T, 9-11 B, 12-14 γ, 15-17 φ, 18-20 v_LOS, 21 vmic, 22 θ, 23 χ². Cada terna va del
nodo de arriba (−2) al de abajo (0). φ ∈ [−90°, 90°]: la ambigüedad de 180° NO está resuelta.
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
from astropy.coordinates import SkyCoord
from scipy import ndimage as ndi

R_SOL_KM = 695700.0
NODOS = np.array([-2.0, -0.8, 0.0])


def coordenadas(h, al):
    """X, Y helioproyectivas ["] de cada píxel de Hinode."""
    ny, nx = h['cont'].shape
    jj, ii = np.mgrid[0:ny, 0:nx]
    return al['x0'] + al['sx'] * ii * h['xs'], al['y0'] + al['sy'] * jj * h['ys']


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

# Inversiones MODEST para el ajuste directo (no se suben a GitHub)

`analisis_s5s6/hinode_directo.py` espera una carpeta por barrido:

```
data/hinode_modest/
├── H11692_0412/
│   ├── inverted_atmos.fits                 # 23 planos, OBINP hinode4d.20130314_2100-2135
│   ├── continuum.fits
│   ├── inverted_obs.1.fits                 # opcional aquí (sí hay continuum.fits)
│   └── hinode4d.20130314_2100-2135.4d.fits # opcional (de aquí salen XCEN/YCEN, ya copiados en el script)
└── H11692_0411/
    ├── inverted_atmos.fits                 # OBINP hinode4d.20130314_1201-1236, θ = 22.75°
    └── inverted_obs.1.fits                 # (166, 263, 4, 111): de aquí sale el continuo
```

Cómo reconocer cada archivo (los nombres que llegan se repiten): el header de
`inverted_atmos.fits` trae `OBINP` con la fecha y hora del barrido; los demás se
identifican por la forma del arreglo: 0412 es 165×224 píxeles, 0411 es 166×263, 215
es 157×164 y 0139/0140 (11203, descartada) 214×685. Para 215 (NOAA 11309) no hay
`inverted_atmos.fits`, solo perfiles (`inverted_profs.1.fits`) y el cubo de nivel 1.

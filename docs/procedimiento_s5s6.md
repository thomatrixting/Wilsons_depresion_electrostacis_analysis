# S5 y S6 con Hinode: datos, propuesta de trabajo y procedimiento

## 1. Qué datos hay

### Incluidos en esta carpeta (listos para usar)

| Archivo | Qué tiene | Para qué sirve |
|---|---|---|
| `resultados/hinode/resumen.csv` | Una fila por barrido (3): alineación con HMI, $B_z$ de Hinode por nodo y de SHARP, $G_{div}$ y $G_{inv}$ en $r<3$ Mm, $z_{rel}$ de los nodos, ajuste de HMI ($B_0$, $R$, $L_{inc}$, $L_{div}$), $Z_W$ de HMI, asimetría limbo/centro, rango de $z_{div}$ de Löptien | Punto de partida de S5 y S6 |
| `resultados/hinode/perfiles_<id>.csv` | Anillos de 0.5 Mm hasta ~15 Mm: $G_{div}$ y $G_{inv}$ por nodo, $B_z$ por nodo y SHARP, $z_{rel}$, $\partial_zB_r$, pendiente requerida | S6: $G(z)$ por radio; diagnóstico de $C$ |
| `resultados/hinode/series/ajuste_<id>.csv` | Ajuste de HMI frame a frame (8–9 frames de 12 min) | Barras de error de $B_0$, $R$, $L$ |
| `resultados/hinode/loptien_ajustes.csv` | Ajustes del método de Löptien con $K=2,3,4$ y nodos | Muestra que $z_{div}$ no es física con estos datos |
| `resultados/modelo_zw_nivel2.csv` | Las 10 ventanas de HMI (5 de Löptien, 5 del catálogo) con $z_{press}$, $z_{div}$ y el $n$ calibrado | Comparar con el $n$ de Löptien |
| `docs/figuras/hinode_*.png` | 7 figuras de la comparación Hinode–HMI | Informe |
| `data/hmi/descarga_hmi_estado.csv` | Estado de la descarga de HMI de los 3 barridos: Ic, M, V (8–10 frames) y SHARP (64–80 archivos), todo `ok` | Prueba de que los recortes existen en la máquina que los bajó |

Los 3 barridos:

| Barrido | NOAA | Fecha y hora (UT) | $\mu$ | Frames HMI |
|---|---|---|---|---|
| H11692_0411 | 11692 | 2013-03-14 12:01–12:36 | 0.92 | 8 |
| H11692_0412 | 11692 | 2013-03-14 21:00–21:35 | 0.94 | 8 |
| H11309_0215 | 11309 | 2011-10-07 02:31–03:18 | 0.93 | 9 |

### No incluidos (hay que conseguirlos para rehacer todo desde cero)

Estado al 2026-12-07: de la carpeta `descarga_gwdg` solo llegó la parte 3 de la descarga (`descarga_gwdg-...-1-003.zip`), con `139/`, `140/` (NOAA 11203, descartada) y `215/inverted_profs.1.fits`. Con este último se hizo la revisión del barrido 215 (paso A.5). Después llegaron las inversiones de 411 y 412 (ver `data/hinode_modest/LEEME.md`). La carpeta 215 recibida no trae `inverted_atmos.fits`: la inversión de ese barrido no está disponible en los datos recibidos.

| Dato | Dónde va | Tamaño aprox. | Cómo se obtiene |
|---|---|---|---|
| Inversiones MODEST (`hinode4d.*`, carpetas `411`, `412`, `215`) | `data/raw/hinode/descarga_gwdg/` | varios GB | Catálogo MODEST (Castellanos Durán et al. 2024); en el proyecto original se bajaron del servidor GWDG |
| Recortes HMI (Ic, M, V) y SHARP CEA de cada barrido ± 30 min | `data/raw/` | ~1–2 GB | `scripts/hinode/descargar_hmi.py` (pide correo registrado en JSOC) |

### Límites de los datos

- **Ningún barrido es de las fechas de Löptien**, así que no hay $z_{div}$ medido para validar. S6 se replantea abajo.
- Los barridos son *fast map* (0.3″); Löptien usó modo normal (0.16″).
- La diferencia de $B_z$ entre nodos de la inversión no cumple $\nabla\cdot\mathbf B=0$ (`hinode.md` §6). Lo confiable es la divergencia horizontal en cada nodo.

## 2. Propuesta de trabajo

**Pregunta de S5 con Hinode.** ¿Cuánto vale $Z_W$ en estas tres manchas y cuánto aporta cada parte del tensor de Maxwell, según cómo caiga el campo con la altura?

**Pregunta de S6 con Hinode.** La calibración con Löptien pide $n\approx-0.24$ ($L'\approx-4.2$), que no es físico. ¿Lo confirman o lo descartan las mediciones de Hinode en tres alturas? En lugar de **calibrar** $n$, se **mide** $L'=1/n$ con $L'=-1-L\,d\ln G/dz$ (`teoria_s5s6.md` §4).

| Paso | Qué se hace | Salida | Estado |
|---|---|---|---|
| S5.1 | Descomposición con $B_0$, $R$, $L$ de HMI: presión (nivel 1 y 2), atmósfera, curvatura con $n=-1,-2,\infty$ | `s5_descomposicion.csv`, `s5_descomposicion.png` | Hecho (preliminar) |
| S5.2 | $C$ integrada con $\partial_zB_r$ de la inversión, como contraste | `s5_C_directa.csv` | Hecho, sale no física |
| S5.3 | Barras de error de $Z_W$ con la dispersión entre frames (`series/`) | columna nueva | Por hacer |
| S6.1 | $G$ en 3 alturas, $d\ln G/dz$ con 3 radios × 3 pares de nodos, $L'$ y $n$ | `s6_n_hinode.csv`, `s6_G_vs_altura.png` | Hecho (preliminar) |
| S6.2 | Comparar el cambio medido de $G$ en 100 km con el que pide cada hipótesis | `s6_prediccion.csv` | Hecho (preliminar) |
| S6.3 | Ajuste de $G(r,z)$ con el modelo completo en todos los anillos de la umbra, en vez de promedios | — | Propuesto |
| S6.4 | Error de $G$ por nodo con bootstrap sobre píxeles (pide los datos crudos) | — | Propuesto, necesita MODEST |
| S4.1 | Revisión del barrido 215 con `inverted_profs`: máscaras, $B_{LOS}$ por centro de gravedad, ajuste de $B_0$ y $R$ | `revision_215.csv`, `revision_215.png` | Hecho |
| S4.2 | Ajuste de $B_0$, $R$, $L$ directamente en los mapas de Hinode | `analisis_s5s6/hinode_directo.py` | Hecho para 11692 (0411, 0412); 215: inversión no disponible en los datos recibidos |
| S6.6 | Comparación con las 24 observaciones de Löptien 2020 (tabla 1): curvas del modelo, curvatura y $L'$ requeridos | `comparacion_loptien.csv`, `comparacion_loptien.png` | Hecho |
| S6.5 | Discusión: ¿qué explica $z_{div}-z_{press}$? Penumbra, sesgo de $z_{div}$, superficies de $\tau$ | texto del informe | Por hacer |

### Resultados preliminares (corrida del 2026-12-06)

**S5.** Con los $B_0$, $R$, $L$ de HMI (nivel 2, umbra M):

| Barrido | $R/L$ | Presión sola [km] | $n=\infty$ [km] | $n=-1$ [km] | $n$ de Löptien [km] |
|---|---|---|---|---|---|
| H11692_0411 | 2.18 | 382 | 268 | 470 | 809 |
| H11692_0412 | 2.09 | 412 | 297 | 502 | 847 |
| H11309_0215 | 1.97 | 338 | 265 | 401 | 665 |

La atmósfera real (nivel 2 − nivel 1) suma ~180–205 km. La curvatura, según la clausura, va de −115 a +90 km con $n$ entre exponencial y lineal; el $n$ de Löptien sumaría 330–435 km.

**S6.** Cambio de $G$ en 100 km hacia arriba (rango intercuartil de 9 variantes) contra lo que pide cada hipótesis:

| Barrido | Medido | Exponencial | Lineal | Löptien |
|---|---|---|---|---|
| H11692_0411 | −6.5 a +8.2 % | −2.3 % | 0 % | +7.6 % |
| H11692_0412 | −12.4 a +10.1 % | −2.3 % | 0 % | +7.7 % |
| H11309_0215 | −15.6 a −4.4 % | −2.9 % | 0 % | +9.7 % |

- **11692 (0411, 0412): no se decide.** La dispersión entre variantes (~15–20 puntos) es mayor que la diferencia entre hipótesis (~10 puntos).
- **11309 (0215): 8 de las 9 variantes dan $G$ cayendo hacia arriba** (de −18 a +3 %), y ninguna llega al +9.7 % que pide Löptien. Eso descarta el $n$ de Löptien en esa mancha y favorece una caída exponencial o más rápida ($C<0$).
- Hay un patrón sistemático: entre $\log\tau=0$ y $-0.8$, $G$ suele crecer; entre $-0.8$ y $-2$, cae. Es decir, $G$ es máximo en el nodo $-0.8$, donde la línea es más sensible. Puede ser un efecto de la respuesta de las líneas y no del campo (`hinode.md` §9).
- $C$ integrada con $\partial_zB_r$ entre nodos da $-0.02$, $-0.86$ y $-2.16\,P_{mag}$: cambia de mancha a mancha tanto como el gradiente de la inversión, así que no sirve como medida.

**Conclusión provisional.** Con tres nodos, Hinode no fija $n$ en general, pero en una de tres manchas excluye el $n$ que haría falta para reproducir a Löptien con el modelo autosimilar. Refuerza la conclusión de `simulacion.md` §8: la curvatura de la umbra no explica $z_{div}-z_{press}$.

## 3. Procedimiento paso a paso

### A. Con lo que ya está en la carpeta (sin descargar nada, ~5 min)

1. **Instalar el entorno.**
   ```bash
   conda create -n sun-spots python=3.13
   conda activate sun-spots
   pip install -r requirements.txt
   ```
   (El proyecto original se probó con 3.14; aquí se probó con 3.13.)
2. **Verificar el código.**
   ```bash
   python tests/test_s5s6.py      # 2 pruebas del estimador de S6
   python tests/test_zrel.py      # 4 pruebas de z_rel (Saha, H2, Maltby)
   python tests/test_loptien.py   # 4 pruebas del método de Löptien sobre una mancha sintética
   ```
3. **Correr S5 y S6.**
   ```bash
   python analisis_s5s6/s5s6_hinode.py
   ```
   Imprime las tablas y escribe `resultados/s5s6/*.csv` y `docs/figuras/s5_descomposicion.png`, `s6_G_vs_altura.png`.
4. **Leer los resultados** con `teoria_s5s6.md` al lado. Las columnas clave:
   - `s5_descomposicion.csv`: `Z_presion_nivel1`, `Z_presion_nivel2`, `efecto_atmosfera`, `Z_nivel2[n=...]`, `dZ_curvatura[n=...]`.
   - `s6_n_hinode.csv`: una fila por variante (`r_max_Mm`, `nodos`), con `G_*`, `z_*_km`, `L_prima`, `n`.
   - `s6_prediccion.csv`: `L_prima_q25/mediana/q75`, `cambio_G_100km_*`, `Z_*`.
5. **Revisión del barrido 215** (si tienes `inverted_profs.1.fits` en `data/raw/hinode/descarga_gwdg/215/`):
   ```bash
   python analisis_s5s6/revision_215.py
   ```
   Escribe `resultados/s5s6/revision_215.csv` y `docs/figuras/revision_215.png`. El orden de los Stokes en ese archivo es I, V, Q, U (el script lo detecta).
6. **Comparación con Löptien 2020**: `python analisis_s5s6/comparacion_loptien.py` → `resultados/s5s6/comparacion_loptien*.csv` y `docs/figuras/comparacion_loptien.png`.
7. **Figura de S1**: `python analisis_s5s6/figura_s1_caja.py` → `docs/figuras/s1_caja.png`.
8. **Variar los supuestos** editando las constantes al inicio del script: `RADIOS`, `NODOS`, `N_LOPTIEN`. Para usar la umbra E o L, cambiar `at.Z_W_maltby(...)` por `at.Z_W_maltby(..., modelo='E')`.

### B. Rehacer todo desde los datos crudos (horas)

1. Registrar un correo en JSOC (<http://jsoc.stanford.edu/ajax/register_email.html>) y ponerlo en `NOTIFY_EMAIL` de `src/config.py`.
2. Copiar las inversiones MODEST a `data/raw/hinode/descarga_gwdg/<411|412|215>/`.
3. Correr en orden:
   ```bash
   python scripts/hinode/descargar_hmi.py     # HMI de cada barrido ± 30 min
   python scripts/hinode/pipeline_hmi.py      # limpieza → análisis → ajuste B0, R, L por frame
   python scripts/hinode/preparar_hinode.py   # MODEST → marco local, ambigüedad, z_rel
   python scripts/hinode/comparar.py          # regenera resultados/hinode/ y las figuras hinode_*
   python analisis_s5s6/s5s6_hinode.py        # S5 y S6
   ```
4. Con los datos crudos de HMI se pueden hacer S6.3 y S6.4 (S4.2 ya está hecho para 11692 sin HMI).

### B.1. El ajuste autosimilar directo con Hinode (S4.2, NOAA 11692)

1. Poner los archivos de cada barrido en `data/hinode_modest/<id>/` como dice `data/hinode_modest/LEEME.md`.
2. `python analisis_s5s6/hinode_directo.py` (unos 2 min). Ajusta $B_0$, $R$, $L$ en los nodos $\log\tau=-2,-0.8,0$, calcula $Z_W$ (S5) y $L'$, $dB_0/dz$ entre nodos (S6), y compara con HMI y con la recta de Löptien. Escribe `resultados/s5s6/hinode_directo_{ajustes,s5,s6,comparacion}.csv` y `docs/figuras/hinode_directo.png`.
3. `python analisis_s5s6/hinode_directo_sensibilidad.py` (unos 8 min): repite con otra limpieza de píxeles y con la posición girada ±30°; da el error sistemático.

No necesita HMI: la posición sale de $\theta$ y XCEN/YCEN, la ambigüedad del método radial (ver el docstring del script y el informe §6.2). El barrido 215 no entra: su inversión no está disponible en los datos recibidos (ver A.5 para la revisión aproximada).

### C. Subirlo a GitHub

```bash
cd hinode_s5s6
git init
git add .
git commit -m "Depresión de Wilson: S5 y S6 con Hinode"
git branch -M main
git remote add origin https://github.com/<usuario>/<repositorio>.git
git push -u origin main
```

El `.gitignore` deja fuera `data/raw/` y `data/processed/` (datos pesados), pero conserva las carpetas vacías.

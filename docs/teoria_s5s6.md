# Teoría para S5 y S6 con Hinode

Este documento reúne la física que usa `analisis_s5s6/s5s6_hinode.py`. Las deducciones de S2 con todo detalle y su revisión independiente están en [`simulacion.md`](simulacion.md) §1; la preparación de los datos de Hinode, en [`hinode.md`](hinode.md).

## 1. Del tensor de Maxwell al balance horizontal (S1, recordatorio)

En magnetostática la fuerza de Lorentz es la divergencia del tensor de esfuerzos de Maxwell:

$$
\mathbf J\times\mathbf B=\nabla\cdot\overline{\overline T}
=-\nabla\left(\frac{B^2}{2\mu_0}\right)+\frac{(\mathbf B\cdot\nabla)\mathbf B}{\mu_0},
\qquad T_{ij}=\frac{1}{\mu_0}\left(B_iB_j-\tfrac12\delta_{ij}B^2\right).
$$

El primer término es la **presión magnética** y el segundo la **tensión** (curvatura de las líneas). Para que $\nabla\cdot\overline{\overline T}$ sea la fuerza hace falta $\nabla\cdot\mathbf B=0$.

Con simetría cilíndrica, campo sin torsión ($\mathbf B=B_r\hat r+B_z\hat z$) y equilibrio magnetohidrostático, la componente radial es $\partial_r p=J_\varphi B_z$ con $\mu_0J_\varphi=\partial_zB_r-\partial_rB_z$. Integrando desde el eje ($B_r=0$) hasta afuera ($B\approx0$):

$$
p_{ext}(z)=p_{eje}(z)+\frac{B_{eje}^2}{2\mu_0}+C(z),\qquad
C(z)=\frac{1}{\mu_0}\int_0^\infty B_z\frac{\partial B_r}{\partial z}\,dr .
$$

- $C=0$: tubo delgado, líneas rectas (Jackson 1962, ec. 10.24). Es el $z_{press}$ de Löptien.
- $C>0$: el campo sostiene más gas de afuera que su presión magnética; la umbra se vacía más y $Z_W$ crece.
- Con $B=3$ kG, $B^2/2\mu_0\approx3.6\times10^4$ Pa.

## 2. Modelo autosimilar y lo que mide una sola capa (S2)

$B_z=B_0(z)\,f(r/R(z))$, $R(z)=R_0\sqrt{B_0(0)/B_0(z)}$ (flujo constante), $f=e^{-\zeta^2}$. La ley de Gauss fija $B_r$:

$$
B_r=-\frac r2\,\frac{dB_0}{dz}\,f(\zeta),\qquad
\tan\gamma=\frac{B_r}{B_z}=\frac{r}{2L},\qquad L\equiv-\frac{B_0}{dB_0/dz}.
$$

HMI da $L$ de dos maneras: la pendiente de $\tan\gamma(r)$ ($L_{inc}$) y $\partial_zB_z=-\nabla_h\cdot\mathbf B_h$ en el centro ($L_{div}$). En las manchas del proyecto $L_{inc}/L_{div}\approx0.99$ y $L\approx R/2$.

## 3. La curvatura depende de cómo cambia $L$ con la altura

Al meter el modelo en $C$ e integrar por partes:

$$
C=-\frac{R^2}{2\mu_0}\left[B_0B_0''-\tfrac12B_0'^2\right]\int_0^\infty\zeta f^2\,d\zeta .
$$

Ahora se escribe $B_0''$ con $L$. Como $L=-B_0/B_0'$,

$$
L'\equiv\frac{dL}{dz}=-1+\frac{B_0B_0''}{B_0'^2}
\quad\Longrightarrow\quad
B_0B_0''=\frac{B_0^2}{L^2}\,(1+L').
$$

Con $\int\zeta f^2d\zeta=1/4$ para la gaussiana queda, **para cualquier $B_0(z)$**:

$$
\boxed{\;\frac{C}{B_0^2/2\mu_0}=-\left(\frac RL\right)^2\frac{1+2L'}{8}\;}
$$

Es la misma fórmula de `autosimilar.factor_curvatura` escrita con $L'$ en lugar de $n$. Para la familia $B_0(z)=B_0(1+z/nL)^{-n}$ se tiene $L(z)=L+z/n$, o sea $L'=1/n$:

| Caída del campo | $n$ | $L'$ | $C/[(R/L)^2P_{mag}]$ |
|---|---|---|---|
| Exponencial | $\infty$ | $0$ | $-1/8$ |
| Lineal | $-1$ | $-1$ | $+1/8$ |
| $\sqrt{B_0}$ lineal | $-2$ | $-1/2$ | $0$ |
| La que pide Löptien | $\approx-0.24$ | $\approx-4.2$ | $\approx+0.9$ |

**Lectura física.** $L'$ dice si la escala de altura del campo crece o se achica hacia arriba. Una sola capa (HMI) da $L$, pero no $L'$. Eso es justo lo que fija la curvatura.

## 4. Cómo mide Hinode $L'$ (S6)

Hinode/SP invertido con SPINOR-2D da $\mathbf B$ en tres nodos ($\log\tau=0,-0.8,-2$). En cada nodo la ley de Gauss da

$$
G(z)\equiv-\frac{\partial B_z}{\partial z}=\nabla_h\cdot\mathbf B_h ,
$$

usando solo derivadas **horizontales**, que en `hinode.md` §5 resultaron confiables (coinciden con HMI dentro del 15 %). En el eje $G=-B_0'$ y $L=B_0/G$, así que

$$
L'=\frac{d}{dz}\left(\frac{B_0}{G}\right)=-1-L\,\frac{d\ln G}{dz}.
$$

Basta medir cómo cambia $G$ entre nodos, en **porcentaje**: un factor común (por promediar en un disco y no en el eje) se cancela en $d\ln G/dz$. Las alturas de los nodos son las $z_{rel}$ de `src/zrel.py` (equilibrio hidrostático con la $T$ invertida): en la umbra, $\approx80$–$100$ km para $-0.8$ y $\approx190$–$240$ km para $-2$.

**Qué precisión hace falta.** Con $L\approx4.3$ Mm, en 100 km de altura $G$ cambia:

| Hipótesis | Cambio de $G$ en 100 km hacia arriba |
|---|---|
| Exponencial ($n=\infty$) | $-2.3$ % |
| Lineal ($n=-1$) | $0$ % |
| Löptien ($n\approx-0.24$) | $+7.6$ % |

Para distinguir lineal de exponencial hay que medir $G$ con un error de ~1 % entre nodos; para descartar lo que pide Löptien, de ~4 %.

**Por qué no se usa la diferencia de $B_z$ entre nodos.** Daría $G$ directamente, pero `hinode.md` §6 muestra que no cumple $\nabla\cdot\mathbf B=0$ (es de 3 a 25 veces mayor que la divergencia horizontal y cambia de signo). El script la calcula como diagnóstico (`L_prima_por_nodo_BzG`, `s5_C_directa.csv`) y no la usa para el resultado.

## 5. De presión a $Z_W$ (S3)

**Nivel 1 (isoterma).** $Z_W=H_p\ln(1+\Delta p/p_0)$, con $H_p=150$ km y $p_0=1.2\times10^4$ Pa.

**Nivel 2 (Maltby et al. 1986 + Modelo S).** El $\tau=1$ de la umbra está a una profundidad $Z_W$ bajo el del Sol tranquilo si

$$
p_{qs}(-Z_W)=p_u(\tau=1)+\frac{B_0^2}{2\mu_0}+C .
$$

Se usa el núcleo umbral M ($p_u=2.69\times10^4$ Pa) y E y L para la banda. Con $\Delta p=0$ ya da $\approx167$ km, porque la umbra fría es más transparente. Es el "método de presión" de Löptien et al. (2018, ec. 7) y reproduce su $z_{press}$ sin parámetros libres (`simulacion.md` §8.1).

## 6. Descomposición de S5

Para cada mancha, con $B_0$, $R$, $L$ de HMI:

1. **Presión magnética sola**: $Z(\Delta p=B_0^2/2\mu_0)$, nivel 1 y nivel 2.
2. **Efecto de la atmósfera real**: nivel 2 − nivel 1.
3. **Efecto de la curvatura**: $Z(P_{mag}+C)-Z(P_{mag})$ para $n=-1,-2,\infty$ y para el $L'$ medido con Hinode.

## 7. Supuestos

- Simetría cilíndrica, campo sin torsión, perfil gaussiano.
- $G$ promediado en $r<2$–$4$ Mm se usa como el del eje (solo entra su cambio relativo con la altura).
- Las alturas de los nodos ($z_{rel}$) vienen de nuestro equilibrio hidrostático, no de la inversión.
- Derivadas tomadas sobre superficies de $\tau$ constante, no sobre planos (error relativo $\sim Z_W/L$).
- $\tau$ a 500 nm; HMI observa a 617.3 nm y Hinode a 630 nm.

## Referencias

- J. D. Jackson, *Classical Electrodynamics*, 1.ª ed. (1962), §10.2–10.3.
- S. K. Solanki, *A&ARv* **11**, 153 (2003), §2.5 (balance con curvatura), §3.7 (gradiente vertical con $\nabla\cdot\mathbf B=0$), §4.4 (modelos autosimilares).
- B. Löptien et al., *A&A* **619**, A42 (2018) y **635**, A202 (2020).
- P. Maltby et al., *ApJ* **306**, 284 (1986).
- C. J. Castellanos Durán et al. (2024), catálogo MODEST de inversiones SPINOR-2D de Hinode/SP.

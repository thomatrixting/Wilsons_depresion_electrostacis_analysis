# S1 · Del tensor de Maxwell al balance horizontal con curvatura

Este capítulo deduce desde las ecuaciones de Maxwell el balance que usa todo el proyecto:

$$
p_{ext}(z)=p_{eje}(z)+\frac{B_{eje}^2}{2\mu_0}+C(z),\qquad C(z)=\frac{1}{\mu_0}\int_0^\infty B_z\frac{\partial B_r}{\partial z}\,dr .
$$

Referencias principales: Jackson (1962) §10.2–10.3 y §6.9; Solanki (2003) §2.5, ecs. 2.1–2.2 (en unidades gaussianas, con $F_c=8\pi C$).

## 1. MHD en un párrafo

En la fotosfera el plasma es muy buen conductor y se mueve despacio. En la ley de Ampère–Maxwell, la corriente de desplazamiento es despreciable frente a la de conducción:

$$
\frac{|\varepsilon_0\,\partial_t\mathbf E|}{|\mathbf J|}\sim\left(\frac vc\right)^2\approx\left(\frac{3\ \text{km/s}}{3\times10^5\ \text{km/s}}\right)^2=10^{-10},
$$

así que queda $\nabla\times\mathbf B=\mu_0\mathbf J$. La fuerza sobre el plasma es la de Lorentz, $\mathbf f=\rho_e\mathbf E+\mathbf J\times\mathbf B\approx\mathbf J\times\mathbf B$ (el plasma es casi neutro).

## 2. La fuerza como divergencia del tensor de Maxwell

Con $\mathbf J=\nabla\times\mathbf B/\mu_0$ y la identidad $(\nabla\times\mathbf B)\times\mathbf B=(\mathbf B\cdot\nabla)\mathbf B-\nabla(B^2/2)$:

$$
\mathbf J\times\mathbf B=\frac{(\mathbf B\cdot\nabla)\mathbf B}{\mu_0}-\nabla\left(\frac{B^2}{2\mu_0}\right).
$$

El tensor de esfuerzos magnético es $T_{ij}=\frac1{\mu_0}\left(B_iB_j-\tfrac12\delta_{ij}B^2\right)$ y su divergencia es

$$
\partial_iT_{ij}=\frac1{\mu_0}\left[(\mathbf B\cdot\nabla)B_j+B_j\,(\nabla\cdot\mathbf B)\right]-\partial_j\frac{B^2}{2\mu_0}.
$$

**Aquí entra la ley de Gauss magnética.** Solo con $\nabla\cdot\mathbf B=0$ el segundo término se anula y $\nabla\cdot\overline{\overline T}=\mathbf J\times\mathbf B$. Es la misma ley que usa Löptien para medir $Z_W$ y la que aquí da $L$ desde una sola capa.

Interpretación: las líneas de campo empujan de lado con una **presión** $B^2/2\mu_0$ y, si se curvan, jalan hacia su centro de curvatura con una **tensión** $B^2/(\mu_0R_c)$.

## 3. Equilibrio magnetohidrostático

Una mancha vive días. Una onda magnetoacústica la cruza en minutos (10 Mm a ~10 km/s). Por eso se toma equilibrio estático:

$$
0=-\nabla p+\rho\mathbf g+\mathbf J\times\mathbf B .
$$

## 4. Balance horizontal con simetría cilíndrica

Se supone simetría cilíndrica, campo sin torsión ($B_\varphi=0$) y $z$ hacia arriba: $\mathbf B=B_r\hat r+B_z\hat z$. Ampère da una corriente puramente azimutal, $\mu_0J_\varphi=\partial_zB_r-\partial_rB_z$. Como $\hat\varphi\times\hat z=\hat r$, la componente radial de la fuerza es $(\mathbf J\times\mathbf B)_r=J_\varphi B_z$, y la gravedad no tiene componente radial:

$$
\frac{\partial p}{\partial r}=J_\varphi B_z=-\frac{\partial}{\partial r}\left(\frac{B_z^2}{2\mu_0}\right)+\frac{1}{\mu_0}B_z\frac{\partial B_r}{\partial z}.
$$

Se integra a $z$ fijo de $r=0$ (eje, $B_r=0$, $B_z=B_{eje}$) a $r\to\infty$ (Sol tranquilo, $B\approx0$):

$$
p_{ext}(z)-p_{eje}(z)=\frac{B_{eje}^2}{2\mu_0}+C(z).
$$

- $J_\varphi$ se concentra en el borde de la mancha: una lámina de corriente azimutal, como la de un solenoide. **La mancha es un solenoide sin bobina, sostenido por el plasma.**
- $C>0$: el campo sostiene más gas de afuera que su presión magnética. Adentro hay menos gas y $Z_W$ crece.
- $C<0$: lo contrario. Un campo potencial ($\mathbf J=0$) da $C=-B_{eje}^2/2\mu_0$: la tensión cancela la presión y no hay fuerza neta (`src/extrapolacion.py` lo comprueba: $-0.998$).

Identidad útil: $C=-B_{eje}^2/2\mu_0+\int_0^\infty B_zJ_\varphi\,dr$. Lo que una sola capa no fija es la corriente azimutal.

## 5. La caja: el teorema de conservación del momento

![Caja delgada](figuras/s1_caja.png)

Se toma una caja de altura $\delta z\to0$ que va del eje hasta afuera, y se aplica $\mathbf F=\oint\overline{\overline T}\cdot\hat n\,da-\oint p\,\hat n\,da=0$ en la dirección $r$:

- **Cara del eje** ($\hat n=-\hat r$): presión del gas $p_{eje}$ y del campo, $-T_{rr}=B_z^2/2\mu_0$ (con $B_r=0$).
- **Cara de afuera** ($\hat n=+\hat r$): solo $p_{ext}$.
- **Tapas** ($\hat n=\pm\hat z$): el esfuerzo cortante $T_{rz}=B_rB_z/\mu_0$. Lo que cuenta es la diferencia entre arriba y abajo, $\delta z\,\partial_zT_{rz}$.
- **Término de geometría**: en cilíndricas, $(\nabla\cdot\overline{\overline T})_r=\partial_rT_{rr}+(T_{rr}-T_{\varphi\varphi})/r+\partial_zT_{rz}$, con $T_{rr}=(B_r^2-B^2/2)/\mu_0$ y $T_{\varphi\varphi}=-B^2/2\mu_0$.

Sumando los tres términos y usando $\nabla\cdot\mathbf B=0$ para escribir $\partial_zB_z=-\frac1r\partial_r(rB_r)$, todo lo que contiene $B_r\partial_rB_r$ y $B_r^2/r$ se cancela y queda

$$
(\nabla\cdot\overline{\overline T})_r=-\frac{\partial}{\partial r}\left(\frac{B_z^2}{2\mu_0}\right)+\frac{1}{\mu_0}B_z\frac{\partial B_r}{\partial z},
$$

que integrado de 0 a $\infty$ da la presión magnética del eje más $C$. La curvatura entra por las tapas: **es el flujo de momento radial que se lleva el campo hacia arriba y hacia abajo de la caja.** De nuevo, sin $\nabla\cdot\mathbf B=0$ la cuenta no cierra.

## 6. El tubo delgado y las cifras

Si las líneas son rectas y verticales, $\partial_zB_r=0$, $C=0$ y

$$
p_{ext}=p_{int}+\frac{B^2}{2\mu_0}
$$

(Jackson 1962, ec. 10.24; en gaussianas, $p+B^2/8\pi=$ cte). Es lo que Löptien llama método de presión ($z_{press}$).

| $B$ | $B^2/2\mu_0$ |
|---|---|
| 2 kG | $1.6\times10^4$ Pa |
| 2.5 kG | $2.5\times10^4$ Pa |
| 3 kG | $3.6\times10^4$ Pa |

La presión del gas en el $\tau=1$ del Sol tranquilo es $1.2\times10^4$ Pa (Maltby et al. 1986). Con 3 kG la presión magnética es tres veces mayor.

**¿Por qué no explota la mancha?** Porque el balance es a la misma altura geométrica. Hacia adentro la presión del gas crece casi exponencialmente (escala de 150–380 km), así que la mancha se equilibra con el gas de afuera a la profundidad en que $p_{ext}$ alcanza a contener al campo. Por eso la superficie visible de la umbra queda más abajo: es la depresión de Wilson.

## 7. Aproximaciones y sus límites

| Supuesto | Por qué vale | Cuándo falla |
|---|---|---|
| Sin corriente de desplazamiento | $(v/c)^2\sim10^{-10}$ | Nunca en la fotosfera |
| Equilibrio estático | vida de días ≫ tiempo de cruce | Flujos de Evershed en la penumbra (unos km/s) |
| Simetría cilíndrica, sin torsión | manchas aisladas y redondas (clase H, α) | Puentes de luz, umbras partidas (11309), manchas complejas |
| Balance a $z$ fijo | es lo que pide la física | Las observaciones dan $\mathbf B$ en superficies de $\tau$ constante, no de $z$ constante |

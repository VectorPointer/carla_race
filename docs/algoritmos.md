# Conductor autónomo de carreras en CARLA: algoritmos y estrategias

Resumen de alto nivel del sistema (CARLA 0.9.15, Town04, curso TSFS12), pensado como base para
la presentación. Cada bloque indica qué problema resuelve, cómo lo hace y qué decisiones de
diseño tomamos (y por qué).

---

## 1. Visión general

Cada coche conduce solo con lo que sabe del **mapa** (su ruta y el ancho de la carretera) y lo que
**ve con sus LiDAR**. Nunca consulta al simulador la posición de los demás coches ni de los
obstáculos.

```mermaid
flowchart LR
    A[Ruta global<br/>A* sobre el grafo de carriles] --> B[Banda de carretera<br/>bordes reales]
    B --> C[Línea de carrera<br/>mínima curvatura QP]
    C --> D[Perfil de velocidad<br/>límites físicos + agarre]
    L[5 LiDAR] --> P[Percepción<br/>clustering + tracking]
    P --> E[Planificador local<br/>maniobras candidatas + coste]
    C --> E
    D --> F[Velocidad objetivo]
    E --> F
    E --> G[Control lateral<br/>pure pursuit / state feedback / MPC]
    F --> H[Control longitudinal<br/>acelerador / freno]
    G --> V((Vehículo))
    H --> V
    V -->|medidas| K[Adaptación online<br/>agarre, frenada, aceleración]
    K --> D
```

Dos niveles de planificación:

| Nivel | Cuándo | Qué decide |
|---|---|---|
| **Global** (offline, una vez) | antes de la carrera | ruta, línea de carrera, perfil de velocidad |
| **Local** (online, 20 Hz) | en cada paso | esquivar obstáculos, velocidad segura, giro y pedales |

---

## 2. Ruta global (A\*)

- `GlobalRoutePlanner` de CARLA: **A\*** sobre el grafo de carriles del mapa (lección 2).
- Para tener una carrera de la longitud pedida se encadenan tramos de A\* hacia puntos de salida
  aleatorios (`long_route`).
- **Decisión:** el A\* solo decide *por qué calles* se va. El carril que elige se ignora, porque la
  línea de carrera usa todo el ancho de la calzada.
- **Limitación conocida:** A\* minimiza distancia, no tiempo. Como la ruta define el circuito y es
  la misma para todos los coches, no afecta a la comparación. Si la carrera fuese de punto a punto
  se podría usar un A\* ponderado por tiempo (longitud / velocidad posible por curvatura).

---

## 3. Banda de carretera (dónde se puede circular)

Para cada waypoint de la ruta se calculan los **bordes reales** de la calzada recorriendo los
carriles vecinos de tipo *Driving*:

1. Borde izquierdo y derecho con la **orientación propia de cada waypoint**.
2. **Referencia** = centro de la calzada, suavizado con un *spline* que se aparta como mucho ~1 m.
3. **Límites laterales** = bordes − margen de seguridad (1.5 m desde el eje del coche).
4. Los límites se abren y cierran de forma gradual (pendiente ≤ 0.12 m/m).

**Por qué así (lección aprendida):** al principio usábamos los centros de carril de la ruta como
referencia. Pero A\* cambia de carril con **saltos laterales de hasta 3 carriles en pocos metros**:
la referencia hacía zigzag, los límites salían mal y aparecían curvas fantasma. En un caso, una
curva de R≈180 m se convertía en R=47 m y el coche frenaba a 77 km/h sin motivo. Los bordes de la
calzada no saltan.

> Resultado en la ruta de la carrera de 4 coches: el tiempo del perfil bajó de 155.9 s a 140.5 s
> (−9.9 %) y el radio mínimo de 4 m a 22 m.

---

## 4. Línea de carrera: mínima curvatura (QP)

Lecciones 5 y 6 (optimización dinámica, planificación).

- La línea es la referencia desplazada lateralmente: **p_i = c_i + n_i · u_i**, con n_i el
  desplazamiento y u_i la normal.
- Se minimiza la curvatura discreta: **min Σ ‖p_{i+1} − 2p_i + p_{i−1}‖²**, sujeto a
  **lo_i ≤ n_i ≤ hi_i**.
- Como p es lineal en n, el problema es un **QP con cotas**. Lo resolvemos con un método de
  *conjunto activo* propio, con nodos cada ~2 m y como máximo 1500 variables.
- La línea densa (cada 1 m) se obtiene con un **spline cúbico por los nodos óptimos**.

**Por qué:** la mínima curvatura es una buena aproximación al tiempo mínimo y es un problema convexo y
rápido. Recorta las curvas usando todo el ancho, de modo que el radio efectivo es mayor y se puede ir
más rápido.

**Lección aprendida:** interpolar el *desplazamiento* n y sumarlo a una referencia con codos
reintroducía esos codos (diente de sierra, curvatura máx. 0.30 1/m). Interpolar los *puntos
óptimos* la deja en 0.028 1/m.

---

## 5. Perfil de velocidad

Lección 6. Velocidad máxima en cada punto de la línea:

1. **Límite lateral:** v ≤ √(a_lat / |κ|).
2. **Frenada anticipada:** pasada hacia atrás con la deceleración máxima.
3. **Aceleración:** pasada hacia delante con la curva de aceleración del motor.

**Estrategias:**

- **Límites sacados de la física de CARLA** (`VehiclePhysicsControl`): curva de par, marchas,
  resistencia aerodinámica, par de frenada y reducción del giro con la velocidad. Cada coche
  calcula su propio perfil.
- **Calibración online** (el modelo físico no es exacto):

  | Magnitud | Modelo | Medido | Cómo se corrige |
  |---|---|---|---|
  | Frenada (Tesla) | 4.1 m/s² | ~8.5 m/s² | se parte de 7.5 m/s² (≈0.8 g) y se ajusta con lo medido al frenar fuerte |
  | Aceleración | el doble de la real | — | factor de escala medido a fondo en recta |
  | Agarre lateral `a_lat` | — | — | sube si toma las curvas al límite sin derrapar, baja si derrapa más de 6° o se sale por fuera |

  En las mediciones se descuenta el efecto de la pendiente y se descartan los golpes.

- **Aprovechar el espacio:** donde hay ≥ 4 m libres por el exterior de la curva, el perfil usa
  hasta un **50 % más** de aceleración lateral. Abrirse o derrapar un poco ahí no cuesta nada.
- **Excepto cerca de obstáculos:** desde 100 m antes de un obstáculo detectado hasta 10 m después se
  usa el perfil **sin bonificación**, porque un coche que desliza no sigue su esquiva. Se llega a esa
  velocidad con una rampa suave (60 % de la frenada máxima) desde que se ve el obstáculo; cambiar
  todo el perfil de golpe provocaba frenazos en plena curva.
- **Lección aprendida:** dejar que el *estimador* tolerase más derrape lo hacía inestable (nunca
  aprendía el agarre real). La agresividad va en el perfil y el estimador se mantiene estricto.

---

## 6. Percepción con LiDAR

| Sensor | Orientación | Alcance | Para qué |
|---|---|---|---|
| Frontal | 0° | 120 m, 50° (32 canales en 4.5° verticales) | obstáculos lejanos (frenar desde velocidad punta) |
| Frontales laterales | ±45° | 80 m | curvas, coches a adelantar |
| Laterales | ±90° | 30 m | coches al lado |

Pipeline en cada fotograma:

1. Puntos al sistema de la **carretera** (s a lo largo de la ruta, e lateral) y se quedan solo los
   de la calzada.
2. **Eliminación del suelo** por altura sobre una superficie de carretera ajustada en cada escaneo (altura de la ruta + desfase + pendiente lateral/peralte, ajustados con las celdas cercanas); ver abajo.
3. **Clustering** por componentes conexas en una rejilla (s, e) → cajas alineadas con la carretera.
4. **Tracking:** asociación al vecino más cercano y filtro **alfa-beta**. La velocidad se estima, el
   LiDAR no la mide.

**Estrategias contra el ruido (lecciones aprendidas):**

- **¿Se mueve o no?** Se decide por el **desplazamiento neto en el último segundo**, no por la
  velocidad instantánea. Una barricada parada parecía moverse a ±3 m/s porque el LiDAR veía unas
  veces el cono, otras la valla y otras ambas, y el centroide saltaba. Por eso el coche cambiaba de
  plan en cada paso.
- **Objetos estáticos:** conservan la **unión** de todo lo visto, así que no encogen cuando solo se
  ve una parte. Además se mantienen **2 s** sin detecciones (los móviles, 0.4 s). Perder una
  barricada unas décimas hacía que el coche abandonara la esquiva.
- **Suelo: una banda estrecha alrededor de la superficie de la carretera.** El LiDAR frontal solo
  toca el suelo en anillos separados ~7 m a 40 m y ~27 m a 80 m. Lejos, un obstáculo bajo (valla de
  0.8 m, cono) llena celdas enteras y su propio punto más bajo se tomaba por «suelo», con lo que le
  quedaba poca altura y se descartaba. Con la tolerancia anterior (±0.5 m) una valla solo se veía a
  menos de ~50 m, demasiado tarde para esquivarla a 150–200 km/h. La superficie (altura de la ruta,
  desfase y peralte) se ajusta con las celdas cercanas, donde sí se ve la carretera, y se aplica
  también lejos con tolerancia ±0.12 m. Validado con un LiDAR simulado y la función real de
  detección: la valla a 70 m pasa de 0 % a 94 % detectada, sin falsos positivos en carreteras con
  peraltes de −8 % a +10 %.
- **Rutas que pasan dos veces por el mismo sitio:** cada punto del LiDAR se asigna al punto de
  ruta más cercano. Si se busca en toda la ruta, y la ruta cruza o recorre la misma carretera en
  los dos sentidos, un punto cercano a la *otra* pasada se asigna a ella y se descarta por estar
  fuera de la ventana del coche. En la grabación, las vallas de una barricada (a +0.65 y +1.95 m de
  la línea de esta pasada y a +0.27 y +1.57 m de la otra) no se veían nunca, y el cono (a −0.75 y
  −1.13 m) sí: los coches pensaban que bastaba con rodear el cono y esquivaban hacia las vallas.
  Ahora la búsqueda se restringe a la ventana del coche. Se detectó comparando la nube de puntos
  real (7 y 10 puntos sobre las vallas) con lo que llegaba al rastreador (4 puntos de obstáculo),
  y tras el arreglo la caja percibida pasa de [−0.7, +0.2] a [−0.7, +2.4] m.
- **Resolución vertical:** con 16 canales de 0.43°, una valla de 0.8 m a 90 m es menos de un anillo.
  Pasamos el LiDAR frontal a 32 canales en +1.0°…−3.5° (0.14°), a un coste de ~0.3 ms por escaneo.
  A 90 m el cono pasa de 0 % a 100 % y la valla de 62 % a 81 %.

---

## 7. Planificador local: esquivar obstáculos

En cada paso se evalúa un conjunto de **maniobras laterales candidatas** sobre la línea de carrera y
se elige la de menor coste.

**Candidatos:**

- Desplazamiento final: 0, ±0.8, ±1.6, ±2.4, ±3.2, ±4.4, ±6 m (recortado a la banda).
- La transición es una **curva de Hermite cúbica** que parte del **estado lateral actual**
  (posición y velocidad lateral) y termina recta en el nuevo desplazamiento. Tiene dos longitudes:
  - **suave:** 5 + 2v m;
  - **rápida:** la mínima que permite el agarre libre, 6·D·v²/L² ≤ a_lat − v²|κ|. Solo se evalúan
    las rápidas si todas las suaves están bloqueadas (si no, habría que frenar).
- **Memoria de maniobra:** la maniobra en curso se *continúa* y, si se cambia de objetivo, la nueva
  conserva la velocidad lateral ya ganada.
- **Lección aprendida:** con transiciones que empezaban siempre con pendiente nula, cada
  replanificación o cambio de objetivo tiraba lo avanzado. En una grabación, el Tesla solo había
  avanzado 0.8 m en 1.5 s y chocó de frente.
- **Si el obstáculo desaparece** (rastro perdido), durante 1 s no se empieza ninguna maniobra nueva
  y se continúa la que estaba en curso.

**Comprobación de colisiones:**

- Obstáculos predichos a velocidad constante a lo largo del tiempo estimado del recorrido.
- El coche se modela con círculos en su mitad delantera.
- Se parte de **donde está el coche de verdad** (error de seguimiento actual), no de donde debería
  estar.

**Coste** (de menor a mayor peso):

| Término | Idea |
|---|---|
| 0.4·\|desplazamiento\| | volver a la línea cuando se pueda |
| histéresis, cambio de maniobra, **cambio de lado** (5) | no dudar entre izquierda y derecha por ruido |
| maniobra rápida | gastar agarre solo si hace falta |
| **holgura < 1.5 m** | pasar con margen: los objetos pequeños se ven tarde |
| coche al lado (80) | no meterse encima de otro |
| **bloqueada** (60 + …) | solo si no hay alternativa |

**Resultado (simulación offline en bucle cerrado):** la percepción se simula ruidosa: partes
visibles aleatorias, el cono solo se ve a menos de 25 m y hay cortes de 0.3 s. Con ella se pasa de
40–80 % de choques y hasta 10 cambios de lado por obstáculo a **0 choques**. En el bench de 1 coche
y 3 barricadas: de 75.9 s y 16 colisiones a 42 s y 0 colisiones.

---

## 8. Control longitudinal

- **Velocidad objetivo** = mínimo entre:
  - el perfil en los próximos 0.4 s;
  - la **velocidad segura** frente al obstáculo de la trayectoria elegida, √(v_lead² + 2·a·(gap − d)).
- **Si no hay hueco para pasar** y lo que bloquea está parado, se detiene a **6 m**, no a 1.5 m.
  Así deja sitio para que él y los demás maniobren y se desbloqueen.
- **Pedales:** *feedforward* de la pendiente del perfil (dv/dt = v·dv/ds) + corrección PI.
  Limitadores de velocidad de pedal, nunca acelerador y freno a la vez, y frenada de emergencia.

---

## 9. Control lateral (cuatro controladores intercambiables)

| Controlador | Lección | Idea |
|---|---|---|
| **Pure pursuit** (por defecto) | 6 | apunta a un punto de la trayectoria a 3 + 0.3·v m; curvatura = 2·sin(α)/d |
| **State feedback** lineal | 6 | δ = κ_ff − k_y·e_y − k_ψ·e_ψ − … |
| **State feedback** no lineal | 6 | igual, con sinc(e_ψ)·e_y (válido lejos de la trayectoria) |
| **MPC** | 7 | modelo cinemático de error, CasADi + IPOPT |

**MPC:** estados (e_y, e_ψ, v), entradas (δ, a). Controla **giro y aceleración a la vez** (el
«enfoque combinado» de la lección 7), con horizonte de 2 s. Coste: error lateral y de orientación,
seguimiento del perfil de velocidad y suavidad. Restricciones: límites de giro, motor y frenos, y
aceleración lateral ≤ agarre (restricción blanda).

**Lecciones aprendidas en pure pursuit:**

- Contravolantear siempre en proporción al ángulo de deriva β hacía que **todos los coches se
  abrieran 1–2 m en las curvas rápidas**: el deslizamiento normal de los neumáticos no es un
  derrape. Ahora solo se contravolantea por encima de 6°.
- Una pequeña **integral del error lateral** corrige el sesgo que queda. Solo actúa con la maniobra
  terminada; si integraba durante la maniobra, el coche se pasaba de largo.

---

## 10. Robustez

- **Atasco:** si quiere avanzar y no se mueve 1.5 s (3 s si espera detrás de algo), hace marcha
  atrás unos metros girando hacia el lado libre.
- **Fin de carrera:** si un coche no sale de un círculo de 3 m en 20 s simulados, la carrera se
  termina (DNF), para no esperar indefinidamente.
- **Conducción manual** desde la ventana: tecla `M`, y el conductor retoma desde donde esté el
  coche.

---

## 11. Herramientas y metodología

- `scripts/race.py`: carrera con ventana, cámaras y superposiciones (trayectorias, sensores,
  nodos A\*).
- `scripts/bench.py`: carrera sin ventana a máxima velocidad de simulación, para comparar
  versiones.
- **Telemetría** (`runs/`): estado y mandos de cada coche a 20 Hz, objetos percibidos, verdad del
  simulador (solo para evaluar) y eventos.
- `analysis/analyze_run.py`: dónde se pierde tiempo frente al perfil y por qué. Además frenadas sin
  motivo, error de seguimiento, colisiones y una figura resumen.
- `analysis/plot_stretch.py`: zoom de un tramo (banda, bordes, línea, trayectoria real).

**Metodología:** reproducir el fallo (bench o telemetría grabada), medir la causa con datos,
corregir, verificar con la misma semilla y, cuando el servidor está ocupado, con simulaciones
*offline* del planificador.

---

## 12. Estado y trabajo futuro

- **Pendiente de validar en carrera completa:** los últimos ajustes (maniobras de Hermite desde el
  estado lateral, perfil prudente en la zona del obstáculo, persistencia de objetos estáticos,
  compromiso de lado, holgura, integral solo con la maniobra terminada). Están probados en
  simulación offline, no en CARLA.
- **En `race.py` cada coche usa un controlador distinto** (car1 pure pursuit, car2 y car3 state
  feedback, car4 MPC). Las correcciones de seguimiento lateral solo están en el pure pursuit; los
  demás controladores aún rozan entre ellos o con obstáculos.
- **MPC con aceleración:** implementado, sin ajustar (se abre hasta 2.4 m a la salida de curvas).
- **A\* ponderado por tiempo**, si la carrera es de punto a punto.
- Modelo de fricción combinada (frenar + girar) en el perfil: frenar fuerte en curva todavía hace
  subvirar.

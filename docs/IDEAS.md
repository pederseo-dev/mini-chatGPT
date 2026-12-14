# Ideas y decisiones · mini-GPT

Documento vivo: acá anotamos qué ya decidimos y qué falta definir **antes** de escribir código.

## Objetivo

Una demo para el **Taller de IA**, que completa la sección *"Dentro del LLM"* de la Parte 2
(después del juego "ChatGPT humano" y la slide de predicción del tereré).

Idea central: construir un **LLM diminuto paso a paso** y mostrar cada paso con animaciones y gráficos,
para que el público entienda que un LLM *predice la siguiente palabra* y cómo aprende a hacerlo.

## Decisiones tomadas ✅

- **Plataforma:** página web + **servidor Node** (para adelantarnos a problemas: cargar archivos, APIs, etc.).
- **El modelo corre en el navegador:** es tan chico que entrenar e inferir en JS tarda segundos.
- **Interfaz minimalista, "casi para bebés", con dos modos** sobre el mismo modelo:

  ```
  Entrenamiento:  [ datos ]  →  [ modelo · rayos X ]  →  [ resultado del entrenamiento ]
  Uso:            [ input ]  →  [ modelo · rayos X ]  →  [ resultado del chat ]
  ```

- **Libertad total:** se puede usar el modelo sin entrenar (dice cualquier cosa), entrenar un poco,
  usar, entrenar más… Así se ve al modelo "madurar".
- **El bloque modelo es un rayos X:** muestra lo que pasa adentro en cada paso.
- **Prototipo v0 hecho** con el nivel 1 (tabla de bigramas) y el corpus cavernícola.

### Rayos X (definido el 2026-12-07)
- **Sin corpus en el rayos X:** el modelo muestra solo **datos estructurados**
  (tokens, números, filas de la tabla, probabilidades), no el texto crudo.
- **La entrada se ve como una columna vertical de tokens**, uno debajo del otro
  (el espacio se muestra como `␣`). La columna crece hacia abajo con cada token generado.
- **Lo que se ve es lo que pasa:** el modelo se ejecuta por etapas y el rayos X solo dibuja
  los valores que esa etapa calculó. Nada de animaciones "actuadas".
- **Solo dos botones:**
  - **Siguiente paso:** avanza una etapa.
  - **Automático:** descarta el paso a paso que estaba a medias y arranca desde cero,
    corriendo completo. No se retoma desde donde quedó → lógica simple.
- **Etapas propuestas** (a confirmar):
  - Uso: texto → tokens → números → mirar el último → probabilidades → dado → el token nuevo se agrega a la columna.
  - Entrenamiento: tomar un ejemplo → ocultar la respuesta → predecir → revelar → medir error → ajustar perillas.

### Red neuronal · prototipo v1 (`index.html`, antes `red.html`)
Mini-transformer real de **1 bloque**, entrenado con backpropagation en el navegador:

| Pieza | Valor |
|---|---|
| Vocabulario | 16 palabras (cavernícola) |
| Contexto | 4 tokens |
| Embedding | 4 números (palabra + posición) |
| Atención | 1 cabeza, Q/K/V de 4×4, causal |
| Red neuronal | 4 → 8 → 4 (ReLU) + residual |
| Salida | 4 → 16 + softmax |
| **Total** | **284 perillas** |

- Sin LayerNorm (una caja menos que explicar).
- Resuelve el caso de la atención:
  `tener hambre . yo buscar → carne`, `tener frío . yo buscar → fuego`.
- Bloques clicables: Tokens → Embedding → Atención → Red neuronal → Salida.
- El panel de datos en entrenamiento muestra **ejemplos estructurados** (`contexto → respuesta`).

### Entrenamiento (definido el 2026-12-07)
- **Tipo:** auto-supervisado, predecir la próxima palabra (las respuestas salen del mismo texto).
- **Error:** entropía cruzada, `error = −log(prob. de la correcta)`.
- **Gradientes:** backpropagation (autograd propio en `red.js`).
- **Algoritmo: SGD con tope.** `perilla nueva = perilla − 0,2 × gradiente`; si el paso total
  supera 1, se achica en la misma proporción. Se eligió sobre Adam porque entra en una slide.
  - SGD simple (sin tope) explota (NaN) en este modelo sin normalización.
  - Con tope aprende en ~8 de cada 10 semillas en 150 vueltas; alguna se traba (pasa de verdad).
    Al abrir la página se usa una semilla probada (5003); «Modelo nuevo» usa una al azar.
- **Un ejemplo por paso** (sin lotes): encaja con el paso a paso del rayos X.
- Etapas de un paso de entrenamiento: ejemplo → tokens → embedding → atención → red → salida →
  revelar → error → ajustar (muestra la regla y si hubo que achicar el paso).

### Configuración y métricas (definido el 2026-12-07)
- El panel izquierdo del modo entrenamiento es **Configuración** (antes: lista de ejemplos):
  - ⏱ **Automático:** máximo de epochs (50/100/200/500/sin límite), early stopping por loss
    (0,5 … 0,01 / nunca), velocidad (muy lenta → máxima, ~3000 ejemplos/s).
  - 🎛 **Hiperparámetros, en vivo:** learning rate (0,01 … 5), tope sí/no, batch size 1.
  - 🧠 **Modelo, requiere modelo nuevo:** embedding 4/8, ocultas 8/16, contexto 4/6, semilla probada/al azar.
  - 📚 **Datos:** elegir corpus y verlo o editarlo (se guarda en `datos/` vía `PUT /api/corpus/<nombre>`).
- **Resultado del entrenamiento** con términos reales: epoch, loss, perplexity (e^loss), accuracy
  (top-1 antes de ajustar), curva de loss y un log tipo terminal:
  `epoch 77 | step 2849 | loss 0.048 | ppl 1.05 | acc 97% | grad_norm 0.33 | clip 5% | lr 0.2 | 2914 ej/s`
- Si las perillas dan NaN, el automático para con «💥 ¡El modelo explotó!» y lo anota en el log
  (se provoca con lr 5 sin tope: sirve para mostrar para qué está el tope).

### Corpus (tres tamaños)
| corpus | frases | palabras | ejemplos | resultado probado |
|---|---|---|---|---|
| `cavernicola` | 10 | 16 | 37 | modelo chico (284 perillas): early stopping en epoch 77, acc 97% |
| `cavernicola-grande` | 30 | 32 | 167 | modelo chico: ~82% |
| `cavernicola-chat` | 45 (15 con `P: … ? R: …`) | 41 | 292 | chico: ~72%; **medio** (emb 8, ocultas 16, ctx 6 = 1217 perillas): 94% en 200 epochs, y responde «P: qué comer mamut ? R:» → «pasto .» |

Lección para el taller: **más datos piden un modelo más grande.**

- **Funciona sin internet** en el taller: nada de CDN; fuentes y librerías guardadas en el proyecto.
- **Estilo visual:** el mismo de las slides del taller (colores Penguin, Poppins + Inter).

### Máquina toda desplegada (2026-12-12; reemplaza puertas y espejo)
- **Todos los pisos a la vista desde el arranque**, cada uno con su **tira de perillas** (los valores reales,
  agrupados: palabras/posición, Pregunta/Clave/Valor, a neuronas/ajustes/de vuelta, moldes/ajustes). Muestra que
  el modelo ya existe y que los datos solo lo atraviesan; no se va armando.
- Sin puertas: entre piso y piso hay un **tubo** que se llena (violeta, ↓) cuando bajan los datos.
- **El error sube por los mismos pisos** (no hay espejo): Error → Salida → Red → Atención → Embedding.
  En cada piso aparece la banda roja «↑ El error pasó por acá» (abierta donde está el error, plegada en los
  demás) y la tira de perillas muestra su culpa. El tubo se pone rojo (↑). Ahora sí se hace scroll hacia arriba.
- **Ajustar** se muestra arriba de todo, en el piso Ejemplo (antes → después de la respuesta); las tiras de
  perillas laten y quedan con sus valores nuevos.
- **Vectores parados (columnas), como las columnas de perillas** (una columna de perillas = un vector).
  - **Embedding** desplegado, sin cajita: por palabra, `palabra + posición N = sale` en columnas. En las perillas
    se marcan, con el color de cada palabra, la columna de su palabra y la de su posición.
  - **Atención** (reemplaza máquinas con cables, grilla de % y cajita «Repartir y mezclar»): una columna por
    palabra que baja en 4 renglones: `1 · entra` → `2 · pasa por las 3 máquinas` (columnitas P, C, V) →
    `3 · a quién mira` (barra que suma 100%, en los colores de las palabras) → `4 · antes + mezcla = después`.
    Se sigue una palabra (por defecto la última; click en su nombre para cambiar); las otras quedan tenues en 3 y 4.
    Con un click: P/C/V → la lupa de esa máquina (y a la izquierda se marca su bloque, o la columna de la caja
    elegida); un pedazo de la barra → la cuenta Pregunta × Clave ÷ √d → %; la mezcla → Valores × %.
    **Estaciones (2026-12-12; reemplaza la «mirada»), con los nombres reales Q, K, V:** nivel 0 = cada palabra en
    columna: entra ↓ a quién mira ↓ después. Nivel 1 (click en una barra) = el **camino** de esa palabra en
    estaciones, en el orden real: entra → **pasa por Q K V** (los 3 bloques de perillas en chiquito, con sus
    agujas) → **compara Q·K** → **mezcla V × %** → + entra = después. Nivel 2: Q K V = la máquina con **hilos**
    (cada hilo es una perilla: 16 hilos = 16 perillas; se elige Q/K/V y la palabra; a la izquierda se marca el
    bloque); compara = **gráfico del softmax** (barras de parecido, pueden ser negativas → barra del 100%);
    mezcla = ¿de quién toma? (hilos desde el V de cada una, grosor = %). Nivel 3: la cuenta de un número de
    Q/K/V (entra × su columna de perillas, sumado, sin bias ni ReLU), de un parecido (Q × K ÷ √d) o de la mezcla.
    **Mismo formato que los otros pisos (2026-12-12; reemplaza el nivel «estaciones»):** nivel 0 = arriba entra
    (una columna por palabra) ↓ **UNA caja ancha Q K V** que cruza todas las columnas (las mismas perillas para
    todas; cada palabra pasa sola, todavía no se mezclan) ↓ por palabra, su **compara Q·K** (barra del %) y su
    **mezcla + entra** (acá sí se miran entre ellas) ↓ después. Tocar la caja Q K V o la comparación/mezcla de una
    palabra va directo a esa estación (nivel 2 de antes); las migas vuelven.
  - **Embedding con el mismo formato (2026-12-12):** cada palabra: su token ↓ una caja con su columna de
    perillas de «palabra» + su columna de «posición» (perillas en chiquito, con sus agujas) ↓ sale. Tocar una
    caja = palabra + posición = sale, número a número (la vista desplegada de antes).
  - Las lupas de P/C/V y de la mezcla muestran solo la palabra elegida (sin botones de palabras ni «Paso a
    paso»): para ver otra, se toca su columnita o su mezcla.
  - **Red neuronal** (reemplaza la caja con flechas y la lupa de cables): una columna por palabra en 3 renglones:
    `1 · entra (de Atención)` → `2 · las neuronas` (columnita de círculos; gris punteado = apagada) →
    `3 · entra + neuronas = sale`. Abajo, «↓ predice» solo en la última. **Cada neurona es una columna de
    perillas** en «a neuronas», «ajustes» y «de vuelta».
    **Por niveles (2026-12-12), cada nivel REEMPLAZA al anterior en el mismo lugar, como una lupa:**
    **Nivel 0:** cada palabra es una columna parada: entra ↓ una **red chiquita** (dibujo con sus hilos) ↓ sale;
    las palabras una al lado de otra. **Nivel 1** (click en una red chiquita): esa red grande con sus **hilos**
    (entra → neuronas → devuelven + entra = sale; cada hilo es una perilla, violeta +/rojo −, más grueso = más
    grande; una apagada no manda hilos). Tocar un número de «sale» muestra su cuenta. **Nivel 2** (click en una
    neurona): en lugar de los hilos, lo de adentro: cada número × su perilla (ruedita) = producto, todo + ajuste
    (**bias**) en un «+» = total → el total cae como un punto sobre el **gráfico de la ReLU** (zona plana =
    apagada, 0; diagonal = pasa tal cual); a la izquierda se marca su columna de perillas. Arriba, **migas**
    («Red neuronal › «palabra» › neurona j») para volver a cualquier nivel.
  - **Salida por niveles (2026-12-12; reemplaza la máquina Moldes con lupa):** nivel 0 = entra (lo que sale de la
    Red para la última palabra, la que predice) ↓ los **moldes** (el bloque de perillas en chiquito) ↓ la
    probabilidad de cada palabra (barras; la elegida y, entrenando, la correcta). Nivel 1 (click en los moldes) =
    **hilos**: cada número de entra con un hilo a cada palabra (4 × 16 = 64 hilos = las 64 perillas «moldes») →
    un puntaje por palabra (barra con signo) → %. Es el mismo «comparar y repartir en 100%» que en Atención.
    Nivel 2 (click en una palabra) = su molde por dentro: entra × su columna de perillas + ajuste (bias) = puntaje,
    como la neurona sin ReLU; a la izquierda se marca su columna. Migas arriba.
- **Dos columnas por piso:** a la izquierda el modelo (nombre, cantidad y perillas, ~460 px), a la derecha los
  datos que pasan. La máquina ocupa todo el ancho de la pantalla. Los tubos van del lado de los datos.
- **Perillas de verdad:** cada una es una ruedita con aguja (izquierda −, arriba 0, derecha +; ±135° = el valor
  más grande del piso) y un tinte suave del signo. La culpa es un anillo rojo (más grueso = más culpa).
  Al ajustar, cada aguja gira desde donde estaba hasta su valor nuevo.
- Lo que sigue abajo sobre puertas y espejo quedó como historia.

### La máquina de pisos (definido el 2026-12-08)
- **Por ahora solo el modelo:** configuración y resultados están ocultos (no borrados; clase `solo-modelo`).
  La vista de tabla (bigramas) salió de la web y quedó en `docs/archivo/nivel-tabla/`.
- El modelo es una **máquina vertical de pisos con título**. Los datos caen de piso en piso;
  «Siguiente paso» abre la puerta y la página baja sola. Lo de arriba queda a la vista.
- **Ida (uso y entrenamiento):** Ejemplo/Entrada → Tokens → Embedding → Atención → Red neuronal → Salida.
  En uso sigue «Tiramos el dado»; en entrenamiento sigue «Error».
- **Espejo (solo entrenamiento):** debajo del Error, los mismos pisos en orden inverso por donde baja
  el error (backpropagation): Salida ↺ → Red neuronal ↺ → Atención ↺ → Embedding ↺ → Ajustar.
  Cada piso muestra la culpa real (gradientes) de sus perillas. Nunca se hace scroll hacia arriba.
- Después de Ajustar (o del dado), **la misma máquina vuelve arriba** con el próximo ejemplo o palabra.
- **Una columna por palabra** (2026-12-08): en Tokens, Embedding y su espejo las palabras van una al lado
  de la otra, con su número o sus vectores debajo. En uso, las palabras que no entran en el contexto
  quedan tachadas en Tokens.
- **Red neuronal: una copia por palabra (opción A, 2026-12-08).** La misma red (las mismas perillas)
  procesa cada palabra por separado, como en un transformer de verdad; no mezcla palabras (eso es la
  atención). Cada copia en filas: vector que entra, neuronas en fila, vector que sale. Predice solo la
  última, así que en el espejo solo esa copia recibe error y las otras quedan apagadas.
  `adelante(..., { soloUltima: true })` saltea las copias que no se usan (automático, mismo resultado).
- **Cada número viene del piso anterior** (2026-12-08): Atención muestra, por palabra,
  `antes` (lo que salió del Embedding) + `mezcla` (lo que trajo mirando a las anteriores, del color de la caja
  Mezcla) = `después` (lo que entra a la red). Antes se llamaban «era» y «juntó»: confundían.
  En la red, una flecha por el costado con «+» muestra la otra suma residual: sale = entra + neuronas.
- **Mostrar en vez de explicar:** se sacaron los textos de ayuda de los pisos. Lo que se pueda ver en el
  dibujo (palabras tachadas, copias apagadas, el recorte del tope) no lleva texto.
- **Cajitas plegables (2026-12-08):** lo que pasa por dentro de un piso va en cajitas de borde punteado.
  Cerradas muestran solo su nombre; con un click se abren y muestran los vectores reales. «Siguiente paso»
  no entra a las cajitas (el piso avanza entero) y quedan abiertas o cerradas entre ejemplos.
  - Atención · **Q, K, V** (query, key, value). Antes «Pregunta, Clave y Valor»; desde 2026-12-12 los nombres reales Q, K, V.
    Vista general: las palabras arriba (cada una con su color) entran a las tres máquinas, que usan las
    mismas perillas para todas, y de cada máquina sale un resultado por palabra, de su color: no se mezclan.
    V **no** usa los resultados de Q ni K; las tres salen en paralelo y se cruzan recién en la grilla de %.
  - Click en una máquina = se despliega como una **lupa entre la máquina y sus resultados** (una por vez;
    así nunca queda en el camino de las flechas), para una palabra (la última; se cambia
    con los botones de colores o tocando su resultado). Adentro, siempre en fila y de arriba hacia abajo:
    el vector de la palabra → **una caja por cada número del resultado, con sus perillas como circulitos**
    (una por número de arriba) → el resultado. Click en una caja: cada número de arriba entra a SU perilla,
    debajo aparece el producto (×) y las líneas se juntan en un «+» sobre el resultado. La fórmula se ve
    en el dibujo, sin texto. **Paso a paso** usa las perillas de a una; el resultado queda en «?» hasta el final.
  - Debajo: la grilla de %, `↓`, la caja **Mezcla: % × Valor** y antes + mezcla = después.
  - Los resultados de Pregunta y Clave quedan **encerrados juntos** y de ese recuadro sale una flecha hacia
    la grilla. El Valor tiene **su propio recuadro y su flecha**: rodea la grilla por la derecha (no
    participa de los %) y entra por el costado a la Mezcla, donde se junta con los % que bajan de la grilla.
  - Click en la Mezcla (o en la Q de una fila): debajo, para esa palabra, cada V de las palabras que ve
    multiplicado por su % número por número (las de % bajo más tenues), y la suma = **mezcla de esa palabra**.
  - **La grilla de %** (una sola: hay una cabeza): **filas = Q de cada palabra**, **columnas = K de cada
    palabra** (solo la etiqueta, sin vector), nombres en el color de cada palabra. Cada
    casilla: el % grande y el puntaje chico. Las vacías (punteadas) son las palabras que vienen después.
    Click en una casilla: se atenúan las otras filas y columnas y debajo aparece su cuenta, dibujada como
    las cajas: pregunta arriba, clave abajo, número contra número (×), productos que se juntan en «+»,
    `÷ √d` (÷ 2) = puntaje → %. El Valor no tiene grilla: usa estos % para mezclarse.
  - Al final de cada fila de la grilla, **«reparte»: una barra partida en los colores de las palabras** que
    mira, que siempre llena todo el ancho (= 100%). Así se ve sin texto que el % es **dentro de la fila**:
    cada palabra reparte su atención como una torta (las columnas no suman 100%).
  - **«?» de pistas** en el encabezado del piso: 3-4 frases cortas, solo para lo que no se puede dibujar.
    Por ahora **solo en Atención**; en otros pisos, solo si se pide.
  - **Red y Salida como máquinas (2026-12-11, a probar):** mismo idioma que Pregunta/Clave/Valor para no
    perder el hilo. Red: las palabras de color entran a UNA caja «Red neuronal» (la misma red para cada una)
    y salen «sale de …»; solo la de la última sigue (las otras tenues: «no predicen»). Click en la caja =
    lupa con la red de neuronas de UNA palabra (botones de color para cambiarla), con círculos grandes.
    Salida: «sale de <última>» entra a la caja **Moldes** → fichas con las 6 palabras más probables y su
    puntaje («… N más») → la **torta del vocabulario** (reparte el 100% entre las 16; el resto en gris).
    Click en Moldes = lupa con la tabla molde + ajuste = puntaje; click en una ficha = su cuenta. Las
    barras de probabilidad se reemplazan por la torta. Cada piso abre su lupa por separado.
  - Salida · **sale × moldes**: el vector de la última copia de la red, y para las mismas palabras que las
    barras, su molde (columna de Ws) + ajuste (bs) = puntaje. Los moldes son una foto tomada antes de ajustar.
- **Las perillas se ven (2026-12-08):** siempre como **cables** (color = signo, grosor = tamaño), sin números.
  Un click en un número o neurona ilumina solo sus cables y muestra su **cuenta** debajo
  (`0.26×-0.17 + 0.27×-0.40 + … + ajuste = -0.58`). El mismo gesto en todos los pisos:
  - Pregunta, Clave y Valor: ver arriba (cajas con perillas en vez de cables).
  - Red neuronal: click en una neurona (cuenta + ajuste; si da ≤ 0, «apagada: 0») o en un número que
    sale (`entra + (neuronas × W2 + ajuste)`, la residual).
  - Salida: click en un puntaje = `sale × molde + ajuste`.
  - Las cuentas usan una foto de las perillas tomada en ese piso (antes de ajustar), así siempre cierran.
- **Cada piso dice cuántas perillas tiene** (Embedding 80 · Atención 48 · Red 76 · Salida 80 = 284).
- En uso, el texto se escribe en la «boca» de la máquina, arriba del primer piso.
- Automático: la máquina muestra el último ejemplo de cada tanda, con todos los pisos llenos.

## Ideas propuestas (a confirmar) 💡

### Vista "planos" (2026-12-11, probando en `planos.html`)
Página aparte, sin tocar el rayos X. Inspirada en los diagramas de capas como planos 3D:
la máquina entera de **izquierda a derecha**, cada tabla de perillas como un plano y los
vectores viajando entre medio. Se arma **por partes**:
1. ✅ **Entrada:** una columna vertical por palabra → su número de vocabulario → su vector `[ ]`.
   (Por ahora el vector de la palabra sola; la posición se suma en la parte siguiente.)
2. ✅ **Placa de palabras (Embedding) en 3/4:** en 3/4 se ven colores (violeta +, naranja −);
   al tocarla gira de frente y muestra números y el nombre de cada fila. Líneas: número de la
   palabra → su fila en la placa → su vector (las dos «yo» salen de la misma fila).
3. ✅ **Placas en columnas + suma con la posición:** la placa de palabras va parada (una columna
   por palabra, 16 × 4) y el número de cada palabra baja **en línea recta** a su columna. Las
   columnas elegidas forman «vectores de la frase» (borde **punteado** = dato, no perilla),
   `+` placa de posición (perillas, una columna por lugar) `=` «entra al modelo» (punteado).
   Tocar cualquiera de las tres las pone **las tres de frente**, con 2 decimales para que la
   cuenta cierre a la vista. Solo entran las últimas 4 palabras; las demás quedan apagadas.
4. ✅ **Máquina 3D con cartuchos (reemplaza la cinta horizontal):** sin flechas. De lejos, las 8
   placas de perillas (palabras, posición, pregunta, clave, valor, red capa 1 y 2, moldes) una
   detrás de otra sobre un riel, como una máquina. **Arrastrar** gira la máquina (3D de CSS, sin
   librerías). **Tocar** una placa la saca como cartucho y queda de frente con sus números (las
   demás se apagan); tocar de nuevo o el fondo la guarda. Dos maneras de salir para comparar:
   «como cartucho» (sube y viene) o «directo de frente». Las columnas que usa la frase siguen
   marcadas con el color de su palabra.
5. ✅ **Más cruda y más rápida (pedido 2026-12-11):** sin animación de cartucho; tocar una placa
   la trae de frente en ~¼ s. Lejos y de frente se ven **igual**: siempre números, pintados
   (violeta +, naranja −, más fuertes cuanto más grandes), sin bloques de color. **Neuronas entre
   placas:** una columna de circulitos con lo que sale de cada placa para la última palabra
   (cuenta real del modelo): palabra, palabra+posición, pregunta, clave, valor, las 8 neuronas
   de la red, la salida de la red y los 16 puntajes.
6. ✅ **Hilos y zoom:** entre neuronas se dibujan los hilos (uno por perilla, violeta + / naranja −,
   más visible cuanto más grande) solo donde la placa conecta de verdad una columna con la
   siguiente: red capa 1 (después de atención → 8 neuronas), red capa 2 (8 → 4) y moldes (4 → 16
   puntajes). Pregunta/clave/valor no llevan hilos en fila porque las tres leen la misma entrada.
   Se agregó la columna «después de atención» (antes + mezcla) antes de la red. Zoom con la rueda
   del mouse o los botones + y −.
7. ✅ **Cada hilo pasa por su perilla:** los hilos ya no cruzan la placa al azar. El hilo de la
   neurona *i* a la neurona *j* atraviesa la placa justo en la casilla fila *i*, columna *j*: el
   número que lo multiplica. Así placa e hilos son un solo dibujo. Se agregó correr la cámara
   (clic derecho o Shift + arrastrar) y el escenario ocupa casi toda la pantalla.
8. ✅ **Recorrido real del transformer (revisión 2026-12-11):** la vista anterior era una sola fila
   de placas con una sola palabra, y eso no es un transformer. Ahora:
   - **Carriles:** entre placas hay matrices de neuronas, **una columna por palabra** (las 4 a la vez).
   - **Pregunta, clave y valor lado a lado**, leyendo el mismo carril de «palabra + posición».
   - **Atención:** placa punteada de % (fila = quién mira, columna = de quién toma; vacía hacia
     adelante). A cada casilla llegan la pregunta de quien mira y la clave de la otra (hilos grises),
     y el valor de la otra pasa por esa casilla hacia la «mezcla», **tan grueso como el %**.
   - «antes + mezcla» con su atajo punteado; la red por carril con su atajo; los moldes solo desde
     la última palabra.
   - Los hilos se dibujan para **una palabra** (la última, o la que se toque arriba en la entrada).
9. … falta: los ajustes (b1, b2, bs) en las placas, para que la suma de los hilos dé el círculo.

Decisiones de diseño (debate 2026-12-11):
- **Placas = perillas** (lo que se aprende), en 3/4. **Datos que pasan** (palabras, números,
  vectores) = planos de frente, entre placas.
- Una placa **es** un manojo de cables: celda fila *i*, columna *j* = cable del nodo *i* a la
  neurona *j*. Al abrir una placa se ve primero **como cables** (la cuenta se deduce mirando) y
  la tabla queda como segunda vista. Sin interruptor general (serían 284 cables a la vez).
- La cuenta se dibuja: cada cable deja una **barrita** (número × perilla) que se apila en la
  neurona; las negativas restan desde la punta; el ajuste es una barrita gris; ReLU corta lo negativo.
- Las neuronas de la Red van entre la placa capa 1 y la capa 2, como columna de nodos.
- Botón «Planos →» en el index para llegar a esta página.

### Pedagogía: el modelo crece de a poco
No separar "partes del modelo" de "entrenamiento": cada parte nueva nace de un error del paso anterior.

1. **Caja negra:** entra texto, sale la próxima palabra.
2. **Tabla de conteo (bigramas):** entrenar = contar. Falla porque solo mira la última palabra.
3. **Red con embeddings 2D:** ya no se puede contar → ajustar perillas, la curva de error baja.
4. **Atención:** el modelo aprende a mirar atrás.
5. **Mismo modelo + diálogos P:/R:** = mini-chatbot.

### Corpus "cavernícola"
- Lenguaje de ~15–20 palabras y ~20 frases, tokens = **palabras** (se lee desde el paso 1).
- Frases diseñadas para que los modelos simples **fallen a propósito**
  (ej.: después de "buscar", ¿*carne* o *fuego*? depende de si dijo *hambre* o *frío*).
- Diálogos con marcas `P:` / `R:` para que el modelo "responda preguntas":
  `P: qué gustar comer hombre ? R: carne .`
- Muestra alucinaciones: preguntas sobre cosas que nunca vio.

### Gran final con datos reales
- Mismo tipo de modelo entrenado con un corpus descargado.
- Candidato favorito: **lista de ciudades/pueblos de Paraguay** → inventa pueblos que suenan paraguayos.
- Alternativas: nombres de persona, Don Quijote (Gutenberg), TinyStories en español.

## Por definir ❓

- [ ] **Definir el modelo:** ¿qué pasos incluimos? ¿llegamos hasta atención?
- [ ] ¿Cómo se elige el nivel del modelo (tabla / red / atención) en la interfaz?
- [ ] Tokens: ¿letras, palabras o un selector con las dos?
- [ ] Confirmar las etapas de uso y de entrenamiento del rayos X.
- [ ] ¿Animación de "llevar el modelo" de entrenamiento a uso?
- [ ] Curva de error en el resultado del entrenamiento (desde el nivel red).
- [ ] Detalles visuales del v0: la fila activa en modo uso se ve pesada; el "." de la tabla se ve chico.
- [ ] ¿Qué muestra cada sección (datos / modelo / chat) y cómo se navega entre pasos?
- [ ] Corpus cavernícola definitivo (vocabulario + frases + diálogos).
- [ ] Corpus real para el final (y su fuente/licencia).
- [ ] ¿La demo vive aparte o también se embebe en el deck de la Parte 2?
- [ ] ¿El público ve código o solo animaciones?

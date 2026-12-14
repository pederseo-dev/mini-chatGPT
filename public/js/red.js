// Modelo nivel 2: un mini-transformer de UN bloque.
//
//   tokens → [ embedding + posición ] → [ atención ] → [ red neuronal ] → [ salida ] → probabilidades
//
// Tamaños (ver docs/IDEAS.md):  vocab 16 · contexto 4 · embedding 4 · 1 cabeza · MLP 4→8→4
//
// Cada número del modelo es un "Valor" que recuerda de dónde salió. Así, después de
// calcular el error, podemos ir hacia atrás y saber cuánto mover cada perilla (backpropagation).

// Separa un texto en palabras (tokens).
export function tokenizar(texto) {
  return texto.trim().toLowerCase().split(/\s+/).filter(Boolean);
}

// ------------------------------------------------------------------ Valor (autograd)
export class Valor {
  constructor(dato, hijos = [], atras = null) {
    this.dato = dato;
    this.grad = 0;
    this.hijos = hijos;
    this.atras = atras;   // cómo repartir el gradiente entre los hijos
  }
  mas(o) {
    o = o instanceof Valor ? o : new Valor(o);
    const r = new Valor(this.dato + o.dato, [this, o]);
    r.atras = () => { this.grad += r.grad; o.grad += r.grad; };
    return r;
  }
  por(o) {
    o = o instanceof Valor ? o : new Valor(o);
    const r = new Valor(this.dato * o.dato, [this, o]);
    r.atras = () => { this.grad += o.dato * r.grad; o.grad += this.dato * r.grad; };
    return r;
  }
  relu() {
    const r = new Valor(Math.max(0, this.dato), [this]);
    r.atras = () => { this.grad += (this.dato > 0 ? 1 : 0) * r.grad; };
    return r;
  }
  exp() {
    const e = Math.exp(this.dato);
    const r = new Valor(e, [this]);
    r.atras = () => { this.grad += e * r.grad; };
    return r;
  }
  log() {
    const r = new Valor(Math.log(this.dato), [this]);
    r.atras = () => { this.grad += (1 / this.dato) * r.grad; };
    return r;
  }
  inversa() {
    const r = new Valor(1 / this.dato, [this]);
    r.atras = () => { this.grad += (-1 / (this.dato * this.dato)) * r.grad; };
    return r;
  }
  // Backpropagation: recorre el cálculo al revés repartiendo el gradiente.
  haciaAtras() {
    const orden = [];
    const vistos = new Set();
    const pila = [[this, false]];
    while (pila.length) {
      const [v, listo] = pila.pop();
      if (listo) { orden.push(v); continue; }
      if (vistos.has(v)) continue;
      vistos.add(v);
      pila.push([v, true]);
      for (const h of v.hijos) if (!vistos.has(h)) pila.push([h, false]);
    }
    this.grad = 1;
    for (let i = orden.length - 1; i >= 0; i--) if (orden[i].atras) orden[i].atras();
  }
}

// ------------------------------------------------------------------ ayudas de álgebra
const sumar = (vs) => vs.reduce((a, b) => a.mas(b));
const punto = (a, b) => sumar(a.map((x, i) => x.por(b[i])));
// vector (n) × matriz (n × m) → vector (m)
const porMatriz = (vec, M) => M[0].map((_, j) => sumar(vec.map((x, i) => x.por(M[i][j]))));
const sumaVec = (a, b) => a.map((x, i) => x.mas(b[i]));

function softmax(vs) {
  const max = Math.max(...vs.map((v) => v.dato));        // solo para estabilidad numérica
  const e = vs.map((v) => v.mas(-max).exp());
  const inv = sumar(e).inversa();
  return e.map((x) => x.por(inv));
}

// Números al azar repetibles (misma "semilla" → mismo modelo recién nacido).
function azarConSemilla(semilla) {
  let s = semilla >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ------------------------------------------------------------------ el modelo
// Tamaños por defecto. Se pueden cambiar desde la configuración (requiere modelo nuevo).
export const TAMANOS = { contexto: 4, embedding: 4, ocultas: 8 };

export function crearRed(vocab, semilla = 7, tamanos = TAMANOS) {
  const azar = azarConSemilla(semilla);
  const normal = () => Math.sqrt(-2 * Math.log(azar() + 1e-9)) * Math.cos(2 * Math.PI * azar());
  const matriz = (filas, cols, escala) =>
    Array.from({ length: filas }, () => Array.from({ length: cols }, () => new Valor(normal() * escala)));
  const vector = (n) => Array.from({ length: n }, () => new Valor(0));

  const { contexto: C, embedding: d, ocultas: h } = tamanos;
  const V = vocab.length;
  const p = {
    palabras: matriz(V, d, 0.5),   // embedding de cada palabra
    posicion: matriz(C, d, 0.5),   // embedding de cada posición
    Wq: matriz(d, d, 0.5),         // atención: pregunta
    Wk: matriz(d, d, 0.5),         // atención: clave
    Wv: matriz(d, d, 0.5),         // atención: valor
    W1: matriz(d, h, 0.5), b1: vector(h),   // red neuronal: capa oculta
    W2: matriz(h, d, 0.3), b2: vector(d),   // red neuronal: vuelta al tamaño del embedding
    Ws: matriz(d, V, 0.5), bs: vector(V),   // salida: un número por palabra
  };
  const perillas = Object.values(p).flat(2);
  return { vocab, tamanos: { ...tamanos }, p, perillas };
}

// Cuántas perillas tendría un modelo (sin crearlo), para mostrar en la configuración.
export function contarPerillas(V, { contexto: C, embedding: d, ocultas: h }) {
  return V * d + C * d + 3 * d * d + d * h + h + h * d + d + d * V + V;
}

// El cálculo hacia adelante, por etapas. Es un generador: en cada `yield` se detiene
// y entrega lo que acaba de calcular, para que el rayos X lo dibuje.
// Devuelve la probabilidad de cada palabra para la ÚLTIMA posición.
// Con `soloUltima`, la red neuronal procesa solo la última palabra: da el mismo resultado
// (las otras copias no se usan para predecir) y es más rápido para el automático.
export function* adelante(red, todos, { soloUltima = false } = {}) {
  const { p } = red;
  const ids = todos.slice(-red.tamanos.contexto);   // solo ve las últimas palabras
  const d = red.tamanos.embedding;

  yield { etapa: 'tokens', ids };

  // 1 · Embedding: cada token se convierte en d números (palabra + posición)
  const xPal = ids.map((id) => p.palabras[id]);
  const xPos = ids.map((_, i) => p.posicion[i]);
  const x = ids.map((_, i) => sumaVec(xPal[i], xPos[i]));
  yield { etapa: 'embedding', xPal, xPos, x };

  // 2 · Atención: cada token mira a los anteriores (y a sí mismo)
  const q = x.map((xi) => porMatriz(xi, p.Wq));
  const k = x.map((xi) => porMatriz(xi, p.Wk));
  const v = x.map((xi) => porMatriz(xi, p.Wv));
  const escala = 1 / Math.sqrt(d);
  const pesos = q.map((qi, i) => softmax(k.slice(0, i + 1).map((kj) => punto(qi, kj).por(escala))));
  const a = pesos.map((fila) => v[0].map((_, c) => sumar(fila.map((w, j) => w.por(v[j][c])))));
  const r = x.map((xi, i) => sumaVec(xi, a[i]));        // conexión residual: x + atención
  yield { etapa: 'atencion', q, k, v, pesos, a, r };

  // 3 · Red neuronal: la MISMA red (las mismas perillas) para cada palabra, por separado.
  //     No mezcla palabras: eso ya lo hizo la atención.
  const pasan = soloUltima ? r.slice(-1) : r;
  const oculta = pasan.map((ri) => sumaVec(porMatriz(ri, p.W1), p.b1).map((z) => z.relu()));
  const y = pasan.map((ri, i) => sumaVec(ri, sumaVec(porMatriz(oculta[i], p.W2), p.b2)));   // + residual
  yield { etapa: 'red', entrada: pasan, oculta, salida: y };

  // 4 · Salida: un puntaje por palabra → probabilidades (predice con la ÚLTIMA palabra)
  const puntajes = sumaVec(porMatriz(y.at(-1), p.Ws), p.bs);
  const probs = softmax(puntajes);
  yield { etapa: 'salida', puntajes, probs };

  return probs;
}

// Correr un generador hasta el final, sin pausas.
export function correr(gen) {
  let r = gen.next();
  while (!r.done) r = gen.next();
  return r.value;
}

// Ajustar perillas: descenso del gradiente (SGD) con tope.
//
//   perilla nueva = perilla − tasa × gradiente
//
// Tope: si todos los pasos juntos son más grandes que `tope`, se achican en la misma
// proporción. Así el modelo nunca da un "paso gigante" que lo desarme.
// Con tope = null no hay límite (útil para mostrar por qué hace falta).
export const OPTIMIZADOR = { tasa: 0.2, tope: 1 };

export function ajustar(red, { tasa, tope } = OPTIMIZADOR) {
  const tamano = Math.sqrt(red.perillas.reduce((s, w) => s + w.grad * w.grad, 0));
  const achique = tope && tamano > tope ? tope / tamano : 1;
  for (const w of red.perillas) {
    w.dato -= tasa * w.grad * achique;
    w.grad = 0;
  }
  return { tamano, achique };   // "grad norm" y cuánto hubo que achicar
}

// Ejemplos de entrenamiento: hasta `contexto` palabras → la palabra que sigue.
export function crearEjemplos(tokens, vocab, contexto = TAMANOS.contexto) {
  const ids = tokens.map((t) => vocab.indexOf(t));
  const ejemplos = [];
  for (let i = 1; i < ids.length; i++) {
    ejemplos.push({ contexto: ids.slice(Math.max(0, i - contexto), i), respuesta: ids[i] });
  }
  return ejemplos;
}

// Un ejemplo completo de entrenamiento, sin pausas (batch size = 1).
// Devuelve las métricas reales del paso.
export function entrenarEjemplo(red, ejemplo, optimizador = OPTIMIZADOR) {
  const probs = correr(adelante(red, ejemplo.contexto, { soloUltima: true }));
  const datos = probs.map((v) => v.dato);
  const acierto = datos.indexOf(Math.max(...datos)) === ejemplo.respuesta;
  const error = probs[ejemplo.respuesta].log().por(-1);   // loss: entropía cruzada
  error.haciaAtras();                                     // backpropagation
  const { tamano, achique } = ajustar(red, optimizador);
  return { loss: error.dato, acierto, tamano, achique };
}

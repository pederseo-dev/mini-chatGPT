// Vista "planos": la máquina en 3D, cruda: siempre se ven los números.
//
//   Placas (borde sólido) = tablas de perillas.   Placas punteadas = datos que se calculan ahora.
//   Matrices de neuronas = lo que pasa entre placas: UNA COLUMNA (carril) POR PALABRA, todas a la vez.
//
//   Recorrido real del modelo (ver red.js):
//     palabras (elegir columna) + posición (sumar)  →  X
//     X → pregunta, clave y valor, LADO A LADO (las tres leen lo mismo)  →  P, C, V
//     atención: cada palabra mira a las anteriores: P·C → % → mezcla de los V  →  mezcla
//     antes + mezcla (atajo)  →  R
//     red, palabra por palabra: capa 1 → 8 neuronas → capa 2 (+ atajo)  →  Y
//     moldes, solo con la última palabra  →  16 puntajes
//
//   Hilos: se dibujan para UNA palabra (el carril elegido; se elige tocando la palabra arriba).
//   Cada hilo pasa por su perilla: cruza la placa en la casilla que lo multiplica.
//   Tocar una placa la trae de frente; arrastrar gira; clic derecho o Shift corre; rueda acerca.
import { tokenizar, crearRed, adelante, TAMANOS } from './red.js';

const SEMILLA = 5003;
const COLORES_PALABRA = ['#7964ce', '#1d9e75', '#d85a30', '#d4537e', '#378add', '#ba7517'];
const PASO = 95;                // distancia en profundidad entre una pieza y la siguiente
const ANCHO_QKV = 300;          // separación a lo ancho entre pregunta, clave y valor
const PERSPECTIVA = 1500;       // igual que en planos.css
const CAMARA_GENERAL = { rx: -32, ry: 38, lejos: 1300, px: 0, py: 40 };
const POSITIVO = '#5b45b8', NEGATIVO = '#c2461c', MEZCLA = '#d85a30';

const estado = { vocab: [], red: null, texto: 'yo tener hambre . yo buscar', afuera: null, carril: null, ...CAMARA_GENERAL };
const $ = (id) => document.getElementById(id);
const fmt = (x) => (Math.abs(x) < 0.005 ? 0 : x).toFixed(2);
const colorDe = (k) => COLORES_PALABRA[k % COLORES_PALABRA.length];
// Un número pintado: violeta si es positivo, naranja si es negativo; más fuerte cuanto más grande.
const numero = (v) => `<span class="pl-num" style="color:${v >= 0 ? POSITIVO : NEGATIVO};opacity:${(0.45 + Math.min(1, Math.abs(v)) * 0.55).toFixed(2)}">${fmt(v)}</span>`;
const porcentaje = (p) => p === null ? '<span class="pl-num pl-vacio">·</span>'
  : `<span class="pl-num" style="color:${MEZCLA};opacity:${(0.35 + p * 0.65).toFixed(2)}">${Math.round(p * 100)}%</span>`;

// ------------------------------------------------------------------ datos
async function iniciar() {
  const frases = await (await fetch('/api/corpus/cavernicola')).json();
  estado.vocab = [...new Set(frases.flatMap(tokenizar))];
  estado.red = crearRed(estado.vocab, SEMILLA, TAMANOS);
  const entrada = $('texto');
  entrada.value = estado.texto;
  entrada.oninput = () => { estado.texto = entrada.value; estado.afuera = null; estado.carril = null; dibujar(); };
  // Tocar una palabra de la entrada elige su carril: sus hilos se dibujan.
  $('entrada-cols').onclick = (e) => {
    const col = e.target.closest('[data-carril]');
    if (!col) return;
    estado.carril = Number(col.dataset.carril);
    dibujar();
  };
  dibujar();
  prepararCamara();
}

// Las palabras de la frase: su número de vocabulario (o -1) y su carril si entran al modelo
// (solo mira las últimas `contexto` palabras conocidas).
function palabrasDe(texto) {
  const todas = tokenizar(texto).map((w, k) => ({ w, k, id: estado.vocab.indexOf(w), color: colorDe(k), lugar: -1 }));
  todas.filter((p) => p.id >= 0).slice(-TAMANOS.contexto).forEach((p, lugar) => { p.lugar = lugar; });
  return todas;
}

const valores = (M) => M.map((fila) => fila.map((v) => v.dato));
const trasponer = (M) => M[0].map((_, j) => M.map((fila) => fila[j]));
const datos = (vecs) => vecs.map((vec) => vec.map((v) => v.dato));

// La cuenta de verdad, etapa por etapa, para todas las palabras.
function trazaDe(ids) {
  const t = {};
  for (const paso of adelante(estado.red, ids)) t[paso.etapa] = paso;
  return t;
}

// Las piezas de la máquina. Cada una tiene su fila en profundidad (z, en pasos) y su lugar a lo ancho (x).
//   placa: tabla de perillas (o de datos, si `datos`), columnas = vectores parados.
//   matriz: neuronas, un carril (columna) por palabra.
//   hilos: [desde, placa, hasta] → de un carril de una matriz, por las casillas de la placa, al mismo carril de otra.
function piezasDe(entran) {
  const { p } = estado.red, V = estado.vocab, n = entran.length;
  const t = trazaDe(entran.map((q) => q.id));
  const colores = entran.map((q) => q.color);
  const marcaPal = new Map(), marcaPos = new Map();
  entran.forEach(({ id, color, lugar }) => { if (!marcaPal.has(id)) marcaPal.set(id, color); marcaPos.set(lugar, color); });
  const placa = (id, titulo, cols, z, extra = {}) => ({ tipo: 'placa', id, titulo, cols, z, x: 0, ...extra });
  const matriz = (id, etiqueta, carriles, z, x = 0) => ({ tipo: 'matriz', id, etiqueta, carriles, colores, z, x });
  const { atencion: at, red } = t;
  const y = datos(red.salida), r = datos(at.r);
  // % de atención: columna = de quién toma (j), fila = quién mira (i). Vacío si j está después de i.
  const pct = entran.map((_, j) => entran.map((_, i) => (j <= i ? at.pesos[i][j].dato : null)));
  return [
    placa('palabras', 'palabras', valores(p.palabras), 0, { nombres: V, marca: marcaPal }),
    placa('posicion', 'posición', valores(p.posicion), 1, { nombres: p.posicion.map((_, i) => `${i + 1}.º`), marca: marcaPos }),
    matriz('X', 'palabra + posición', datos(t.embedding.x), 2),
    placa('Wq', 'pregunta', trasponer(valores(p.Wq)), 3.3, { x: -ANCHO_QKV }),
    placa('Wk', 'clave', trasponer(valores(p.Wk)), 3.3),
    placa('Wv', 'valor', trasponer(valores(p.Wv)), 3.3, { x: ANCHO_QKV }),
    matriz('Q', 'pregunta', datos(at.q), 4.6, -ANCHO_QKV),
    matriz('K', 'clave', datos(at.k), 4.6),
    matriz('V', 'valor', datos(at.v), 4.6, ANCHO_QKV),
    placa('pct', 'atención: cuánto toma cada palabra de las otras', pct, 6, {
      datos: true, formato: porcentaje, nombres: entran.map((q) => `de ${q.w}`), filas: entran.map((q) => q.w) }),
    matriz('A', 'mezcla (% × valor)', datos(at.a), 7.2),
    matriz('R', 'antes + mezcla', r, 8.2),
    placa('W1', 'red · capa 1', trasponer(valores(p.W1)), 9.4),
    matriz('H', '8 neuronas', datos(red.oculta), 10.6),
    placa('W2', 'red · capa 2', trasponer(valores(p.W2)), 11.8),
    matriz('Y', 'sale de la red + atajo', y, 13),
    placa('Ws', 'moldes (solo la última palabra)', trasponer(valores(p.Ws)), 14.2, { nombres: V }),
    { ...matriz('S', `puntajes después de «${entran.at(-1).w}»`, [datos([t.salida.puntajes])[0]], 15.4), colores: [colores.at(-1)], soloUltima: true },
  ];
}

// ------------------------------------------------------------------ dibujo
function columnaEntrada({ w, id, color, lugar }) {
  const nota = id < 0 ? 'no está en el vocabulario' : lugar < 0 ? `no entra: mira solo las últimas ${TAMANOS.contexto}` : '';
  const elegida = lugar >= 0 && lugar === estado.carril;
  return `<div class="pl-col${id < 0 || lugar < 0 ? ' desconocida' : ''}${elegida ? ' elegida' : ''}" style="--c:${color}"
    ${lugar >= 0 ? `data-carril="${lugar}" title="ver los hilos de «${w}»"` : ''}>
    <span class="pl-palabra">${w}</span><span class="pl-baja">↓</span>
    <span class="pl-id">${id < 0 ? '?' : id}</span>
    ${nota ? `<small>${nota}</small>` : ''}</div>`;
}

function htmlPlaca({ id, titulo, cols, nombres, filas, marca, datos: esDato, formato = numero }, n) {
  const columnas = cols.map((col, j) => {
    const c = marca?.get(j);
    return `<div class="pl-pcol${c ? ' usada' : ''}"${c ? ` style="--c:${c}"` : ''}>
      ${col.map(formato).join('')}${nombres ? `<em>${nombres[j]}</em>` : ''}</div>`;
  }).join('');
  const cuantas = esDato ? '' : `<small>${cols.length} × ${cols[0].length} = ${cols.length * cols[0].length} perillas</small>`;
  const rotulos = filas ? `<div class="pl-pcol pl-rotulos">${filas.map((f) => `<span class="pl-num">${f} →</span>`).join('')}</div>` : '';
  return `<div class="pl-placa${esDato ? ' datos' : ''}" data-n="${n}" data-id="${id}">
    <div class="pl-placa-tit">${titulo} ${cuantas}</div>
    <div class="pl-pcols">${rotulos}${columnas}</div></div>`;
}

// Una matriz de neuronas: un carril (columna de circulitos) por palabra.
function htmlMatriz({ id, etiqueta, carriles, colores }) {
  return `<div class="pl-matriz" data-id="${id}">
    <small class="pl-nodos-etq">${etiqueta}</small>
    ${carriles.map((vec, k) => `<div class="pl-carril" style="--c:${colores[k]}">
      ${vec.map((v) => `<span class="pl-nodo">${numero(v)}</span>`).join('')}</div>`).join('')}</div>`;
}

function dibujar() {
  const palabras = palabrasDe(estado.texto);
  const entran = palabras.filter((q) => q.lugar >= 0);
  if (estado.carril === null || estado.carril >= entran.length) estado.carril = entran.length - 1;
  $('entrada-cols').innerHTML = palabras.map(columnaEntrada).join('');
  const mundo = $('mundo');
  if (!entran.length) { mundo.innerHTML = ''; return; }
  const piezas = piezasDe(entran);
  const ultimaZ = Math.max(...piezas.map((pz) => pz.z));
  const zDe = (pz) => (pz.z - ultimaZ / 2) * PASO;   // la primera atrás, la última adelante
  let n = 0;
  mundo.innerHTML = `<div class="pl-piso"></div>` + piezas.map((pz) =>
    (pz.tipo === 'placa' ? htmlPlaca(pz, n++) : htmlMatriz(pz))).join('');
  // Cada pieza en su lugar: centrada en (x, 0) y a su profundidad.
  piezas.forEach((pz) => {
    const el = mundo.querySelector(`[data-id="${pz.id}"]`);
    pz.el = el;
    el.dataset.x = pz.x; el.dataset.z = zDe(pz);
    el.style.left = `${pz.x - el.offsetWidth / 2}px`;
    el.style.top = `${-el.offsetHeight / 2}px`;
  });
  mundo.insertAdjacentHTML('beforeend', `<div class="pl-hilos">${hilos(piezas, entran.length)}</div>`);
  const largo = ultimaZ * PASO + 260;
  Object.assign(mundo.querySelector('.pl-piso').style, { width: `${2 * ANCHO_QKV + 420}px`, height: `${largo}px`,
    left: `${-ANCHO_QKV - 210}px`, top: `${-largo / 2}px` });
  ubicar();
}

// ------------------------------------------------------------------ hilos
// Puntos en el espacio de la máquina: x a lo ancho, y para abajo, z en profundidad.
// offsetLeft/offsetTop de un hijo se miden desde la pieza (su offsetParent); se suma el borde.
function puntoEn(pieza, hijo) {
  return [parseFloat(pieza.style.left) + pieza.clientLeft + hijo.offsetLeft + hijo.offsetWidth / 2,
    parseFloat(pieza.style.top) + pieza.clientTop + hijo.offsetTop + hijo.offsetHeight / 2, Number(pieza.dataset.z)];
}
const nodosDe = (matriz, k) => [...matriz.querySelectorAll('.pl-carril')[k].querySelectorAll('.pl-nodo')].map((nd) => puntoEn(matriz, nd));
const centroDe = (puntos) => [0, 1, 2].map((e) => puntos.reduce((s, q) => s + q[e], 0) / puntos.length);
const casillaDe = (placa, i, j) => puntoEn(placa, placa.querySelectorAll('.pl-pcol:not(.pl-rotulos)')[j].querySelectorAll('.pl-num')[i]);

// Un tramo recto de un punto a otro: una rayita (div) girada en 3D.
function tramo([x1, y1, z1], [x2, y2, z2], color, opacidad, grosor = 1.5, punteado = false) {
  const dx = x2 - x1, dy = y2 - y1, dz = z2 - z1, largo = Math.hypot(dx, dy, dz);
  if (largo < 1) return '';
  const giroY = Math.atan2(-dz, dx), giroZ = Math.asin(dy / largo);
  return `<i class="pl-hilo${punteado ? ' punteado' : ''}" style="--hc:${color};opacity:${opacidad.toFixed(2)};height:${grosor}px;width:${largo.toFixed(1)}px;transform:translate3d(${x1}px,${y1}px,${z1}px) rotateY(${giroY}rad) rotateZ(${giroZ}rad)"></i>`;
}
const colorPerilla = (w) => (w >= 0 ? POSITIVO : NEGATIVO);
const fuerza = (w) => 0.15 + Math.min(1, Math.abs(w)) * 0.6;

// Hilos de una placa de perillas para un carril: neurona i de entrada → casilla (i, j) → neurona j de salida.
function hilosPorPlaca(desde, placa, hasta, kEntra, kSale = kEntra) {
  const a = nodosDe(desde, kEntra), b = nodosDe(hasta, kSale);
  const M = placa.__cols;
  return a.flatMap((pa, i) => b.map((pb, j) => {
    const w = M[j][i], c = casillaDe(placa, i, j);
    return tramo(pa, c, colorPerilla(w), fuerza(w)) + tramo(c, pb, colorPerilla(w), fuerza(w));
  })).join('');
}

function hilos(piezas, n) {
  const el = Object.fromEntries(piezas.map((pz) => [pz.id, pz.el]));
  piezas.filter((pz) => pz.tipo === 'placa').forEach((pz) => { pz.el.__cols = pz.cols; });
  const k = estado.carril, ultima = n - 1;
  const centro = (id, carril) => centroDe(nodosDe(el[id], carril));
  let h = '';
  // Pregunta, clave y valor: las tres leen el mismo carril de X.
  h += hilosPorPlaca(el.X, el.Wq, el.Q, k) + hilosPorPlaca(el.X, el.Wk, el.K, k) + hilosPorPlaca(el.X, el.Wv, el.V, k);
  // Atención del carril k: para cada palabra j que puede mirar (j ≤ k), su casilla de % (fila k, columna j)
  // recibe la pregunta de k y la clave de j; y el valor de j pasa por esa casilla hacia la mezcla de k,
  // tan grueso como el %.
  const pct = piezas.find((pz) => pz.id === 'pct').cols;
  for (let j = 0; j <= k; j++) {
    const c = casillaDe(el.pct, k, j), p = pct[j][k];
    h += tramo(centro('Q', k), c, '#8a88a8', 0.5, 1) + tramo(centro('K', j), c, '#8a88a8', 0.5, 1);
    h += tramo(centro('V', j), c, MEZCLA, 0.25 + p * 0.7, 1 + p * 6) + tramo(c, centro('A', k), MEZCLA, 0.25 + p * 0.7, 1 + p * 6);
  }
  // Atajo: antes (X) + mezcla (A) = R.
  h += tramo(centro('A', k), centro('R', k), '#8a88a8', 0.6, 2) + tramo(centro('X', k), centro('R', k), '#8a88a8', 0.5, 2, true);
  // Red, palabra por palabra (el mismo carril), con su atajo de R a Y.
  h += hilosPorPlaca(el.R, el.W1, el.H, k) + hilosPorPlaca(el.H, el.W2, el.Y, k);
  h += tramo(centro('R', k), centro('Y', k), '#8a88a8', 0.5, 2, true);
  // Moldes: solo la última palabra predice.
  h += hilosPorPlaca(el.Y, el.Ws, el.S, ultima, 0);
  return h;
}

// ------------------------------------------------------------------ cámara
// Cuánto se acerca a la cámara la placa elegida: lo justo para que ocupe ~80% del ancho.
function cercania(el) {
  const escala = Math.min(1.8, Math.max(0.8, (0.8 * $('escenario').clientWidth) / el.offsetWidth));
  return estado.lejos + PERSPECTIVA * (1 - 1 / escala);
}

// Ubica la cámara y cada pieza. La placa elegida se trae frente a la cámara
// deshaciendo el giro de la máquina (primero vuelve al centro a lo ancho).
function ubicar() {
  const { rx, ry, afuera, lejos, px, py } = estado;
  const mundo = $('mundo');
  mundo.style.transform = `translate(${px}px, ${py}px) translateZ(${-lejos}px) rotateX(${rx}deg) rotateY(${ry}deg)`;
  mundo.querySelectorAll('.pl-placa').forEach((el, n) => {
    const elegida = n === afuera;
    el.classList.toggle('afuera', elegida);
    el.classList.toggle('apagada', afuera !== null && !elegida);
    el.style.transform = elegida
      ? `translate3d(${-el.dataset.x}px, 0px, 0px) rotateY(${-ry}deg) rotateX(${-rx}deg) translate3d(0px, 0px, ${cercania(el)}px)`
      : `translate3d(0px, 0px, 0px) rotateY(0deg) rotateX(0deg) translate3d(0px, 0px, ${el.dataset.z}px)`;
  });
  mundo.querySelectorAll('.pl-matriz').forEach((el) => {
    el.classList.toggle('apagada', afuera !== null);
    el.style.transform = `translate3d(0px, 0px, ${el.dataset.z}px)`;
  });
  mundo.querySelector('.pl-hilos')?.classList.toggle('apagada', afuera !== null);
}

function prepararCamara() {
  const vp = $('escenario');
  let toque = null;
  vp.onpointerdown = (e) => {
    if (e.target.closest('.pl-controles')) return;
    // Clic derecho o Shift: correr la cámara. Si no: girar.
    toque = { x: e.clientX, y: e.clientY, rx: estado.rx, ry: estado.ry, px: estado.px, py: estado.py,
      correr: e.button === 2 || e.shiftKey, movio: 0 };
    vp.setPointerCapture(e.pointerId);
  };
  vp.onpointermove = (e) => {
    if (!toque) return;
    const dx = e.clientX - toque.x, dy = e.clientY - toque.y;
    toque.movio = Math.max(toque.movio, Math.abs(dx) + Math.abs(dy));
    if (toque.movio < 5) return;
    vp.classList.add('arrastrando');
    if (toque.correr) { estado.px = toque.px + dx; estado.py = toque.py + dy; } else {
      estado.ry = toque.ry + dx * 0.3;
      estado.rx = Math.max(-75, Math.min(75, toque.rx - dy * 0.3));
    }
    ubicar();
  };
  vp.onpointerup = (e) => {
    vp.classList.remove('arrastrando');
    const fue = toque; toque = null;
    if (!fue || fue.movio >= 5) return;
    // Un toque sin arrastrar: traer o devolver la placa tocada (la que se ve adelante).
    const el = document.elementsFromPoint(e.clientX, e.clientY).map((x) => x.closest('.pl-placa')).find(Boolean);
    const n = el ? Number(el.dataset.n) : null;
    estado.afuera = n === estado.afuera ? null : n;
    ubicar();
  };
  vp.oncontextmenu = (e) => e.preventDefault();
  $('vista-general').onclick = () => { estado.afuera = null; Object.assign(estado, CAMARA_GENERAL); ubicar(); };
  // Zoom: la rueda del mouse (o los botones) acerca y aleja la cámara.
  const zoom = (cuanto) => { estado.lejos = Math.max(-500, Math.min(2600, estado.lejos + cuanto)); ubicar(); };
  vp.addEventListener('wheel', (e) => { e.preventDefault(); zoom(e.deltaY > 0 ? 60 : -60); }, { passive: false });
  $('acercar').onclick = () => zoom(-150);
  $('alejar').onclick = () => zoom(150);
}

iniciar();

// Interfaz de la red neuronal con rayos X: una MÁQUINA de pisos, TODA a la vista desde el arranque
// (con sus perillas): el modelo ya existe, los datos solo lo atraviesan. "Siguiente paso" hace caer
// los datos un piso y el cálculo REAL avanza una etapa (es un generador que se pausa). Al entrenar,
// el error SUBE por los mismos pisos (backpropagation) y al final todas las perillas se ajustan ahí mismo.
// "Automático" descarta lo que estaba a medias y corre desde cero, completo.
import {
  tokenizar,
  crearRed, adelante, correr, ajustar, crearEjemplos, entrenarEjemplo, contarPerillas, TAMANOS, OPTIMIZADOR,
} from './red.js';

const $ = (id) => document.getElementById(id);

// Con SGD, a veces un modelo arranca con perillas "de mala suerte" y se traba (pasa de verdad).
// Con «semilla probada» arranca siempre igual; con «al azar», cada modelo nuevo es distinto.
const SEMILLA_SEGURA = 5003;

// Velocidad del automático: cuántos ejemplos entrena en cada tic (como mucho ~40 ms por tic).
const VELOCIDADES = [
  { nombre: 'Muy lenta', ejemplos: 1 },
  { nombre: 'Lenta', ejemplos: 5 },
  { nombre: 'Normal', ejemplos: 25 },
  { nombre: 'Rápida', ejemplos: 100 },
  { nombre: 'Máxima', ejemplos: Infinity },
];

const estado = {
  modo: 'entrenar',
  corpus: [],            // corpus disponibles: [{ nombre, frases }]
  vocab: [],
  ejemplos: [],
  red: null,
  // configuración
  config: {
    // modelo (requiere modelo nuevo)
    corpus: 'cavernicola',
    tamanos: { ...TAMANOS },
    semilla: 'probada',
    // en vivo
    tasa: OPTIMIZADOR.tasa,
    tope: true,
    maxEpochs: 200,
    lossObjetivo: 0.05,
    velocidad: 2,
  },
  editando: false,       // editor de corpus abierto
  // paso a paso
  gen: null,
  traza: {},             // lo que calculó cada piso: { [id del piso]: datos }
  etapa: null,           // piso actual
  reloj: null,
  abiertas: new Set(),   // cajitas abiertas (por dentro de un piso): 'moldes'
  foco: null,            // el número clickeado cuya cuenta se muestra: 'qkv:q:2', 'red:k:capa:j', 'moldes:j'
  qkvAbierta: null,      // qué máquina de la atención está desplegada: 'q' (Pregunta), 'k' (Clave), 'v' (Valor)
  palabraQKV: null,      // qué palabra se mira dentro de la máquina desplegada (null = la última)
  palabraAtt: null,      // Atención: qué palabra se sigue de arriba abajo (null = la última, la que predice)
  pasoQKV: null,         // «Paso a paso»: cuántas perillas ya se usaron (null = todas)
  relojQKV: null,
  maqAbiertas: new Set(), // Red / Salida: qué máquinas tienen la lupa abierta: 'red', 'moldes'
  palabraRed: null,      // (viejo) qué palabra se mira dentro de la lupa de la Red
  attAbierta: false,     // Atención: la caja compartida abierta (nivel 1: Q K V por palabra + la tabla)
  attVista: 'qkv',       // Atención, nivel 1: qué zoom está abierto: 'qkv' (las redes) o 'tabla'
  attQKV: null,          // Atención, nivel 1: de qué palabra están desplegadas las 3 redes Q K V
  attCuenta: null,       // Atención, nivel 1: la cuenta abierta: { tipo: 'cas', cq, r } o { tipo: 'mez', k }
  embZoom: false,        // Embedding: la suma palabra + posición abierta
  salZoom: false,        // Salida: los moldes abiertos con sus hilos (nivel 1)
  redZoom: null,     // Red neuronal: qué palabra está abierta con sus hilos (null = ninguna, vista base)
  // entrenamiento: métricas reales
  siguienteEjemplo: 0,
  ejemplo: null,
  step: 0,
  epoch: 0,              // epochs completos
  tokensVistos: 0,
  acum: null,            // acumuladores del epoch en curso
  historia: [],          // por epoch: { loss, acc, ppl }
  log: [],
  velocidadReal: 0,      // ejemplos por segundo (automático)
  muestra: '',
  // uso
  entrada: 'yo tener hambre . yo buscar',
  respuesta: [],
  probs: null,
  elegida: null,
};

const nuevoAcum = () => ({ loss: 0, aciertos: 0, n: 0, norma: 0, recortes: 0 });

// ================================================================ arranque
async function iniciar() {
  estado.corpus = await (await fetch('/api/corpus/')).json();
  $('modo-entrenar').onclick = () => cambiarModo('entrenar');
  $('modo-usar').onclick = () => cambiarModo('usar');
  $('reiniciar').onclick = () => modeloNuevo();
  $('siguiente').onclick = () => { detener(); siguientePaso(); };
  $('auto').onclick = () => (estado.reloj ? detener() : automatico());
  // Cajitas: un click abre o cierra lo que pasa por dentro de un piso.
  // Un click en un número muestra su cuenta (otro click la esconde).
  $('maquina').onclick = (e) => {
    // Atención: elegir la palabra que se sigue de arriba abajo (cierra lo que estaba abierto).
    const attSel = e.target.closest('[data-att-sel]');
    if (attSel) {
      pararPasoQKV();
      Object.assign(estado, { palabraAtt: Number(attSel.dataset.attSel), qkvAbierta: null, foco: null });
      return dibujarMaquina(false);
    }
    // Embedding: abrir la suma palabra + posición; las migas vuelven.
    if (e.target.closest('[data-emb-zoom]')) { estado.embZoom = true; return dibujarMaquina(false); }
    if (e.target.closest('[data-emb-nivel]')) { estado.embZoom = false; return dibujarMaquina(false); }
    // Salida por niveles: abrir los moldes; las migas vuelven.
    if (e.target.closest('[data-sal-zoom]')) {
      Object.assign(estado, { salZoom: true, foco: null });
      return dibujarMaquina(false);
    }
    const salNivel = e.target.closest('[data-sal-nivel]');
    if (salNivel) {
      Object.assign(estado, { salZoom: salNivel.dataset.salNivel === '1', foco: null });
      return dibujarMaquina(false);
    }
    // Atención por niveles: la caja compartida, una estación, lo de adentro; las migas vuelven.
    const attAbrir = e.target.closest('[data-att-abrir]');
    if (attAbrir) {
      Object.assign(estado, { attAbierta: true, attVista: attAbrir.dataset.attVista || 'qkv', attQKV: attAbrir.dataset.attAbrir ? Number(attAbrir.dataset.attAbrir) : null, attCuenta: null, foco: null, qkvAbierta: null });
      return dibujarMaquina(false);
    }
    // Nivel 1: el ícono Q K V de una palabra despliega (o cierra) sus 3 redes.
    const attQKV = e.target.closest('[data-att-qkv]');
    if (attQKV) {
      const k = Number(attQKV.dataset.attQkv);
      Object.assign(estado, { attQKV: estado.attQKV === k ? null : k, foco: null, qkvAbierta: null });
      return dibujarMaquina(false);
    }
    // Nivel 1: una casilla o una mezcla abre (u oculta) su cuenta debajo de la tabla.
    const attCas = e.target.closest('[data-att-cas]');
    const attMez = e.target.closest('[data-att-mez]');
    if (attCas || attMez) {
      const nueva = attCas
        ? { tipo: 'cas', cq: Number(attCas.dataset.attCas.split(':')[0]), r: Number(attCas.dataset.attCas.split(':')[1]) }
        : { tipo: 'mez', k: Number(attMez.dataset.attMez) };
      estado.attCuenta = JSON.stringify(nueva) === JSON.stringify(estado.attCuenta) ? null : nueva;
      return dibujarMaquina(false);
    }
    const attNivel = e.target.closest('[data-att-nivel]');
    if (attNivel) {
      Object.assign(estado, { attAbierta: attNivel.dataset.attNivel === '1', attQKV: null, attCuenta: null, foco: null, qkvAbierta: null });
      return dibujarMaquina(false);
    }
    // Red neuronal: abrir (zoom 1) los hilos de una palabra; tocar la palabra abierta la cierra.
    const nivel = e.target.closest('[data-red-nivel]');
    if (nivel) {
      if (nivel.dataset.redNivel === '0') estado.redZoom = null;
      if (/^(neu|rvu|rsal):/.test(estado.foco || '')) estado.foco = null;
      return dibujarMaquina(false);
    }
    const redZoom = e.target.closest('[data-red-zoom]');
    if (redZoom) {
      const k = Number(redZoom.dataset.redZoom);
      if (/^(neu|rvu|rsal):/.test(estado.foco || '')) estado.foco = null;
      estado.redZoom = estado.redZoom === k ? null : k;
      return dibujarMaquina(false);
    }
    const foco = e.target.closest('[data-foco]');
    if (foco) {
      pararPasoQKV();
      // `data-fijo`: elegir (no alternar), p. ej. los botones de palabra dentro de un detalle abierto.
      const mismo = estado.foco === foco.dataset.foco && foco.dataset.fijo === undefined;
      estado.foco = mismo ? null : foco.dataset.foco;
      // Atención: una cuenta por vez (la barra o la mezcla cierran la lupa de P/C/V) y se sigue esa palabra.
      const [tipo, i] = (estado.foco || '').split(':');
      if (tipo === 'att' || tipo === 'mez') Object.assign(estado, { qkvAbierta: null, palabraAtt: Number(i) });
      // Atención: una neurona N de las redes desplegadas marca su columna de perillas a la izquierda.
      if (estado.attQKV !== null && foco.dataset.foco.startsWith('qkv:')) {
        Object.assign(estado, { qkvAbierta: tipo === 'qkv' ? i : null, palabraQKV: estado.attQKV });
      }
      return dibujarMaquina(false);
    }
    // Pregunta / Clave / Valor: abrir o cerrar la máquina, o elegir la palabra que se mira adentro.
    const qkv = e.target.closest('[data-qkv]');
    if (qkv) {
      pararPasoQKV();
      const letra = qkv.dataset.qkv;
      if (qkv.dataset.palabra !== undefined) {
        const k = Number(qkv.dataset.palabra);
        // Click en la misma columnita que ya está abierta = cerrar (los botones de adentro de la lupa no cierran).
        // Por niveles: la máquina reemplaza a lo que se veía (se vuelve con las migas).
        estado.qkvAbierta = letra;
        estado.palabraQKV = k;
        estado.palabraAtt = k;
        if (estado.foco?.startsWith('att:') || estado.foco?.startsWith('mez:')) estado.foco = null;
      } else {
        estado.qkvAbierta = estado.qkvAbierta === letra ? null : letra;
      }
      return dibujarMaquina(false);
    }
    // Red neuronal / Moldes: abrir o cerrar la lupa, o elegir la palabra que se mira adentro.
    const maq = e.target.closest('[data-maq]');
    if (maq) {
      const cual = maq.dataset.maq;
      if (maq.dataset.palabra !== undefined) {
        estado.maqAbiertas.add(cual);
        estado.palabraRed = Number(maq.dataset.palabra);
        if (estado.foco?.startsWith('red:')) estado.foco = null;
      } else {
        if (!estado.maqAbiertas.delete(cual)) estado.maqAbiertas.add(cual);
      }
      return dibujarMaquina(false);
    }
    const cab = e.target.closest('[data-caja]');
    if (!cab) return;
    const id = cab.dataset.caja;
    if (!estado.abiertas.delete(id)) estado.abiertas.add(id);
    dibujarMaquina(false);
  };
  await modeloNuevo();
}

async function cargarCorpus() {
  const frases = await (await fetch(`/api/corpus/${estado.config.corpus}`)).json();
  const tokens = frases.flatMap(tokenizar);
  estado.vocab = [...new Set(tokens)];
  estado.ejemplos = crearEjemplos(tokens, estado.vocab, estado.config.tamanos.contexto);
}

async function modeloNuevo() {
  detener();
  await cargarCorpus();
  const { config } = estado;
  const semilla = config.semilla === 'probada' ? SEMILLA_SEGURA : Math.floor(Math.random() * 1e6);
  estado.red = crearRed(estado.vocab, semilla, config.tamanos);
  estado.corpusDelModelo = config.corpus;
  Object.assign(estado, {
    gen: null, traza: {}, etapa: null,
    siguienteEjemplo: 0, ejemplo: null, step: 0, epoch: 0, tokensVistos: 0,
    acum: nuevoAcum(), historia: [], log: [], velocidadReal: 0,
    respuesta: [], probs: null, elegida: null,
  });
  if (config.corpus.includes('chat')) estado.entrada = 'P: qué comer mamut ? R:';
  else if (!idsDeEntrada().length) estado.entrada = 'yo tener hambre . yo buscar';
  estado.muestra = hablar();
  $('izq').innerHTML = '';
  dibujarBoca();
  explicar(`Modelo recién nacido: ${estado.red.perillas.length} perillas con valores al azar. Apretá «Siguiente paso».`);
  dibujar();
}

function cambiarModo(modo) {
  detener();
  Object.assign(estado, { modo, gen: null, traza: {}, etapa: null, ejemplo: null, probs: null, elegida: null });
  $('izq').innerHTML = '';
  $('modo-entrenar').classList.toggle('activo', modo === 'entrenar');
  $('modo-usar').classList.toggle('activo', modo === 'usar');
  dibujarBoca();
  explicar(modo === 'entrenar'
    ? 'Entrenar: el modelo adivina, compara con la respuesta y ajusta sus perillas.'
    : 'Usar: el modelo ya no cambia, solo calcula.');
  dibujar();
  window.scrollTo({ top: 0, behavior: 'smooth' });
}

const optimizador = () => ({ tasa: estado.config.tasa, tope: estado.config.tope ? OPTIMIZADOR.tope : null });

// ================================================================ los pisos de la máquina
function PISOS() {
  const { contexto: C, embedding: d, ocultas: h } = estado.red?.tamanos || TAMANOS;
  const V = estado.vocab.length;
  const ida = [
    estado.modo === 'entrenar'
      ? { id: 'ejemplo', titulo: 'Ejemplo', sub: 'una frase del corpus, con la respuesta tapada' }
      : { id: 'entrada', titulo: 'Entrada', sub: 'el texto que escribimos' },
    { id: 'tokens', titulo: 'Tokens', sub: 'cada palabra pasa a su número' },
    // `perillas`: cuántas tiene cada piso (sumadas dan el total del modelo).
    { id: 'embedding', titulo: 'Embedding', sub: `cada número pasa a ${d} números: palabra + posición`, perillas: V * d + C * d },
    { id: 'atencion', titulo: 'Atención', sub: 'cada palabra mira a las anteriores', perillas: 3 * d * d },
    { id: 'red', titulo: 'Red neuronal', sub: `${d} → ${h} neuronas → ${d}`, perillas: d * h + h + h * d + d },
    { id: 'salida', titulo: 'Salida', sub: 'un puntaje por palabra → probabilidades', perillas: d * V + V },
  ];
  if (estado.modo === 'usar') {
    return [...ida, { id: 'elegida', titulo: 'Tiramos el dado', sub: 'elegimos la próxima palabra según las probabilidades' }];
  }
  return [...ida, { id: 'error', titulo: 'Error', sub: 'destapamos la respuesta y medimos cuánto se equivocó' }];
}

// Al entrenar, la vuelta (el error que sube) pasa por los MISMOS pisos: cada etapa se muestra en su piso.
const PISO_DE = { 'g-salida': 'salida', 'g-red': 'red', 'g-atencion': 'atencion', 'g-embedding': 'embedding', ajustar: 'ejemplo' };
const pisoDe = (etapa) => PISO_DE[etapa] ?? etapa;
const CULPA_SUB = {
  salida: '¿qué puntajes tenían que cambiar?',
  red: 'la culpa de cada neurona y de cada conexión',
  atencion: 'la culpa de las perillas de Q, K y V',
  embedding: 'la culpa de cada fila de palabra y de posición',
};

// Las perillas de cada piso, por grupo, todas con la misma altura (una fila por número del embedding).
function gruposPerillas(id) {
  const p = estado.red.p;
  const T = transpuesta;
  switch (id) {
    case 'embedding': return [['palabras', T(p.palabras)], ['posición', T(p.posicion)]];
    case 'atencion': return [['Q (query)', p.Wq], ['K (key)', p.Wk], ['V (value)', p.Wv]];
    case 'red': return [['a neuronas', p.W1], ['ajustes', [p.b1]], ['de vuelta', T(p.W2)], ['ajustes', p.b2.map((b) => [b])]];
    case 'salida': return [['LM head', p.Ws], ['ajustes', [p.bs]]];
    default: return null;
  }
}

// Las perillas del piso, como perillas de verdad: una ruedita cuya aguja apunta según su valor
// (izquierda = negativo, arriba = 0, derecha = positivo; ±135° es el valor más grande del piso).
// El tinte suave dice el signo. Siempre a la vista. Mientras el error pasó por el piso y todavía no se
// ajustó, un anillo rojo marca la culpa de cada perilla: más grueso, más va a girar.
// Cuando una perilla cambia de valor, su aguja gira desde donde estaba (se ve al ajustar).
const PERILLA = { S: 22, R: 8.5 };
const anguloDibujado = new WeakMap();   // perilla → ángulo con que se dibujó la última vez

// `marcas`: por grupo, las columnas que usaron los datos: [{ col, color, etq }] (se rodean con el color
// de la palabra y llevan su nombre abajo).
function marcasPerillas(id) {
  // Atención: con la lupa de una máquina abierta se marca su bloque; si se eligió una caja de la lupa
  // (un número del resultado), solo su columna: son las perillas que usa esa caja.
  if (id === 'atencion' && estado.qkvAbierta && estado.traza.atencion) {
    const gi = QKV.findIndex((c) => c.clave === estado.qkvAbierta);
    const d = estado.red.tamanos.embedding;
    const k = Math.min(estado.palabraQKV ?? Infinity, (estado.traza.tokens?.ids.length ?? 1) - 1, estado.red.tamanos.contexto - 1);
    const [tipo, letra, j] = (estado.foco || '').split(':');
    const cols = tipo === 'qkv' && letra === estado.qkvAbierta ? [Number(j)] : [...Array(d).keys()];
    const marcas = [[], [], []];
    marcas[gi] = cols.map((col) => ({ col, color: COLORES_PALABRA[k], etq: '' }));
    return marcas;
  }
  // Red neuronal: una neurona es una COLUMNA en «a neuronas», «ajustes» y «de vuelta».
  const [tipo, kF, jF] = (estado.foco || '').split(':');
  // Cada neurona marca SUS perillas: una de la ida, su columna en «a neuronas» y su ajuste; una de la
  // vuelta, su fila en «de vuelta» y su ajuste.
  if (id === 'red' && tipo === 'neu' && estado.traza.red) {
    const m = [{ col: Number(jF), color: COLORES_PALABRA[Number(kF)], etq: `${Number(jF) + 1}` }];
    return [m, m, [], []];
  }
  if (id === 'red' && tipo === 'rvu' && estado.traza.red) {
    const m = [{ fila: Number(jF), color: COLORES_PALABRA[Number(kF)], etq: '' }];
    return [[], [], m, m];
  }
  // Salida: el molde de una palabra es una COLUMNA en «moldes» y «ajustes».
  if (id === 'salida' && tipo === 'moldes' && estado.salZoom && estado.traza.salida) {
    const m = [{ col: Number(kF), color: '#7964ce', etq: estado.vocab[Number(kF)] }];
    return [m, m];
  }
  if (id !== 'embedding' || !estado.traza.embedding || !estado.traza.tokens) return null;
  const ids = estado.traza.tokens.ids.slice(-estado.red.tamanos.contexto);
  return [
    ids.map((i, k) => ({ col: i, color: COLORES_PALABRA[k], etq: estado.vocab[i] })),
    ids.map((_, k) => ({ col: k, color: COLORES_PALABRA[k], etq: String(k + 1) })),
  ];
}

function tiraPerillas(id, { culpa = false } = {}) {
  const grupos = gruposPerillas(id);
  if (!grupos) return '';
  const marcas = marcasPerillas(id);
  const { S, R } = PERILLA;
  const escala = maxAbs(grupos.flatMap(([, M]) => M.flat().map((w) => w.dato)));
  const escalaCulpa = culpa ? maxAbs(grupos.flatMap(([, M]) => M.flat().map((w) => w.grad))) : 1;
  const ruedita = (w, x, y) => {
    const v = Number.isFinite(w.dato) ? Math.max(-1, Math.min(1, w.dato / escala)) : 0;
    const ang = v * 135;
    const antes = anguloDibujado.get(w) ?? ang;
    anguloDibujado.set(w, ang);
    const tinte = `rgba(${v >= 0 ? '121,100,206' : '237,28,36'},${(0.1 + 0.45 * Math.abs(v)).toFixed(2)})`;
    const c = culpa ? Math.abs(w.grad) / escalaCulpa : 0;
    const anillo = c > 0.03
      ? `<circle cx="${x}" cy="${y}" r="${R + 1.6}" fill="none" stroke="#ed1c24" stroke-width="${(0.6 + 2.6 * c).toFixed(1)}"/>` : '';
    const titulo = `<title>${num(w.dato, 3)}${culpa ? ` · culpa ${fmtCulpa(w.grad)}` : ''}</title>`;
    return `${anillo}<circle cx="${x}" cy="${y}" r="${R}" fill="${tinte}" stroke="#8a88a8" stroke-width="1">${titulo}</circle>
      <g transform="translate(${x} ${y})"><line class="aguja" x1="0" y1="0" x2="0" y2="${1.5 - R}"
        style="transform:rotate(${antes.toFixed(1)}deg)"${Math.abs(antes - ang) > 0.5 ? ` data-ang="${ang.toFixed(1)}"` : ''}/></g>`;
  };
  return `<div class="perillas-piso${culpa ? ' en-culpa' : ''}">${grupos.map(([nombre, M], gi) => {
      const f = M.length, c = M[0].length;
      const mg = marcas?.[gi] || [];
      const alto = f * S + (mg.some((m) => m.etq) ? 14 : 0);
      const rodeos = mg.map(({ col, fila, color: co, etq }) => fila !== undefined
        ? `<rect x="1" y="${fila * S + 1}" width="${c * S - 2}" height="${S - 2}" rx="${S / 2 - 1}" fill="${co}" fill-opacity=".15" stroke="${co}" stroke-width="2"/>`
        : `
          <rect x="${col * S + 1}" y="1" width="${S - 2}" height="${f * S - 2}" rx="${S / 2 - 1}" fill="${co}" fill-opacity=".15" stroke="${co}" stroke-width="2"/>
          <text x="${col * S + S / 2}" y="${f * S + 11}" text-anchor="middle" font-size="10" font-weight="700" fill="${co}">${etq.length > 4 ? `${etq.slice(0, 3)}.` : etq}</text>`).join('');
      return `<div class="grupo-perillas"><small>${nombre}</small>
        <svg width="${c * S}" height="${alto}" viewBox="0 0 ${c * S} ${alto}">${rodeos}${M.map((fila, i) =>
          fila.map((w, j) => ruedita(w, j * S + S / 2, i * S + S / 2)).join('')).join('')}</svg>
      </div>`;
    }).join('')}
      <span class="que-perillas">${culpa ? '↑ el anillo rojo es la culpa de cada perilla' : ''}</span>
    </div>`;
}

// ================================================================ los cálculos, por pisos
// Uso: calcular la próxima palabra.
function* pasoUso() {
  const ids = idsDeEntrada();
  if (!ids.length) { yield { etapa: 'aviso', texto: 'Escribí palabras que el modelo conozca.' }; return; }
  yield { etapa: 'entrada', ids };
  const probs = yield* adelante(estado.red, ids);                // ← los 5 pisos del modelo
  const p = probs.map((v) => v.dato);
  const elegida = tirarDado(p);
  yield { etapa: 'elegida', probs: p, elegida };
}

// Entrenamiento: un ejemplo completo (batch size = 1). Baja por la ida y después por el espejo.
function* pasoEntrenar() {
  const ejemplo = tomarEjemplo();
  yield { etapa: 'ejemplo', ejemplo };

  // Ida: adivina sin ver la respuesta (guardamos lo calculado para el espejo).
  const ida = {};
  const gen = adelante(estado.red, ejemplo.contexto);
  let r = gen.next();
  while (!r.done) { ida[r.value.etapa] = r.value; yield r.value; r = gen.next(); }
  const probs = r.value;
  const datos = probs.map((v) => v.dato);
  const antes = datos[ejemplo.respuesta];
  const acierto = datos.indexOf(Math.max(...datos)) === ejemplo.respuesta;

  const error = probs[ejemplo.respuesta].log().por(-1);          // loss = −log(prob. de la correcta)
  yield { etapa: 'error', ejemplo, antes, error: error.dato };

  // Espejo: backpropagation. Un solo cálculo real reparte la culpa en TODAS las perillas;
  // después la mostramos piso por piso, de abajo hacia arriba del modelo.
  error.haciaAtras();
  const { p } = estado.red;
  const g = (vs) => vs.map((v) => v.grad);
  // La red tiene una copia por palabra: apagadas y culpas van por copia.
  const apagadas = ida.red.oculta.map((o) => o.map((v) => v.dato <= 0));
  yield { etapa: 'g-salida', puntajes: g(ida.salida.puntajes) };
  yield {
    etapa: 'g-red',
    salida: ida.red.salida.map(g),
    oculta: ida.red.oculta.map((o, k) => o.map((v, j) => (apagadas[k][j] ? 0 : v.grad))),
    entrada: ida.red.entrada.map(g),
    W1: p.W1.map(g), W2: p.W2.map(g), apagadas,
  };
  yield { etapa: 'g-atencion', Wq: p.Wq.map(g), Wk: p.Wk.map(g), Wv: p.Wv.map(g) };
  const ids = ida.tokens.ids;
  yield { etapa: 'g-embedding', ids, palabras: ids.map((id) => g(p.palabras[id])), posicion: ids.map((_, i) => g(p.posicion[i])) };

  const { tamano, achique } = ajustar(estado.red, optimizador()); // SGD con tope
  const despues = correr(adelante(estado.red, ejemplo.contexto, { soloUltima: true }))[ejemplo.respuesta].dato;
  yield { etapa: 'ajustar', ejemplo, antes, despues, metricas: { loss: error.dato, acierto, tamano, achique } };
}

function tomarEjemplo() {
  const ejemplo = estado.ejemplos[estado.siguienteEjemplo];
  estado.siguienteEjemplo = (estado.siguienteEjemplo + 1) % estado.ejemplos.length;
  return ejemplo;
}

function siguientePaso() {
  let nuevo = false;
  if (!estado.gen) {
    estado.gen = estado.modo === 'entrenar' ? pasoEntrenar() : pasoUso();
    estado.traza = {};
    nuevo = true;
  }
  const r = estado.gen.next();
  if (r.done) { estado.gen = null; return siguientePaso(); }   // terminó: vuelve arriba con uno nuevo
  aplicar(r.value);
  dibujar({ animar: true });
  if (nuevo) window.scrollTo({ top: 0, behavior: 'smooth' });
  else $(`piso-${pisoDe(r.value.etapa)}`)?.scrollIntoView({ behavior: 'smooth', block: 'center' });
}

// Guarda lo que calculó un piso y actualiza el estado visible.
function aplicar(paso, silencioso = false) {
  estado.etapa = paso.etapa;
  estado.traza[paso.etapa] = paso;
  const { embedding: d, ocultas: h } = estado.red.tamanos;
  const decir = (t) => { if (!silencioso) explicar(t); };

  switch (paso.etapa) {
    case 'entrada': decir('El texto entra a la máquina. Las palabras tachadas no las conoce.'); break;
    case 'tokens': decir('Cada palabra se convierte en su número de vocabulario.'); break;
    case 'embedding': decir(`Cada número se convierte en ${d} números: la palabra + su posición.`); break;
    // Fotos de las perillas de este momento: al ajustar cambian y las cuentas no coincidirían.
    case 'atencion':
      paso.W = { q: foto(estado.red.p.Wq), k: foto(estado.red.p.Wk), v: foto(estado.red.p.Wv) };
      decir('Cada palabra mira a las anteriores y mezcla lo que ve.');
      break;
    case 'red':
      Object.assign(paso, { W1: foto(estado.red.p.W1), b1: foto(estado.red.p.b1), W2: foto(estado.red.p.W2), b2: foto(estado.red.p.b2) });
      decir(`La misma red neuronal procesa cada palabra por separado: ${d} → ${h} neuronas → ${d}.`);
      break;
    case 'salida':
      // Foto de los moldes de este momento: al ajustar, las perillas cambian y no coincidirían.
      paso.moldes = transpuesta(foto(estado.red.p.Ws));
      paso.ajustes = foto(estado.red.p.bs);
      decir('Un puntaje por palabra → se convierten en probabilidades.');
      break;
    case 'aviso': decir(paso.texto); break;
    case 'elegida':
      estado.probs = paso.probs;
      estado.elegida = paso.elegida;
      estado.respuesta.push(estado.vocab[paso.elegida]);
      decir(`Tiro el dado… sale «${estado.vocab[paso.elegida]}». La agrego y vuelvo a empezar arriba.`);
      break;
    case 'ejemplo':
      estado.ejemplo = { ...paso.ejemplo, revelada: false };
      decir('Tomo un ejemplo y tapo la respuesta. ¿Qué palabra sigue?');
      break;
    case 'error':
      estado.ejemplo.revelada = true;
      decir(`La respuesta era «${estado.vocab[paso.ejemplo.respuesta]}». Loss (error): ${paso.error.toFixed(2)}. Ahora el error sube por los mismos pisos.`);
      break;
    case 'g-salida': decir('Backpropagation: el error entra por la Salida. La correcta tenía que subir y las otras bajar.'); break;
    case 'g-red': decir('El error sube a la red. Solo le llega a la copia de la última palabra: es la única que predijo.'); break;
    case 'g-atencion': decir('Sigue subiendo: las perillas de la atención también reciben su culpa.'); break;
    case 'g-embedding': decir('Llega al principio: cada fila de palabra y de posición sabe cuánto se equivocó.'); break;
    case 'ajustar':
      registrarPaso(paso.ejemplo, paso.metricas);
      if (!silencioso) {
        estado.muestra = hablar();
        explicar(`Cada perilla da un pasito. «${estado.vocab[paso.ejemplo.respuesta]}» pasó de ${pct(paso.antes)} a ${pct(paso.despues)}. «Siguiente» trae otro ejemplo.`);
      }
      break;
  }
}

// ================================================================ métricas reales
function registrarPaso(ejemplo, m) {
  const a = estado.acum;
  estado.step += 1;
  estado.tokensVistos += ejemplo.contexto.length;
  a.loss += m.loss;
  a.aciertos += m.acierto ? 1 : 0;
  a.n += 1;
  a.norma += m.tamano;
  a.recortes += m.achique < 1 ? 1 : 0;
  if (estado.siguienteEjemplo === 0) cerrarEpoch();             // dio la vuelta completa
}

function cerrarEpoch() {
  const a = estado.acum;
  estado.epoch += 1;
  const loss = a.loss / a.n;
  const fila = { epoch: estado.epoch, loss, ppl: Math.exp(loss), acc: a.aciertos / a.n };
  estado.historia.push(fila);
  const vel = estado.velocidadReal ? ` | ${Math.round(estado.velocidadReal)} ej/s` : '';
  estado.log.push(
    `epoch ${estado.epoch} | step ${estado.step} | loss ${num(loss, 3)} | ppl ${num(fila.ppl, 2)} | acc ${pct(fila.acc)}`
    + ` | grad_norm ${num(a.norma / a.n, 2)} | clip ${pct(a.recortes / a.n)} | lr ${estado.config.tasa}${vel}`,
  );
  if (estado.log.length > 300) estado.log.shift();
  estado.acum = nuevoAcum();
}

const num = (v, dec) => (Number.isFinite(v) ? v.toFixed(dec) : 'NaN');
const roto = () => !estado.red.perillas.every((w) => Number.isFinite(w.dato));

// ================================================================ automático
// Descarta el paso a paso que estaba a medias y corre desde cero.
function automatico() {
  estado.gen = null;
  if (estado.modo === 'entrenar') {
    const motivo = motivoParaParar();
    if (motivo) { explicar(motivo + ' Cambiá los límites o creá un modelo nuevo.'); return; }
  }
  $('auto').textContent = '❚❚ Pausa';
  $('auto').classList.add('encendido');

  if (estado.modo === 'entrenar') {
    explicar('Entrenando solo… la máquina muestra el último ejemplo de cada tanda.');
    estado.reloj = setInterval(ticEntrenar, 60);
  } else {
    explicar('Generando solo, palabra por palabra, hasta el punto.');
    estado.reloj = setInterval(ticUsar, 700);
  }
}

// Un ejemplo completo por la máquina, guardando lo que calcula cada piso (sin pausas).
function entrenarConTraza() {
  estado.traza = {};
  for (const paso of pasoEntrenar()) aplicar(paso, true);
}

function ticEntrenar() {
  const t0 = performance.now();
  const cuota = VELOCIDADES[estado.config.velocidad].ejemplos;
  let hechos = 0;
  let motivo = null;
  // Todos los ejemplos de la tanda menos el último van rápido…
  while (hechos < cuota - 1 && performance.now() - t0 < 40) {
    const ejemplo = tomarEjemplo();
    registrarPaso(ejemplo, entrenarEjemplo(estado.red, ejemplo, optimizador()));
    hechos += 1;
    motivo = motivoParaParar();
    if (motivo || estado.siguienteEjemplo === 0) break;          // parar, o dibujar al cerrar cada epoch
  }
  // …y el último pasa por todos los pisos, para que la máquina lo muestre.
  if (!motivo) { entrenarConTraza(); hechos += 1; motivo = motivoParaParar(); }
  const seg = (performance.now() - t0) / 1000;
  if (seg > 0) estado.velocidadReal = 0.8 * estado.velocidadReal + 0.2 * (hechos / seg);
  if (motivo) {
    detener(); explicar(motivo);
    if (roto()) estado.log.push(`step ${estado.step} | loss NaN | 💥 explotó con lr ${estado.config.tasa}${estado.config.tope ? '' : ' y sin tope'}`);
  }
  if (estado.siguienteEjemplo === 0 || !estado.reloj) estado.muestra = roto() ? '¡💥!' : hablar();
  dibujar();
}

// Los límites del automático (como en un entrenamiento real).
function motivoParaParar() {
  const ultimo = estado.historia.at(-1);
  if (roto() || (ultimo && !Number.isFinite(ultimo.loss))) {
    return '💥 ¡El modelo explotó! El loss se fue a NaN: los pasos fueron demasiado grandes.';
  }
  if (estado.config.maxEpochs && estado.epoch >= estado.config.maxEpochs && estado.siguienteEjemplo === 0) {
    return `Listo: llegó al máximo de ${estado.config.maxEpochs} epochs.`;
  }
  if (estado.config.lossObjetivo && ultimo && ultimo.loss <= estado.config.lossObjetivo && estado.siguienteEjemplo === 0) {
    return `Early stopping: el loss bajó a ${ultimo.loss.toFixed(3)}, por debajo de ${estado.config.lossObjetivo}.`;
  }
  return null;
}

function ticUsar() {
  if (!idsDeEntrada().length) { detener(); explicar('Escribí palabras que el modelo conozca.'); return; }
  estado.traza = {};
  for (const paso of pasoUso()) aplicar(paso, true);
  const palabra = estado.vocab[estado.elegida];
  explicar(`Sale «${palabra}». La agrego y vuelvo a empezar arriba.`);
  if (palabra === '.' || estado.respuesta.length >= 15) detener();
  dibujar();
}

function detener() {
  clearInterval(estado.reloj);
  estado.reloj = null;
  $('auto').textContent = '▶ Automático';
  $('auto').classList.remove('encendido');
}

// ================================================================ ayudas
function idsDeEntrada() {
  return tokenizar(estado.entrada).concat(estado.respuesta)
    .map((w) => estado.vocab.indexOf(w))
    .filter((i) => i >= 0);
}

function tirarDado(p) {
  let u = Math.random(), a = 0;
  for (let j = 0; j < p.length; j++) { a += p[j]; if (u < a) return j; }
  return p.length - 1;
}

function hablar() {
  if (roto()) return '¡💥!';
  const ids = [Math.max(0, estado.vocab.indexOf('yo'))];
  for (let k = 0; k < 8; k++) ids.push(tirarDado(correr(adelante(estado.red, ids, { soloUltima: true })).map((v) => v.dato)));
  return ids.map((i) => estado.vocab[i]).join(' ');
}

const pct = (p) => (Number.isFinite(p) ? `${Math.round(p * 100)}%` : '–');
function explicar(t) { $('explicacion').textContent = t; }

// Color de un número: violeta si es positivo, rojo si es negativo. `escala` = qué valor es "lleno".
function color(v, escala = 1.5) {
  if (!Number.isFinite(v)) return '#28274a';
  const a = Math.min(1, Math.abs(v) / (escala || 1)) * 0.85 + 0.08;
  return v >= 0 ? `rgba(121,100,206,${a.toFixed(2)})` : `rgba(237,28,36,${a.toFixed(2)})`;
}
const maxAbs = (vs) => vs.reduce((m, v) => (Number.isFinite(v) ? Math.max(m, Math.abs(v)) : m), 0) || 1;
// Las culpas (gradientes) son chiquitas: dos decimales, y "0" si casi no hay.
const fmtCulpa = (v) => (!Number.isFinite(v) ? 'NaN' : Math.abs(v) < 0.005 ? '0' : v.toFixed(2));
const celda = (v, escala = 1.5, texto = num(v, 2)) =>
  `<div class="num" style="background:${color(v, escala)}" title="${num(v, 4)}">${texto}</div>`;
const vec = (vs) => `<div class="vec">${vs.map((v) => celda(v.dato ?? v)).join('')}</div>`;
// Un vector parado (en columna), como las columnas de perillas. `etq`: nombre chico arriba.
const vecCol = (vs, etq = '') => `<div class="vec-col">${etq ? `<small>${etq}</small>` : ''}${vs.map((v) => celda(v.dato ?? v)).join('')}</div>`;
const vecCulpa = (vs, escala) => `<div class="vec">${vs.map((v) => celda(v, escala, fmtCulpa(v))).join('')}</div>`;
const transpuesta = (M) => M[0].map((_, j) => M.map((fila) => fila[j]));
// Los números de un vector o matriz de Valores, copiados (una "foto").
const foto = (vs) => vs.map((v) => (Array.isArray(v) ? foto(v) : v.dato));

// La cuenta de un número: entradas × perillas (+ ajuste) = resultado. Para mostrar al hacer click.
// `base` (opcional) es un número que se suma tal cual, por ejemplo la conexión residual.
function cuenta(entradas, perillas, { ajuste = null, base = null, antes = '', despues = (total) => '' } = {}) {
  const f = (v) => num(v, 2);
  const terminos = entradas.map((x, i) => `<span class="term${x === 0 ? ' cero' : ''}">${f(x)}×${f(perillas[i])}</span>`).join(' + ');
  const total = entradas.reduce((s, x, i) => s + x * perillas[i], (ajuste ?? 0) + (base ?? 0));
  return `<div class="cuenta">${antes}${base === null ? '' : `<span class="term residual">${f(base)}</span> + (`}${terminos}${
    ajuste === null ? '' : ` + <span class="term ajuste">${f(ajuste)}</span>`}${base === null ? '' : ')'}
    = <b>${f(total)}</b>${despues(total)}</div>`;
}

// ---------------------------------------------------------------- atención: Pregunta, Clave y Valor
// Cada palabra tiene su color, para ver que pasan por las máquinas sin mezclarse.
const COLORES_PALABRA = ['#7964ce', '#1d9e75', '#d85a30', '#d4537e', '#378add', '#ba7517'];
const QKV = [
  { clave: 'q', nombre: 'Q', ingles: 'query' },
  { clave: 'k', nombre: 'K', ingles: 'key' },
  { clave: 'v', nombre: 'V', ingles: 'value' },
];

// Red neuronal, zoom 1: UNA palabra acostada con sus hilos. Columna «entra» (d números) → cada número con
// un hilo a CADA neurona (los hilos de la neurona j son la columna j de «a neuronas») → las neuronas
// (gris punteado = apagada: no manda hilos) → hilos a «devuelven» (la columna j de «de vuelta») → + entra = sale.
// Hilo violeta = perilla positiva, rojo = negativa; más grueso = más grande. Con una neurona elegida,
// solo se ven fuertes sus hilos.
// Dos capas de neuronas, dibujadas igual que en Q K V: cada neurona es un círculo N y a su lado su resultado.
//   Ida: d números → h neuronas N (con ReLU: la apagada queda gris punteada y da 0, y no manda hilos).
//   Vuelta: los h resultados → d neuronas N (sin ReLU) = lo que devuelven; + entra = sale.
// Tocar una N abre lo que hace por dentro (`neu:` la ida, `rvu:` la vuelta).
function hilosRed({ entra, oculta, devuelven, sale, W1, W2, k, focoNeu, focoVu = null, focoSal }) {
  const d = entra.length, h = oculta.length;
  const W = 880, paso = h > 8 ? 32 : 42, H = 50 + Math.max(h * paso, d * 64);
  const yN = (j) => 40 + paso / 2 + j * paso + (H - 40 - h * paso) / 2 - 10;
  const yV = (i) => 40 + (H - 40) * (i + 0.5) / d;
  const xE = 50, xN = 250, xO = 330, xV = 540, xD = 620, xS = 805, cw = 72, rN = Math.min(16, paso * 0.38);
  const max1 = maxAbs(W1.flat()), max2 = maxAbs(W2.flat());
  const foco = focoNeu !== null || focoVu !== null;
  const hilo = (x1, y1, x2, y2, w, max, propio) => {
    if (!Number.isFinite(w) || w === 0) return '';
    const f = Math.abs(w) / max;
    const op = !foco ? 0.12 + 0.5 * f : propio ? 0.35 + 0.65 * f : 0.04;
    return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${w >= 0 ? '#7964ce' : '#ed1c24'}"
      stroke-opacity="${op.toFixed(2)}" stroke-width="${(0.6 + 3.4 * f).toFixed(1)}"><title>perilla ${num(w, 2)}</title></line>`;
  };
  let svg = `<svg class="hilos-red" viewBox="0 0 ${W} ${H}">
    <text x="${xE}" y="22" text-anchor="middle" font-size="16" fill="#8a88a8">entra</text>
    <text x="${(xN + xO) / 2}" y="22" text-anchor="middle" font-size="16" fill="#8a88a8">neuronas</text>
    <text x="${(xV + xD) / 2}" y="22" text-anchor="middle" font-size="16" fill="#8a88a8">de vuelta</text>
    <text x="${xS}" y="22" text-anchor="middle" font-size="16" font-weight="700" fill="#28274a">sale</text>`;
  for (let i = 0; i < d; i++) for (let j = 0; j < h; j++) svg += hilo(xE + cw / 2, yV(i), xN - rN, yN(j), W1[i][j], max1, j === focoNeu);
  for (let j = 0; j < h; j++) {
    if (oculta[j] <= 0) continue;                       // apagada: no manda nada
    for (let c = 0; c < d; c++) svg += hilo(xO + cw / 2, yN(j), xV - rN, yV(c), W2[j][c], max2, j === focoNeu || c === focoVu);
  }
  const caja = (x, y, v, extra = '', alto = 40) => `<rect x="${x - cw / 2}" y="${y - alto / 2}" width="${cw}" height="${alto}" rx="8" fill="${color(v)}" stroke="#28274a" stroke-width="1" ${extra}/>
    <text x="${x}" y="${y + 6}" text-anchor="middle" font-size="${alto < 40 ? 15 : 17}" font-weight="700" fill="#28274a" pointer-events="none">${num(v, 2)}</text>`;
  // Una neurona: el círculo N, una rayita y su resultado al lado.
  const neurona = (foc, x, xr, y, v, on, apagada, titulo, alto) => `<g class="clickeable" data-foco="${foc}"><title>${titulo}</title>
      <circle cx="${x}" cy="${y}" r="${rN}" fill="${apagada ? '#eeedf3' : '#fff'}" stroke="${on ? 'var(--c)' : apagada ? '#b4b2c9' : '#28274a'}" stroke-width="${on ? 4 : 1.5}" ${apagada ? 'stroke-dasharray="4 3"' : ''}/>
      <text x="${x}" y="${y + 5}" text-anchor="middle" font-size="14" font-weight="700" fill="${apagada ? '#b4b2c9' : '#28274a'}" pointer-events="none">N</text>
      <line x1="${x + rN}" y1="${y}" x2="${xr - cw / 2}" y2="${y}" stroke="${apagada ? '#b4b2c9' : '#4e4b7c'}" stroke-width="2"/>
      ${apagada
        ? `<rect x="${xr - cw / 2}" y="${y - alto / 2}" width="${cw}" height="${alto}" rx="8" fill="#eeedf3" stroke="#b4b2c9" stroke-width="1.5" stroke-dasharray="4 3"/>
           <text x="${xr}" y="${y + 5}" text-anchor="middle" font-size="15" font-weight="700" fill="#b4b2c9" pointer-events="none">0</text>`
        : caja(xr, y, v, on ? 'stroke-width="3" style="stroke:var(--c)"' : '', alto)}</g>`;
  entra.forEach((v, i) => { svg += caja(xE, yV(i), v); });
  const altoN = Math.min(30, paso - 6);
  oculta.forEach((v, j) => {
    svg += neurona(`neu:${k}:${j}`, xN, xO, yN(j), v, focoNeu === j, v <= 0, `neurona ${j + 1}: ver qué hace`, altoN);
  });
  devuelven.forEach((v, c) => {
    svg += neurona(`rvu:${k}:${c}`, xV, xD, yV(c), v, focoVu === c, false, `neurona de vuelta ${c + 1}: ver qué hace`, 40)
      + `<text x="${(xD + xS) / 2}" y="${yV(c) + 5}" text-anchor="middle" font-size="13" fill="#8a88a8">+ entra =</text>`
      + `<g class="clickeable" data-foco="rsal:${k}:${c}">${caja(xS, yV(c), sale[c], focoSal === c ? 'stroke-width="4" style="stroke:var(--c)"' : '')}</g>`;
  });
  return svg + '</svg>';
}

// Red neuronal, nivel 0: la red de UNA palabra en chiquito (entra · neuronas · sale, con sus hilos);
// solo un dibujo para tocar y acercarse. Las apagadas, grises punteadas y sin hilos de salida.
function miniRed(oculta, W1, W2) {
  const d = W1.length, h = oculta.length, W = 116, H = Math.max(h, d) * 15 + 10;
  const yE = (i) => 5 + (H - 10) * (i + 0.5) / d, yN = (j) => 5 + (H - 10) * (j + 0.5) / h;
  const m1 = maxAbs(W1.flat()), m2 = maxAbs(W2.flat());
  const hilo = (x1, y1, x2, y2, w, m) => `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${w >= 0 ? '#7964ce' : '#ed1c24'}" stroke-opacity="${(0.15 + 0.6 * Math.abs(w) / m).toFixed(2)}" stroke-width="1"/>`;
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  for (let i = 0; i < d; i++) for (let j = 0; j < h; j++) svg += hilo(8, yE(i), 58, yN(j), W1[i][j], m1);
  for (let j = 0; j < h; j++) if (oculta[j] > 0) for (let o = 0; o < d; o++) svg += hilo(58, yN(j), 108, yE(o), W2[j][o], m2);
  for (let i = 0; i < d; i++) svg += `<circle cx="8" cy="${yE(i)}" r="4" fill="#8a88a8"/><circle cx="108" cy="${yE(i)}" r="4" fill="#8a88a8"/>`;
  oculta.forEach((v, j) => { svg += `<circle cx="58" cy="${yN(j)}" r="6" fill="${v <= 0 ? '#eeedf3' : color(v)}" stroke="${v <= 0 ? '#b4b2c9' : '#28274a'}" stroke-width="1" ${v <= 0 ? 'stroke-dasharray="2 1.5"' : ''}/>`; });
  return svg + '</svg>';
}

// Red neuronal, zoom 2: lo que pasa ADENTRO de una neurona, dibujado. Cada número que entra × su perilla
// (la columna de la neurona) = un producto; los productos + el ajuste se juntan en un «+» = el total;
// el total cae sobre el gráfico de la ReLU: si es negativo queda en la zona plana (apagada: 0); si no, sube
// por la diagonal y sale tal cual.
function detalleNeurona({ entra, perillas, ajuste = 0, nombre, c, relu = true, sale = 'neurona', conAjuste = relu }) {
  // Sin `relu` (las máquinas Q, K, V): no hay ajuste ni ReLU, el total es el número que sale.
  const d = entra.length, W = relu ? 900 : 640, fila = 48, H = (relu ? 100 : 60) + d * fila + (conAjuste && !relu ? 40 : 0);
  const y = (i) => 74 + i * fila, yM = 74 + (d * fila) / 2 - fila / 2;
  const xE = 50, xP = 150, xR = 270, xSum = 400, xT = 500, xF = 840, cw = 76;
  const caja = (x, yy, v, borde = '#28274a', w = 2) => `<rect x="${x - cw / 2}" y="${yy - 18}" width="${cw}" height="36" rx="7" fill="${color(v)}" stroke="${borde}" stroke-width="${w}"/>
    <text x="${x}" y="${yy + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="#28274a">${num(v, 2)}</text>`;
  const perilla = (x, yy, v, esc) => {
    const a = Math.max(-1, Math.min(1, v / esc)) * 135;
    return `<circle cx="${x}" cy="${yy}" r="17" fill="${color(v, esc)}" stroke="#8a88a8" stroke-width="1.5"><title>perilla ${num(v, 3)}</title></circle>
      <g transform="translate(${x} ${yy}) rotate(${a.toFixed(1)})"><line x1="0" y1="0" x2="0" y2="-13" stroke="#28274a" stroke-width="3" stroke-linecap="round"/></g>
      <text x="${x + 24}" y="${yy + 5}" font-size="13" fill="#4e4b7c">${num(v, 2)}</text>`;
  };
  const esc = maxAbs([...perillas, ajuste]);
  // El ajuste (bias) es la perilla donde se juntan los hilos; debajo, «+» y su número: se suma al total.
  const bias = () => `<circle cx="${xSum}" cy="${yM}" r="19" fill="${color(ajuste, esc)}" stroke="#4e4b7c" stroke-width="2.5"><title>ajuste ${num(ajuste, 3)}</title></circle>
    <g transform="translate(${xSum} ${yM}) rotate(${(Math.max(-1, Math.min(1, ajuste / esc)) * 135).toFixed(1)})"><line x1="0" y1="0" x2="0" y2="-14" stroke="#28274a" stroke-width="3" stroke-linecap="round"/></g>
    <text x="${xSum}" y="${yM + 44}" text-anchor="middle" font-size="18" font-weight="700" fill="#28274a">+ ${num(ajuste, 2)}</text>
    <text x="${xSum}" y="${yM + 62}" text-anchor="middle" font-size="13" fill="#4e4b7c">ajuste (bias)</text>`;
  const mas = `<circle cx="${xSum}" cy="${yM}" r="18" fill="#fff" stroke="#4e4b7c" stroke-width="2.5"/>
    <text x="${xSum}" y="${yM + 7}" text-anchor="middle" font-size="22" font-weight="700" fill="#4e4b7c">+</text>`;
  const prods = entra.map((x, i) => x * perillas[i]);
  const total = prods.reduce((s, v) => s + v, ajuste);
  let svg = `<svg class="neurona-adentro" viewBox="0 0 ${W} ${H}">
    <text x="10" y="22" font-size="17" font-weight="700" fill="${c}">${nombre}</text>
    <text x="${xE}" y="22" text-anchor="middle" font-size="14" fill="#8a88a8"></text>
    <text x="${xP}" y="48" text-anchor="middle" font-size="15" fill="#8a88a8">su perilla</text>
    <text x="${xR}" y="48" text-anchor="middle" font-size="14"><tspan fill="#7964ce" font-weight="700">suma</tspan><tspan fill="#8a88a8"> · </tspan><tspan fill="#ed1c24" font-weight="700">resta</tspan></text>`;
  entra.forEach((v, i) => {
    svg += `<line x1="${xR + cw / 2}" y1="${y(i)}" x2="${xSum - 18}" y2="${yM}" stroke="#4e4b7c" stroke-width="2" stroke-opacity=".7"/>`
      + caja(xE, y(i), v)
      + `<text x="${(xE + xP) / 2 - 10}" y="${y(i) + 6}" text-anchor="middle" font-size="18" fill="#8a88a8">×</text>`
      + perilla(xP, y(i), perillas[i], esc)
      + `<text x="${(xP + xR) / 2 + 18}" y="${y(i) + 6}" text-anchor="middle" font-size="18" fill="#8a88a8">=</text>`
      + `<rect x="${xR - cw / 2}" y="${y(i) - 18}" width="${cw}" height="36" rx="7" fill="${prods[i] >= 0 ? "#efedfb" : "#fde8e8"}" stroke="${prods[i] >= 0 ? "#7964ce" : "#ed1c24"}" stroke-width="2.5"><title>${prods[i] >= 0 ? "mismo signo: suma" : "signo distinto: resta"}</title></rect>
         <text x="${xR}" y="${y(i) + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="${prods[i] >= 0 ? "#4e3fa8" : "#c0151c"}">${num(prods[i], 2)}</text>`;
  });
  if (!relu) {
    svg += `${conAjuste ? bias() : mas}
    <line x1="${xSum + 18}" y1="${yM}" x2="${xT - cw / 2}" y2="${yM}" stroke="#4e4b7c" stroke-width="2.5"/>
    ${caja(xT, yM, total, c, 3)}
    <text x="${xT}" y="${yM - 28}" text-anchor="middle" font-size="15" font-weight="700" fill="${c}">${sale}</text>`;
    return `<div class="neurona-dentro">${svg}</svg></div>`;
  }
  svg += `${bias()}
    <line x1="${xSum + 18}" y1="${yM}" x2="${xT - cw / 2}" y2="${yM}" stroke="#4e4b7c" stroke-width="2.5"/>
    ${caja(xT, yM, total)}
    <text x="${xT}" y="${yM - 28}" text-anchor="middle" font-size="15" fill="#8a88a8">total</text>
    ${graficoRelu({ total, x0: xT + cw / 2 + 24, x1: xF - cw / 2 - 24, yM, alto: Math.min(H - 40, 190), c })}
    ${total > 0 ? caja(xF, yM, total, c, 3) : `<rect x="${xF - cw / 2}" y="${yM - 18}" width="${cw}" height="36" rx="7" fill="#eeedf3" stroke="#b4b2c9" stroke-width="2" stroke-dasharray="5 4"/>
      <text x="${xF}" y="${yM + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="#8a88a8">0</text>`}
    <text x="${xF}" y="${yM - 28}" text-anchor="middle" font-size="15" fill="#8a88a8">neurona</text>`;
  return `<div class="neurona-dentro">${svg}</svg></div>`;
}

// El gráfico de la ReLU (sale = el total si es positivo, si no 0), con el total de esta neurona como un
// punto sobre la curva. Zona gris a la izquierda = apagada; a la derecha = pasa tal cual.
function graficoRelu({ total, x0, x1, yM, alto, c }) {
  const R = Math.max(Math.abs(total) * 1.3, 0.5);           // el rango del eje: que el punto siempre entre
  const xO = (x0 + x1) / 2, esc = Math.min((x1 - x0) / 2 / R, (alto - 40) / R);
  const yO = yM + (alto - 40) / 2;                          // el 0 de «sale», abajo (casi todo es para arriba)
  const X = (v) => xO + v * esc, Y = (v) => yO - v * esc;
  const sale = Math.max(0, total), prende = total > 0;
  const punto = prende ? '#7964ce' : '#ed1c24';
  return `<rect x="${x0}" y="${yO - (alto - 40)}" width="${xO - x0}" height="${alto - 40}" fill="#eeedf3" opacity=".7"/>
    <text x="${(x0 + xO) / 2}" y="${yO - (alto - 40) + 16}" text-anchor="middle" font-size="16" fill="#8a88a8">apagada</text>
    <text x="${(xO + x1) / 2}" y="${yO - (alto - 40) + 16}" text-anchor="middle" font-size="16" fill="#8a88a8">pasa</text>
    <line x1="${x0}" y1="${yO}" x2="${x1}" y2="${yO}" stroke="#b4b2c9" stroke-width="1.5"/>
    <line x1="${xO}" y1="${yO + 6}" x2="${xO}" y2="${yO - (alto - 40)}" stroke="#b4b2c9" stroke-width="1.5"/>
    <text x="${x1}" y="${yO + 16}" text-anchor="end" font-size="15" fill="#8a88a8">total →</text>
    <text x="${xO + 5}" y="${yO - (alto - 40) + 30}" font-size="15" fill="#8a88a8">sale ↑</text>
    <polyline points="${X(-R)},${Y(0)} ${xO},${Y(0)} ${X(R)},${Y(R)}" fill="none" stroke="#7964ce" stroke-width="3.5" stroke-linejoin="round"/>
    <line x1="${X(total)}" y1="${yO}" x2="${X(total)}" y2="${Y(sale)}" stroke="${punto}" stroke-width="1.5" stroke-dasharray="4 3"/>
    <line x1="${x0 - 24}" y1="${yM}" x2="${x0}" y2="${yM}" stroke="#4e4b7c" stroke-width="2.5"/>
    <polyline points="${X(total)},${Y(sale)} ${x1 + 6},${Y(sale)} ${x1 + 24},${yM}" fill="none" stroke="${prende ? c : '#b4b2c9'}" stroke-width="2" stroke-dasharray="4 3"/>
    <circle cx="${X(total)}" cy="${Y(sale)}" r="8" fill="${punto}" stroke="#28274a" stroke-width="1.5"><title>total ${num(total, 2)} → sale ${num(sale, 2)}</title></circle>
    <text x="${X(total)}" y="${yO + 34}" text-anchor="middle" font-size="16" font-weight="700" fill="${punto}">${num(total, 2)}</text>`;
}

// El detalle de la Mezcla para UNA palabra (una fila de la grilla): cada Valor de las palabras que ve,
// multiplicado por su %, número por número; abajo, la suma = la mezcla de esa palabra.
function detalleMezcla({ palabras, fila, pesos, vs, junto }) {
  const W = 1000, d = junto.length, m0 = 250, ancho = (W - m0 - 40) / d;
  const xc = (c) => m0 + ancho * (c + 0.5), cw = Math.min(84, ancho - 10), fs = d > 4 ? 13 : 16;
  const filas = pesos.slice(0, fila + 1), alto = 46, yS = 30 + filas.length * alto, H = yS + 70;
  const celda = (v, x, y, borde, op = 1, t = '') => `<g opacity="${op}"><rect x="${x - cw / 2}" y="${y - 17}" width="${cw}" height="34" rx="7"
      fill="${color(v)}" stroke="${borde}" stroke-width="2.5">${t ? `<title>${t}</title>` : ''}</rect>
    <text x="${x}" y="${y + 6}" text-anchor="middle" font-size="${fs}" font-weight="700" fill="#28274a" pointer-events="none">${num(v, 2)}</text></g>`;
  let svg = `<svg class="cuenta-att" viewBox="0 0 ${W} ${H}">`;
  filas.forEach((p, j) => {
    const y = 30 + j * alto, op = 0.35 + 0.65 * p, c = COLORES_PALABRA[j];
    svg += `<g opacity="${op}"><rect x="10" y="${y - 15}" width="66" height="30" rx="6" fill="rgba(246,192,66,${(0.12 + 0.88 * p).toFixed(2)})"/>
        <text x="43" y="${y + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="#28274a">${pct(p)}</text>
        <text x="92" y="${y + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="#8a88a8">×</text>
        <text x="110" y="${y + 6}" font-size="16" font-weight="700" fill="${c}">V ${palabras[j]}</text></g>`;
    vs[j].forEach((v, k) => { svg += celda(p * v, xc(k), y, c, op, `${pct(p)} × ${num(v, 2)}`); });
  });
  svg += `<line x1="${m0}" y1="${yS - 8}" x2="${W - 40}" y2="${yS - 8}" stroke="#4e4b7c" stroke-width="1.5"/>
    <text x="${m0 - 20}" y="${yS + 30}" text-anchor="end" font-size="22" font-weight="700" fill="#4e4b7c">=</text>
    <text x="10" y="${yS + 36}" font-size="16" font-weight="700" fill="${COLORES_PALABRA[fila]}">mezcla de ${palabras[fila]}</text>`;
  junto.forEach((v, k) => { svg += celda(v, xc(k), yS + 30, COLORES_PALABRA[fila]); });
  // Solo la palabra elegida: para ver otra, se toca su columna «mezcla».
  return `<div class="qkv-detalle mezcla-detalle">${svg}</div>`;
}

// La máquina desplegada, para UNA palabra: su vector arriba, una caja por cada número del resultado
// (con sus perillas adentro, una por número de arriba) y el resultado abajo.
// Click en una caja: cada número de arriba entra a SU perilla (×) y las líneas se juntan abajo (+).
// `paso` (Paso a paso): cuántas perillas ya se usaron; el resultado queda en «?» hasta la última.
function detalleQKV({ clave, nombre, palabras, sel, entrada, M, salida, foco, paso }) {
  const W = 1000, d = entrada.length, m0 = 120, gap = d > 4 ? 10 : 18;
  const ancho = (W - m0 - 16 - gap * (d - 1)) / d;
  const x0 = (j) => m0 + j * (ancho + gap), mid = (j) => x0(j) + ancho / 2;
  const cx = (j, i) => x0(j) + (ancho * (i + 0.5)) / d;
  const r = Math.min(22, ancho / d / 2.3), cw = Math.min(84, ancho - 8);
  const yT = 34, yB = 104, hB = 104, yC = yB + 40, yO = 300, H = 330;
  const escala = maxAbs(M.flat());
  const usada = (i) => paso === null || i < paso;
  const colorPal = COLORES_PALABRA[sel];
  let svg = `<svg class="qkv-detalle-svg" viewBox="0 0 ${W} ${H}">
    <text x="10" y="${yT + 6}" font-size="18" font-weight="700" fill="${colorPal}">${palabras[sel]}</text>
    <text x="10" y="${yO + 6}" font-size="16" font-weight="700" fill="#28274a">${nombre}</text>`;
  if (foco !== null) {
    for (let i = 0; i < d; i++) {
      const op = usada(i) ? 0.85 : 0.12;
      svg += `<line x1="${mid(i)}" y1="${yT + 18}" x2="${cx(foco, i)}" y2="${yC - r}" stroke="#4e4b7c" stroke-width="${usada(i) ? 2.2 : 1}" stroke-opacity="${op}"/>
        <line x1="${cx(foco, i)}" y1="${yB + hB}" x2="${mid(foco)}" y2="${yO - 18}" stroke="#4e4b7c" stroke-width="${usada(i) ? 2.2 : 1}" stroke-opacity="${op}"/>`;
    }
    if (paso === null) {
      svg += `<circle cx="${mid(foco)}" cy="${yO - 44}" r="13" fill="#fff" stroke="#4e4b7c" stroke-width="2"/>
        <text x="${mid(foco)}" y="${yO - 38}" text-anchor="middle" font-size="18" font-weight="700" fill="#4e4b7c">+</text>`;
    }
  }
  entrada.forEach((v, i) => {
    const marcada = foco !== null && usada(i);
    svg += `<rect x="${mid(i) - cw / 2}" y="${yT - 18}" width="${cw}" height="36" rx="7" fill="${color(v)}"
        stroke="${marcada ? '#7964ce' : '#28274a'}" stroke-width="${marcada ? 3 : 1}"><title>${num(v, 4)}</title></rect>
      <text x="${mid(i)}" y="${yT + 6}" text-anchor="middle" font-size="${d > 4 ? 13 : 16}" font-weight="700" fill="#28274a">${num(v, 2)}</text>`;
  });
  for (let j = 0; j < d; j++) {
    const on = foco === j, apagada = foco !== null && !on;
    svg += `<g class="clickeable" data-foco="qkv:${clave}:${j}" opacity="${apagada ? 0.35 : 1}">
      <rect x="${x0(j)}" y="${yB}" width="${ancho}" height="${hB}" rx="14" fill="#fff"
        stroke="${on ? '#7964ce' : '#8a88a8'}" stroke-width="${on ? 3 : 1.3}" ${on ? '' : 'stroke-dasharray="6 4"'}/>`;
    for (let i = 0; i < d; i++) {
      const w = M[i][j], lit = on && usada(i);
      svg += `<circle cx="${cx(j, i)}" cy="${yC}" r="${r}" fill="${color(w, escala)}" stroke="${lit ? '#7964ce' : '#28274a'}" stroke-width="${lit ? 3 : 1}"><title>perilla ${num(w, 4)}</title></circle>`;
      if (r >= 13) svg += `<text x="${cx(j, i)}" y="${yC + 4}" text-anchor="middle" font-size="10" font-weight="700" fill="#28274a" pointer-events="none">${num(w, 2)}</text>`;
      if (lit) svg += `<text x="${cx(j, i)}" y="${yB + 84}" text-anchor="middle" font-size="${d > 4 ? 10 : 13}" font-weight="600" fill="#4e4b7c" pointer-events="none">${num(entrada[i] * w, 2)}</text>`;
    }
    svg += '</g>';
    const v = salida[j], oculto = on && paso !== null;
    svg += `<g class="clickeable" data-foco="qkv:${clave}:${j}">
      <rect x="${mid(j) - cw / 2}" y="${yO - 18}" width="${cw}" height="36" rx="7" fill="${oculto ? '#fff' : color(v)}"
        stroke="${on ? '#7964ce' : '#28274a'}" stroke-width="${on ? 3 : 1}">${oculto ? '' : `<title>${num(v, 4)}</title>`}</rect>
      <text x="${mid(j)}" y="${yO + 6}" text-anchor="middle" font-size="${d > 4 ? 13 : 16}" font-weight="700" fill="#28274a">${oculto ? '?' : num(v, 2)}</text>
    </g>`;
  }
  svg += '</svg>';
  // Solo la palabra elegida: para ver otra, se toca su columnita P/C/V (sin botones ni «Paso a paso»).
  return `<div class="qkv-detalle">${svg}</div>`;
}

// Atención, nivel 1 (estación Q K V): un bloque de perillas en chiquito, con sus agujas de verdad.
function miniPerillas(M, etq, p = 15) {
  const d = M.length, h = M[0].length, esc = maxAbs(M.flat()), r = p * 0.42;
  let svg = `<svg width="${h * p + 2}" height="${d * p + 2}" viewBox="0 0 ${h * p + 2} ${d * p + 2}">`;
  M.forEach((fila, i) => fila.forEach((v, j) => {
    const x = 1 + p / 2 + j * p, y = 1 + p / 2 + i * p, a = Math.max(-1, Math.min(1, v / esc)) * 135;
    svg += `<circle cx="${x}" cy="${y}" r="${r}" fill="${color(v, esc)}" stroke="#8a88a8" stroke-width=".8"/>
      <g transform="translate(${x} ${y}) rotate(${a.toFixed(0)})"><line x1="0" y1="0" x2="0" y2="${-(r - 1.3).toFixed(1)}" stroke="#28274a" stroke-width="${(p / 10).toFixed(1)}" stroke-linecap="round"/></g>`;
  }));
  return `<div class="est-perillas"><b>${etq}</b>${svg}</div>`;
}

// Atención, nivel 0: UN bloque (Q, K o V) en chiquito, con sus hilos: los d números de arriba, un hilo a
// cada número de abajo (cada hilo, una perilla: violeta positiva, roja negativa). Solo un dibujo para tocar.
function miniBloque(M, letra, colorLetra) {
  // Como el zoom: arriba los números que entran (puntitos), hilos, y abajo las neuronas (círculos N).
  const d = M.length, W = 15 * d + 4, H = 56, x = (i) => 2 + (W - 4) * (i + 0.5) / d, max = maxAbs(M.flat());
  const rN = Math.min(6.5, (W - 4) / d / 2 - 0.5);
  let svg = `<svg viewBox="0 0 ${W} ${H + 16}">`;
  for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) {
    const w = M[i][j];
    svg += `<line x1="${x(i)}" y1="5" x2="${x(j)}" y2="${H - 7 - rN}" stroke="${w >= 0 ? '#7964ce' : '#ed1c24'}" stroke-opacity="${(0.15 + 0.6 * Math.abs(w) / max).toFixed(2)}" stroke-width="1"/>`;
  }
  for (let i = 0; i < d; i++) {
    svg += `<circle cx="${x(i)}" cy="5" r="2.6" fill="#8a88a8"/>
      <circle cx="${x(i)}" cy="${H - 7}" r="${rN}" fill="#fff" stroke="${colorLetra}" stroke-width="1.2"/>
      <text x="${x(i)}" y="${H - 7 + rN * 0.45}" text-anchor="middle" font-size="${(rN * 1.3).toFixed(1)}" font-weight="700" fill="#28274a">N</text>`;
  }
  svg += `<text x="${W / 2}" y="${H + 13}" text-anchor="middle" font-size="13" font-weight="700" fill="${colorLetra}">${letra}</text>`;
  return svg + '</svg>';
}

// Atención, nivel 2 (estación Q K V): la máquina, como la Red. Los d números de entra, un hilo a cada
// neurona (círculo N): cada hilo es UNA perilla (d × d hilos = d × d perillas). De cada N sale su resultado.
// Tocar una neurona (o su resultado) abre su cuenta, y a la izquierda se marca su columna de perillas.
function hilosQKV({ entra, M, salida, letra, foco, c, palabra }) {
  const d = entra.length, W = 640, fila = 46, H = 70 + d * fila;
  const y = (i) => 60 + i * fila, xE = 60, xN = 400, xS = 570, cw = 76, rN = 18, max = maxAbs(M.flat());
  let svg = `<svg class="hilos-qkv" viewBox="0 0 ${W} ${H}">
    <text x="${xE}" y="24" text-anchor="middle" font-size="15" fill="${c}">entra «${palabra}»</text>
    <text x="${(xE + xN) / 2}" y="24" text-anchor="middle" font-size="13" fill="#8a88a8">${d * d} hilos = las ${d * d} perillas de ${letra}</text>
    <text x="${xN}" y="24" text-anchor="middle" font-size="15" fill="#8a88a8">neuronas</text>
    <text x="${xS}" y="24" text-anchor="middle" font-size="15" font-weight="700" fill="#28274a">${letra} de «${palabra}»</text>`;
  for (let i = 0; i < d; i++) for (let j = 0; j < d; j++) {
    const w = M[i][j], f = Math.abs(w) / max, propio = foco === j;
    const op = foco === null ? 0.15 + 0.55 * f : propio ? 0.45 + 0.55 * f : 0.05;
    svg += `<line x1="${xE + cw / 2}" y1="${y(i)}" x2="${xN - rN}" y2="${y(j)}" stroke="${w >= 0 ? '#7964ce' : '#ed1c24'}" stroke-opacity="${op.toFixed(2)}" stroke-width="${(0.8 + 4 * f).toFixed(1)}"><title>perilla ${num(w, 2)}</title></line>`;
  }
  const caja = (x, yy, v, borde, w) => `<rect x="${x - cw / 2}" y="${yy - 17}" width="${cw}" height="34" rx="7" fill="${color(v)}" stroke="${borde}" stroke-width="${w}"/>
    <text x="${x}" y="${yy + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="#28274a" pointer-events="none">${num(v, 2)}</text>`;
  entra.forEach((v, i) => { svg += caja(xE, y(i), v, c, 2); });
  salida.forEach((v, j) => {
    const on = foco === j;
    svg += `<g class="clickeable" data-foco="qkv:${letra.toLowerCase()}:${j}"><title>ver qué hace la neurona ${j + 1}</title>
      <circle cx="${xN}" cy="${y(j)}" r="${rN}" fill="#fff" stroke="${on ? c : '#28274a'}" stroke-width="${on ? 4 : 1.5}"/>
      <text x="${xN}" y="${y(j) + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="#28274a" pointer-events="none">N</text>
      <line x1="${xN + rN}" y1="${y(j)}" x2="${xS - cw / 2}" y2="${y(j)}" stroke="#4e4b7c" stroke-width="2"/>
      ${caja(xS, y(j), v, on ? c : '#28274a', on ? 4 : 1.5)}</g>`;
  });
  return svg + '</svg>';
}

// Atención, nivel 2 (estación compara): el gráfico del softmax. Arriba, el parecido de la Q de la palabra
// con la K de cada una (puede ser negativo); abajo, cómo eso se reparte en el 100%. Tocar una barra = su cuenta.
function graficoSoftmax({ scores, pesos, palabras, i }) {
  const n = scores.length, W = 760, yO = 150, alto = 95, esc = alto / Math.max(maxAbs(scores), 0.01);
  const ancho = Math.min(130, (W - 120) / n), x = (j) => 90 + j * (ancho + 20);
  let svg = `<svg class="softmax-att" viewBox="0 0 ${W} 345">
    <text x="10" y="22" font-size="15" fill="#4e4b7c">parecido: Q de «${palabras[i]}» comparada con la K de cada una</text>
    <line x1="70" y1="${yO}" x2="${W - 20}" y2="${yO}" stroke="#b4b2c9" stroke-width="1.5"/>
    <text x="64" y="${yO + 5}" text-anchor="end" font-size="13" fill="#8a88a8">0</text>`;
  scores.forEach((s, j) => {
    const h = s * esc, cj = COLORES_PALABRA[j];
    svg += `<g class="clickeable" data-att-par="${j}"><title>ver la cuenta</title>
      <rect x="${x(j)}" y="${h > 0 ? yO - h : yO}" width="${ancho}" height="${Math.max(Math.abs(h), 2)}" rx="4" fill="${cj}" opacity=".75"/>
      <text x="${x(j) + ancho / 2}" y="${h > 0 ? yO - h - 8 : yO - h + 18}" text-anchor="middle" font-size="15" font-weight="700" fill="#28274a">${num(s, 2)}</text>
      <text x="${x(j) + ancho / 2}" y="${h > 0 ? yO + 20 : yO - 8}" text-anchor="middle" font-size="14" font-weight="700" fill="${cj}">«${palabras[j]}»</text></g>`;
  });
  svg += `<text x="${W / 2}" y="${yO + alto + 44}" text-anchor="middle" font-size="15" fill="#4e4b7c">↓ se reparte en 100% (el más parecido se lleva más; todas reciben algo)</text>`;
  let x0 = 70;
  const w100 = W - 90;
  pesos.forEach((p, j) => {
    svg += `<rect x="${x0}" y="${yO + alto + 58}" width="${p * w100}" height="32" fill="${COLORES_PALABRA[j]}"/>
      ${p >= 0.08 ? `<text x="${x0 + (p * w100) / 2}" y="${yO + alto + 80}" text-anchor="middle" font-size="15" font-weight="700" fill="#fff">${pct(p)}</text>` : ''}`;
    x0 += p * w100;
  });
  return svg + '</svg>';
}

// Atención, nivel 2 (estación mezcla): ¿de quién toma? Arriba, el V de cada palabra que ve, más fuerte cuanto
// más %; un hilo de cada una (grosor = %) baja a la mezcla. Mezcla + entra = después.
function tomaAtt({ i, palabras, vs, pesos, mezcla, entra, despues }) {
  const d = mezcla.length, fila = 30, cw = 64, W = 1000;
  const sp = i > 0 ? Math.min(180, 560 / i) : 0, xj = (j) => 90 + j * sp;
  const yV = (r) => 60 + r * fila, fondo = yV(d - 1) + 13, yB = (r) => fondo + 110 + r * fila, H = yB(d - 1) + 30;
  const xM = 720, xE = 830, xD = 940, ci = COLORES_PALABRA[i];
  const caja = (x, y, v, borde = '#28274a', w = 1, op = 1) => `<g opacity="${op}"><rect x="${x - cw / 2}" y="${y - 13}" width="${cw}" height="26" rx="6" fill="${color(v)}" stroke="${borde}" stroke-width="${w}"/>
    <text x="${x}" y="${y + 5}" text-anchor="middle" font-size="14" font-weight="700" fill="#28274a" pointer-events="none">${num(v, 2)}</text></g>`;
  let svg = `<svg class="toma-att" viewBox="0 0 ${W} ${H}">`;
  pesos.forEach((p, j) => {
    const cj = COLORES_PALABRA[j], x = xj(j);
    svg += `<path d="M${x} ${fondo} C ${x} ${fondo + 70}, ${xM} ${yB(0) - 80}, ${xM} ${yB(0) - 13}" fill="none" stroke="${cj}" stroke-width="${(1.5 + 14 * p).toFixed(1)}" stroke-opacity="${(0.3 + 0.6 * p).toFixed(2)}"/>
      <text x="${x}" y="22" text-anchor="middle" font-size="15" font-weight="700" fill="${cj}">V de «${palabras[j]}»</text>
      ${vs[j].map((v, r) => caja(x, yV(r), v, cj, 2, 0.3 + 0.7 * p)).join('')}
      <rect x="${x - 34}" y="${fondo + 14}" width="68" height="26" rx="13" fill="#fff" stroke="${cj}" stroke-width="2"/>
      <text x="${x}" y="${fondo + 32}" text-anchor="middle" font-size="14" font-weight="700" fill="#28274a">× ${pct(p)}</text>`;
  });
  svg += `<g class="clickeable" data-foco="mez:${i}"><title>ver la cuenta de la mezcla</title>
      <text x="${xM}" y="${yB(0) - 22}" text-anchor="middle" font-size="14" font-weight="700" fill="${ci}">mezcla</text>
      ${mezcla.map((v, r) => caja(xM, yB(r), v, ci, 2.5)).join('')}</g>
    <text x="${xE}" y="${yB(0) - 22}" text-anchor="middle" font-size="13" fill="#4e4b7c">entra</text>
    <text x="${xD}" y="${yB(0) - 22}" text-anchor="middle" font-size="14" font-weight="700" fill="#28274a">después</text>`;
  for (let r = 0; r < d; r++) {
    svg += caja(xE, yB(r), entra[r]) + caja(xD, yB(r), despues[r], '#28274a', 2)
      + `<text x="${(xM + xE) / 2}" y="${yB(r) + 6}" text-anchor="middle" font-size="16" fill="#8a88a8">+</text>
         <text x="${(xE + xD) / 2}" y="${yB(r) + 6}" text-anchor="middle" font-size="16" fill="#8a88a8">=</text>`;
  }
  return svg + '</svg>';
}

// La cuenta de una casilla de la grilla, dibujada como las cajas: la pregunta arriba y la clave debajo,
// número contra número (×), los productos se juntan en un «+», se divide por √d y la fila pasa a %.
function cuentaCasilla({ q, k, raiz, pq, pk, cq, ck, porc, iq = null, ik = null }) {
  const W = 1000, d = q.length, m0 = 190, ancho = (W - m0 - 30) / d;
  const xc = (c) => m0 + ancho * (c + 0.5), xm = m0 + (W - m0 - 30) / 2;
  const cw = Math.min(84, ancho - 10), yQ = 30, yK = 84, yP = 136, yS = 190, yR = 236;
  const fs = d > 4 ? 13 : 16;
  const crudo = q.reduce((s, z, c) => s + z * k[c], 0);
  const celda = (v, x, y, borde) => `<rect x="${x - cw / 2}" y="${y - 17}" width="${cw}" height="34" rx="7" fill="${color(v)}" stroke="${borde}" stroke-width="2.5"/>
    <text x="${x}" y="${y + 6}" text-anchor="middle" font-size="${fs}" font-weight="700" fill="#28274a">${num(v, 2)}</text>`;
  let svg = `<svg class="cuenta-att" viewBox="0 0 ${W} ${yR + 22}">
    <g ${iq !== null ? `class="clickeable" data-qkv="q" data-palabra="${iq}"` : ""}><text x="10" y="${yQ + 6}" font-size="16" font-weight="700" fill="${cq}">Q</text><text x="10" y="${yQ + 22}" font-size="12" fill="${cq}">de «${pq}»</text></g>
    <g ${ik !== null ? `class="clickeable" data-qkv="k" data-palabra="${ik}"` : ""}><text x="10" y="${yK + 6}" font-size="16" font-weight="700" fill="${ck}">K</text><text x="10" y="${yK + 22}" font-size="12" fill="${ck}">de «${pk}»</text></g>`;
  for (let c = 0; c < d; c++) {
    svg += `<line x1="${xc(c)}" y1="${yP + 12}" x2="${xm}" y2="${yS - 14}" stroke="#4e4b7c" stroke-width="2" stroke-opacity=".8"/>`;
  }
  for (let c = 0; c < d; c++) {
    svg += celda(q[c], xc(c), yQ, cq) + celda(k[c], xc(c), yK, ck)
      + `<text x="${xc(c)}" y="${(yQ + yK) / 2 + 6}" text-anchor="middle" font-size="16" font-weight="700" fill="#8a88a8">×</text>
         <text x="${xc(c)}" y="${yP + 6}" text-anchor="middle" font-size="${fs}" font-weight="700" fill="#4e4b7c">${num(q[c] * k[c], 2)}</text>`;
  }
  svg += `<circle cx="${xm}" cy="${yS}" r="14" fill="#fff" stroke="#4e4b7c" stroke-width="2"/>
    <text x="${xm}" y="${yS + 6}" text-anchor="middle" font-size="18" font-weight="700" fill="#4e4b7c">+</text>
    <text x="${xm}" y="${yR + 6}" text-anchor="middle" font-size="18" font-weight="700" fill="#28274a">${num(crudo, 2)}  ÷ ${num(raiz, 0)}  =  ${num(crudo / raiz, 2)}   →   ${pct(porc)}</text>`;
  return svg + '</svg>';
}

// Salida, nivel 0: el LM head en chiquito, como el nivel 1: los d números que entran (puntitos a la izquierda),
// un hilo a cada palabra (círculos a la derecha; cada hilo, una perilla). Solo un dibujo para tocar.
function miniSalida(moldes, filas) {
  const d = moldes[0].length, n = filas.length, W = 120, paso = 9, H = n * paso + 6;
  const yP = (r) => 3 + paso / 2 + r * paso, yE = (i) => 3 + (H - 6) * (i + 0.5) / d;
  const max = maxAbs(filas.flatMap(([j]) => moldes[j]));
  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  filas.forEach(([j], r) => {
    for (let i = 0; i < d; i++) {
      const w = moldes[j][i];
      svg += `<line x1="10" y1="${yE(i)}" x2="${W - 14}" y2="${yP(r)}" stroke="${w >= 0 ? '#7964ce' : '#ed1c24'}" stroke-opacity="${(0.1 + 0.5 * Math.abs(w) / max).toFixed(2)}" stroke-width="1"/>`;
    }
  });
  for (let i = 0; i < d; i++) svg += `<circle cx="8" cy="${yE(i)}" r="4" fill="#8a88a8"/>`;
  filas.forEach((_, r) => { svg += `<circle cx="${W - 10}" cy="${yP(r)}" r="3.2" fill="#fff" stroke="#28274a" stroke-width="1"/>`; });
  return `<div class="est-perillas"><b>LM head</b>${svg}</div>`;
}

// Salida, nivel 1: los moldes con hilos. Los d números de entra, un hilo a cada palabra del vocabulario
// (cada hilo es una perilla de «moldes»); a la derecha, su puntaje (barra con signo) y su probabilidad.
function hilosSalida({ entra, filas, moldes, puntajes, probs, elegida, correcta, c, palabra }) {
  const d = entra.length, n = filas.length, fila = 30, W = 900, H = 60 + n * fila;
  const yP = (r) => 50 + r * fila, yE = (i) => 50 + ((n - 1) * fila) * (i + 0.5) / d;
  const xE = 50, xW = 330, xB = 600, cw = 72;
  const max = maxAbs(filas.flatMap(([j]) => moldes[j])), maxP = Math.max(maxAbs(filas.map(([j]) => puntajes[j])), 0.01);
  let svg = `<svg class="hilos-sal" viewBox="0 0 ${W} ${H}">
    <text x="${xE}" y="22" text-anchor="middle" font-size="14" fill="${c}">entra «${palabra}»</text>
    <text x="${xW + 20}" y="22" font-size="14" fill="#8a88a8">palabra (LM head)</text>
    <text x="${xB}" y="22" text-anchor="middle" font-size="14" fill="#8a88a8">puntaje</text>
    <text x="${W - 50}" y="22" text-anchor="middle" font-size="14" fill="#8a88a8">%</text>
    <line x1="${xB}" y1="34" x2="${xB}" y2="${H - 10}" stroke="#b4b2c9"/>`;
  filas.forEach(([j], r) => {
    for (let i = 0; i < d; i++) {
      const w = moldes[j][i], f = Math.abs(w) / max;
      svg += `<line x1="${xE + cw / 2}" y1="${yE(i)}" x2="${xW - 9}" y2="${yP(r)}" stroke="${w >= 0 ? '#7964ce' : '#ed1c24'}" stroke-opacity="${(0.08 + 0.4 * f).toFixed(2)}" stroke-width="${(0.5 + 2.5 * f).toFixed(1)}"/>`;
    }
  });
  entra.forEach((v, i) => {
    svg += `<rect x="${xE - cw / 2}" y="${yE(i) - 16}" width="${cw}" height="32" rx="7" fill="${color(v)}" stroke="${c}" stroke-width="2"/>
      <text x="${xE}" y="${yE(i) + 6}" text-anchor="middle" font-size="15" font-weight="700" fill="#28274a">${num(v, 2)}</text>`;
  });
  filas.forEach(([j, p], r) => {
    const y = yP(r), s = puntajes[j], b = (s / maxP) * 100, marca = j === elegida ? '#7964ce' : j === correcta ? '#1d9e75' : null;
    svg += `<g class="clickeable" data-foco="moldes:${j}"><title>ver la cuenta de «${estado.vocab[j]}»</title>
      <rect x="${xW - 12}" y="${y - 13}" width="${W - xW}" height="26" rx="6" fill="${marca ? marca : '#fff'}" fill-opacity="${marca ? 0.12 : 0}"/>
      <circle cx="${xW}" cy="${y}" r="7" fill="#fff" stroke="#28274a" stroke-width="1.5"/>
      <text x="${xW + 16}" y="${y + 5}" font-size="14" font-weight="${marca ? 700 : 400}" fill="#28274a">${estado.vocab[j]}${j === elegida ? ' ← elegida' : ''}${j === correcta ? ' ✓ correcta' : ''}</text>
      <rect x="${b >= 0 ? xB : xB + b}" y="${y - 8}" width="${Math.max(Math.abs(b), 1)}" height="16" rx="3" fill="${s >= 0 ? '#7964ce' : '#ed1c24'}" opacity=".6"/>
      <text x="${xB + 150}" y="${y + 5}" text-anchor="end" font-size="13" fill="#4e4b7c">${num(s, 2)}</text>
      <rect x="${W - 125}" y="${y - 8}" width="${Math.max(p * 75, 1)}" height="16" rx="3" fill="${c}" opacity=".75"/>
      <text x="${W - 4}" y="${y + 5}" text-anchor="end" font-size="13" font-weight="700" fill="#28274a">${pct(p)}</text></g>`;
  });
  return svg + '</svg>';
}

// ---------------------------------------------------------------- Red y Salida como máquinas
// Mismo idioma que Pregunta/Clave/Valor: las palabras en fila entran a UNA máquina (mismas perillas para
// todas) y salen con su resultado. Los cables se ven solo en la lupa (click en la máquina).
const MAQ = { W: 1000, x1: 320, x2: 680, yB: 92, hB: 64 };

// Mitad de arriba: lo que entra (fichas de color) → la máquina. Con la lupa abierta, dos líneas punteadas
// bajan desde la máquina hasta el detalle.
function maquinaArriba({ entradas, titulo, sub, maq, abierta }) {
  const { W, x1, x2, yB, hB } = MAQ, n = entradas.length, mid = (x1 + x2) / 2;
  const xw = (k) => (W * (k + 0.5)) / n, ancho = Math.min(170, W / n - 30);
  const desp = (k) => (k - (n - 1) / 2) * Math.min(40, 260 / n);
  const H = yB + hB + (abierta ? 30 : 2);
  let svg = `<svg class="qkv-resumen" viewBox="0 0 ${W} ${H}">`;
  entradas.forEach((e, k) => {
    svg += `<line x1="${xw(k)}" y1="45" x2="${mid + desp(k)}" y2="${yB}" stroke="${e.color}" stroke-width="2.5" stroke-opacity="${0.6 * e.op}"/>`;
    if (!abierta) svg += `<line x1="${mid + desp(k)}" y1="${yB + hB}" x2="${mid + desp(k)}" y2="${H}" stroke="${e.color}" stroke-width="2.5" stroke-opacity="${0.6 * e.op}"/>`;
  });
  entradas.forEach((e, k) => {
    svg += `<g opacity="${e.op}"><rect x="${xw(k) - ancho / 2}" y="15" width="${ancho}" height="30" rx="8" fill="${e.color}" fill-opacity=".18" stroke="${e.color}" stroke-width="1.5"/>
      <text x="${xw(k)}" y="36" text-anchor="middle" font-size="17" font-weight="600" fill="#28274a">${e.texto}</text></g>`;
  });
  if (abierta) {
    svg += `<path d="M${x1},${yB + hB} L6,${H} M${x2},${yB + hB} L${W - 6},${H}" fill="none" stroke="var(--violeta)" stroke-width="2" stroke-dasharray="6 5"/>`;
  }
  svg += `<g class="clickeable" data-maq="${maq}">
      <rect x="${x1}" y="${yB}" width="${x2 - x1}" height="${hB}" rx="14" fill="#fff"
        stroke="${abierta ? '#7964ce' : '#8a88a8'}" stroke-width="${abierta ? 3.5 : 1.5}" ${abierta ? '' : 'stroke-dasharray="7 5"'}/>
      <text x="${mid}" y="${yB + 29}" text-anchor="middle" font-size="22" font-weight="700" fill="#28274a">${titulo}</text>
      <text x="${mid}" y="${yB + 51}" text-anchor="middle" font-size="14" fill="#8a88a8">${sub}</text>
    </g>`;
  return svg + '</svg>';
}

// Mitad de abajo de la Salida: de la máquina Moldes sale un puntaje por palabra del vocabulario.
// Se ven las más probables como fichas (palabra + puntaje); click en una = su cuenta.
function moldesAbajo({ filas, puntajes, abierta, focoJ, correcta, elegida, resto }) {
  const { W, x1, x2 } = MAQ, mid = (x1 + x2) / 2, m = filas.length;
  const paso = (W - 160) / m, xf = (i) => 40 + paso * (i + 0.5), fw = Math.min(130, paso - 14);
  const yF = 70, H = yF + 56;
  let svg = `<svg class="qkv-resumen" viewBox="0 0 ${W} ${H}">`;
  filas.forEach(([j, p], i) => {
    if (!abierta) svg += `<line x1="${mid + (i - (m - 1) / 2) * 30}" y1="0" x2="${xf(i)}" y2="${yF - 26}" stroke="#8a88a8" stroke-width="1.5" stroke-opacity=".6"/>`;
    const borde = j === correcta ? '#1d9e75' : focoJ === j || j === elegida ? '#7964ce' : '#8a88a8';
    const grosor = j === correcta || focoJ === j || j === elegida ? 3.5 : 1.3;
    svg += `<g class="clickeable" data-foco="moldes:${j}">
        <rect x="${xf(i) - fw / 2}" y="${yF - 26}" width="${fw}" height="52" rx="9" fill="rgba(121,100,206,${(0.1 + 0.7 * p).toFixed(2)})"
          stroke="${borde}" stroke-width="${grosor}"/>
        <text x="${xf(i)}" y="${yF - 5}" text-anchor="middle" font-size="16" font-weight="700" fill="#28274a">${estado.vocab[j]}${j === correcta ? ' ✓' : ''}</text>
        <text x="${xf(i)}" y="${yF + 16}" text-anchor="middle" font-size="14" fill="#4e4b7c">${num(puntajes[j], 2)}</text>
      </g>`;
  });
  if (resto > 0) svg += `<text x="${W - 70}" y="${yF + 6}" text-anchor="middle" font-size="15" fill="#8a88a8">… ${resto} más</text>`;
  return svg + '</svg>';
}

// La torta del vocabulario: el 100% repartido entre todas las palabras. Las que se ven como fichas,
// del mismo tono; el resto, en gris.
function tortaVocab(filas, probs) {
  const vistas = new Set(filas.map(([j]) => j));
  const resto = probs.reduce((s, p, j) => s + (vistas.has(j) ? 0 : (Number.isFinite(p) ? p : 0)), 0);
  const ord = [...filas].sort((a, b) => b[1] - a[1]);
  const porciones = ord.map(([j, p]) => `<span style="width:${(p * 100).toFixed(1)}%;background:rgba(121,100,206,${(0.35 + 0.65 * p).toFixed(2)})"
      title="${estado.vocab[j]}: ${pct(p)}">${p >= 0.1 ? `${estado.vocab[j]} ${pct(p)}` : ''}</span>`).join('')
    + `<span style="width:${(resto * 100).toFixed(1)}%;background:#b4b2a9" title="otras: ${pct(resto)}">${resto >= 0.1 ? `otras ${pct(resto)}` : ''}</span>`;
  return `<div class="torta-vocab"><small>reparte el 100% entre las ${probs.length} palabras</small><div class="att-barra">${porciones}</div></div>`;
}

function pararPasoQKV() {
  clearInterval(estado.relojQKV);
  estado.relojQKV = null;
  estado.pasoQKV = null;
}

// ================================================================ dibujo
function dibujar({ animar = false } = {}) {
  dibujarMaquina(animar);
  if (estado.modo === 'entrenar') { dibujarConfiguracion(); dibujarResultadoEntrenamiento(); }
  else { dibujarEntrada(); dibujarChat(); }
}

// La boca de la máquina (solo en uso): ahí se escribe lo que entra.
function dibujarBoca() {
  const boca = $('boca');
  if (estado.modo !== 'usar') { boca.innerHTML = ''; return; }
  boca.innerHTML = `
    <input id="entrada-texto" class="entrada-linea" spellcheck="false" autocomplete="off">
    <button id="borrar-respuesta" class="boton suave">Borrar respuesta</button>`;
  $('entrada-texto').value = estado.entrada;
  const reiniciarUso = () => {
    detener();
    Object.assign(estado, { respuesta: [], probs: null, elegida: null, gen: null, traza: {}, etapa: null });
    dibujar();
  };
  $('entrada-texto').oninput = (e) => { estado.entrada = e.target.value; reiniciarUso(); };
  $('borrar-respuesta').onclick = reiniciarUso;
}

// La tercera columna de cada piso: frases cortas de refuerzo, fijas por piso, y abajo los nombres en inglés.
// Solo lo que ayuda a entender lo que se ve; lo demás lo dicen los dibujos.
function EXPLICA() {
  const { embedding: d, ocultas: h } = estado.red?.tamanos || TAMANOS;
  return {
    ejemplo: { frases: ['Una frase del corpus con la última palabra tapada.', 'El modelo tiene que adivinarla; después la destapamos y medimos cuánto se equivocó.'], en: 'training example · target' },
    entrada: { frases: ['Lo que escribimos.', 'El modelo solo ve las últimas palabras que entran en su contexto.'], en: 'prompt · context window' },
    tokens: { frases: ['El modelo no lee letras: cada palabra se cambia por su número del vocabulario.', 'La misma palabra siempre tiene el mismo número.'], en: 'tokenization · token ID' },
    embedding: { frases: [`Cada número pasa a un vector de ${d} números: su columna de perillas.`, 'Se le suma el vector de su posición: así el modelo sabe el orden.', 'Al entrenar, las palabras que se usan parecido terminan con vectores parecidos.'], en: 'token embedding · positional embedding' },
    atencion: { frases: ['Es el único piso donde las palabras se miran entre sí.', 'Cada una mira solo a ella misma y a las anteriores, nunca a las que vienen después.', 'Reparte su atención en un 100% y toma el V de cada una según su %.'], en: 'self-attention · query · key · value · causal mask' },
    red: { frases: ['Cada palabra pasa sola por la misma red: acá no se mezclan.', `Agranda a ${h} neuronas que detectan patrones (la ReLU apaga las que no) y vuelve a ${d}.`, 'Lo que devuelve se suma a lo que entró.'], en: 'MLP · feed-forward · ReLU · residual' },
    salida: { frases: ['Solo predice con la última palabra.', 'El LM head le da un puntaje a cada palabra del vocabulario.', 'Los puntajes se pasan a % que suman 100%.'], en: 'LM head · logits · softmax' },
    elegida: { frases: ['No elige siempre la más probable: tira un dado cargado con esos %.', 'Por eso puede contestar distinto cada vez.'], en: 'sampling' },
    error: { frases: ['Destapamos la respuesta y miramos qué % le había dado.', 'Menos % = más error. Ese error sube por los mismos pisos y ajusta las perillas.'], en: 'cross-entropy loss · backpropagation' },
  };
}

// Toda la máquina, siempre: cada piso con sus perillas, aunque los datos todavía no hayan llegado.
// Entre piso y piso, un tubo: se llena (violeta) cuando los datos bajan y se pone rojo cuando el error sube.
function dibujarMaquina(animar) {
  const pisos = PISOS();
  const { traza, etapa } = estado;
  const actualId = pisoDe(etapa);
  const subiendo = !!etapa && (etapa.startsWith('g-') || etapa === 'ajustar');
  const ajustado = !!traza.ajustar;
  let html = '';
  pisos.forEach((p, i) => {
    const t = traza[p.id];
    const g = traza[`g-${p.id}`];
    const esActual = p.id === actualId;
    const recien = animar && esActual;
    if (i > 0) {
      // El tubo de arriba de este piso: lleno si los datos llegaron acá; rojo si el error subió por él.
      const error = !!traza[`g-${pisos[i - 1].id}`];
      const anima = animar && (error ? etapa === `g-${pisos[i - 1].id}` : !subiendo && esActual);
      const clase = error ? 'error' : t ? 'lleno' : '';
      // El tubo va del lado de los datos (a la derecha); a la izquierda, el modelo sigue de corrido.
      html += `<div class="tramo"><span class="tramo-modelo"></span>
          <div class="tubo${anima ? '' : ` ${clase}`}"${anima ? ` data-anim="${clase}"` : ''}><i></i><b>${error ? '↑' : '↓'}</b></div><span class="tramo-explica"></span>
        </div>`;
    }
    const explica = EXPLICA()[p.id];
    // La culpa que dejó el error al pasar: abierta en el piso donde está ahora; en los otros, plegada.
    let culpa = '';
    if (g) {
      const cid = `culpa-${p.id}`, abierta = etapa === `g-${p.id}` || estado.abiertas.has(cid);
      culpa = `<div class="culpa-piso${abierta ? ' abierta' : ''}${recien && !ajustado ? ' sube' : ''}">
          <button class="caja-cab" data-caja="${cid}"><span class="chev">${abierta ? '▾' : '▸'}</span><b>↑ El error pasó por acá</b><small>${CULPA_SUB[p.id]}</small></button>
          ${abierta ? `<div class="caja-dentro">${contenidoPiso(`g-${p.id}`, g)}</div>` : ''}
        </div>`;
    }
    // Arriba de todo, al terminar la vuelta: todas las perillas se ajustaron.
    const ajuste = p.id === 'ejemplo' && ajustado
      ? `<div class="culpa-piso abierta ajuste-piso${recien ? ' sube' : ''}"><div class="caja-cab"><b>↻ Ajustar</b><small>todas las perillas se mueven a la vez</small></div>
          <div class="caja-dentro">${contenidoPiso('ajustar', traza.ajustar)}</div></div>`
      : '';
    html += `
      <section id="piso-${p.id}" class="piso${t ? '' : ' vacio'}${esActual ? (subiendo ? ' actual sube' : ' actual') : ''}${recien && !subiendo ? ' cae' : ''}">
        <div class="piso-modelo">
          <header><h3>${p.titulo}</h3></header>
          <small class="piso-sub">${p.sub}</small>
          ${p.perillas ? `<span class="cant-perillas">${p.perillas} perillas</span>` : ''}
          ${tiraPerillas(p.id, { culpa: !!g && !ajustado })}
        </div>
        <div class="piso-datos">${(`${t ? `<div class="carga">${contenidoPiso(p.id, t)}</div>` : ''}
          ${culpa}${ajuste}`).trim() || '<span class="espera">todavía no llegaron datos</span>'}</div>
        ${explica ? `<aside class="piso-explica"><ul>${explica.frases.map((x) => `<li>${x}</li>`).join('')}</ul><small class="en">${explica.en}</small></aside>` : '<aside class="piso-explica"></aside>'}
      </section>`;
  });
  $('maquina').innerHTML = html;
  // El tubo recién recorrido: se dibuja vacío y en el cuadro siguiente se llena (así se ve moverse).
  $('maquina').querySelectorAll('[data-anim]').forEach((el) => {
    requestAnimationFrame(() => requestAnimationFrame(() => el.classList.add(el.dataset.anim)));
  });
  // Las perillas que cambiaron de valor: la aguja arranca donde estaba y gira hasta su lugar nuevo.
  const agujas = $('maquina').querySelectorAll('.aguja[data-ang]');
  if (agujas.length) {
    requestAnimationFrame(() => requestAnimationFrame(() => agujas.forEach((a) => { a.style.transform = `rotate(${a.dataset.ang}deg)`; })));
  }
}

function contenidoPiso(id, t) {
  const { contexto: C, embedding: d } = estado.red.tamanos;
  const ids = estado.traza.tokens?.ids.slice(-C) || [];
  const palabras = ids.map((i) => estado.vocab[i]);
  const n = palabras.length;
  const ficha = (w, clase = '') => `<span class="ficha${clase}">${w}</span>`;
  // Una grilla con una COLUMNA por palabra; cada fila puede tener una etiqueta corta a la izquierda.
  const grilla = (filas, clase = '') => `
    <div class="grilla-palabras${d > 4 ? ' chica' : ''}${clase}" style="grid-template-columns:auto repeat(${n}, auto)">
      ${filas.map(([etq, celdas]) => `<span class="etq-fila">${etq}</span>${celdas.join('')}`).join('')}
    </div>`;
  const signo = (s) => palabras.map(() => `<span class="op">${s}</span>`);
  // Una cajita dentro del piso: cerrada muestra solo su nombre (y `siempre`); abierta, lo de adentro.
  const caja = (cid, titulo, sub, dentro, siempre = '') => {
    const abierta = estado.abiertas.has(cid);
    return `<div class="caja${abierta ? ' abierta' : ''}">
        <button class="caja-cab" data-caja="${cid}"><span class="chev">${abierta ? '▾' : '▸'}</span><b>${titulo}</b><small>${sub}</small></button>
        ${abierta ? `<div class="caja-dentro">${dentro}</div>` : ''}${siempre}
      </div>`;
  };

  switch (id) {
    case 'ejemplo': {
      const e = estado.ejemplo;
      return `<div class="fichas">
          <span class="contador">${estado.ejemplos.indexOf(t.ejemplo) + 1} / ${estado.ejemplos.length}</span>
          ${e.contexto.map((i) => ficha(estado.vocab[i])).join('')}
          <span class="a">→</span>
          ${ficha(e.revelada ? estado.vocab[e.respuesta] : '?', e.revelada ? ' respuesta' : ' respuesta oculta')}
        </div>`;
    }

    case 'entrada': {
      const fichas = tokenizar(estado.entrada).map((w) => ficha(w, estado.vocab.includes(w) ? '' : ' desconocida'))
        .concat(estado.respuesta.map((w) => ficha(w, ' nueva')));
      return `<div class="fichas">${fichas.join('')}</div>`;
    }

    case 'tokens': {
      // En uso pueden entrar más palabras que las que mira el modelo: las de más quedan afuera.
      const todos = estado.modo === 'usar' && estado.traza.entrada ? estado.traza.entrada.ids : ids;
      const fuera = todos.length - ids.length;
      return `<div class="columnas">${todos.map((i, k) => `
          <div class="col-palabra${k < fuera ? ' fuera' : ''}">
            ${ficha(estado.vocab[i])}<span class="baja">↓</span><span class="id">${k < fuera ? '✕' : i}</span>
          </div>`).join('')}</div>`;
    }

    case 'embedding': {
      // Como los otros pisos: cada palabra en columna: su token ↓ la caja de perillas (su columna de «palabras»
      // + su columna de «posición», en chiquito) ↓ lo que sale. Tocar una caja = palabra + posición = sale,
      // número a número (zoom). A la izquierda siempre se marcan las columnas que usó cada palabra.
      const ids = estado.traza.tokens.ids.slice(-estado.red.tamanos.contexto);
      const col1 = (vs) => vs.map((v) => [v.dato ?? v]);
      if (estado.embZoom) {
        return `<nav class="migas"><button class="miga" data-emb-nivel="0">Embedding</button><span class="miga-sep">›</span><button class="miga" disabled>palabra + posición</button></nav>
          <div class="emb-palabras">${palabras.map((w, k) => `
          <div class="emb-palabra" style="--c:${COLORES_PALABRA[k]}">
            <span class="ficha emb-ficha">${w}</span>
            <div class="emb-suma">
              ${vecCol(t.xPal[k], 'palabra')}<span class="op">+</span>${vecCol(t.xPos[k], `posición ${k + 1}`)}<span class="op">=</span>${vecCol(t.x[k], '<b>sale</b>')}
            </div>
          </div>`).join('')}</div>`;
      }
      return `<nav class="migas"><button class="miga" disabled>Embedding</button></nav>
        <div class="red-palabras">${palabras.map((w, k) => `<div class="red-palabra" style="--c:${COLORES_PALABRA[k]}">
            <span class="ficha att-ficha">${w}</span><small class="predice">token ${ids[k]}</small><span class="flecha-baja">↓</span>
            <button class="mini-red emb-caja" data-emb-zoom title="ver palabra + posición">${miniPerillas(col1(t.xPal[k]), 'palabra', 26)}<span class="op">+</span>${miniPerillas(col1(t.xPos[k]), `posición ${k + 1}`, 26)}</button>
            <span class="flecha-baja">↓</span>${vecCol(t.x[k], '<b>sale</b>')}</div>`).join('')}</div>
        <small class="pista-zoom">Cada palabra toma su columna de perillas y la de su posición. Tocá una caja para ver la suma.</small>`;
    }

    case 'atencion': {
      // Solo 2 niveles (las migas vuelven): 0 = entra → la caja compartida → sale; 1 = la caja abierta.
      const x = estado.traza.embedding.x;
      const datos = (vs) => vs.map((z) => z.dato);
      const qs = t.q.map(datos), ks = t.k.map(datos), vs = t.v.map(datos);
      const pesos = (i) => t.pesos[i].slice(0, i + 1).map((p) => (Number.isFinite(p.dato) ? p.dato : 0));
      const raiz = Math.sqrt(d);
      const scores = (i) => ks.slice(0, i + 1).map((k) => qs[i].reduce((s, z, c) => s + z * k[c], 0) / raiz);
      const [tipoFoco, letraFoco, jFoco] = (estado.foco || '').split(':');
      const miga = (txt, nivel, actual) => `<button class="miga" data-att-nivel="${nivel}" ${actual ? 'disabled' : ''}>${txt}</button>`;
      const abierta = estado.attAbierta;
      const migas = [miga('Atención', 0, !abierta)];
      if (abierta) migas.push(miga(estado.attVista === 'qkv' ? 'Q K V' : 'tabla', 1, true));
      const cab = `<nav class="migas">${migas.join('<span class="miga-sep">›</span>')}</nav>`;
      const barra = (i, resaltar = null) => `<div class="att-barra att-mira">${pesos(i).map((w, j) =>
        `<span style="width:${(w * 100).toFixed(1)}%;background:${COLORES_PALABRA[j]};opacity:${resaltar === null || resaltar === j ? 1 : 0.3}">${w >= 0.25 ? pct(w) : ''}</span>`).join('')}</div>`;

      // Nivel 0, como los otros pisos: por palabra, entra ↓ UNA caja ancha compartida (acá se mezclan las
      // palabras; adentro, en chiquito, Q K V → el triángulo de la tabla) ↓ sale (después).
      // Nivel 0, como los otros pisos: por palabra, entra ↓ su ícono Q K V (sus 3 redes en chiquito) ↓ sale.
      // Tocar un ícono abre el nivel 1 con las redes de esa palabra desplegadas.
      if (!abierta) {
        const fila = (html) => palabras.map((w, k) => `<div class="att-celda" style="--c:${COLORES_PALABRA[k]}">${html(w, k)}</div>`).join('');
        return `${cab}<div class="att-general" style="grid-template-columns:repeat(${n}, minmax(0, 1fr))">
            ${fila((w) => `<span class="ficha att-ficha">${w}</span>`)}
            ${fila((w, k) => `${vecCol(x[k], 'entra')}<span class="flecha-baja">↓</span>`)}
            ${fila((w, k) => `<button class="mini-red att-icono" data-att-abrir="${k}" title="ver la atención de «${w}» por dentro">
              <span class="att-bloques">${QKV.map((q) => `<span class="att-bloque">${miniBloque(t.W[q.clave], q.nombre, COLORES_PALABRA[k])}</span>`).join('')}</span></button>`)}
            ${fila(() => '<span class="flecha-baja">↓</span>')}
            <button class="att-tabla-ancha" data-att-abrir="" data-att-vista="tabla" style="grid-column:1/-1" title="ver la tabla por dentro: a quién mira cada una y la mezcla">
              <span class="att-tri" style="grid-template-columns:repeat(${n}, 1fr)">${palabras.map((_, r) => palabras.map((__, cq) => r > cq
                ? '<i class="vacia"></i>'
                : `<i style="background:${COLORES_PALABRA[r]};opacity:${(0.25 + 0.75 * pesos(cq)[r]).toFixed(2)}"></i>`).join('')).join('')}
                ${palabras.map(() => '<i class="att-tri-mez"></i>').join('')}</span>
              <small>tabla</small>
            </button>
            ${fila((w, k) => `<span class="flecha-baja">↓ + entra</span>${vecCol(t.r[k], '<b>sale</b>')}`)}
          </div>
          <small class="pista-zoom">Tocá un Q K V o la tabla para ver por dentro.</small>`;
      }

      // Nivel 1 (la caja abierta), de arriba abajo, una columna por palabra:
      //   entra ↓ su ícono Q K V (tocarlo despliega abajo sus 3 redes, una debajo de la otra; tocar una N
      //   muestra su cuenta ahí mismo) ↓ la TABLA (columnas = el Q de cada palabra, filas = el K y el V de
      //   cada palabra; cada casilla: el % y el V ya multiplicado) ↓ la última fila de la tabla = la MEZCLA
      //   (la suma de la columna) ↓ + entra = sale. Las cuentas se abren debajo, sin otro nivel.
      const cols = `grid-template-columns:auto repeat(${n}, minmax(0, 1fr))`;
      const fila = (etq, html) => `<span class="att-tab-etq">${etq}</span>${palabras.map((w, k) => `<div class="att-celda" style="--c:${COLORES_PALABRA[k]}">${html(w, k)}</div>`).join('')}`;
      const ancha = (html, color = '#7964ce') => `<div class="att-despliegue" style="grid-column:1/-1;--c:${color}">${html}</div>`;
      const pk = estado.attQKV !== null && estado.attQKV < n ? estado.attQKV : null;
      const icono = (w, k) => `<button class="mini-red att-icono${pk === k ? ' sel' : ''}" data-att-qkv="${k}" title="Q K V de «${w}»: ${pk === k ? 'cerrar' : 'ver sus 3 redes'}">
          <span class="att-bloques">${QKV.map((q) => `<span class="att-bloque">${miniBloque(t.W[q.clave], q.nombre, COLORES_PALABRA[k])}</span>`).join('')}</span></button>`;
      let redes = '';
      if (pk !== null) {
        const cp = COLORES_PALABRA[pk];
        redes = ancha(QKV.map((q) => {
          const j = tipoFoco === 'qkv' && letraFoco === q.clave ? Number(jFoco) : null;
          const det = j === null ? '' : `<div class="att-cuenta">${detalleNeurona({
            entra: datos(x[pk]), perillas: t.W[q.clave].map((f) => f[j]), relu: false, c: cp,
            nombre: `neurona ${j + 1} de ${q.nombre} de «${palabras[pk]}» = entra × su columna de perillas, sumado`,
            sale: `${q.nombre} ${j + 1}`,
          })}</div>`;
          return `<div class="att-red-qkv">${hilosQKV({ entra: datos(x[pk]), M: t.W[q.clave], salida: datos(t[q.clave][pk]), letra: q.nombre, foco: j, c: cp, palabra: palabras[pk] })}${det}</div>`;
        }).join('') + '<small class="pista-zoom">Las mismas perillas para todas las palabras. Tocá una neurona N para ver su cuenta.</small>', cp);
      }
      const cu = estado.attCuenta;
      const casilla = (r, cq) => {
        if (r > cq) return `<div class="att-cas vacia" title="«${palabras[cq]}» no mira a «${palabras[r]}»: viene después">·</div>`;
        const p = pesos(cq)[r], cr = COLORES_PALABRA[r], sel = cu?.tipo === 'cas' && cu.cq === cq && cu.r === r;
        return `<button class="att-cas${sel ? ' sel' : ''}" data-att-cas="${cq}:${r}" style="--c:${cr};--p:${Math.round(8 + 30 * p)}%"
            title="cuánto mira «${palabras[cq]}» a «${palabras[r]}»: ver la cuenta"><b>${pct(p)}</b><span class="att-cas-v">${vs[r].map((v) => num(p * v, 2)).join('<br>')}</span></button>`;
      };
      const tabla = palabras.map((wr, r) => `<span class="att-tab-etq" style="color:${COLORES_PALABRA[r]}">K, V de «${wr}»</span>${palabras.map((_, cq) => casilla(r, cq)).join('')}`).join('');
      let cuenta = '';
      if (cu?.tipo === 'cas' && cu.cq < n && cu.r <= cu.cq) {
        const { cq, r } = cu, p = pesos(cq)[r];
        cuenta = ancha(`${cuentaCasilla({ q: qs[cq], k: ks[r], raiz, pq: palabras[cq], pk: palabras[r], cq: COLORES_PALABRA[cq], ck: COLORES_PALABRA[r], porc: p })}
          <div class="att-reparto"><small>los parecidos de «${palabras[cq]}» se reparten en el 100%:</small>${barra(cq, r)}</div>
          <div class="att-por-v" style="--c:${COLORES_PALABRA[r]}">${vecCol(vs[r], `V de «${palabras[r]}»`)}<span class="op">× ${pct(p)} =</span>${vecCol(vs[r].map((v) => v * p), 'en la casilla')}</div>`, COLORES_PALABRA[cq]);
      } else if (cu?.tipo === 'mez' && cu.k < n) {
        cuenta = ancha(detalleMezcla({ palabras, fila: cu.k, pesos: pesos(cu.k), vs, junto: datos(t.a[cu.k]) }), COLORES_PALABRA[cu.k]);
      }
      // Zoom de un Q K V: solo las redes (entra ↓ los íconos; el elegido despliega sus 3 redes debajo).
      if (estado.attVista === 'qkv') {
        return `${cab}<div class="att-general" style="${cols}">
            ${fila('', (w) => `<span class="ficha att-ficha">${w}</span>`)}
            ${fila('entra', (w, k) => vecCol(x[k]))}
            ${fila('', () => '<span class="flecha-baja">↓</span>')}
            ${fila('Q K V', icono)}
            ${redes}
          </div>
          <small class="pista-zoom">Tocá el Q K V de otra palabra para ver sus redes.</small>`;
      }
      // Zoom de la tabla: solo la tabla (a quién mira cada una, el V ya multiplicado) → la mezcla → + entra = sale.
      return `${cab}<div class="att-general" style="${cols}">
          ${fila('<small>K y V ↓ · Q →</small>', (w, k) => `<span class="ficha att-ficha">${w}</span><span class="att-tab-q" style="color:${COLORES_PALABRA[k]}">Q de «${w}»</span>`)}
          ${tabla}
          ${fila('<b class="att-mez-etq">mezcla</b><br><small>suma de la columna</small>', (w, k) => `<button class="mini-red att-suma${cu?.tipo === 'mez' && cu.k === k ? ' sel' : ''}" data-att-mez="${k}" title="ver la suma de «${w}»">${vecCol(t.a[k])}</button>`)}
          ${cuenta}
          ${fila('<small>+ entra</small>', () => '<span class="flecha-baja">↓</span>')}
          ${fila('sale', (w, k) => vecCol(t.r[k]))}
        </div>
        <small class="pista-zoom">Cada columna suma 100%. Tocá una casilla o una mezcla para ver su cuenta.</small>`;
    }

    case 'red': {
      // Por niveles, cada uno REEMPLAZA al anterior en el mismo lugar (como una lupa que se acerca):
      //   Nivel 0: cada palabra es una columna parada: entra ↓ una red chiquita ↓ sale. Las palabras, una al lado de otra.
      //   Nivel 1 (click en una red chiquita): esa red grande con sus HILOS: entra → neuronas → devuelven + entra = sale.
      //   Nivel 2 (click en una neurona): lo de adentro: entra × su perilla, + ajuste (bias) = total → ReLU.
      //   Arriba, las migas («Red neuronal › «palabra» › neurona j») vuelven a cualquier nivel.
      const datos = (vs) => vs.map((v) => v.dato);
      const offset = n - t.entrada.length;            // en el automático solo se calcula la última
      const hay = (k) => k >= offset;
      const ent = (k) => datos(t.entrada[k - offset]);
      const ocu = (k) => datos(t.oculta[k - offset]);
      const sal = (k) => datos(t.salida[k - offset]);
      const neur = (k) => sal(k).map((v, c) => v - ent(k)[c]);   // lo que devuelven las neuronas (sin lo que entra)
      const zoom = estado.redZoom !== null && estado.redZoom < n && hay(estado.redZoom) ? estado.redZoom : null;
      const [tipo, kF, jF] = (estado.foco || '').split(':');
      const focoNeu = zoom !== null && tipo === 'neu' && Number(kF) === zoom ? Number(jF) : null;
      const focoSal = zoom !== null && tipo === 'rsal' && Number(kF) === zoom ? Number(jF) : null;
      const focoVu = zoom !== null && tipo === 'rvu' && Number(kF) === zoom ? Number(jF) : null;
      const predice = (k) => `<small class="predice">${k === n - 1 ? '↓ predice' : 'no predice'}</small>`;
      const c = zoom === null ? '' : COLORES_PALABRA[zoom];
      const migas = [`<button class="miga" data-red-nivel="0" ${zoom === null ? 'disabled' : ''}>Red neuronal</button>`];
      if (zoom !== null) migas.push(`<button class="miga" data-red-nivel="1" style="--c:${c}" ${focoNeu === null && focoVu === null ? 'disabled' : ''}>«${palabras[zoom]}»</button>`);
      if (focoNeu !== null) migas.push(`<button class="miga" disabled style="--c:${c}">neurona ${focoNeu + 1}</button>`);
      if (focoVu !== null) migas.push(`<button class="miga" disabled style="--c:${c}">neurona de vuelta ${focoVu + 1}</button>`);
      const cab = `<nav class="migas">${migas.join('<span class="miga-sep">›</span>')}</nav>`;

      // Nivel 0: columnas entra ↓ red chiquita ↓ sale.
      if (zoom === null) {
        const columna = (w, k) => `<div class="red-palabra" style="--c:${COLORES_PALABRA[k]}">
            <span class="ficha att-ficha">${w}</span>
            ${hay(k) ? `${vecCol(ent(k), 'entra')}<span class="flecha-baja">↓</span>
            <button class="mini-red" data-red-zoom="${k}" title="abrir la red de «${w}»">${miniRed(ocu(k), t.W1, t.W2)}</button>
            <span class="flecha-baja">↓</span>${vecCol(sal(k), '<b>sale</b>')}` : '<span class="no-calc">·</span>'}
            ${predice(k)}</div>`;
        return `${cab}<div class="red-palabras">${palabras.map(columna).join('')}</div>
          <small class="pista-zoom">Tocá la red de una palabra para acercarte.</small>`;
      }

      // Nivel 2: adentro de una neurona (reemplaza a los hilos).
      const col = (M, j) => M.map((f) => f[j]);
      if (focoNeu !== null) {
        return `${cab}<div class="red-abierta" style="--c:${c}">${detalleNeurona({
          entra: ent(zoom), perillas: col(t.W1, focoNeu), ajuste: t.b1[focoNeu],
          nombre: `neurona ${focoNeu + 1} de «${palabras[zoom]}»`, c,
        })}</div>`;
      }
      // Una neurona de la vuelta: le entran los resultados de las neuronas de la ida (las apagadas, 0), sin ReLU.
      if (focoVu !== null) {
        return `${cab}<div class="red-abierta" style="--c:${c}">${detalleNeurona({
          entra: ocu(zoom), perillas: col(t.W2, focoVu), ajuste: t.b2[focoVu], relu: false, conAjuste: true, sale: 'devuelve',
          nombre: `neurona de vuelta ${focoVu + 1} de «${palabras[zoom]}»`, c,
        })}</div>`;
      }

      // Nivel 1: la red de esa palabra con sus hilos.
      const cuentaSal = focoSal === null ? '' : cuenta(ocu(zoom), col(t.W2, focoSal), {
        ajuste: t.b2[focoSal],
        base: ent(zoom)[focoSal],
        antes: `<span class="que-cuenta">sale ${focoSal + 1} de «${palabras[zoom]}» = entra + neuronas × sus hilos + ajuste:</span> `,
      });
      return `${cab}<div class="red-abierta" style="--c:${c}">
          <div class="red-abierta-cab">${predice(zoom)}<small class="pista-zoom">tocá una neurona N (de la ida o de la vuelta) para ver qué hace</small></div>
          ${hilosRed({ entra: ent(zoom), oculta: ocu(zoom), devuelven: neur(zoom), sale: sal(zoom), W1: t.W1, W2: t.W2, k: zoom, focoNeu: null, focoSal })}
          ${cuentaSal}
        </div>`;
    }

    case 'salida': {
      // Por niveles, como Atención y la Red (cada uno REEMPLAZA al anterior):
      //   Nivel 0: entra (lo que sale de la Red para la última palabra) ↓ los moldes ↓ la probabilidad de cada
      //     palabra del vocabulario → la elegida (y, entrenando, la correcta).
      //   Nivel 1 (click en los moldes): los hilos: cada número de entra con un hilo a cada palabra (cada hilo
      //     es una perilla de «moldes») → un puntaje por palabra (puede ser negativo) → se reparte en el 100%.
      //   Nivel 2 (click en una palabra): su molde por dentro: entra × su columna de perillas + ajuste = puntaje.
      const correcta = estado.modo === 'entrenar' && estado.ejemplo?.revelada ? estado.ejemplo.respuesta : null;
      const elegida = estado.traza.elegida ? estado.traza.elegida.elegida : null;
      const probs = t.probs.map((v) => (Number.isFinite(v.dato) ? v.dato : 0));
      const puntajes = t.puntajes.map((v) => v.dato);
      const sale = estado.traza.red.salida.at(-1).map((v) => v.dato);
      const ult = n - 1, c = COLORES_PALABRA[ult];
      const zoom = estado.salZoom;
      const focoJ = zoom && estado.foco?.startsWith('moldes:') ? Number(estado.foco.split(':')[1]) : null;
      const V = probs.length, cuantas = Math.min(V, 16);
      const filas = elegidas(probs, cuantas, elegida, correcta).sort((a, b) => b[1] - a[1]);
      const miga = (txt, nivel, actual) => `<button class="miga" ${nivel !== null ? `data-sal-nivel="${nivel}"` : ''} ${actual ? 'disabled' : ''}>${txt}</button>`;
      const migas = [miga('Salida', 0, !zoom)];
      if (zoom) migas.push(miga('LM head', 1, focoJ === null));
      if (focoJ !== null) migas.push(miga(`«${estado.vocab[focoJ]}»`, null, true));
      const cab = `<nav class="migas">${migas.join('<span class="miga-sep">›</span>')}</nav>`;
      const resto = V > cuantas ? `<small class="pista-zoom">(y ${V - cuantas} palabras más, con menos %)</small>` : '';

      if (!zoom) {
        return `${cab}<div class="sal-general">
            <div class="red-palabra" style="--c:${c}">
              <span class="ficha att-ficha">${palabras[ult]}</span><small class="predice">la que predice</small>
              ${vecCol(sale, 'entra')}<span class="flecha-baja">↓</span>
              <button class="mini-red" data-sal-zoom title="ver el LM head">${miniSalida(t.moldes, filas)}</button>
              <span class="flecha-baja">↓</span>
              <small class="predice">sale</small>
              <span class="ficha att-ficha sal-elegida">${estado.vocab[elegida ?? probs.indexOf(Math.max(...probs))]}</span>
              <small class="predice">${pct(probs[elegida ?? probs.indexOf(Math.max(...probs))])}</small>
            </div>
          </div>
          <small class="pista-zoom">Tocá el LM head para ver el puntaje y el % de cada palabra.</small>`;
      }
      if (focoJ !== null) {
        return `${cab}<div class="red-abierta" style="--c:${c}">${detalleNeurona({
          entra: sale, perillas: t.moldes[focoJ], ajuste: t.ajustes[focoJ], relu: false, conAjuste: true, c,
          nombre: `«${estado.vocab[focoJ]}» = entra × su columna del LM head + ajuste`, sale: 'puntaje',
        })}<small class="pista-zoom">Después, los puntajes de todas se reparten en el 100%: «${estado.vocab[focoJ]}» se lleva ${pct(probs[focoJ])}.</small></div>`;
      }
      return `${cab}<div class="red-abierta" style="--c:${c}">
          ${hilosSalida({ entra: sale, filas, moldes: t.moldes, puntajes, probs, elegida, correcta, c, palabra: palabras[ult] })}
          ${resto}<small class="pista-zoom">Cada hilo es una perilla del LM head. Tocá una palabra para ver su cuenta.</small>
        </div>`;
    }

    case 'elegida':
      return `<div class="chat"><span class="previo">${estado.entrada}</span> <span class="nuevo">${estado.respuesta.join(' ')}</span></div>`;

    case 'error':
      return `<div class="antes-despues">
          ${ficha(estado.vocab[t.ejemplo.respuesta], ' respuesta')}
          <span class="riel"><span class="relleno" style="width:${Math.round(t.antes * 100) || 0}%"></span></span><b>${pct(t.antes)}</b>
        </div>
        <div class="formula">loss = −log(${num(t.antes, 2)}) = <b>${num(t.error, 2)}</b></div>`;

    case 'g-salida': {
      const filas = t.puntajes.map((g, j) => [j, g]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 6);
      const max = maxAbs(filas.map((f) => f[1]));
      return `<div class="culpas">${filas.map(([j, g]) => `
          <div class="culpa">
            <span class="nombre">${estado.vocab[j]}</span>
            <span class="riel-doble"><span class="${g < 0 ? 'sube' : 'baja'}" style="width:${(50 * Math.abs(g)) / max}%"></span></span>
            <span class="que">${g < 0 ? '↑' : '↓'} ${fmtCulpa(Math.abs(g))}</span>
          </div>`).join('')}</div>`;
    }

    case 'g-red':
      return dibujarRedes({
        copias: t.entrada.map((_, k) => ({
          palabra: palabras[palabras.length - t.entrada.length + k],
          filas: [t.entrada[k], t.oculta[k], t.salida[k]],
          apagadas: t.apagadas[k],
          activa: t.salida[k].some((v) => v !== 0),
        })),
        conexiones: [t.W1, t.W2],
        culpa: true,
      });

    case 'g-atencion': {
      const escala = maxAbs([...t.Wq.flat(), ...t.Wk.flat(), ...t.Wv.flat()]);
      const matriz = (M, nombre, sub) => `
        <div class="matriz"><b>${nombre}</b><small>${sub}</small>
          <div class="grilla" style="grid-template-columns:repeat(${M[0].length}, auto)">
            ${M.flat().map((v) => celda(v, escala, d <= 4 ? fmtCulpa(v) : '')).join('')}
          </div></div>`;
      return `<div class="matrices">${matriz(t.Wq, 'Q', 'query')}${matriz(t.Wk, 'K', 'key')}${matriz(t.Wv, 'V', 'value')}</div>`;
    }

    case 'g-embedding': {
      const escala = maxAbs([...t.palabras.flat(), ...t.posicion.flat()]);
      return grilla([
        ['', t.ids.map((i) => ficha(estado.vocab[i]))],
        ['palabra', t.palabras.map((v) => vecCulpa(v, escala))],
        ['posición', t.posicion.map((v) => vecCulpa(v, escala))],
      ]);
    }

    case 'ajustar': {
      const m = t.metricas;
      const tope = estado.config.tope ? OPTIMIZADOR.tope : null;
      // Barra de la culpa total, con la marca del tope: lo que pasa del tope se recorta.
      const fondo = Math.max(m.tamano, tope || 0) * 1.15 || 1;
      const hasta = (v) => `${Math.min(100, (100 * v) / fondo).toFixed(1)}%`;
      const recortada = tope && m.tamano > tope;
      return `<div class="formula">perilla nueva = perilla − ${estado.config.tasa} × culpa</div>
        <div class="tope">
          <span class="etq-fila">culpa total</span>
          <span class="riel-tope">
            <span class="relleno" style="width:${hasta(recortada ? tope : m.tamano)}"></span>
            ${recortada ? `<span class="recorte" style="left:${hasta(tope)};width:calc(${hasta(m.tamano)} - ${hasta(tope)})"></span>` : ''}
            ${tope ? `<span class="marca" style="left:${hasta(tope)}"><small>tope</small></span>` : ''}
          </span>
          <b>${num(m.tamano, 2)}</b>
        </div>
        <div class="antes-despues">
          ${ficha(estado.vocab[t.ejemplo.respuesta], ' respuesta')}
          <span class="riel"><span class="relleno" style="width:${Math.round(t.antes * 100) || 0}%"></span></span><b>${pct(t.antes)}</b>
          <span class="a">↓</span>
          <span class="riel"><span class="relleno verde" style="width:${Math.round(t.despues * 100) || 0}%"></span></span><b>${pct(t.despues)}</b>
        </div>`;
    }
  }
  return '';
}

// La red neuronal: UNA COPIA POR PALABRA, una al lado de la otra. Todas usan las mismas perillas
// (por eso sus cables se ven iguales). En cada copia: arriba el vector que entra, en el medio las
// neuronas, abajo el vector que sale. Con la culpa (`culpa`, el error que sube) se dibuja igual,
// y las copias que no reciben error quedan apagadas.
// En la ida, cada neurona y cada número que sale se puede clickear: `foco` = [copia, fila, índice]
// ilumina sus cables y debajo aparece su cuenta.
function dibujarRedes({ copias, conexiones, ajustes = null, foco = null, culpa = false }) {
  const grande = copias.length === 1 && !culpa;   // una sola palabra (lupa): círculos y números más grandes
  if (foco && !copias[foco[0]]) foco = null;
  const G = copias.length, W = 1000, sep = 40, margen = 28;     // margen: lugar para la flecha residual
  const ancho = (W - margen - sep * (G - 1)) / G;
  const H = 300, ys = [62, 167, 272], yNombre = 20;
  const maxCon = conexiones.map((M) => maxAbs(M.flat()));
  const escalas = [0, 1, 2].map((k) => (culpa ? maxAbs(copias.flatMap((c) => c.filas[k])) : 1.5));
  let svg = `<svg class="neuronas" viewBox="0 0 ${W} ${H}">
    <defs><marker id="punta" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M0,0 L10,5 L0,10 z" fill="#8a88a8"/></marker></defs>`;
  copias.forEach((cp, g) => {
    const x0 = margen + g * (ancho + sep);
    const xs = cp.filas.map((f) => f.map((_, i) => x0 + (ancho * (i + 0.5)) / f.length));
    svg += `<g opacity="${cp.activa ? 1 : 0.25}">`;
    // Conexión residual: lo que entra baja por el costado y se suma a lo que calcularon las neuronas.
    const xr = x0 - 16, ym = (ys[1] + ys[2]) / 2;
    svg += `<path d="M${x0 - 2},${ys[0]} H${xr} V${ys[2]} H${x0 - 6}" fill="none" stroke="#8a88a8" stroke-width="2" marker-end="url(#punta)"/>
      <circle cx="${xr}" cy="${ym}" r="9" fill="#fff" stroke="#8a88a8" stroke-width="2"/>
      <text x="${xr}" y="${ym + 5}" text-anchor="middle" font-size="15" font-weight="700" fill="#4e4b7c">+</text>`;
    if (cp.activa) {
      conexiones.forEach((M, c) => M.forEach((fila, i) => fila.forEach((w, j) => {
        if (!Number.isFinite(w) || w === 0) return;
        const neurona = c === 0 ? j : i;                       // la neurona que toca este cable
        const fuerza = Math.abs(w) / maxCon[c];
        const apagado = cp.apagadas[neurona] ? 0.12 : 1;
        let op = (0.06 + 0.6 * fuerza) * apagado;
        if (foco && foco[0] === g) op = foco[1] === c + 1 && foco[2] === j ? 0.35 + 0.65 * fuerza : 0.03;
        svg += `<line x1="${xs[c][i]}" y1="${ys[c]}" x2="${xs[c + 1][j]}" y2="${ys[c + 1]}"
          stroke="${w >= 0 ? '#7964ce' : '#ed1c24'}" stroke-opacity="${op.toFixed(2)}"
          stroke-width="${(0.4 + 2.6 * fuerza).toFixed(1)}"/>`;
      })));
    }
    cp.filas.forEach((f, k) => {
      const r = Math.min(grande ? 27 : 17, ancho / f.length / 2.4);
      f.forEach((v, i) => {
        const x = xs[k][i], y = ys[k];
        const fondo = (k === 1 && cp.apagadas[i]) || (culpa && v === 0) ? '#e4e3ef' : color(v, escalas[k]);
        const titulo = `<title>${num(v, 4)}</title>`;
        const clickeable = !culpa && k > 0;
        const enFoco = foco && foco[0] === g && foco[1] === k && foco[2] === i;
        const borde = enFoco ? 'stroke="#7964ce" stroke-width="4"' : 'stroke="#28274a" stroke-width="1.3"';
        if (clickeable) svg += `<g class="clickeable" data-foco="red:${g}:${k}:${i}">`;
        svg += k === 1
          ? `<circle cx="${x}" cy="${y}" r="${r}" fill="${fondo}" ${borde}>${titulo}</circle>`
          : `<rect x="${x - r}" y="${y - r * 0.8}" width="${2 * r}" height="${1.6 * r}" rx="5" fill="${fondo}" ${borde}>${titulo}</rect>`;
        if (r >= 12) {
          svg += `<text x="${x}" y="${y + 4}" text-anchor="middle" font-size="${grande ? 15 : 10}" font-weight="700" fill="#28274a" pointer-events="none">${culpa ? fmtCulpa(v) : num(v, 2)}</text>`;
        }
        if (clickeable) svg += '</g>';
      });
    });
    svg += `<text x="${x0 + ancho / 2}" y="${yNombre}" text-anchor="middle" font-size="16" font-weight="700" fill="#28274a">${cp.palabra}</text></g>`;
  });
  svg += '</svg>';
  if (!foco || !ajustes) return svg;

  // La cuenta del número clickeado.
  const [g, k, j] = foco;
  const cp = copias[g];
  const col = (M) => M.map((fila) => fila[j]);
  if (k === 1) {
    return svg + cuenta(cp.filas[0], col(conexiones[0]), {
      ajuste: ajustes[0][j],
      antes: `<span class="que-cuenta">neurona ${j + 1} de «${cp.palabra}»:</span> `,
      despues: (z) => (z > 0 ? '' : ' → <b>apagada: 0</b>'),
    });
  }
  return svg + cuenta(cp.filas[1], col(conexiones[1]), {
    ajuste: ajustes[1][j],
    base: cp.filas[0][j],
    antes: `<span class="que-cuenta">sale ${j + 1} de «${cp.palabra}» = entra + neuronas:</span> `,
  });
}

// Las palabras más probables, asegurando que estén la elegida y la correcta: [[índice, prob], …]
function elegidas(probs, cuantas, elegida = null, correcta = null) {
  const orden = probs.map((p, j) => [j, Number.isFinite(p) ? p : 0]).sort((a, b) => b[1] - a[1]).slice(0, cuantas);
  if (elegida !== null && !orden.some(([j]) => j === elegida)) orden[cuantas - 1] = [elegida, probs[elegida]];
  if (correcta !== null && !orden.some(([j]) => j === correcta)) orden[cuantas - 1] = [correcta, probs[correcta]];
  return orden;
}

function barras(probs, cuantas, elegida = null, correcta = null) {
  const orden = elegidas(probs, cuantas, elegida, correcta);
  return `<div class="candidatas" style="width:100%;max-width:460px">${orden.map(([j, p]) => `
    <div class="candidata${j === elegida ? ' elegida' : ''}${j === correcta ? ' correcta' : ''}">
      <span class="nombre">${estado.vocab[j]}</span>
      <span class="riel"><span class="relleno" style="width:${Math.round((Number.isFinite(p) ? p : 0) * 100)}%"></span></span>
      <span class="porc">${pct(p)}</span>
    </div>`).join('')}</div>`;
}

// ---------------------------------------------------------------- configuración (izquierda)
function dibujarConfiguracion() {
  $('titulo-izq').textContent = 'Configuración';
  const { config } = estado;
  // Si el panel ya existe, solo actualizamos lo que cambia en vivo (no rompemos lo que se está tocando).
  if ($('config')) { actualizarResumenModelo(); return; }

  const opciones = (lista, actual) => lista.map(([v, t]) => `<option value="${v}"${String(v) === String(actual) ? ' selected' : ''}>${t}</option>`).join('');
  $('izq').innerHTML = `
    <div id="config" class="config">
      <section class="grupo">
        <h3>⏱ Automático</h3>
        <label>Máximo de epochs
          <select id="c-max">${opciones([[50, '50'], [100, '100'], [200, '200'], [500, '500'], [0, 'sin límite']], config.maxEpochs)}</select></label>
        <label>Parar si el loss baja de
          <select id="c-obj">${opciones([[0.5, '0,5'], [0.1, '0,1'], [0.05, '0,05'], [0.01, '0,01'], [0, 'nunca']], config.lossObjetivo)}</select></label>
        <label>Velocidad
          <select id="c-vel">${opciones(VELOCIDADES.map((v, i) => [i, v.nombre]), config.velocidad)}</select></label>
      </section>

      <section class="grupo">
        <h3>🎛 Hiperparámetros <small>en vivo</small></h3>
        <label>Learning rate <b id="c-tasa-v">${config.tasa}</b>
          <input id="c-tasa" type="range" min="0" max="${TASAS.length - 1}" step="1" value="${indiceTasa(config.tasa)}"></label>
        <label class="fila">Tope (gradient clipping)
          <input id="c-tope" type="checkbox"${config.tope ? ' checked' : ''}></label>
        <label>Batch size <b>1</b> <small>(un ejemplo por ajuste)</small></label>
      </section>

      <section class="grupo">
        <h3>🧠 Modelo <small>requiere modelo nuevo</small></h3>
        <label>Embedding
          <select id="c-emb">${opciones([[4, '4 números'], [8, '8 números']], config.tamanos.embedding)}</select></label>
        <label>Neuronas ocultas
          <select id="c-ocu">${opciones([[8, '8'], [16, '16']], config.tamanos.ocultas)}</select></label>
        <label>Contexto
          <select id="c-ctx">${opciones([[4, '4 palabras'], [6, '6 palabras']], config.tamanos.contexto)}</select></label>
        <label>Semilla
          <select id="c-sem">${opciones([['probada', 'probada (siempre igual)'], ['azar', 'al azar']], config.semilla)}</select></label>
      </section>

      <section class="grupo">
        <h3>📚 Datos <small>requiere modelo nuevo</small></h3>
        <label>Corpus
          <select id="c-cor">${opciones(estado.corpus.map((c) => [c.nombre, `${c.nombre} (${c.frases} frases)`]), config.corpus)}</select></label>
        <button id="c-editar" class="boton suave chico">Ver / editar corpus</button>
        <div id="editor"></div>
      </section>

      <div id="resumen-modelo" class="resumen"></div>
    </div>`;

  const cambiar = (clave, valor, enVivo = false) => {
    if (clave.startsWith('tamanos.')) config.tamanos[clave.split('.')[1]] = valor;
    else config[clave] = valor;
    if (!enVivo) actualizarResumenModelo();
  };
  $('c-max').onchange = (e) => cambiar('maxEpochs', Number(e.target.value), true);
  $('c-obj').onchange = (e) => cambiar('lossObjetivo', Number(e.target.value), true);
  $('c-vel').onchange = (e) => cambiar('velocidad', Number(e.target.value), true);
  $('c-tasa').oninput = (e) => { cambiar('tasa', TASAS[e.target.value], true); $('c-tasa-v').textContent = config.tasa; };
  $('c-tope').onchange = (e) => cambiar('tope', e.target.checked, true);
  $('c-emb').onchange = (e) => cambiar('tamanos.embedding', Number(e.target.value));
  $('c-ocu').onchange = (e) => cambiar('tamanos.ocultas', Number(e.target.value));
  $('c-ctx').onchange = (e) => cambiar('tamanos.contexto', Number(e.target.value));
  $('c-sem').onchange = (e) => cambiar('semilla', e.target.value);
  $('c-cor').onchange = async (e) => { cambiar('corpus', e.target.value); if (estado.editando) await abrirEditor(); };
  $('c-editar').onclick = () => (estado.editando ? cerrarEditor() : abrirEditor());
  actualizarResumenModelo();
  if (estado.editando) abrirEditor();
}

const TASAS = [0.01, 0.05, 0.1, 0.2, 0.5, 1, 2, 5];
const indiceTasa = (t) => Math.max(0, TASAS.indexOf(t));

// Resumen: cuántas perillas tiene el modelo actual y cuántas tendría con la configuración elegida.
function actualizarResumenModelo() {
  const el = $('resumen-modelo');
  if (!el) return;
  const { config, red } = estado;
  const actual = red.tamanos;
  const mismoTamano = ['contexto', 'embedding', 'ocultas'].every((k) => actual[k] === config.tamanos[k]);
  const corpusActual = estado.corpusDelModelo ?? config.corpus;
  const pendiente = !mismoTamano || corpusActual !== config.corpus;
  el.innerHTML = `
    <div><b>${red.perillas.length}</b> perillas · <b>${estado.ejemplos.length}</b> ejemplos · <b>${estado.vocab.length}</b> palabras</div>
    ${pendiente ? `<div class="pendiente">Hay cambios de modelo o datos sin aplicar.
      <button id="c-aplicar" class="boton chico">Crear modelo nuevo</button></div>` : ''}`;
  if (pendiente) $('c-aplicar').onclick = () => modeloNuevo();
}

async function abrirEditor() {
  estado.editando = true;
  const texto = await (await fetch(`/api/corpus/${estado.config.corpus}?crudo`)).text();
  $('editor').innerHTML = `
    <textarea id="c-texto" class="entrada editor-corpus" spellcheck="false"></textarea>
    <div class="fila-botones">
      <button id="c-guardar" class="boton chico">Guardar</button>
      <span id="c-estado" class="nota"></span>
    </div>
    <p class="nota">Una frase por línea, palabras separadas por espacios. Las líneas con # son comentarios.</p>`;
  $('c-texto').value = texto;
  $('c-editar').textContent = 'Cerrar editor';
  $('c-guardar').onclick = async () => {
    const r = await fetch(`/api/corpus/${estado.config.corpus}`, { method: 'PUT', body: $('c-texto').value });
    const datos = await r.json();
    $('c-estado').textContent = r.ok ? `Guardado: ${datos.frases} frases. Creá un modelo nuevo para usarlo.` : `No se pudo guardar: ${datos.error}`;
    estado.corpus = await (await fetch('/api/corpus/')).json();
    estado.corpusDelModelo = '(editado)';
    actualizarResumenModelo();
  };
}

function cerrarEditor() {
  estado.editando = false;
  $('editor').innerHTML = '';
  $('c-editar').textContent = 'Ver / editar corpus';
}

// ---------------------------------------------------------------- resultados (derecha)
function dibujarResultadoEntrenamiento() {
  $('titulo-der').textContent = 'Resultado del entrenamiento';
  const ultimo = estado.historia.at(-1);
  const a = estado.acum;
  const enCurso = a.n ? `${a.n}/${estado.ejemplos.length}` : '';
  const tarjeta = (termino, explicacion, valor) => `
    <div class="dato"><div class="etiqueta"><b>${termino}</b> · ${explicacion}</div><div class="numero">${valor}</div></div>`;
  $('der').innerHTML = `
    <div class="datos-fila">
      ${tarjeta('epoch', 'vueltas completas', `${estado.epoch}${enCurso ? `<small> + ${enCurso}</small>` : ''}`)}
      ${tarjeta('loss', 'error', ultimo ? num(ultimo.loss, 2) : '–')}
      ${tarjeta('perplexity', 'entre cuántas duda', ultimo ? num(ultimo.ppl, 1) : '–')}
      ${tarjeta('accuracy', 'aciertos', ultimo ? pct(ultimo.acc) : '–')}
    </div>
    <p class="nota">Loss por epoch:</p>
    <canvas id="curva" class="curva"></canvas>
    <p class="nota">El modelo ahora habla así:</p>
    <div class="habla">${estado.muestra}</div>
    <p class="nota">Log de entrenamiento · step ${estado.step} · ${estado.tokensVistos} tokens vistos</p>
    <pre id="log" class="log">${estado.log.slice(-40).join('\n') || 'Todavía no terminó ningún epoch.'}</pre>`;
  $('log').scrollTop = $('log').scrollHeight;
  dibujarCurva();
}

function dibujarCurva() {
  const c = $('curva');
  const W = (c.width = c.clientWidth * devicePixelRatio);
  const H = (c.height = c.clientHeight * devicePixelRatio);
  const g = c.getContext('2d');
  const e = estado.historia.map((f) => f.loss).filter(Number.isFinite);
  if (e.length < 2) {
    g.fillStyle = '#8a88a8';
    g.font = `${14 * devicePixelRatio}px Segoe UI, sans-serif`;
    g.fillText('Completá dos epochs para ver la curva', 14 * devicePixelRatio, H / 2);
    return;
  }
  const max = Math.max(...e), pad = 12 * devicePixelRatio;
  g.strokeStyle = '#7964ce';
  g.lineWidth = 3 * devicePixelRatio;
  g.lineJoin = 'round';
  g.beginPath();
  e.forEach((v, i) => {
    const x = pad + (i / (e.length - 1)) * (W - 2 * pad);
    const y = H - pad - (v / max) * (H - 2 * pad);
    i ? g.lineTo(x, y) : g.moveTo(x, y);
  });
  g.stroke();
}

// ---------------------------------------------------------------- modo uso (paneles ocultos por ahora)
function dibujarEntrada() {
  $('titulo-izq').textContent = 'Input de texto';
  if ($('entrada')) return;
  $('izq').innerHTML = `
    <textarea id="entrada" class="entrada" spellcheck="false"></textarea>
    <button id="borrar" class="boton suave">Borrar respuesta</button>
    <p class="nota">Palabras que conoce el modelo:</p>
    <div class="vocabulario">${estado.vocab.join(' · ')}</div>`;
  $('entrada').value = estado.entrada;
  $('entrada').oninput = (e) => {
    estado.entrada = e.target.value;
    Object.assign(estado, { respuesta: [], probs: null, elegida: null, gen: null });
    dibujarChat();
  };
  $('borrar').onclick = () => {
    detener();
    Object.assign(estado, { respuesta: [], probs: null, elegida: null, gen: null, traza: {}, etapa: null });
    dibujar();
  };
}

function dibujarChat() {
  $('titulo-der').textContent = 'Resultado del chat';
  $('der').innerHTML = `
    <div class="chat"><span class="previo">${estado.entrada}</span> <span class="nuevo">${estado.respuesta.join(' ')}</span></div>
    ${estado.probs ? `<p class="nota">¿Qué palabra sigue?</p>${barras(estado.probs, 5, estado.elegida)}` : ''}`;
}

iniciar();

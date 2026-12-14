// Interfaz del mini-GPT: dos modos (entrenamiento y uso) sobre el MISMO modelo.
// Todo es libre: se puede usar el modelo sin entrenar, entrenar un poco, usar, entrenar más…
import { tokenizar, prepararCorpus, crearModelo, entrenarPaso, probabilidades, elegir, generar } from './modelo.js';

const $ = (id) => document.getElementById(id);

const estado = {
  modo: 'entrenar',      // 'entrenar' | 'usar'
  frases: [],
  corpus: null,          // { tokens, vocab, pares }
  modelo: null,
  // entrenamiento
  paso: 0,               // índice del próximo par a leer
  repeticiones: 0,
  ultimo: null,          // { fila, columna } de la última celda tocada
  // uso
  entrada: 'yo tener hambre . yo buscar',
  respuesta: [],
  candidatas: [],        // [{ palabra, p, elegida }]
  filaActiva: null,
  // automático
  reloj: null,
};

// ---------------------------------------------------------------- arranque
async function iniciar() {
  const res = await fetch('/api/corpus/cavernicola');
  estado.frases = await res.json();
  estado.corpus = prepararCorpus(estado.frases);
  modeloNuevo();

  $('modo-entrenar').onclick = () => cambiarModo('entrenar');
  $('modo-usar').onclick = () => cambiarModo('usar');
  $('reiniciar').onclick = modeloNuevo;
  $('paso').onclick = () => { detener(); darPaso(); };
  $('auto').onclick = () => (estado.reloj ? detener() : arrancar());
  $('velocidad').oninput = () => { if (estado.reloj) { detener(); arrancar(); } };
}

function modeloNuevo() {
  detener();
  estado.modelo = crearModelo(estado.corpus.vocab);
  estado.paso = 0;
  estado.repeticiones = 0;
  estado.ultimo = null;
  limpiarRespuesta();
  explicar('Modelo recién nacido: todas sus perillas están en cero.');
  dibujar();
}

function cambiarModo(modo) {
  detener();
  estado.modo = modo;
  estado.ultimo = null;
  estado.filaActiva = null;
  $('izq').innerHTML = '';   // la columna izquierda cambia de contenido
  $('modo-entrenar').classList.toggle('activo', modo === 'entrenar');
  $('modo-usar').classList.toggle('activo', modo === 'usar');
  explicar(modo === 'entrenar'
    ? 'Entrenar: el modelo lee pares de palabras y ajusta sus perillas.'
    : 'Usar: el modelo ya no cambia, solo lee sus perillas para elegir.');
  dibujar();
}

// ---------------------------------------------------------------- pasos
function darPaso() {
  if (estado.modo === 'entrenar') pasoEntrenar();
  else pasoUsar();
}

function pasoEntrenar() {
  const { pares } = estado.corpus;
  const [a, b] = pares[estado.paso];
  estado.ultimo = entrenarPaso(estado.modelo, a, b);
  estado.repeticiones += 1;
  estado.paso = (estado.paso + 1) % pares.length;
  explicar(`Leí «${a} → ${b}»: esa perilla sube +1.`);
  dibujar();
}

function pasoUsar() {
  const { vocab } = estado.modelo;
  const contexto = tokenizar(estado.entrada).concat(estado.respuesta);
  let ultima = contexto[contexto.length - 1];

  if (!ultima) { explicar('Escribí algo para empezar.'); return; }
  let aviso = '';
  if (!vocab.includes(ultima)) {
    aviso = `No conozco «${ultima}», así que adivino a ciegas. `;
  }

  const probs = probabilidades(estado.modelo, ultima);
  const j = elegir(probs);
  const elegida = vocab[j];

  estado.filaActiva = vocab.indexOf(ultima);
  estado.ultimo = estado.filaActiva >= 0 ? { fila: estado.filaActiva, columna: j } : null;
  estado.candidatas = vocab
    .map((palabra, k) => ({ palabra, p: probs[k], elegida: k === j }))
    .sort((x, y) => y.p - x.p)
    .slice(0, 5);
  if (!estado.candidatas.some((c) => c.elegida)) {
    estado.candidatas[4] = { palabra: elegida, p: probs[j], elegida: true };
  }
  estado.respuesta.push(elegida);

  explicar(`${aviso}Miro la fila de «${ultima}», tiro el dado… y sale «${elegida}».`);
  // En automático, cortamos al terminar la frase.
  if (estado.reloj && (elegida === '.' || estado.respuesta.length >= 15)) detener();
  dibujar();
}

function limpiarRespuesta() {
  estado.respuesta = [];
  estado.candidatas = [];
  estado.filaActiva = null;
}

// ---------------------------------------------------------------- automático
function arrancar() {
  const v = Number($('velocidad').value);              // 1 (lento) … 10 (rápido)
  const ms = estado.modo === 'entrenar' ? 1100 / v ** 1.6 : 1600 / v;
  estado.reloj = setInterval(darPaso, ms);
  $('auto').textContent = '❚❚ Pausa';
  $('auto').classList.add('encendido');
}

function detener() {
  clearInterval(estado.reloj);
  estado.reloj = null;
  $('auto').textContent = '▶ Auto';
  $('auto').classList.remove('encendido');
}

// ---------------------------------------------------------------- dibujo
function explicar(texto) { $('explicacion').textContent = texto; }

function dibujar() {
  dibujarTabla();
  if (estado.modo === 'entrenar') { dibujarDatos(); dibujarResultadoEntrenamiento(); }
  else { dibujarEntrada(); dibujarChat(); }
}

function dibujarTabla() {
  const { vocab, conteos } = estado.modelo;
  const n = vocab.length;
  const max = Math.max(1, ...conteos.flat());
  const t = $('tabla');
  t.style.gridTemplateColumns = `auto repeat(${n}, minmax(18px, 34px))`;

  let html = '<div></div>';
  vocab.forEach((v, j) => {
    const activa = estado.ultimo && estado.ultimo.columna === j;
    html += `<div class="cab col${activa ? ' activa' : ''}${v === '.' ? ' punto' : ''}">${v}</div>`;
  });
  conteos.forEach((fila, i) => {
    const activa = (estado.ultimo && estado.ultimo.fila === i) || estado.filaActiva === i;
    html += `<div class="cab fila${activa ? ' activa' : ''}${vocab[i] === '.' ? ' punto' : ''}">${vocab[i]}</div>`;
    fila.forEach((c, j) => {
      const toque = estado.ultimo && estado.ultimo.fila === i && estado.ultimo.columna === j;
      const enFila = estado.modo === 'usar' && estado.filaActiva === i;
      const fondo = c ? `rgba(121, 100, 206, ${0.2 + 0.8 * (c / max)})` : '';
      html += `<div class="celda${toque ? ' toque' : ''}${enFila ? ' fila-activa' : ''}"`
        + ` style="${fondo ? `background:${fondo}` : ''}" title="${vocab[i]} → ${vocab[j]}: ${c}">${c || ''}</div>`;
    });
  });
  t.innerHTML = html;
}

function dibujarDatos() {
  $('titulo-izq').textContent = 'Datos';
  // marcar el par que se acaba de leer
  const leido = estado.repeticiones ? (estado.paso - 1 + estado.corpus.pares.length) % estado.corpus.pares.length : -1;
  let k = 0;
  $('izq').innerHTML = estado.frases.map((frase) => {
    const palabras = tokenizar(frase).map((p) => {
      const marcar = leido >= 0 && (k === leido || k === leido + 1);
      k += 1;
      return `<span class="palabra${marcar ? ' leyendo' : ''}">${p}</span>`;
    });
    return `<div class="frase">${palabras.join(' ')}</div>`;
  }).join('');
}

function dibujarResultadoEntrenamiento() {
  $('titulo-der').textContent = 'Resultado del entrenamiento';
  const vueltas = Math.floor(estado.repeticiones / estado.corpus.pares.length);
  // En automático rápido no regeneramos la frase en cada paso para que se pueda leer.
  if (!estado.reloj || estado.repeticiones % 8 === 0 || !estado.muestra) {
    estado.muestra = generar(estado.modelo, 'yo', 8);
  }
  $('der').innerHTML = `
    <div class="dato"><div class="etiqueta">Pares leídos</div><div class="numero">${estado.repeticiones}</div></div>
    <div class="dato"><div class="etiqueta">Vueltas al corpus</div><div class="numero">${vueltas}</div></div>
    <p class="nota">El modelo ahora habla así:</p>
    <div class="habla">${estado.muestra}</div>`;
}

function dibujarEntrada() {
  $('titulo-izq').textContent = 'Input de texto';
  if (!$('entrada')) {
    $('izq').innerHTML = `
      <textarea id="entrada" class="entrada" spellcheck="false"></textarea>
      <button id="borrar" class="boton suave">Borrar respuesta</button>
      <p class="nota">Palabras que conoce el modelo:</p>
      <div class="vocabulario">${estado.modelo.vocab.join(' · ')}</div>`;
    $('entrada').value = estado.entrada;
    $('entrada').oninput = (e) => { estado.entrada = e.target.value; limpiarRespuesta(); dibujar(); };
    $('borrar').onclick = () => { detener(); limpiarRespuesta(); dibujar(); };
  }
}

function dibujarChat() {
  $('titulo-der').textContent = 'Resultado del chat';
  const barras = estado.candidatas.map((c) => `
    <div class="candidata${c.elegida ? ' elegida' : ''}">
      <span class="nombre">${c.palabra}</span>
      <span class="riel"><span class="relleno" style="width:${Math.round(c.p * 100)}%"></span></span>
      <span class="porc">${Math.round(c.p * 100)}%</span>
    </div>`).join('');
  $('der').innerHTML = `
    <div class="chat"><span class="previo">${estado.entrada}</span> <span class="nuevo">${estado.respuesta.join(' ')}</span></div>
    ${barras ? `<p class="nota">¿Qué palabra sigue?</p><div class="candidatas">${barras}</div>` : ''}`;
}

iniciar();

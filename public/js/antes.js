// «Antes del modelo»: lo que hace falta antes de la máquina, con los datos REALES del mini-GPT.
//   1 · Tokenización: el corpus → el vocabulario (cada palabra distinta y cuántas veces aparece) → los
//       casilleros (cada palabra, su número). Una frase del corpus se convierte en números.
//   2 · Embedding: cada casillero tiene su vector (su columna de perillas) → la matriz de embedding.
//       Son los mismos números con los que arranca el modelo recién nacido de la página principal
//       (misma semilla), así que al principio son al azar.
// Cada escena se ve terminada desde el principio; «▶ Reproducir» la arma de nuevo, rápido y una vez.
import { tokenizar, crearRed, TAMANOS } from './red.js';

const SEMILLA_SEGURA = 5003;            // la misma que usa la página principal («semilla probada»)
const $ = (id) => document.getElementById(id);
const espera = (ms) => new Promise((r) => setTimeout(r, ms));
const num = (v) => v.toFixed(2);
// Violeta si es positivo, rojo si es negativo; más fuerte cuanto más grande (como en la máquina).
const color = (v, escala = 1.2) => {
  const a = Math.min(1, Math.abs(v) / escala) * 0.85 + 0.08;
  return v >= 0 ? `rgba(121,100,206,${a.toFixed(2)})` : `rgba(237,28,36,${a.toFixed(2)})`;
};

const est = { frases: [], tokens: [], vocab: [], cuenta: {}, red: null, d: TAMANOS.embedding, frase: [] };
const corrida = { tok: 0, emb: 0 };     // para cortar una animación si se vuelve a reproducir

async function cargar() {
  const lista = await (await fetch('/api/corpus/')).json();
  $('corpus').innerHTML = lista.map((c) => `<option value="${c.nombre}">${c.nombre} (${c.frases} frases)</option>`).join('');
  $('corpus').value = lista.some((c) => c.nombre === 'cavernicola') ? 'cavernicola' : lista[0]?.nombre;
  $('corpus').onchange = preparar;
  $('dim').onchange = preparar;
  document.querySelectorAll('[data-play]').forEach((b) => { b.onclick = () => (b.dataset.play === 'tok' ? animarTok() : animarEmb()); });
  await preparar();
}

async function preparar() {
  corrida.tok++; corrida.emb++;
  est.frases = await (await fetch(`/api/corpus/${$('corpus').value}`)).json();
  est.tokens = est.frases.flatMap(tokenizar);
  est.vocab = [...new Set(est.tokens)];                  // el orden de aparición = el número del casillero
  est.cuenta = {};
  est.tokens.forEach((w) => { est.cuenta[w] = (est.cuenta[w] || 0) + 1; });
  est.d = Number($('dim').value);
  est.red = crearRed(est.vocab, SEMILLA_SEGURA, { ...TAMANOS, embedding: est.d });
  est.frase = tokenizar(est.frases[0] || '');
  dibujarTok();
  dibujarEmb();
}

// ------------------------------------------------------------------ 1 · Tokenización
const activo = (escena, paso) => document.querySelectorAll(`#escena-${escena} .panel-a`).forEach((p) => p.classList.toggle('activo', Number(p.dataset.paso) === paso));

function lineasCorpus() {
  let k = 0;
  return est.frases.map((f) => `<div class="linea">${tokenizar(f).map((w) => `<span data-k="${k++}">${w}</span>`).join(' ')}</div>`).join('');
}
const filaVocab = (w, n) => `<div class="voc" data-w="${w}"><span>${w}</span><b>×${n}</b></div>`;
const casillero = (i, w, extra = '') => `<div class="cas${extra}" data-i="${i}"><small>${i}</small><span>${w ?? ''}</span></div>`;
const fraseHtml = (numeros) => `<div class="frase-fila">${est.frase.map((w) => `<span class="chip">${numeros ? est.vocab.indexOf(w) : w}</span>`).join('')}</div>`;

function dibujarTok() {
  activo('tok', -1);
  $('tok-corpus').innerHTML = lineasCorpus();
  const orden = [...est.vocab].sort((a, b) => est.cuenta[b] - est.cuenta[a]);
  $('tok-vocab').innerHTML = orden.map((w) => filaVocab(w, est.cuenta[w])).join('');
  $('tok-cas').innerHTML = est.vocab.map((w, i) => casillero(i, w, est.frase.includes(w) ? ' marcado' : '')).join('');
  $('tok-frase').innerHTML = `<small>«${est.frase.join(' ')}» →</small>${fraseHtml(true)}`;
}

async function animarTok() {
  const yo = ++corrida.tok, sigue = () => yo === corrida.tok;
  // 1) el corpus: las frases aparecen
  activo('tok', 0);
  $('tok-vocab').innerHTML = '';
  $('tok-cas').innerHTML = est.vocab.map((_, i) => casillero(i, null)).join('');
  $('tok-frase').innerHTML = '';
  $('tok-corpus').innerHTML = lineasCorpus();
  const lineas = [...$('tok-corpus').children];
  lineas.forEach((l) => l.classList.add('oculta'));
  for (const l of lineas) { if (!sigue()) return; l.classList.remove('oculta'); await espera(Math.min(120, 1200 / lineas.length)); }
  await espera(300);
  // 2) el vocabulario: se recorre palabra por palabra; la nueva entra, la repetida suma
  activo('tok', 1);
  const vistos = {}, paso = Math.max(20, Math.min(160, 5000 / est.tokens.length));
  for (let k = 0; k < est.tokens.length; k++) {
    if (!sigue()) return;
    const w = est.tokens[k];
    $('tok-corpus').querySelector('.leyendo')?.classList.remove('leyendo');
    const span = $('tok-corpus').querySelector(`[data-k="${k}"]`);
    span.classList.add('leyendo', 'leido');
    vistos[w] = (vistos[w] || 0) + 1;
    let fila = $('tok-vocab').querySelector(`[data-w="${CSS.escape(w)}"]`);
    if (!fila) { $('tok-vocab').insertAdjacentHTML('beforeend', filaVocab(w, 1)); fila = $('tok-vocab').lastElementChild; fila.classList.add('nueva'); }
    else { fila.querySelector('b').textContent = `×${vistos[w]}`; fila.classList.remove('suma'); void fila.offsetWidth; fila.classList.add('suma'); }
    await espera(paso);
  }
  $('tok-corpus').querySelector('.leyendo')?.classList.remove('leyendo');
  await espera(400);
  // 3) los casilleros: cada palabra cae en el suyo, en el orden en que apareció
  activo('tok', 2);
  for (let i = 0; i < est.vocab.length; i++) {
    if (!sigue()) return;
    const cas = $('tok-cas').querySelector(`[data-i="${i}"]`);
    cas.querySelector('span').textContent = est.vocab[i];
    cas.classList.add('cae');
    $('tok-vocab').querySelector(`[data-w="${CSS.escape(est.vocab[i])}"]`)?.classList.add('usada');
    await espera(Math.min(140, 2400 / est.vocab.length));
  }
  await espera(400);
  // …y una frase se convierte en números
  $('tok-frase').innerHTML = `<small>«${est.frase.join(' ')}» →</small>${fraseHtml(false)}`;
  const chips = [...$('tok-frase').querySelectorAll('.chip')];
  for (let j = 0; j < chips.length; j++) {
    if (!sigue()) return;
    const i = est.vocab.indexOf(est.frase[j]);
    $('tok-cas').querySelector(`[data-i="${i}"]`).classList.add('marcado');
    await espera(350);
    chips[j].textContent = i; chips[j].classList.add('numero');
  }
}

// ------------------------------------------------------------------ 2 · Embedding
const vectorDe = (i) => est.red.p.palabras[i].map((v) => v.dato);

function verVector(i, { animar = false } = {}) {
  const v = vectorDe(i);
  $('emb-sub').innerHTML = `«${est.vocab[i]}» · casillero ${i} → ${est.d} números`;
  $('emb-vec').innerHTML = v.map((x, r) => `<div class="celda-v${animar ? ' entra' : ''}" style="background:${color(x)};animation-delay:${animar ? r * 50 : 0}ms"><small>${r + 1}</small><b>${num(x)}</b></div>`).join('');
  $('emb-cas').querySelectorAll('.cas').forEach((c) => c.classList.toggle('sel', Number(c.dataset.i) === i));
  $('emb-mat').querySelectorAll('.col').forEach((c) => c.classList.toggle('sel', Number(c.dataset.i) === i));
}

function columna(i, llena) {
  const v = vectorDe(i);
  return `<div class="col" data-i="${i}" title="«${est.vocab[i]}»"><small>${i}</small>${v.map((x) => `<i style="${llena ? `background:${color(x)}` : ''}"></i>`).join('')}</div>`;
}

function dibujarEmb() {
  activo('emb', -1);
  const V = est.vocab.length;
  $('emb-cas').innerHTML = est.vocab.map((w, i) => casillero(i, w)).join('');
  $('emb-mat-sub').textContent = `${V} casilleros × ${est.d} números = ${V * est.d} perillas · una columna por palabra`;
  $('emb-mat').innerHTML = est.vocab.map((_, i) => columna(i, true)).join('');
  $('emb-cierre').classList.add('visible');
  $('emb-cas').onclick = (e) => { const c = e.target.closest('.cas'); if (c) { corrida.emb++; verVector(Number(c.dataset.i), { animar: true }); } };
  $('emb-mat').onclick = (e) => { const c = e.target.closest('.col'); if (c) { corrida.emb++; verVector(Number(c.dataset.i), { animar: true }); } };
  verVector(est.vocab.indexOf(est.frase[0]) >= 0 ? est.vocab.indexOf(est.frase[0]) : 0);
}

async function animarEmb() {
  const yo = ++corrida.emb, sigue = () => yo === corrida.emb;
  $('emb-mat').innerHTML = est.vocab.map((_, i) => columna(i, false)).join('');
  $('emb-cierre').classList.remove('visible');
  $('emb-vec').innerHTML = '';
  // primero las palabras de la frase, despacio; después el resto, rápido
  const primero = [...new Set(est.frase)].map((w) => est.vocab.indexOf(w)).filter((i) => i >= 0);
  const orden = [...primero, ...est.vocab.map((_, i) => i).filter((i) => !primero.includes(i))];
  for (let n = 0; n < orden.length; n++) {
    if (!sigue()) return;
    const i = orden[n], lento = n < primero.length;
    activo('emb', 0);
    verVector(i, { animar: true });
    await espera(lento ? 500 : 60);
    activo('emb', 1);
    await espera(lento ? 600 : 90);
    if (!sigue()) return;
    activo('emb', 2);
    const col = $('emb-mat').querySelector(`.col[data-i="${i}"]`);
    vectorDe(i).forEach((x, r) => { const c = col.children[r + 1]; c.style.background = color(x); c.classList.add('cae'); });
    await espera(lento ? 600 : 70);
  }
  activo('emb', -1);
  $('emb-cierre').classList.add('visible');
}

cargar();

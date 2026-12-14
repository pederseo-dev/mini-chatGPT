// Modelo nivel 1: la TABLA (bigramas).
// Sus "perillas" son una tabla de conteos: cuántas veces vino la palabra B después de la A.
// Entrenar = leer un par (A → B) y sumar +1.  Usar = mirar la fila de A y tirar un dado.

export function tokenizar(texto) {
  return texto.trim().toLowerCase().split(/\s+/).filter(Boolean);
}

// Todo el corpus como una sola fila de palabras, y la lista de pares (A → B) para entrenar.
export function prepararCorpus(frases) {
  const tokens = frases.flatMap(tokenizar);
  const vocab = [...new Set(tokens)];
  const pares = [];
  for (let i = 0; i < tokens.length - 1; i++) pares.push([tokens[i], tokens[i + 1]]);
  return { tokens, vocab, pares };
}

export function crearModelo(vocab) {
  return {
    vocab,
    conteos: vocab.map(() => vocab.map(() => 0)),
  };
}

export function entrenarPaso(modelo, a, b) {
  const i = modelo.vocab.indexOf(a);
  const j = modelo.vocab.indexOf(b);
  modelo.conteos[i][j] += 1;
  return { fila: i, columna: j };
}

// Probabilidad de cada palabra siguiente. Si la fila está vacía (modelo sin entrenar
// o palabra nunca vista), todas valen lo mismo: el modelo "adivina a ciegas".
export function probabilidades(modelo, palabra) {
  const n = modelo.vocab.length;
  const i = modelo.vocab.indexOf(palabra);
  const fila = i >= 0 ? modelo.conteos[i] : null;
  const total = fila ? fila.reduce((s, c) => s + c, 0) : 0;
  return modelo.vocab.map((_, j) => (total ? fila[j] / total : 1 / n));
}

// Tirar el dado: elige un índice según las probabilidades.
export function elegir(probs, azar = Math.random()) {
  let acumulado = 0;
  for (let j = 0; j < probs.length; j++) {
    acumulado += probs[j];
    if (azar < acumulado) return j;
  }
  return probs.length - 1;
}

export function generar(modelo, inicio, cantidad) {
  const salida = [inicio];
  let palabra = inicio;
  for (let k = 0; k < cantidad; k++) {
    palabra = modelo.vocab[elegir(probabilidades(modelo, palabra))];
    salida.push(palabra);
  }
  return salida.join(' ');
}

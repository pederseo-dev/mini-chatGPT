// Servidor mínimo del mini-GPT: sirve la web (public/) y los corpus (datos/).
// Sin dependencias, solo Node.  Arrancar con:  npm start
const http = require('http');
const fs = require('fs');
const path = require('path');

const PUERTO = process.env.PORT || 3000;
const PUBLICO = path.join(__dirname, 'public');
const DATOS = path.join(__dirname, 'datos');

const TIPOS = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.txt': 'text/plain; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.woff2': 'font/woff2',
};

function enviar(res, estado, tipo, cuerpo) {
  res.writeHead(estado, { 'Content-Type': tipo, 'Cache-Control': 'no-store' });
  res.end(cuerpo);
}

const json = (res, estado, datos) => enviar(res, estado, TIPOS['.json'], JSON.stringify(datos));

// Nombres de corpus válidos: minúsculas, números y guiones (evita rutas raras).
const NOMBRE_VALIDO = /^[a-z0-9-]{1,40}$/;
const archivoDe = (nombre) => path.join(DATOS, nombre + '.txt');

// datos/<nombre>.txt → una frase por línea; las líneas con # son comentarios.
function frasesDe(texto) {
  return texto
    .split(/\r?\n/)
    .map((linea) => linea.trim())
    .filter((linea) => linea && !linea.startsWith('#'));
}

function leerCuerpo(req, limite = 100_000) {
  return new Promise((ok, mal) => {
    let cuerpo = '';
    req.setEncoding('utf8');
    req.on('data', (parte) => {
      cuerpo += parte;
      if (cuerpo.length > limite) { mal(new Error('demasiado grande')); req.destroy(); }
    });
    req.on('end', () => ok(cuerpo));
    req.on('error', mal);
  });
}

async function apiCorpus(req, res, url) {
  const nombre = url.pathname.slice('/api/corpus/'.length);

  // GET /api/corpus/ → lista de corpus disponibles con su tamaño
  if (!nombre) {
    const lista = fs.readdirSync(DATOS)
      .filter((f) => f.endsWith('.txt'))
      .map((f) => {
        const frases = frasesDe(fs.readFileSync(path.join(DATOS, f), 'utf8'));
        return { nombre: f.slice(0, -4), frases: frases.length };
      });
    return json(res, 200, lista);
  }
  if (!NOMBRE_VALIDO.test(nombre)) return json(res, 400, { error: 'nombre inválido' });

  // PUT /api/corpus/<nombre> → guardar el texto (desde el editor de la demo)
  if (req.method === 'PUT') {
    try {
      const texto = await leerCuerpo(req);
      fs.writeFileSync(archivoDe(nombre), texto, 'utf8');
      return json(res, 200, { ok: true, frases: frasesDe(texto).length });
    } catch (e) {
      return json(res, 400, { error: e.message });
    }
  }

  // GET /api/corpus/<nombre>        → ["yo tener hambre .", ...]
  // GET /api/corpus/<nombre>?crudo  → el archivo tal cual (con comentarios), para editarlo
  try {
    const texto = fs.readFileSync(archivoDe(nombre), 'utf8');
    if (url.searchParams.has('crudo')) return enviar(res, 200, TIPOS['.txt'], texto);
    return json(res, 200, frasesDe(texto));
  } catch {
    return json(res, 404, { error: 'corpus no encontrado' });
  }
}

const servidor = http.createServer((req, res) => {
  const url = new URL(req.url, 'http://localhost');

  if (url.pathname.startsWith('/api/corpus/')) return apiCorpus(req, res, url);

  // Archivos estáticos
  let ruta = decodeURIComponent(url.pathname);
  if (ruta.endsWith('/')) ruta += 'index.html';
  const archivo = path.normalize(path.join(PUBLICO, ruta));
  if (!archivo.startsWith(PUBLICO)) return enviar(res, 403, TIPOS['.txt'], 'prohibido');

  fs.readFile(archivo, (err, contenido) => {
    if (err) return enviar(res, 404, TIPOS['.txt'], 'no encontrado');
    enviar(res, 200, TIPOS[path.extname(archivo)] || 'application/octet-stream', contenido);
  });
});

servidor.listen(PUERTO, () => {
  console.log(`mini-GPT listo en http://localhost:${PUERTO}`);
});

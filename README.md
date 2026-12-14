# mini-chatGPT

Demo del **Taller de IA**: un LLM diminuto construido paso a paso, con animaciones,
para mostrar cómo funciona un modelo de lenguaje por dentro.

> 🚧 Etapa actual: **prototipo v1** (mini-transformer con rayos X). Seguimos definiendo ideas.
> Las decisiones y pendientes están en [docs/IDEAS.md](docs/IDEAS.md).

## Cómo se ve

Dos modos sobre el **mismo modelo**, cada uno con tres columnas:

```
Entrenamiento:  [ datos ]  →  [ modelo · rayos X ]  →  [ resultado del entrenamiento ]
Uso:            [ input ]  →  [ modelo · rayos X ]  →  [ resultado del chat ]
```

Todo es libre: se puede usar el modelo sin entrenar, entrenar un poco y volver a usarlo.
En el modelo, **→ Paso** avanza a mano y **▶ Auto** repite solo.

## Estructura

```
mini-chatGPT/
├── docs/IDEAS.md       ← decisiones tomadas y pendientes
├── docs/archivo/       ← la vista de tabla (bigramas), guardada fuera de la web
├── datos/
│   ├── cavernicola.txt         ← corpus mini (10 frases), una frase por línea
│   ├── cavernicola-grande.txt  ← 30 frases
│   └── cavernicola-chat.txt    ← 30 frases + 15 preguntas «P: … ? R: …»
├── public/             ← la web que sirve Node
│   ├── index.html      ← el mini-transformer con rayos X (config y resultados ocultos por ahora)
│   ├── css/estilo.css  ← mismo look que las slides del taller
│   ├── js/red.js       ← el modelo (autograd + transformer de 1 bloque)
│   ├── js/red-app.js   ← la interfaz (paso a paso real con generadores)
│   └── fuentes/        ← (pendiente) fuentes locales para funcionar sin internet
├── server.js           ← servidor Node sin dependencias
└── package.json
```

## Cómo correrlo

Necesita Node 18 o más nuevo. No hace falta `npm install`.

```
npm start
```

Después abrí http://localhost:3000

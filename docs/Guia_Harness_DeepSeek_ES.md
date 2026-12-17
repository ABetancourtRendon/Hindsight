# Guía barata: DeepSeek Harness + GitHub para terminar Hindsight

Actualizada 2026-12-18. El work order completo YA VIVE DENTRO del repositorio
(`WORKORDER.md` y `STATUS.md` en la rama `feat/boat-env`, commit `03802101`).
Ya no pegas instrucciones largas: pegas 5 líneas y el agente lee el resto del repo.

**Por qué esto ahorra dinero** (el costo real de un agente = tokens re-enviados en cada paso):
1. Un prompt largo pegado como tarea se re-factura en CADA turno de la sesión. Si vive en el repo, se lee del disco (gratis para ti) una sola vez.
2. Sesiones cortas por fase: cada corrida arranca con contexto pequeño en vez de una sesión gigante cuya historia completa se re-factura en cada paso.
3. El work order prohíbe pegar logs largos: los guarda en archivos e imprime solo las últimas líneas.
4. Sin subagentes, sin búsqueda web, sin equipos de agentes (cada uno duplica o triplica el gasto).

---

## Paso 1 — Token de GitHub (una sola vez, ya hecho si ya lo creaste)

1. `github.com/settings/personal-access-tokens/new`
2. Nombre `hindsight-harness` · 90 días · "Only select repositories" → `ABetancourtRendon/Hindsight`
3. Permissions → Repository permissions → **Contents** → `Read and write`
4. Generate, copiar, guardar en bloc de notas LOCAL. Nunca en un chat.
5. Opcional al terminar el proyecto: revocar el token viejo que quedó expuesto en chats.

## Paso 2 — Configuración del Harness en modo ahorro

| Ajuste | Valor | Razón |
| --- | --- | --- |
| Modelo | DeepSeek V4.1 Flash 1214 | el barato que elegiste |
| Concha (shell): tiempo de espera | MÁXIMO (ideal 3600 s) | una corrida cortada a medias = dinero tirado |
| Concha (shell): límite de salida | moderado (10–20 mil caracteres) | protege el contexto de logs gigantes |
| Bucle de agente: presupuesto | ~60 por tarea | las fases son cortas; suficiente holgura |
| Subagente | 0 / desactivado | cada subagente = otra sesión completa pagando |
| Búsqueda web | DESACTIVADA | el work order la prohíbe; ahorro directo |
| Revisión de autorización automática | DESACTIVADA | sin interrupciones ni turnos extra |
| Equipos de agentes | DESACTIVADO | multiplica el gasto sin necesidad |
| Solicitudes de cambio y worktrees | DESACTIVADO | no hace falta gh CLI |
| Reutilizar sesión | DESACTIVADO | cada fase arranca limpia y pequeña |
| Tipo de tarea | ÚNICA (one-time), zona UTC-5 Bogotá | una corrida por fase |
| Espacio de trabajo vinculado | una carpeta fija del proyecto | las fases 2–4 reusan el clon (no re-clonar) |

## Paso 3 — El ÚNICO prompt que necesitas (igual para las 4 corridas)

Copia y pega esto como instrucción de cada tarea automatizada:

```
Clone https://github.com/ABetancourtRendon/Hindsight and: git switch feat/boat-env
(if the clone already exists in the workspace: git fetch origin && git pull --ff-only).
Read WORKORDER.md and STATUS.md at the repo root and follow them exactly.
Execute ONLY the first unchecked phase in STATUS.md. Keep replies under 12 lines;
full logs to data/logs/. When done: flip the checkbox in STATUS.md, commit, push,
verify with git ls-remote, print a summary of at most 10 lines, and stop.
For pushes I will provide the token: ask me to run
read -rs GITHUB_TOKEN && export GITHUB_TOKEN
```

El mismo texto sirve para la Fase 1, 2, 3 y 4: el propio `STATUS.md` le dice al agente qué fase toca.

## Paso 4 — Cómo se entra el token (cuando el agente lo pida)

En la terminal escribes: `read -rs GITHUB_TOKEN && export GITHUB_TOKEN` → Enter →
pega el token (no se ve: normal) → Enter. Solo vive en la memoria de esa corrida.

## Paso 5 — Monitorear SIN gastar un solo token

Abre en el navegador:
`https://github.com/ABetancourtRendon/Hindsight/blob/feat/boat-env/STATUS.md`
Las casillas marcadas = progreso real. Nada de preguntarle al chat (cada pregunta cuesta).

## Paso 6 — Reglas si algo se rompe

- Corrida muerta a mitad de fase: crea otra tarea única con el MISMO prompt del Paso 3. El agente ve en STATUS.md qué falta y continúa. Nada se pierde (todo empujado a GitHub).
- Push rechazado: el agente debe parar y reportarte (regla del work order). Nunca aceptes `--force` ni `--amend` ni reescribir historial.
- Si propone cambiar semillas, split, presupuesto CE o criterios "para mejorar un número": recházalo — el work order lo prohíbe.
- Señal de alerta: el agente empezando a leer archivos gigantes o pegando logs enormes → recuérdale la disciplina de costos del work order.

## Las 4 fases (qué hace cada corrida)

| Corrida | Fase | Contenido |
| --- | --- | --- |
| 1 | PHASE 1 | entorno, datos, HF cache, verify PASS 5/5, pytest 112/1 |
| 2 | PHASE 2 | sweep de readout (regla B), decisión eq.7, puerta de diagnóstico |
| 3 | PHASE 3 | evaluación de planning congelada (400 eventos) + auditoría cardinal |
| 4 | PHASE 4 | versión 1.0.0, merge a main, tag, GitHub Release, REPORT final |

Al final de la corrida 4, el repo queda en v1.0.0 con Release publicado.

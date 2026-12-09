# AGENTS.md — Proyecto Hugging Face (`hf`)

## What this is

MkDocs Material (español) con un **curso práctico de 14 h (7 sesiones × 2 h)** sobre Hugging Face, para el Curso de Especialización en IA y Big Data (CE IA&BD), Comunitat Valenciana, 2026-2027. No es código de aplicación: es documentación + notebooks.

Se imparte en paralelo a **ML** (Manuel Quinto) y **DL**, sin repetir sus contenidos. La base de diseño es `GUIA.md` (propuesta de Manuel Quinto, 29/10/2026), refinada y actualizada a 2026.

## Commands

```bash
mkdocs serve          # desarrollo con live reload
mkdocs build          # build estático
mkdocs build --clean  # build limpio
```

O `./serve.sh` (crea venv, instala requirements y lanza `mkdocs serve`).

## Setup

```bash
python3 -m venv ~/virtual-envs/hf-mkdocs
source ~/virtual-envs/hf-mkdocs/bin/activate
pip install -r requirements.txt
```

## Key config

- `mkdocs.yml` es la fuente de verdad (nav temático por sesiones).
- `use_directory_urls: false` → URLs `.html`.
- **No hay PDF**: solo web + notebooks.
- Render de notebooks vía `mkdocs-jupyter`; `hooks.py` añade botones **Abrir en Colab** / **Descargar .ipynb**.
- Matemáticas con MathJax; Mermaid vía `pymdownx.superfences` + `docs/assets/js/init.js`.
- Tema `deep orange`, idioma `es`.

## Estructura

```
PLAN.md, AGENTS.md, README.md, FUENTES.md, GUIA.md, curriculo.yml
mkdocs.yml, hooks.py, requirements.txt, serve.sh
docs/
  index.md, relacion_ra.md
  sesiones/    (7 × {sesionNN_*.md, sesionNN_*.ipynb})
  evaluacion/  (index.md, retos.md, proyecto_final.md)
  assets/js/init.js
```

## Convenciones de contenido

- Cada sesión = un `.md` (guía de clase: objetivo, apuntes, práctica, reto, autoevaluación) + un `.ipynb` (notebook Colab con celdas TODO).
- Formato de sesión: ~30 min explicación · ~75 min notebook · ~15 min reto.
- Citar la documentación oficial de HF como fuente (`FUENTES.md`).
- Licencia prevista: CC BY-NC-SA 4.0.

## Decisiones (2026-11-12)

- **7 sesiones temáticas** (no 8): se fusiona Datasets + Fine-tuning en una sesión (S4).
- **Sin agentes (`smolagents`)** por decisión del docente.
- **Evaluación** según la guía (40 % retos + 60 % proyecto final, demo Gradio en local); pendiente de reconciliar con la Orden 8/2025.
- **Nav temático** + página aparte `relacion_ra.md` para la documentación oficial de RA.

## Pendientes (para la revisión)

1. ~~Verificar enunciado/CE de los RA (RD 279/2021).~~ **Hecho** (PIA = 5073; `RAPIA.3` = convergencia tecnológica).
2. ~~Cobertura de MIA · RA5.~~ **Decidido:** fuera de alcance (se imparte en `mia`).
3. ~~Reconciliar evaluación con la Orden 8/2025.~~ **Decidido:** retos 40 % + Space 60 % (guía de Manuel Quinto).
4. Confirmar fechas/calendario del centro.

## Session history

- **2026-11-11:** esqueleto inicial (estructura por módulo/RA), repo `jmperez-profesor/hf`, CI a Pages.
- **2026-11-12:** redactados los 4 bloques por módulo/RA (7 sesiones + 8 notebooks).
- **2026-11-12:** tras revisar `GUIA.md`, **reestructurado a 7 sesiones temáticas** (nav por sesiones + `relacion_ra.md`), fusionando Datasets+Fine-tuning, sin agentes, con evaluación de la guía.
- **2026-11-12:** integrado el material de **Aitor Medrano** (CC BY-NC-SA 4.0) como referencia: enriquecidas S1 (plataforma/CLI), S4 (crear/persistir/publicar datasets) y S7 (Blocks/disposición), y corregido `relacion_ra.md` con los códigos oficiales `RAPIA.3`/`CEPIA.3*` y `RAMIA.1`/`CEMIA.1*`.
- **2026-11-12:** verificado el **RD 279/2021** (BOE-A-2021-7686): corregida la numeración (**PIA = 5073**, 5072 = ML) y transcritos los RA/CE oficiales de MIA y PIA en `curriculo.yml`. Decisiones de revisión: **RA5 fuera de alcance** y **evaluación = retos 40 % + Space 60 %**.
- **2026-11-13:** alineada la numeración de sesiones con `GUIA.md` (S29, S31, S34, S36, S39, S42, S44). Datasets (S36) y Fine-tuning (S39) quedan como sesiones separadas; la sesión de LLMs se aplaza al bloque futuro de LLMs.
- **2026-11-17:** reajuste de numeración por cambios de planificación (S28→S29, S33→S34, S38→S39, S41→S42).
- **2026-11-22:** reestructuración pedagógica: las sesiones 29 y 31 se fusionan en una **"29_31"** (introducción basada en la presentación `IABD_HF_SESIONES_29_y_31.pdf`), y su contenido de profundización se mueve a la **S34** (Transformers, pipelines y tokenizadores).
- **2026-11-23:** siguiendo el hilo conductor de Aitor Medrano (Hub → Spaces → Modelos → Datasets), la sesión de **Hub, Gradio y Spaces** (antes S44) se adelanta a la **S34**, y la profundización (pipelines, tokenizadores, Transformers) se fusiona en la **S39** (fine-tuning).
- **2026-11-24:** con la autorización expresa de Aitor Medrano, se copian **tal cual** (texto, imágenes y enlaces) las secciones **Spaces, Modelos y Datasets** de su `hf.html` en la sesión **S34**. Se descargan sus imágenes (prefijo `aitor_`) y CSV a `docs/assets/`.
- **2026-12-03:** cambio de planificación: la S42 (09/12) se cancela por un taller y las sesiones de **Tasks** (42 y 44) se fusionan en una sola. La **S42 se reescribe** como *"Tasks: visión por computador y Gradio"* (14/12), basada en los apuntes de visión de `Tasks_vc` y el tutorial de Gradio de Aitor Medrano. El contenido anterior de S42 (fine-tuning + profundización) se retira: fine-tuning pasa a un apunte en *Recursos* (`recursos/fine_tuning.md`) y los 3 notebooks de profundización (pipelines/tokenizadores/Transformers) se mueven a *Recursos*. Audio (Whisper) y multimodal quedan fuera de alcance.
- **2026-12-09:** la S42 se amplía a **"Tasks: NLP y Visión"**: se fusiona el material de *Tasks NLP* del curso anterior (sentimiento con lección multilingüe, zero-shot y generación) con las tareas de visión. Audio se excluye (lo cubren los alumnos con el proyecto LARA). Se copian las imágenes `tasks_nlp_hf.png` y `tasks_nlp_pipeline.png` a `docs/assets/images/42/`.
- **2026-12-09:** la sesión de Tasks se **renombra de S42 a S44** (para alinearla con la numeración final de la guía). Se renombran los ficheros (`sesion44_tasks.*`, `sesion44_tasks_soluciones.ipynb`), la carpeta de imágenes (`assets/images/44/`) y todas las referencias en nav, índice, RA y recursos.

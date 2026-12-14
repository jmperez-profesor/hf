---
sesion: "44"
titulo: "Tasks: NLP y Visión"
fecha: 2026-12-14
duracion: 120 min
---

# Sesión 44 · Tasks: NLP y Visión (14/12/2026)

> **Objetivo:** resolver tareas de **NLP** (sentimiento, zero-shot, generación) y de **visión** (clasificación, detección, segmentación, zero-shot) con `pipeline` de Hugging Face, y envolverlas en demos interactivas con Gradio.
>
> Formato: ~30 min de explicación · ~75 min de notebook guiado · ~15 min de reto.

!!! note "Esta sesión usa transformers v5"
    Las pipelines que usamos aquí **siguen disponibles en v5**: de texto (`sentiment-analysis`, `zero-shot-classification`, `text-generation`) y de visión (`image-classification`, `object-detection`, `image-segmentation`, `zero-shot-image-classification`). En v5 solo se eliminaron `translation`, `summarization`, `question-answering`, `image-to-text` y `visual-question-answering`. Ver [Migración v4 → v5](../recursos/migracion_v5.md).

## Qué vas a aprender

| # | Al terminar la sesión serás capaz de… |
|---|---|
| 1 | Explicar qué es un *task* en Hugging Face y localizar modelos en el Hub |
| 2 | Analizar sentimiento (y elegir un modelo en español, no el genérico en inglés) |
| 3 | Clasificar textos **zero-shot** con etiquetas propias |
| 4 | Generar texto con `text-generation` y controlar su longitud |
| 5 | Clasificar, **detectar** y **segmentar** imágenes con ViT/DETR/SegFormer |
| 6 | Clasificar imágenes **zero-shot** con CLIP |
| 7 | Envolver cualquiera de estos modelos en una demo Gradio (`Interface`/`Blocks`) |

## Cuaderno de la sesión

[Abrir en Colab](https://colab.research.google.com/github/jmperez-profesor/hf/blob/main/docs/sesiones/sesion44_tasks.ipynb){ .md-button } · [ver en el sitio](sesion44_tasks.ipynb)

## Casos de uso reales

Los *tasks* de Hugging Face no son teoría: están detrás de aplicaciones que usamos a diario. Ejemplos reales de cada tarea que veremos:

| Task | Caso de uso real |
|---|---|
| 📝 `sentiment-analysis` | Monitorizar la percepción de una marca en redes sociales (X, reseñas) y detectar crisis de reputación |
| 📝 `zero-shot-classification` | Clasificar tickets de soporte o emails por tema **sin** dataset etiquetado |
| 📝 `text-generation` | Asistentes de escritura, chatbots, borradores de email y posts |
| 🖼️ `image-classification` | Diagnóstico médico (radiografías), control de calidad en fábrica, moderación de contenido |
| 🖼️ `object-detection` | Conducción autónoma (peatones, señales), conteo de inventario, videovigilancia |
| 🖼️ `image-segmentation` | Segmentar tumores en resonancias, quitar el fondo de una foto, mapas para vehículos autónomos |
| 🖼️ `zero-shot-image-classification` | Clasificar productos de una tienda o moderar imágenes con **categorías propias**, sin entrenar |

> 🎙️ **Nuestro propio caso real — el proyecto LARA:** transcribir audios a texto con Whisper (tarea `automatic-speech-recognition`). Es el mismo patrón (entrada → modelo → resultado), pero con audio en vez de texto o imagen. Esa tarea la trabajáis en el proyecto LARA.

## 1 · ¿Qué es un *task*?

Un ***task*** (tarea) en Hugging Face define el tipo de problema que un modelo está diseñado para resolver. La página [Tasks](https://huggingface.co/tasks) agrupa todos los modelos del Hub por su utilidad, lo que facilita buscar, probar y reutilizar modelos.

![Tareas de NLP y visión en Hugging Face](../assets/images/44/01-hf-tasks-nlp-vision.png)

En esta sesión trabajamos tareas de **texto** (NLP) y de **imagen** (visión):

| Modalidad | Task | Pipeline | ¿Qué devuelve? |
|---|---|---|---|
| 📝 Texto | Análisis de sentimiento | `sentiment-analysis` | Etiqueta + *score* |
| 📝 Texto | Clasificación zero-shot | `zero-shot-classification` | Etiquetas propias sin entrenar |
| 📝 Texto | Generación | `text-generation` | Texto nuevo |
| 🖼️ Imagen | Clasificación | `image-classification` | Etiqueta + *score* |
| 🖼️ Imagen | Detección | `object-detection` | Objetos con *bounding box* |
| 🖼️ Imagen | Segmentación | `image-segmentation` | Máscaras por objeto |
| 🖼️ Imagen | Zero-shot | `zero-shot-image-classification` | Etiquetas propias sin entrenar |

> 💡 El flujo es siempre el mismo: **entrada → tokenizador/procesador → modelo → post-procesado → resultado**. En texto el *tokenizer* convierte palabras en números; en visión el **procesador de imagen** (`AutoImageProcessor`) hace lo propio con los píxeles.

### Las 6 modalidades de la página Tasks

La página [Tasks](https://huggingface.co/tasks) agrupa las tareas en **6 modalidades**:

| Modalidad | Qué es | Ejemplos |
|---|---|---|
| 🧩 **Multimodal** | Combina varias modalidades (texto + imagen, vídeo…) | `image-text-to-text`, `visual-question-answering`, `text-to-image` |
| 📝 **NLP** | Texto | `text-classification`, `text-generation`, `translation`, `summarization` |
| 👁️ **Visión** | Imagen y vídeo | `image-classification`, `object-detection`, `image-segmentation` |
| 🔊 **Audio** | Sonido | `automatic-speech-recognition`, `text-to-speech` |
| 📊 **Tabular** | Datos en tablas (filas/columnas) | `tabular-classification`, `tabular-regression` |
| 🎮 **Refuerzo** | Aprendizaje por refuerzo (agente por ensayo/error) | `reinforcement-learning` |

El nombre de cada tarea indica **qué entra y qué sale** (`entrada-a-salida`): `text-to-image` = texto → imagen; `image-text-to-text` = imagen + texto → texto.

> 💡 En este curso no vemos **audio** (lo cubrís con el proyecto LARA) ni **tabular**/**refuerzo**. Nos centramos en **NLP** y **visión**, y de *multimodal* solo mencionamos `image-text-to-text` (el VLM de la ampliación).

## 2 · Tasks de NLP

> ⚙️ **Antes de empezar:** esta sesión usa **transformers v5**. Si al importar te salta un `ImportError` de `huggingface-hub` (conflicto de versiones entre transformers v4 y `huggingface-hub` 2.x), actualiza transformers:
>
> ```bash
> pip install -U transformers
> ```
>
> Y comprueba que quedan alineadas:
>
> ```bash
> pip show transformers huggingface-hub | grep -E "Name|Version"
> ```

### 2.1 · Análisis de sentimiento (y el "truco" del idioma)

```python title="sentimiento.py" 
from transformers import pipeline

clasificador = pipeline("sentiment-analysis")
print(clasificador("Este taller es aburrido"))
# ⚠️ El modelo por defecto está entrenado en INGLÉS: falla (o acierta por casualidad) en español.
```

La pipeline sin `model` carga un modelo **en inglés**: [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert/distilbert-base-uncased-finetuned-sst-2-english) — DistilBERT (la versión ligera de BERT) afinado para sentimiento sobre el dataset SST-2. Para texto en español hay que elegir un modelo entrenado en ese idioma:

```python 
clasificador_es = pipeline(
    "sentiment-analysis",
    model="pysentimiento/robertuito-sentiment-analysis",  # español
)
print(clasificador_es("Este taller es aburrido"))
# [{'label': 'NEG', 'score': 0.95}]
```

| Modelo | Idioma | Qué es |
|---|---|---|
| [`pysentimiento/robertuito-sentiment-analysis`](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis) | Español | RoBERTuito: RoBERTa para tweets en español (POS/NEG/NEU) |
| [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest) | Inglés (X) | RoBERTa afinado en tweets (POS/NEG/NEU) |
| [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment) | Multilingüe | BERT multilingüe con 5 niveles (1–5 estrellas) |

> 💡 **Lección:** leer la *model card* (idioma, dataset, tarea) es la mitad del trabajo antes de usar un modelo.

### 2.2 · Clasificación zero-shot

La clasificación de texto **"zero-shot"** se podría traducir por *"sin ejemplos previos"*. Es una tarea del procesamiento del lenguaje natural en la que un modelo se entrena con un conjunto de ejemplos etiquetados, pero luego es capaz de clasificar nuevos ejemplos de clases no vistas anteriormente.

![Ejemplo de clasificación Zero-Shot en NLP](../assets/images/44/02-hf-task-nlp-zero-shot.png)

La clasificación Zero Shot consiste en predecir **una clase que el modelo no vio durante el entrenamiento**. Este método, que utiliza un modelo de lenguaje preentrenado, puede considerarse un ejemplo de [aprendizaje por transferencia](https://www.youtube.com/watch?v=BqqfQnyjmgg), que generalmente se refiere al uso de un modelo entrenado para una tarea en una aplicación diferente a aquella para la que fue entrenado originalmente. Esto resulta particularmente útil en situaciones donde la cantidad de datos etiquetados es pequeña.

![Aprendizaje por transferencia](../assets/images/44/03-hf-aprendizaje-por-transferencia.png)

En la clasificación de cero ejemplos, proporcionamos al modelo una indicación y una secuencia de texto que describe, en lenguaje natural, lo que queremos que haga. Este método excluye cualquier ejemplo de la tarea deseada. Esto difiere de la clasificación de uno o pocos ejemplos, ya que estas incluyen uno o pocos ejemplos de la tarea seleccionada.

La clasificación con cero, una o pocas muestras parece ser una característica emergente de los modelos de lenguaje de gran tamaño. Esta característica suele manifestarse cuando el tamaño del modelo supera los 100 millones de parámetros. La eficacia de un modelo en tareas de cero, una o pocas muestras parece aumentar con su tamaño, lo que significa que los modelos más grandes (con más parámetros o capas entrenables) generalmente obtienen mejores resultados en esta tarea.

Clasifica en **categorías que tú defines**, sin entrenar. Con un modelo que entienda español (NLI multilingüe):

??? note "Ejemplos reales de aprendizaje por transferencia"
    El *transfer learning* es reutilizar lo aprendido en una tarea para resolver otra distinta. Ejemplos reales:

    - **De ImageNet → diagnóstico médico**: un modelo entrenado con 1,4 M de imágenes generales se afina con unas pocas radiografías para detectar neumonía (p. ej. *CheXNet*).
    - **De "leer Wikipedia" → sentimiento/NER/QA**: BERT se preentrena enmascarando palabras y luego se afina para clasificar sentimiento o detectar entidades. Es lo que hacemos con RoBERTuito.
    - **De predecir la siguiente palabra → escribir/traducir**: GPT-2 aprende el lenguaje leyendo muchísimo texto y luego genera, traduce o resume sin entrenar de cero.
    - **De emparejar imagen-texto → clasificar categorías nuevas**: CLIP aprende a alinear imágenes con su texto y de ahí sale la zero-shot.
    - **De transcripción multilingüe → dictado de un dominio**: Whisper se afina para dominios concretos (médico, *call-center*…).
    - **Productos que usas**: Google Translate (transferencia entre idiomas), el filtro de *spam* del correo, el reconocimiento facial (Face ID) y los coches autónomos.

    La idea común: el modelo aprende primero lo **general** (bordes, gramática, patrones) y luego solo se **ajusta** a tu tarea con pocos datos.

```python title="zero-shot.py"
from transformers import pipeline

clasificador = pipeline(
    "zero-shot-classification",
    model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
)
texto = "Dune es la mejor película de la historia."
resultado = clasificador(texto, ["cine", "arte", "música", "economía"])

print(resultado)
print(resultado["labels"][0], round(resultado["scores"][0], 2)) # cine 0.93
print(resultado["labels"][1], round(resultado["scores"][1], 2)) # arte 0.05
print(resultado["labels"][2], round(resultado["scores"][2], 2)) # música 0.01
print(resultado["labels"][3], round(resultado["scores"][3], 2)) # economía 0.01
```

??? note "¿Qué ficheros se descargan al usar un modelo?"
    La primera vez que usas un modelo, Hugging Face descarga varios ficheros (luego quedan en **caché** y ya no se repiten):

    | Fichero | Qué es |
    |---|---|
    | `config.json` | La "ficha técnica": arquitectura, nº de capas, tamaño oculto… (sin pesos) |
    | `model.safetensors` | **Los pesos** aprendidos (el fichero grande) |
    | `tokenizer_config.json` | Configuración del tokenizador |
    | `spm.model` | Vocabulario SentencePiece (divide el texto en subpalabras) |
    | `tokenizer.json` | Tokenizador rápido (Rust) con todo el vocabulario |
    | `added_tokens.json` / `special_tokens_map.json` | Tokens especiales y su "mapa" (`[CLS]`, `[SEP]`, `[PAD]`…) |

    Los mensajes `downloading bytes` / `reconstructing file` son del backend **Xet** de HF (descarga por trozos, reanudable), y `Loading weights` es la carga de los pesos en memoria, tensor a tensor.

> 🔗 Modelo: [`MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`](https://huggingface.co/MoritzLaurer/mDeBERTa-v3-base-mnli-xnli) — mDeBERTa (DeBERTa multilingüe) afinado para *entailment* (NLI); entiende etiquetas en español.

### 2.3 · Generación de texto

Genera texto nuevo a partir de un *prompt*. Controlas la longitud con `max_new_tokens` (tokens **nuevos**):

```python title="generador.py"
from transformers import pipeline

generador = pipeline("text-generation", model="datificate/gpt2-small-spanish")

print(generador("Había una vez", max_new_tokens=40)[0]["generated_text"])
'''
Loading weights: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████| 149/149 [00:00<00:00, 44263.14it/s]
[transformers] GPT2LMHeadModel LOAD REPORT from: datificate/gpt2-small-spanish
Key                                     | Status     |  | 
----------------------------------------+------------+--+-
transformer.h.{0...11}.attn.masked_bias | UNEXPECTED |  | 

Notes:
- UNEXPECTED:   can be ignored when loading from different task/architecture; not ok if you expect identical arch.
Había una vez más a la banda, el grupo se disolvió, se lanzó la marca "Alien" y en el año 2000 el grupo se disolvió. La canción "Light It Up" fue elegida como lado
'''

```

??? note "¿Qué es el *load report* y qué significa `UNEXPECTED`?"
    Al ejecutar, transformers v5 imprime un **LOAD REPORT** con el estado de los pesos al cargar el modelo:

    ```
    transformer.h.{0...11}.attn.masked_bias | UNEXPECTED
    ```

    - **No es un error**: el modelo cargó y generó texto correctamente.
    - `UNEXPECTED` significa que el *checkpoint* (de 2021) trae unos tensores —`masked_bias`, uno por capa de atención— que la implementación **actual** de GPT-2 ya no usa.
    - `masked_bias` era un *buffer* (no un peso aprendido) que la versión antigua usaba para la **máscara causal** de la atención; las versiones modernas la calculan al vuelo, así que se descarta sin problema.

    > 💡 En transformers v4 este aviso era *"Some weights of the model checkpoint were not used…"*. En v5 se presenta de forma más clara con este *load report*.

> 🔗 Modelo: [`datificate/gpt2-small-spanish`](https://huggingface.co/datificate/gpt2-small-spanish) — GPT-2 (small) entrenado con corpus en español; genera texto en castellano.

> 💡 Parámetros útiles: `temperature` (creatividad: 0.1 conservador → 1.5 muy creativo), `do_sample=True`, `top_k`/`top_p` (cómo elige el siguiente token) y `num_return_sequences` (variaciones).

Estos parámetros controlan **cómo elige el modelo la siguiente palabra**. Por defecto, un modelo de generación siempre escoge el token *más probable* (*greedy*), lo que produce texto correcto pero **aburrido y repetitivo**. Estos parámetros te dejan "soltar las riendas" para que haya variedad:

| Parámetro | Qué hace | Para qué sirve |
|---|---|---|
| `do_sample=True` | Activa el **muestreo** (elegir el siguiente token al azar según su probabilidad) | Sin él, `temperature`/`top_k`/`top_p` no tienen efecto. Es el interruptor que "enciende" la creatividad |
| `temperature` | Escala la distribución: **baja** = muy pico (determinista), **alta** = más plana (aleatoria) | Ajustar la creatividad: `0.1` para texto factual, `1.5` para ideas locas |
| `top_k` | Solo deja elegir entre los **k** tokens más probables | Evitar que salga un token absurdamente improbable |
| `top_p` (nucleus) | Deja elegir entre el conjunto mínimo de tokens que suman **p** de probabilidad | Igual que `top_k` pero **adaptativo** (mejor opción en general) |
| `num_return_sequences` | Cuántas **variantes** genera de una vez | Pedir 3-4 opciones y elegir la que más te guste |

```python
generador = pipeline("text-generation", model="datificate/gpt2-small-spanish")

# Conservador (siempre casi la misma respuesta)
generador("El futuro de la IA", temperature=0.2, do_sample=True, max_new_tokens=30)

# Creativo (cada ejecución da algo distinto)
generador("El futuro de la IA", temperature=1.2, do_sample=True, top_p=0.95, max_new_tokens=30)
```

**Regla rápida:**

- **`temperature` baja + sin sampling** → salida determinista, ideal para respuestas que deben ser consistentes.
- **`temperature` media + `top_p=0.9`** → equilibrio creatividad/coherencia (lo más habitual).
- **`temperature` alta** → mucha variedad, pero riesgo de sinsentidos.

> 💡 `temperature`, `top_k` y `top_p` solo actúan si `do_sample=True`. Sin él, el modelo hace *greedy* y los ignora.

## 3 · Gradio: envuelve tu modelo en una demo

**Gradio** convierte cualquier `pipeline` en una **app web** interactiva (ya lo viste en la sesión 34). La clase de alto nivel es [`Interface`](https://www.gradio.app/docs/gradio/interface):

```python
import gradio as gr

clasificador = pipeline("sentiment-analysis", model="pysentimiento/robertuito-sentiment-analysis")

def analizar(texto):
    r = clasificador(texto)[0]
    return f"{r['label']} ({r['score']:.2f})"

demo = gr.Interface(fn=analizar, inputs="text", outputs="text")
demo.launch()
```

Con [`Blocks`](https://www.gradio.app/docs/gradio/blocks) controlas flujo y disposición (`Row`, `Column`, `Tab`, `Accordion`) y los eventos (`click`, `change`):

```python
with gr.Blocks() as demo:
    gr.Markdown("## Detector de objetos")
    with gr.Row():
        entrada = gr.Image(type="pil", label="Imagen")
        salida = gr.Image(label="Detección")
    btn = gr.Button("Detectar")
    btn.click(fn=detecta, inputs=entrada, outputs=salida)

demo.launch()
```

> 💡 Sin publicar en un Space, puedes **compartir** tu demo temporalmente con `demo.launch(share=True)` (enlace público de 72 h) o, simplemente, probarla **en local** dentro del propio Colab.

Más información: [Apuntes de Aitor Medrano sobre Gradio](https://aitor-medrano.github.io/iabd/hf/gradio.html)

## Actividad 1 - Demo Gradio de generación de texto (NLP · 1p)

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 1p). Crea una demo Gradio que genere texto con `datificate/gpt2-small-spanish` y permita **modificar los parámetros desde la interfaz**: `do_sample` (checkbox), `temperature` (slider), `top_k` (slider), `top_p` (slider) y `num_return_sequences` (slider).

![Solución del ejercicio1 en Gradio](../assets/images/44/04-hf-tasks-nlp-actividad1-final.png)

Vamos a construirla **paso a paso** en clase.

**Instalamos las librerías**:
```bash
pip install transformers torch gradio
```

### Paso 1 · Hola Gradio

Empezamos con lo más sencillo: una interfaz que recibe un texto y devuelve otro, sin modelo todavía. Así comprobamos que Gradio funciona.

```python
import gradio as gr

def generar(prompt):
    return "Esto es un texto de ejemplo"

demo = gr.Interface(fn=generar, inputs="text", outputs="text")
demo.launch()
```

![Paso 1 del ejercicio1 en Gradio](../assets/images/44/05-hf-tasks-nlp-actividad1-paso1.png)

### Paso 2 · Añadimos el modelo

Sustituimos la función por una que use la pipeline de **generación de texto** con el modelo en español `datificate/gpt2-small-spanish`.

```python
import gradio as gr
from transformers import pipeline

generador = pipeline("text-generation", model="datificate/gpt2-small-spanish")

def generar(prompt):
    return generador(prompt, max_new_tokens=40)[0]["generated_text"]

demo = gr.Interface(fn=generar, inputs="text", outputs="text")
demo.launch()
```
![Paso 2 del ejercicio1 en Gradio](../assets/images/44/06-hf-tasks-nlp-actividad1-paso2.png)

### Paso 3 · Añadimos un parámetro: `temperature`

Para que el usuario controle la creatividad, añadimos un [`gr.Slider`](https://aitor-medrano.github.io/iabd/hf/gradio.html#slider). **Ojo:** `temperature` solo hace efecto si `do_sample=True`, así que lo activamos en la llamada.

```python
import gradio as gr
from transformers import pipeline

generador = pipeline("text-generation", model="datificate/gpt2-small-spanish")

def generar(prompt, temperature):
    return generador(prompt, max_new_tokens=40, do_sample=True, temperature=temperature)[0]["generated_text"]

demo = gr.Interface(
    fn=generar,
    inputs=["text", gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="Temperatura (temperature)")],
    outputs="text",
)
demo.launch()
```
![Paso 3 del ejercicio1 en Gradio](../assets/images/44/07-hf-tasks-nlp-actividad1-paso3.png)

### Paso 4 · Añadimos el resto de parámetros con `Blocks`

Con [`gr.Blocks`](https://aitor-medrano.github.io/iabd/hf/gradio.html#la-clase-blocks) organizamos todos los controles: un `gr.Checkbox` (`do_sample`) y los `gr.Slider` (`top_k`, `top_p`, `num_return_sequences`). Cuando `do_sample=False` usamos *beam search* para poder pedir varias secuencias.

La clase [`Blocks`](https://www.gradio.app/docs/gradio/blocks) es la API de bajo nivel de *Gradio* que nos permite controlar el flujo de datos, la disposición y agrupación de los componentes y los eventos que disparan la ejecución de las funciones de las aplicaciones *Gradio*, como si fueran bloques.

El uso básico de `Blocks` es el siguiente: tras crear un objeto `Blocks`, lo usaremos como contexto (mediante la sentencia [`with`](https://realpython.com/python-with-statement/) y definiremos los diseños, componentes o eventos dentro del contexto `Blocks`. Finalmente, llamaremos al método `launch()` para lanzar el gradio.

Más información: [https://aitor-medrano.github.io/iabd/hf/gradio.html#la-clase-blocks](https://aitor-medrano.github.io/iabd/hf/gradio.html#la-clase-blocks)

```python title="actividad1.py"
import gradio as gr
from transformers import pipeline

generador = pipeline("text-generation", model="datificate/gpt2-small-spanish")

def generar(prompt, do_sample, temperature, top_k, top_p, num_return_sequences):
    n = int(num_return_sequences)
    if do_sample:
        resultados = generador(prompt, max_new_tokens=50, do_sample=True,
                                temperature=temperature, top_k=int(top_k), top_p=top_p,
                                num_return_sequences=n)
    else:
        # sin muestreo (greedy/beam): temperature/top_k/top_p no aplican
        resultados = generador(prompt, max_new_tokens=50, do_sample=False,
                                num_beams=n, num_return_sequences=n)
    return "\n\n".join(str(i + 1) + ". " + t["generated_text"] for i, t in enumerate(resultados))

with gr.Blocks() as demo:
    gr.Markdown("## Generador de texto (GPT-2 español)")
    prompt = gr.Textbox(label="Prompt", value="Había una vez", lines=2)
    do_sample = gr.Checkbox(label="do_sample (muestreo)", value=True)
    with gr.Row():
        temperature = gr.Slider(0.1, 1.5, value=0.8, step=0.1, label="temperature")
        top_k = gr.Slider(1, 100, value=50, step=1, label="top_k")
    with gr.Row():
        top_p = gr.Slider(0.0, 1.0, value=0.95, step=0.05, label="top_p")
        num_return_sequences = gr.Slider(1, 5, value=1, step=1, label="num_return_sequences")
    btn = gr.Button("Generar")
    salida = gr.Textbox(label="Resultado", lines=8)
    btn.click(generar, inputs=[prompt, do_sample, temperature, top_k, top_p, num_return_sequences], outputs=salida)

demo.launch()
```
![Solución del ejercicio1 en Gradio](../assets/images/44/04-hf-tasks-nlp-actividad1-final.png)

**Entregable:** el código y una **captura** de la demo con los controles visibles.

## 4 · Tasks de Visión

**Hugging Face** también proporciona una amplia colección de modelos preentrenados para tareas de visión artificial. Con todos estos modelos alojados previamente entrenados, podemos crear aplicaciones interesantes que detectan objetos en imágenes, la edad de una persona y más. En este tema, aprenderemos a realizar las primeras cuatro tareas utilizando modelos de Hugging Face. 

### 4.1 · Clasificación de imágenes (Image Classification)

La clasificación de imágenes es una tarea de visión por computador que consiste en asignar una o varias etiquetas predefinidas a una imagen, según su contenido.
![Tasks (tareas) en Hugging Face](../assets/images/44/08-hf-tasks-classification-images.png)

#### Ejemplos de aplicaciones
- Diagnóstico médico: clasificación de radiografías para detectar enfermedades.
- Reconocimiento de objetos
- Clasificación de productos en e-commerce
- Moderación de contenido visual

#### Modelos disponibles en Hugging Face

| Modelo | Arquitectura | Dataset | Qué es |
|---|---|---|---|
| [`google/vit-base-patch16-224`](https://huggingface.co/google/vit-base-patch16-224) | Vision Transformer (ViT) | ImageNet | Transformer aplicado a imágenes (por *patches*) |
| [`microsoft/resnet-50`](https://huggingface.co/microsoft/resnet-50) | ResNet-50 (CNN) | ImageNet | Red convolucional clásica |
| [`facebook/deit-base-patch16-224`](https://huggingface.co/facebook/deit-base-patch16-224) | DeiT | ImageNet | ViT entrenado con menos datos |

```python title="clasificador.py"
from transformers import pipeline

clasificador = pipeline("image-classification")   # por defecto: google/vit-base-patch16-224 and revision 3f49326
print(clasificador("cat.jpg")[:3])
#[{
# 'label': 'tabby, tabby cat', 'score': 0.7105123996734619}, {
# 'label': 'tiger cat', 'score': 0.17863206565380096}, {
# 'label': 'Egyptian cat', 'score': 0.10447109490633011}]
```

### 4.2 · Detección de objetos

![Tasks - Object detection in Hugging Face](../assets/images/44/09-hf-tasks-object-detection.png)

La detección de objetos predice la distancia de cada píxel respecto a la cámara usando solo una imagen. Es una técnica fundamental en visión computacional que permite identificar y localizar instancias de objetos definidos dentro de imágenes. Es ampliamente utilizada en aplicaciones como **conducción autónoma**, **seguimiento de objetos en deportes**, **búsqueda de imágenes** y **conteo de objetos en diferentes escenarios**. 

Hugging Face alberga varios modelos que han sido entrenados previamente para detectar objetos en imágenes. Podemos ver una lista de modelos en [https://huggingface.co/models?pipeline_tag=object-detection&sort=trending](https://huggingface.co/models?pipeline_tag=object-detection&sort=trending) 

En la figura siguiente podemos visualizar un listado de la categoría *Object Detection*:

![Listado de Tasks en HF](../assets/images/44/10-hf-object-detection.png)

Ejemplo de uso del modelo [**facebook/detr-resnet-50**](https://huggingface.co/facebook/detr-resnet-50) en el API Reference de HF para la detección de objetos:

![Ejemplo de uso del modelo facebook/detr-resnet-50 en el API Reference de HF](../assets/images/44/11-hf-object-detection-dtr.png)

Podemos probar el modelo directamente utilizando la API de inferencia alojada en Hugging Face. Para ello, usaremos una imagen de una oficina con algunos objetos, ordenadores, plantas y mujeres trabajando:
![](../assets/images/44/12-good-smile-company-offices-ladies.jpg)

Fuente: [https://en.wikipedia.org/wiki/Office#/media/File:Good_Smile_Company_offices_ladies.jpg](https://en.wikipedia.org/wiki/Office#/media/File:Good_Smile_Company_offices_ladies.jpg) 

Antes del hackeo a HF podíamos usar la sección "Inference API" alojada en la página del modelo en Hugging Face arrastrando y soltando cualquier imagen. El resultado era una la lista de objetos detectados, así como sus probabilidades correspondientes:
![Resultado de usar el "Inference API"](../assets/images/44/13-good-smile-company-offices-ladies-object-detection.png)

Al pasar el ratón por encima del nombre de un objeto detectado, la imagen resalta el cuadro delimitador del objeto seleccionado.

#### Algunos modelos disponibles en Hugging Face

Hugging Face ofrece modelos preentrenados que permiten realizar detección de objetos sin necesidad de entrenamiento adicional.

| Modelo | Arquitectura | Dataset | Enlace |
|--------|--------------|---------|--------|
| `facebook/detr-resnet-50` | DETR (DEtection TRansformer) | COCO | 🔗 [Ver modelo](https://huggingface.co/facebook/detr-resnet-50) |
| `hustvl/yolos-small` | YOLOS (Vision Transformer) | COCO | 🔗 [Ver modelo](https://huggingface.co/hustvl/yolos-small) |

#### Principales Aplicaciones

- **Conducción autónoma:** Los coches sin conductor usan la detección de objetos para reconocer peatones, bicicletas, semáforos y señales de tráfico, ayudando a la toma de decisiones en tiempo real.
- **Seguimiento en deportes:** En partidos de fútbol o tenis se rastrea el balón o los jugadores para mejorar el arbitraje y el análisis estadístico.
- **Búsqueda de imágenes:** Los teléfonos inteligentes permiten buscar lugares u objetos directamente en internet mediante la detección de entidades en fotos.
- **Conteo de objetos:** La detección ayuda a contar existencias en almacenes, tiendas, o personas en eventos.

### Actividad 2 - Demo Gradio de visión (1p)

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 1p). Crea paso a paso una demo en Gradio de la tarea de visión siguiente: **detección** (DETR, dibujando los *bounding boxes*).

Desarrollar con Gradio una aplicación similar a esta: 
![Resultado de object detection actividad2](../assets/images/44/14-hf-tasks-object-detection-gradio.png)

> 💡 **Pistas**: para detección, dibuja los *boxes* con `PIL`; para CLIP, añade un `gr.Textbox` con las categorías separadas por comas.

**Entregable:** el código y una **captura** de la demo funcionando.

> 🔗 Modelo: [`facebook/detr-resnet-50`](https://huggingface.co/facebook/detr-resnet-50) — DETR (*DEtection TRansformer*) con *backbone* ResNet-50, entrenado en COCO.

Vamos a probar un ejemplo de detección de  objetos usando un DETR (DEtection TRansformer) el cual usa un objeto *pipeline* del modelo ```facebook/detr-resnet-50```.

Así es como se carga: 

```python title="actividad2.py"
from transformers import pipeline

detector = pipeline("object-detection", model="facebook/detr-resnet-50")
resultados = detector("Good_Smile_Company_offices_ladies.jpg")

```
Una vez que hayamos creado el objeto tipo pipeline (detección en este caso), podemos pasar directamente la imagen (en formato PIL) al pipeline y obtener el resultado: 

```python
resultados = detector(image)
resultados
```
Debemos tener en cuenta que el objeto de tipo `pipeline (detección)` también puede incluir una URL de una imagen, no solo un objeto de imagen tipo PIL. Es decir, también podemos llamar al objeto pipeline de la siguiente manera: 

```python
resultados = detector('https://jmperez-profesor.github.io/iabd/hf/img/Good_Smile_Company_offices_ladies.jpg')
```
```python
# Si no funcionara, prueba a descargar el fichero y ejecutarlo de forma local:
resultados = detector('Good_Smile_Company_offices_ladies.jpg')
```
Debemos instalar la librería ```timm``` (PyTorch Image Models) para Python. Es una extensa colección de modelos de visión por computadora de última generación (SOTA, por sus siglas en inglés). Está diseñada para ser utilizada con el framework PyTorch y es muy apreciada en la comunidad de aprendizaje profundo por su flexibilidad y la gran cantidad de modelos preentrenados que ofrece.
```bash
pip install timm
```
El resultado impreso se vería así:
```json
[{'score': 0.9179903864860535,
  'label': 'person',
  'box': {'xmin': 549, 'ymin': 145, 'xmax': 564, 'ymax': 165}},
 {'score': 0.9960624575614929,
  'label': 'tv',
  'box': {'xmin': 317, 'ymin': 212, 'xmax': 416, 'ymax': 299}},
 {'score': 0.9425505995750427,
  'label': 'chair',
  'box': {'xmin': 508, 'ymin': 306, 'xmax': 661, 'ymax': 429}},
 {'score': 0.9753392338752747,
  'label': 'person',
  'box': {'xmin': 673, 'ymin': 135, 'xmax': 705, 'ymax': 174}},
 {'score': 0.962176501750946,
  'label': 'person',
  'box': {'xmin': 703, 'ymin': 115, 'xmax': 722, 'ymax': 140}},
 {'score': 0.9881888628005981,
  'label': 'person',
  'box': {'xmin': 454, 'ymin': 142, 'xmax': 497, 'ymax': 202}},
 {'score': 0.9871691465377808,
  'label': 'keyboard',
  'box': {'xmin': 344, 'ymin': 276, 'xmax': 445, 'ymax': 346}},
 {'score': 0.9371852874755859,
  'label': 'tv',
  'box': {'xmin': 309, 'ymin': 194, 'xmax': 374, 'ymax': 237}},
 {'score': 0.9975801706314087,
  'label': 'person',
  'box': {'xmin': 395, 'ymin': 152, 'xmax': 446, 'ymax': 216}},
 {'score': 0.9986708164215088,
  'label': 'person',
  'box': {'xmin': 237, 'ymin': 174, 'xmax': 308, 'ymax': 264}},
 {'score': 0.9173707365989685,
  'label': 'person',
  'box': {'xmin': 720, 'ymin': 112, 'xmax': 737, 'ymax': 131}},
 {'score': 0.9895991086959839,
  'label': 'potted plant',
  'box': {'xmin': 124, 'ymin': 211, 'xmax': 230, 'ymax': 330}},
 {'score': 0.9996592998504639,
  'label': 'person',
  'box': {'xmin': 369, 'ymin': 226, 'xmax': 535, 'ymax': 427}},
 {'score': 0.9821581840515137,
  'label': 'tv',
  'box': {'xmin': 491, 'ymin': 181, 'xmax': 530, 'ymax': 223}},
 {'score': 0.9970135688781738,
  'label': 'person',
  'box': {'xmin': 516, 'ymin': 177, 'xmax': 628, 'ymax': 318}}]
```

Identifica y **localiza** objetos devolviendo su etiqueta, confianza y **cuadro delimitador**:

```python title="actividad2.py"
detector = pipeline("object-detection", model="facebook/detr-resnet-50")
#es mejor descargar la imagen y usarla de forma local
resultados = detector("Good_Smile_Company_offices_ladies.jpg")

for obj in resultados:
    print(obj["label"], round(obj["score"], 2), obj["box"])
# person 0.98 {'xmin': 395, 'ymin': 152, 'xmax': 446, 'ymax': 216}
```

Para dibujar los *boxes* sobre la imagen:

```python
from PIL import Image, ImageDraw
import random

#Image.open normalmente requiere un archivo local o un flujo de bytes usando requests, por lo que pasarle una URL 
# directamente suele dar error en Python estándar).
imagen = Image.open("Good_Smile_Company_offices_ladies.jpg")
draw = ImageDraw.Draw(imagen)

for obj in resultados:
    box = list(obj["box"].values())           # [xmin, ymin, xmax, ymax]
    #tupla con tres números aleatorios entre 0 y 255 para crear un color aleatorio en formato RGB (Rojo, Verde, Azul).
    print(
        f"Detectado {obj['label']} con una confianza del "
        f"{(obj['score'] * 100):.2f}% en {box}"
    )
    color = tuple(random.randint(0, 255) for _ in range(3)) 
    draw.rectangle(box, outline=color, width=2)
    #Escribe el nombre del objeto (obj["label"]) en color blanco justo encima de la esquina superior izquierda del recuadro 
    # (restando 10 píxeles en el eje vertical Y).
    draw.text((box[0], box[1] - 10), obj["label"], fill="white")
imagen.show()
```
Integramos el código anterior con el que tenemos y comprobamos que funciona.

![Resultado de object detection actividad2](../assets/images/44/15-good-smile-company-offices-ladies-object-detection-act2.png)

> La imagen se guarda en una carpeta temporal

Solución final:

```python title="actividad2.py"
from transformers import pipeline
from PIL import Image, ImageDraw
import random

detector = pipeline("object-detection", model="facebook/detr-resnet-50")
resultados = detector('Good_Smile_Company_offices_ladies.jpg')

#Image.open normalmente requiere un archivo local o un flujo de bytes usando requests, por lo que pasarle una URL 
# directamente suele dar error en Python estándar).
imagen = Image.open("Good_Smile_Company_offices_ladies.jpg")
draw = ImageDraw.Draw(imagen)

for obj in resultados:
    #print(obj["label"], round(obj["score"], 2), obj["box"]) # person 0.98 {'xmin': 395, 'ymin': 152, 'xmax': 446, 'ymax': 216}
    box = list(obj["box"].values())           # [xmin, ymin, xmax, ymax]
    print(
        f"Detectado {obj['label']} con una confianza del "
        f"{(obj['score'] * 100):.2f}% en {box}"
    )
    color = tuple(random.randint(0, 255) for _ in range(3))
    draw.rectangle(box, outline=color, width=2)
    draw.text((box[0], box[1] - 10), obj["label"], fill="black")

imagen.show()
```
> 📊 Métricas típicas: **AP** (*Average Precision*), **mAP** (promedio por clase) y **AP@IoU** (con umbral de solapamiento).

La imagen sería idéntica a la que se muestra anteriormente pero con los cuadrados correspondientes. Con el objeto pipeline, también podemos obtener una lista de etiquetas directamente mediante el atributo ```model.config.id2label```: 
```python
detection.model.config.id2label
```
#### Integrar Gradio con la aplicación Actividad guiada

Definir:

- Una función llamada *predict*
- Interface Gradio que envíe una imagen y muestre la imagen con los objetos detectados

Código final en Gradio:
```python title="actividad2"
import gradio as gr
from PIL import Image, ImageDraw
from transformers import pipeline
import random 

def predict(imagen):    

    detector = pipeline("object-detection", model="facebook/detr-resnet-50")
    resultados = detector(imagen)
    
    draw = ImageDraw.Draw(imagen)

    for obj in resultados:
        #print(obj["label"], round(obj["score"], 2), obj["box"]) # person 0.98 {'xmin': 395, 'ymin': 152, 'xmax': 446, 'ymax': 216}
        box = list(obj["box"].values())           # [xmin, ymin, xmax, ymax]
        print(
            f"Detectado {obj['label']} con una confianza del "
            f"{(obj['score'] * 100):.2f}% en {box}"
        )
        color = tuple(random.randint(0, 255) for _ in range(3))
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0], box[1] - 10), obj["label"], fill="black")

    return imagen

demo = gr.Interface(
    predict, 
    inputs=gr.Image(type="pil"), 
    outputs="image")

demo.launch()
```
Lo único que quedaría por hacer es que aparezcan cada una de las etiquetas con su porcentaje.

### 4.3 · Segmentación de imágenes (Image segmentation)

#### CONTENIDO NUEVO 
Divide la imagen en **regiones**, devolviendo una **máscara** por segmento:

```python
segmentador = pipeline("image-segmentation", model="nvidia/segformer-b0-finetuned-ade-512-512")
resultado = segmentador("https://bit.ly/46iDeJQ")

for seg in resultado:
    print(seg["label"])      # wall, building, sky, person, airplane
```

> 🔗 Modelo: [`nvidia/segformer-b0-finetuned-ade-512-512`](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512) — SegFormer (variante b0, la más ligera) afinado en ADE20k para segmentación semántica.

Para aislar un objeto se **invierte** la máscara y se aplica sobre la imagen:

```python
from PIL import Image, ImageOps
import requests

imagen = Image.open(requests.get("https://bit.ly/46iDeJQ", stream=True).raw)

for seg in resultado:
    base = imagen.copy()
    mascara = ImageOps.invert(seg["mask"])   # el objeto queda visible
    base.paste(mascara, mask=mascara)
    base.show()
```

La segmentación de imágenes es una técnica de visión por computador que divide una imagen en segmentos o regiones, cada una correspondiente a un objeto de interés. Con la segmentación de imágenes, podemos analizar una imagen y extraer información valiosa de ella. 

![Explicación de la segmentación de imágenes](../assets/images/44/16-hf-image-segmentation-explication.png)

Algunos de sus usos son: 

- **Imágenes médicas**: se utilizan para identificar y segmentar tumores en resonancias magnéticas o tomografías computarizadas 
- **Detección y reconocimiento de objetos**: al igual que la detección de objetos que hemos visto anteriormente, también podemos utilizar la segmentación de imágenes para identificar y localizar objetos en una imagen 
- **Procesamiento de documentos**: se utiliza para segmentar regiones de texto en documentos escaneados 
- **Biometría**: se utiliza para identificar y localizar rostros en imágenes o fotogramas de vídeo 

Hugging Face incluye varios modelos de segmentación de imágenes que podemos usar. Uno de ellos es el modelo SegFormer ["SegFormer model fine-tuned on ADE20k"](https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512), optimizado con **ADE20k**.

La siguiente imagen muestra el modelo **SegFormer** *fine-tuned* (optimizado) por el modelo **ADE20k** en la `Inference API` de Hugging Face:
![Inference API de HF usando el modelo SegFormer *fine-tuned* (optimizado) por el modelo ADE20k](../assets/images/44/17-hf-image-segmentation-ade20k.png)

El curso pasado probamos el modelo de segmentación con una imagen del Taj Mahal. 

Imagen del **Taj Mahal**:
![](../assets/images/44/Taj_Mahal_Agra,_India_edit3.jpg)
Fuente: [https://mng.bz/5vzD](https://mng.bz/5vzD)

La arrastramos y la soltamos en la sección de "**Hosted inference API**" alojada en la página de Hugging Face:
![](../assets/images/44/tasks_image_segmentation_taj_mahal_result.png)


Como podemos ver en el resultado, el modelo puede detectar diferentes objetos en la imagen (edificios, cielos, árboles, etcétera) y resaltar los diversos segmentos en dicha imagen. De hecho, podemos pasar el ratón sobre las diversas etiquetas segmentadas y la imagen resaltará dicha etiqueta seleccionada. 

#### Uso del modelo con pipeline

Como es habitual, usaremos el modelo mediante programación. Primero, cargamos el modelo y luego verificamos cuántos objetos puede detectar el modelo. La forma más fácil de usar el modelo es usar un pipeline  de la librería ```transformers```: 

```python {linenums="1"}
from transformers import pipeline 
  
segmentation = pipeline("image-segmentation",  
               model="nvidia/segformer-b0-finetuned-ade-512-512") 
  
print(segmentation.model.config.id2label)
```
Estos son los primeros y últimos cinco objetos que puede detectar (el modelo puede detectar un total de 150 objetos): 
```json
{0: 'wall', 
 1: 'building', 
 2: 'sky', 
 3: 'floor', 
 4: 'tree', 
 ... 
 145: 'shower', 
 146: 'radiator', 
 147: 'glass', 
 148: 'clock', 
 149: 'flag'} 
```
Para este ejemplo, usaremos una imagen donde vemos a un hombre y a un avión que vuela por encima, para así descubrir los distintos segmentos de dicha imagen: 

![](../assets/images/44/photo-1487553333251-6c8e26d3dc2c.avif) 

Fuente: [https://unsplash.com/photos/EC_GhFRGTAY](https://unsplash.com/photos/EC_GhFRGTAY)

Para detectar los distintos segmentos de la imagen, pasamos la dirección URL de una imagen al objeto *pipeline*. Antes, de nada, tendremos que instalar mediante PIP la librería PIL para el procesamiento de imágenes:
```bash
pip install Pillow
``` 
Una vez instalada, probamos el siguiente código:

```python {hl_lines="5 6" linenums="1"} 
from transformers import pipeline 
from PIL import Image
import requests

segmentation = pipeline("image-segmentation",  
               model="nvidia/segformer-b0-finetuned-ade-512-512") 
  
url = 'https://bit.ly/46iDeJQ'
results = segmentation(url)
print(results)
```
La salida de la variable *results* es una lista de diccionarios que contiene detalles de cada uno de los segmentos detectados en la imagen: 
```json
[{'score': None,
  'label': 'wall',
  'mask': <PIL.Image.Image image mode=L size=1587x2381>},
 {'score': None,
  'label': 'building',
  'mask': <PIL.Image.Image image mode=L size=1587x2381>},
 {'score': None,
  'label': 'sky',
  'mask': <PIL.Image.Image image mode=L size=1587x2381>},
 {'score': None,
  'label': 'person',
  'mask': <PIL.Image.Image image mode=L size=1587x2381>},
 {'score': None,
  'label': 'airplane',
  'mask': <PIL.Image.Image image mode=L size=1587x2381>}]
```
En particular, el elemento *mask* contiene la máscara del segmento detectado. Para ver cada una de las máscaras detectadas, recorremos la variable *results*: 

```python {hl_lines="2 3" linenums="1"} 
for result in results:
    print(result['label'])
    result['mask'].show()
``` 
Por pantalla visualizamos las etiquetas encontradas:
```bash
wall
building
sky
person
airplane
```
La figura siguiente muestra las máscaras detectadas para *person* (persona) y *airplane* (avión):
![](../assets/images/44/parte_blanca_hombre_avion.jpg)

La parte blanca de la máscara representa la parte de la imagen que contiene el segmento de interés. Podemos aplicar la máscara sobre la imagen original mediante el siguiente fragmento de código: 

```python {hl_lines="8 10" linenums="1"} 
image = Image.open(requests.get(url, stream=True).raw) 
  
for result in results: 
    base_image = image.copy() 
    mask_image = result['mask'] 
     
    # Aplica la máscara sobre la imagen original
    base_image.paste(mask_image, mask=mask_image) 
    #Imprime la etiqueta del segmento
    print(result['label']) 
    result['mask'].show()
``` 
La figura siguiente muestra las máscaras de *person* (persona) y *airplane* (avión) aplicadas sobre la imagen original:
![](../assets/images/44/mascaras_en_imagen_original.jpg)

Cuando aplicamos la máscara sobre la imagen, observaremos que el segmento de interés está en blanco. Sería más natural invertir esto, es decir, el segmento de interés debería mostrarse mientras que el resto debería estar en blanco. Para hacerlo, podemos invertir la máscara usando la función ```invert()``` de la clase ```ImageOps``` en el paquete ```PIL```. Los siguientes cambios invierten la máscara y, a continuación, la aplican sobre la imagen original: 

```python {hl_lines="1" linenums="1"} 
from PIL import ImageOps 
```

```python {hl_lines="6 8" linenums="1"} 
for result in results: 
    base_image = image.copy() 
    mask_image = result['mask'] 
     
    mask_image = ImageOps.invert(mask_image)  #Invierte la máscara 
    base_image.paste(mask_image, mask=mask_image)  #Aplica la máscara sobre la imagen original 
    print(result['label'])  #Imprime la etiqueta del segmento
    base_image.show()
```
La figura siguiente muestra las máscaras invertidas para *person* (persona) y *airplane* (avión)aplicadas en la imagen original. 

![](../assets/images/44/imagenes_mascaras_invertidas.jpg)

### Actividad 3 · Gradio para segmentación de imágenes

Crea un prototipo mediante Gradio haciendo uso de la clase Interface que te permita probar el modelo de segmentación basándote en el siguiente prototipo: 
![](../assets/images/44/act2_prototipo_gradio.png)

Pasamos una foto y en el campo Label especificamos el objeto a buscar, por ejemplo, person: 
![](../assets/images/44/act2_imagen_con_etiqueta.png)

Resultados: 
Detección de *person*
![](../assets/images/44/act2_resultado_con_gradio_person.png)

Detección de *airplane*
![](../assets/images/44/act2_resultado_con_gradio_airplane.png)

Pasos:  

- Definir la interfaz de Gradio con los componentes de entrada y de salida similares al prototipo de la imagen 
- Crea una función “segmentation” que reciba los parámetros de entrada correspondientes. Dentro de dicha función 
- Cuando el modelo devuelva el resultado, iterará a través del resultado y buscará la etiqueta especificada por el usuario (en el parámetro label). 
- A continuación, la función invierte la máscara correspondiente, la aplica a la imagen y la devuelve automáticamente. 
> CONSEJO: Dentro de la función deberías de imprimir los labels que te devuelve el modelo para saber que etiquetas ha detectado el modelo.

Realiza algunas pruebas con imágenes diferentes y adjunta en este documento los resultados. 

Entrega el fichero py y las imágenes que hayas utilizado. 


### 4.4 · Modelo de clasificación de imágenes sin entrenamiento previo (Zero-shot Image Classification)

La clasificación de imágenes sin entrenamiento previo (Zero-shot) es una tarea de visión artificial que consiste en clasificar imágenes de una o de varias clases, sin ningún entrenamiento previo ni conocimiento de dichas clases.  

![](../assets/images/44/zero_shot_image_classification_explication.png)

#### Pero, ¿qué es eso del aprendizaje zero-shot (Zero-Shot learning)?

El **aprendizaje zero-shot (ZSL)** es un enfoque de machine learning en el que un modelo es capaz de reconocer o clasificar categorías para las que no ha visto ningún ejemplo etiquetado durante el entrenamiento. En lugar de aprender directamente a partir de ejemplos de esas clases, se apoya en conocimiento auxiliar (descripciones textuales, atributos, embeddings, etc.) y en lo que ya ha aprendido sobre otras clases relacionadas.​

#### Idea básica
En el aprendizaje supervisado clásico (y en few-shot/one-shot) el modelo ve ejemplos etiquetados de todas las clases que luego tendrá que reconocer. En zero-shot, el modelo nunca ve ejemplos etiquetados de las clases “no vistas”, pero puede inferirlas gracias a información semántica sobre esas clases (por ejemplo, descripciones, atributos o relaciones con clases conocidas).​

**Un ejemplo intuitivo**: un niño puede aprender qué es un “pájaro” leyendo una descripción (tiene plumas, pico, alas…) y luego reconocer un pájaro sin haber visto antes fotos etiquetadas como “pájaro”.​

#### Zero-shot vs. few-shot y generalizado zero-shot
- **Few-shot** / **one-shot**: el modelo recibe unos pocos ejemplos etiquetados (p. ej. 1, 5 o 10) de las nuevas clases para adaptarse.​
- **Zero-shot**: no hay ejemplos etiquetados de las nuevas clases; solo información auxiliar.​

En muchos escenarios reales, el modelo debe clasificar datos que pueden pertenecer tanto a clases ya vistas como a clases nuevas: esto se llama aprendizaje generalizado zero-shot (GZSL). En GZSL hay un problema adicional: el modelo tiende a sesgarse hacia las clases vistas, así que se necesitan técnicas específicas para reducir ese sesgo.​

#### Papel de la información auxiliar y las incrustaciones (embeddings)

Como no hay ejemplos etiquetados de las clases nuevas, los métodos ZSL suelen usar información auxiliar como:​
- Descripciones de texto de las clases (por ejemplo, “oso polar: parecido a un oso pardo pero con pelaje blanco”).​
- Atributos semánticos (color, forma, “insecto volador amarillo a rayas”, etc.).​
- Embeddings vectoriales (representaciones numéricas) de palabras, imágenes u otras modalidades.​

Una estrategia común es representar tanto las muestras como las clases como vectores en un espacio de incrustación conjunta y luego clasificar midiendo la similitud (coseno, distancia euclídea, etc.) entre la muestra y cada clase. Si la incrustación de una muestra está más cerca de la incrustación de la clase “abeja” que de otras, se clasifica como “abeja”, aunque nunca se hayan visto ejemplos etiquetados de abejas.​ La palabra rei está más cerca de reina que la de manzana. Pero también debemos pensar que mantequilla y tostada suelen estar "cerca" semánticamente ya que aparecen juntas en muchos textos.

#### Relación con modelos preentrenados y aprendizaje por transferencia
ZSL suele apoyarse en aprendizaje por transferencia: se reutilizan modelos ya entrenados (por ejemplo, **BERT** para texto, **ResNet** o **ViT** para imágenes) para obtener buenas representaciones sin empezar desde cero. Estos modelos preentrenados generan *embeddings* útiles que luego se pueden combinar con información auxiliar para hacer clasificación zero-shot.​

Los grandes modelos de lenguaje (LLM) son especialmente interesantes para ZSL porque, al estar entrenados en enormes *corpus* de texto, capturan el significado de las palabras y las etiquetas, y pueden razonar sobre clases que no han visto etiquetadas explícitamente.​

#### Variantes y métodos generativos
Además de los métodos basados en incrustaciones, existen enfoques generativos que usan modelos como **VAE**, **GAN** o modelos de IA generativa para sintetizar ejemplos de las clases no vistas a partir de sus descripciones. Una vez generados y etiquetados esos ejemplos sintéticos, el problema se convierte en un aprendizaje supervisado clásico.​

> “Ejemplos sintéticos” son datos creados artificialmente por un modelo o algoritmo, en lugar de venir de casos reales observados.​
En el contexto de zero-shot, significa que el modelo genera “falsos ejemplos” de una clase nueva (por ejemplo, textos que describen o simulan esa clase) usando su conocimiento previo y descripciones auxiliares; después, esos ejemplos generados se tratan como si fueran datos de entrenamiento normales para entrenar o ajustar otro modelo

En resumen, **el aprendizaje zero-shot permite que un modelo generalice a categorías nuevas utilizando conocimiento semántico y modelos preentrenados, reduciendo la necesidad de grandes conjuntos de datos etiquetados para cada nueva clase que se quiera reconocer**.

---
Volviendo a la visión por computador, la clasificación de imágenes sin entrenamiento previo funciona transfiriendo el conocimiento aprendido durante el entrenamiento de un modelo para clasificar clases nuevas que no estaban presentes en los datos de entrenamiento. Por lo tanto, se trata de una variante del aprendizaje por transferencia. Por ejemplo, **un modelo entrenado para diferenciar coches de aviones puede utilizarse para clasificar imágenes de barcos**.

#### Aprendizaje con pocos ejemplos
El aprendizaje con pocos ejemplos es un método en el que los sistemas aprenden a reconocer nuevos objetos utilizando solo un pequeño número de ejemplos. Por ejemplo, si le mostramos a un modelo algunas imágenes de un pingüino, un pelícano y un frailecillo (este pequeño grupo se llama el "conjunto de soporte"), aprende cómo son estos pájaros. 

Más tarde, si le mostramos al modelo una nueva imagen, como un pingüino, compara esta nueva imagen con las de su conjunto de soporte y elige la coincidencia más cercana. Cuando es difícil reunir una gran cantidad de datos, este método es beneficioso porque el sistema aún puede aprender y adaptarse con solo unos pocos ejemplos.

![](../assets/images/44/aprendizaje_con_pocos_ejemplos.png)

#### Aprendizaje Zero-shot
Tal y como hemos comentado, el aprendizaje zero-shot es una forma de que las máquinas reconozcan cosas que nunca han visto antes sin necesidad de ejemplos de ellas. Utiliza información semántica, como descripciones, para ayudar a establecer conexiones.

Por ejemplo, si una máquina ha aprendido sobre animales como gatos, leones y caballos comprendiendo características como "pequeño y esponjoso", "gran felino salvaje" o "cara larga", puede utilizar este conocimiento para identificar un nuevo animal, como un tigre. Incluso si nunca ha visto un tigre antes, puede utilizar una descripción como "un animal parecido a un león con rayas oscuras" para identificarlo correctamente. Esto facilita que las máquinas aprendan y se adapten sin necesidad de muchos ejemplos.

![](../assets/images/44/aprendizaje_zero_shot.png)

#### Aprendizaje por transferencia (Transfer learning)
El **aprendizaje por transferencia** es un paradigma de aprendizaje en el que un modelo utiliza lo que ha aprendido de una tarea para ayudar a resolver una tarea nueva similar. Esta técnica es especialmente útil cuando se trata de tareas de visión artificial como la detección de objetos, la clasificación de imágenes y el reconocimiento de patrones. 

Por ejemplo, en visión artificial, un modelo preentrenado puede reconocer objetos generales, como animales, y luego ajustarse mediante el aprendizaje por transferencia para identificar objetos específicos, como diferentes razas de perros. Al reutilizar el conocimiento de tareas anteriores, el aprendizaje por transferencia facilita el entrenamiento de **modelos de visión artificial** en conjuntos de datos más pequeños, lo que ahorra tiempo y esfuerzo.

![](../assets/images/44/aprendizaje_por_transferencia.png)

#### Aplicaciones en el mundo real de varios paradigmas de aprendizaje

#### Diagnóstico de enfermedades raras con aprendizaje de pocos ejemplos
El aprendizaje con pocos ejemplos ha cambiado las reglas del juego para el sector de la salud, especialmente en imágenes médicas. Puede ayudar a los médicos a diagnosticar enfermedades raras utilizando solo unos pocos ejemplos o incluso descripciones, sin necesidad de grandes cantidades de datos. Esto es especialmente útil cuando los datos son limitados, lo que suele ser el caso porque la recopilación de grandes conjuntos de datos para afecciones raras puede ser un desafío.

Por ejemplo, [SHEPHERD](https://www.medrxiv.org/content/10.1101/2022.12.07.22283238v3.full) utiliza el aprendizaje con pocos ejemplos y grafos de conocimiento biomédico para diagnosticar trastornos genéticos raros. Mapea la información del paciente, como los síntomas y los resultados de las pruebas, en una red de genes y enfermedades conocidos. Esto ayuda a identificar la causa genética probable y a encontrar casos similares, incluso cuando los datos son limitados. 

![](../assets/images/44/zsl_modelo_shepherd.png)

#### Mejora de la detección de enfermedades de plantas con aprendizaje zero-shot
En agricultura, la identificación rápida de enfermedades en las plantas es esencial porque los retrasos en la detección pueden provocar daños generalizados en los cultivos, la reducción de los rendimientos y pérdidas financieras significativas. Los métodos tradicionales a menudo se basan en grandes conjuntos de datos y conocimientos especializados, que no siempre son accesibles, especialmente en áreas remotas o con recursos limitados. Aquí es donde entran en juego los avances en IA, como el aprendizaje zero-shot.

Supongamos que un agricultor cultiva tomates y patatas y observa síntomas como hojas amarillentas o manchas marrones. El aprendizaje cero puede ayudar a identificar enfermedades como el tizón tardío sin necesidad de grandes conjuntos de datos. Utilizando descripciones de los síntomas, el modelo puede classify enfermedades que no ha visto antes. Este método es rápido, escalable y permite a los agricultores detectar diversos problemas de las plantas. Les ayuda a controlar la salud de los cultivos de forma más eficaz, tomar medidas a tiempo y reducir las pérdidas.

![](../assets/images/44/zsl_tomato_potato.png)

#### Vehículos autónomos y aprendizaje por transferencia
Los vehículos autónomos a menudo necesitan adaptarse a diferentes entornos para navegar de forma segura. El aprendizaje por transferencia les ayuda a utilizar el conocimiento previo para adaptarse rápidamente a nuevas condiciones sin comenzar su entrenamiento desde cero. Combinadas con la visión artificial, que ayuda a los vehículos a interpretar la información visual, estas tecnologías permiten una navegación más fluida en diferentes terrenos y condiciones climáticas, lo que hace que la conducción autónoma sea más eficiente y fiable.

Un buen ejemplo de ello es un [sistema de gestión de aparcamientos](https://docs.ultralytics.com/es/guides/parking-management/#what-is-parking-management-system) que utiliza [YOLO11 Ultralytics](https://ultralytics.com/) para controlar las plazas de aparcamiento. YOLO11, un modelo de detección de objetos preentrenado, puede ajustarse mediante aprendizaje por transferencia para identificar plazas de aparcamiento vacías y ocupadas en tiempo real. Al entrenar el modelo en un conjunto de datos más pequeño de imágenes de aparcamientos, aprende a detectar con precisión plazas abiertas, plazas llenas e incluso zonas reservadas.

![](../assets/images/44/zsl_parking_with_yolo.png)
‍
Integrado con otras tecnologías, este sistema puede guiar a los conductores hasta la plaza disponible más cercana, ayudando a reducir el tiempo de búsqueda y la congestión del tráfico. El aprendizaje por transferencia lo hace posible basándose en las capacidades de detección de objetos existentes de YOLO11, lo que le permite adaptarse a las necesidades específicas de la gestión de aparcamientos sin empezar de cero. Este enfoque ahorra tiempo y recursos al tiempo que crea una solución altamente eficiente y escalable que mejora las operaciones de aparcamiento y mejora la experiencia general del usuario.

Los datos en este paradigma de aprendizaje consisten en:

- **Datos vistos**: imágenes y sus etiquetas correspondientes.
- **Datos no vistos**: solo etiquetas y sin imágenes.
- **Información auxiliar**: información adicional proporcionada al modelo durante el entrenamiento que conecta los datos vistos y no vistos. Esto puede ser en forma de descripción textual o incrustaciones de palabras.

Tradicionalmente, la clasificación de imágenes ha requierdo entrenar un modelo con un conjunto específico de imágenes etiquetadas, y este modelo aprende a «asignar» ciertas características de las imágenes a las etiquetas. Cuando es necesario utilizar dicho modelo para una tarea de clasificación que introduce un nuevo conjunto de etiquetas, es necesario realizar un fine-tunning (ajuste fino) para «recalibrar» el modelo.

Por el contrario, los modelos de clasificación de imágenes de vocabulario abierto o sin entrenamiento previo suelen ser modelos multimodales que se han entrenado con un gran conjunto de datos de imágenes y descripciones asociadas. Estos modelos aprenden representaciones alineadas de visión y lenguaje que pueden utilizarse para muchas tareas posteriores, incluida la clasificación de imágenes sin entrenamiento previo.

Se trata de un enfoque más flexible de la clasificación de imágenes que permite a los modelos generalizar a categorías nuevas y desconocidas sin necesidad de datos de entrenamiento adicionales y permite a los usuarios consultar imágenes con descripciones de texto de formato libre de sus objetos de destino.

Hugging Face proporciona herramientas y procesos para implementar la clasificación de imágenes sin entrenamiento previo utilizando modelos multimodales preentrenados como **CLIP** (Contrastive Language–Image Pre-training), que se entrenan con grandes conjuntos de datos de imágenes emparejadas con descripciones en lenguaje natural. Estos modelos aprenden a comprender la relación entre el contenido visual y el lenguaje, lo que los hace muy eficaces para tareas sin entrenamiento previo. **Por ejemplo**, un modelo entrenado en categorías de objetos comunes puede clasificar una imagen de un barco comparando sus características visuales con la incrustación semántica de la palabra «barco».

#### CONTENIDO NUEVO

Clasifica imágenes en **categorías propias** sin entrenar (el espejo de la zero-shot de texto):

```python
clip = pipeline("zero-shot-image-classification")
resultado = clip("gato.jpg", candidate_labels=["gato", "perro", "coche", "avión"])

for r in resultado:
    print(r["label"], round(r["score"], 2))
# gato 0.95, perro 0.03, coche 0.01, avión 0.01
```

> 🔗 Modelo: [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32) — CLIP: alinea imagen y texto en un espacio común para clasificar sin entrenar.

> 💡 El *zero-shot learning* reconoce categorías **no vistas** durante el entrenamiento apoyándose en conocimiento auxiliar (descripciones, *embeddings*). Es una variante del *transfer learning*, igual en texto que en imagen.

### Cómo usar la tarea en Python

Hugging Face proporciona la tarea mediante `pipeline`. Para poder ejecuarlo necesitamos instalar previamente las librerías `transformers`, `torch` y `PIL` (CLIPImageProcessor require la librería PIL):

```bash
pip install transformers torch pillow
```
A continuación probamos un ejemplo sencillo en el que pasamos una imagen al pipeline y mostramos el resulado por la consola.

![](../assets/images/44/jevgeni.jpg)

> La imagen la podéis descargar desde esta url [https://unsplash.com/photos/g8oS8-82DxI/download?ixid=MnwxMjA3fDB8MXx0b3BpY3x8SnBnNktpZGwtSGt8fHx8fDJ8fDE2NzgxMDYwODc&force=true&w=640](https://unsplash.com/photos/g8oS8-82DxI/download?ixid=MnwxMjA3fDB8MXx0b3BpY3x8SnBnNktpZGwtSGt8fHx8fDJ8fDE2NzgxMDYwODc&force=true&w=640)

```python
from transformers import pipeline

classifier = pipeline("zero-shot-image-classification", model="openai/clip-vit-base-patch32")

image_path = "jevgeni-fil-g8oS8-82DxI-unsplash.jpg"
candidate_labels = ["fox", "bear", "seagull", "owl"] #["zorro", "oso", "gaviota", "búho"]

results = classifier(image_path, candidate_labels)
print(results)
```
Predicciones:
```bash
Using a slow image processor as "use_fast" is unset and a slow processor was saved with this model. 
"use_fast=True" will be the default behavior in v4.52, even if the model was saved with a slow processor. 
This will result in minor differences in outputs. You'll still be able to use a slow processor with "use_fast=False".
Device set to use cpu
[
 {'score': 0.9991915822029114, 'label': 'owl'}, 
 {'score': 0.00041212819633074105, 'label': 'seagull'}, 
 {'score': 0.00024944543838500977, 'label': 'bear'}, 
 {'score': 0.00014685299538541585, 'label': 'fox'}
]
```
> Es posible que veamos una advertencia del `transformers` indicando que el `image processor`se guardó con el modelo más lento (“slow”), y que en una versión futura (v4.52) el valor por defecto será `use_fast=True`.

Para eliminar la advertencia instalamos las librerías `accelerate` y `torchvision`:
```bash
pip install accelerate torchvision
```
Y retocamos el código anterior realizando los siguientes ajustes:
```python
from transformers import pipeline, AutoImageProcessor

model_name = "openai/clip-vit-base-patch32"

# Forzamos el uso del procesador "fast"
image_processor = AutoImageProcessor.from_pretrained(model_name, use_fast=True)

classifier = pipeline(
    task="zero-shot-image-classification",
    model=model_name,
    image_processor=image_processor,  # usamos el procesador rápido
    device_map="auto"  # si tenemos GPU configurada, la usa. Si no, usa la CPU normal
)

image_path = "jevgeni-fil-g8oS8-82DxI-unsplash.jpg"
candidate_labels = ["fox", "bear", "seagull", "owl"]

results = classifier(image_path, candidate_labels)
print(results)
```
Resultado (ya no se muestra la advertencia):
```bash
Device set to use cpu
[
    {'score': 0.9991913437843323, 'label': 'owl'}, 
    {'score': 0.0004113616014365107, 'label': 'seagull'}, 
    {'score': 0.00025038630701601505, 'label': 'bear'}, 
    {'score': 0.00014685996575281024, 'label': 'fox'}
]
```
### Actividad 4 · Clasificación Zero-Shot con CLIP usando Gradio

Crea una interfaz interactiva con Gradio que permita subir una imagen, introducir etiquetas personalizadas y mostrar las probabilidades para cada etiqueta.

![](../assets/images/44/act4_prototipo.png)

#### Requisitos:
- Usar el modelo [`openai/clip-vit-base-patch32`](https://huggingface.co/openai/clip-vit-base-patch32).
- Implementar la interfaz con Gradio.
- Mostrar las etiquetas ordenadas por puntuación (score).

<!-- 
## Ejercicios para casa (2p en total)

La sesión suma **4 puntos**: las dos actividades (**2 p**) más estos **4 ejercicios de 0,5 p cada uno** (4 × 0,5 = **2 p**). Se hacen en casa y se entregan en el mismo PDF.

### Ejercicio 1 · Detector de emociones (0,5p)

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 0,5p). Analiza el sentimiento de **10 frases en español** (tweets o reseñas) con `pysentimiento/robertuito-sentiment-analysis` y compáralo con el modelo genérico en inglés.

> 💡 **Pistas**: usa `return_all_scores=True` para ver todas las probabilidades y compara qué modelo acierta en español.

**Entregable:** captura con las 10 frases y el resultado de ambos modelos + un comentario sobre cuál funciona mejor.

### Ejercicio 2 · Clasificador de noticias zero-shot (0,5p)

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 0,5p). Clasifica **5 noticias** (o titulares) en categorías propias con `MoritzLaurer/mDeBERTa-v3-base-mnli-xnli`.

> 💡 **Pistas**: define 4-5 categorías y muestra, para cada noticia, la etiqueta predicha y su confianza.

**Entregable:** captura con las 5 noticias y su categoría + confianza.

### Ejercicio 3 · Asistente de escritura creativa (0,5p)

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 0,5p). Genera texto con `datificate/gpt2-small-spanish` a partir de un *prompt*, probando **al menos dos** valores de `temperature`.

> 💡 **Pistas**: compara `temperature=0.2` (conservador) con `temperature=1.2` (creativo) y comenta la diferencia. Controla la longitud con `max_new_tokens`.

**Entregable:** captura con las generaciones a distintas `temperature` + tu comentario.

### Ejercicio 4 · Visión: zero-shot con CLIP (0,5p)

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 0,5p). Clasifica una imagen con `zero-shot-image-classification` (CLIP) usando **categorías propias**.

> 💡 **Pistas**: elige una imagen (producto, animal…) y define 5 categorías; muestra las etiquetas ordenadas por confianza.

**Entregable:** captura con la imagen y el resultado ordenado por confianza.

-->

## Ejercicios de autoevaluación

**1.** ¿Qué es un *task* en Hugging Face?

??? tip "Solución"
    La clasificación del tipo de problema que un modelo resuelve (sentimiento, clasificación, detección…), que agrupa los modelos del Hub y facilita su búsqueda y reutilización.

**2.** ¿Por qué el `pipeline("sentiment-analysis")` genérico falla con texto en español?

??? tip "Solución"
    Porque sin `model` carga un modelo entrenado en inglés (distilbert + SST-2). Para español hay que elegir un modelo multilingüe o entrenado en español.

**3.** ¿Qué es la clasificación zero-shot (texto e imagen)?

??? tip "Solución"
    Clasificar en categorías definidas por el usuario sin entrenar: en texto con `zero-shot-classification` (NLI) y en imagen con CLIP (`zero-shot-image-classification`), comparando con las descripciones de las etiquetas.

**4.** ¿Qué diferencia hay entre `image-classification`, `object-detection` y `image-segmentation`?

??? tip "Solución"
    La clasificación etiqueta toda la imagen; la detección localiza cada objeto con su *bounding box*; la segmentación marca, píxel a píxel, la máscara de cada región.

**5.** ¿Para qué sirve `gr.Interface(fn, inputs, outputs)`?

??? tip "Solución"
    Crea una demo web enlazando una función Python (`fn`) con componentes de entrada (`inputs`) y de salida (`outputs`), sin escribir HTML/JS.

## FAQs de la sesión

**¿El `score` es una probabilidad real o solo un número de confianza?**

??? note "Respuesta"
    No es una probabilidad calibrada. Sale de un *softmax* sobre los *logits* del modelo (suma 1), así que se lee como **confianza relativa**, pero un `0.9` **no** significa "90 % seguro de acertar". Sirve para ordenar y comparar, no como probabilidad absoluta.

**¿Cómo "decide" realmente el modelo en clasificación zero-shot?**

??? note "Respuesta"
    Son modelos NLI (*natural language inference*). Para cada etiqueta construye una hipótesis ("El texto trata de *deportes*", "El texto trata de *política*"…) y evalúa si el texto **implica** (*entailment*) o **contradice** cada hipótesis. Gana la etiqueta con mayor *entailment*. No "entiende" la etiqueta: compara texto e hipótesis en un espacio entrenado.

**¿Por qué el modelo por defecto falla en español y qué cambia al elegir otro?**

??? note "Respuesta"
    Sin `model=` se carga un modelo afinado en **inglés** (distilbert + SST-2), entrenado con frases y etiquetas en inglés. Con texto en español acierta por casualidad. Elegir un modelo multilingüe o entrenado en español (RoBERTuito, mDeBERTa) lo arregla.

**¿Qué es exactamente la `temperature` y por qué cambia la creatividad?**

??? note "Respuesta"
    Antes del *softmax*, la `temperature` escala los *logits*. Baja (<1) → los agranda → el *softmax* se hace muy "pico" → casi siempre elige el token más probable (determinista). Alta (>1) → los aplana → distribución más uniforme → más variedad (pero más riesgo de incoherencias).

**¿Qué diferencia hay entre *greedy*, *sampling* y *beam search*?**

??? note "Respuesta"
    - **Greedy**: elige siempre el token más probable en cada paso (determinista, a veces repetitivo).
    - **Sampling** (`do_sample=True`): sortea el siguiente token según la distribución (se controla con `temperature`, `top_k`, `top_p`); da variedad.
    - **Beam search**: mantiene varias secuencias candidatas en paralelo y se queda con la mejor global; más coherente pero más costoso.

**¿Por qué GPT-2 necesita `pad_token_id`?**

??? note "Respuesta"
    GPT-2 no tiene un token de *padding* definido (solo *eos*). Al generar, sobre todo en *batch*, hay que indicarle qué token usar de relleno; se suele usar el `eos_token_id`. Es un detalle técnico de GPT-2, no algo que debas tocar siempre.

**¿Por qué los modelos de visión redimensionan a 224×224?**

??? note "Respuesta"
    Es el tamaño con el que se entrenaron (ImageNet usa 224×224). El **procesador** redimensiona y normaliza tu imagen a ese tamaño antes de pasarla al modelo. No es un límite "físico", es una convención del entrenamiento.

**¿Qué es un *patch* en un Vision Transformer (ViT)?**

??? note "Respuesta"
    El ViT no ve píxeles sueltos: divide la imagen en cuadrados de 16×16 px (los *patches*), aplana cada uno en un vector y los trata como "tokens" de imagen, igual que BERT trata las palabras. Por eso se llama *Transformer* aplicado a visión.

**¿Cómo puede CLIP clasificar categorías que nunca ha visto?**

??? note "Respuesta"
    CLIP se entrenó para alinear **imagen** y **texto** en un espacio común: proyecta la imagen y cada etiqueta a vectores (*embeddings*) y mide la **similitud coseno**. Como compara con el texto de las etiquetas (no con clases fijas), clasifica categorías nuevas con solo describirlas.

**¿En qué se diferencia DETR de YOLO?**

??? note "Respuesta"
    **DETR** plantea la detección como predicción de un conjunto con un *Transformer*: sin *anchors* ni *non-maximum suppression* manual, pero más lento. **YOLO** es una CNN optimizada para velocidad (tiempo real) que usa anclas y NMS. Para una demo sencilla DETR es más fácil; para producción/vídeo, YOLO.

**¿Qué es el IoU y para qué se usa?**

??? note "Respuesta"
    *Intersection over Union*: el área de solapamiento entre la caja predicha y la real, dividida por el área de su unión. Mide cuánto "encaja" la detección. Se usa en métricas como `AP50` (acierto = IoU > 0,5).

**¿Puedo ejecutar estos modelos sin GPU?**

??? note "Respuesta"
    Sí, en CPU funcionan, pero los modelos de visión (ViT, DETR, SegFormer) son pesados y tardan. Para clase, activa la GPU T4 en Colab (*Runtime → Change runtime type*). En local sin GPU, usa modelos pequeños y paciencia.

**¿Un modelo multilingüe "entiende" español o solo hace *matching* estadístico?**

??? note "Respuesta"
    Entiende **estadísticamente**: se entrenó con corpus en varias lenguas, así que sus representaciones captan patrones del español, pero no "comprende" como un humano. Un modelo entrenado solo en español (RoBERTuito) suele ir mejor para esa lengua que uno multilingüe genérico.

**¿Puedo hacer *fine-tuning* de estos modelos con mis propios datos?**

??? note "Respuesta"
    Sí. Son modelos **preentrenados**; puedes afinarlos con tus datos usando `Trainer` (ver *Recursos → Apunte · Fine-tuning con Trainer*). Parten de conocimiento general y se adaptan a tu dominio con pocos ejemplos.

**¿Qué son los *embeddings* y qué papel juegan en CLIP y en zero-shot?**

??? note "Respuesta"
    Vectores numéricos que representan texto o imagen en un espacio de alta dimensión; cosas parecidas quedan **cerca** en ese espacio. CLIP y la zero-shot se apoyan en comparar estos vectores (similitud coseno): la etiqueta cuyo vector está más cerca de la imagen gana.

## 🎬 Vídeos de la sesión

- [Clasificación de imágenes con Vision Transformer](https://www.youtube.com/watch?v=iPQRqNEJiz0) — Codificando Bits, ~27 min — ViT.
- [¿Cómo funcionan los TOKENS en los Grandes Modelos de Lenguaje?](https://www.youtube.com/watch?v=6bKdKTIf09Y) — Codificando Bits, ~35 min.
- [De imagen a demo con Gradio](https://www.gradio.app/guides/quickstart) — Gradio Quickstart (inglés).

## Observaciones

- `%pip install transformers torch gradio timm Pillow` en el Colab (instala la **última versión** de `transformers`, es decir, **v5**; algunos modelos de visión necesitan `timm`).
- Ejecutamos la demo en **Colab** (GPU T4 gratuita) en vez de un Space con ZeroGPU: Hugging Face exige que la cuenta tenga **más de 30 días** para usar ZeroGPU, y en CPU los modelos de visión van lentos.
- Primera descarga de un modelo puede tardar; después se reutiliza desde la caché.
- Usa imágenes pequeñas para no saturar la RAM; en Colab gratuito activa la GPU T4 en *Runtime*.

## Fuentes y atribución

- Contenido adaptado de los apuntes de *Tasks NLP* del curso IABD (José Manuel Pérez), de los apuntes de visión por computador y del tutorial de **Gradio** de **Aitor Medrano** (CC BY-NC-SA 4.0): https://aitor-medrano.github.io/iabd/hf/gradio.html
- [HF Tasks](https://huggingface.co/tasks)
- Documentación de `pipeline`: https://huggingface.co/docs/transformers/main_classes/pipelines

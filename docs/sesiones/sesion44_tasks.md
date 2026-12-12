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

### 4.1 · Clasificación de imágenes

```python title="clasificador"
clasificador = pipeline("image-classification")   # por defecto: ViT + ImageNet
print(clasificador("gato.jpg")[:3])
# [{'label': 'tabby, tabby cat', 'score': 0.97...}, ...]
```

| Modelo | Arquitectura | Dataset | Qué es |
|---|---|---|---|
| [`google/vit-base-patch16-224`](https://huggingface.co/google/vit-base-patch16-224) | Vision Transformer (ViT) | ImageNet | Transformer aplicado a imágenes (por *patches*) |
| [`microsoft/resnet-50`](https://huggingface.co/microsoft/resnet-50) | ResNet-50 (CNN) | ImageNet | Red convolucional clásica |
| [`facebook/deit-base-patch16-224`](https://huggingface.co/facebook/deit-base-patch16-224) | DeiT | ImageNet | ViT entrenado con menos datos |

### 4.2 · Detección de objetos

Identifica y **localiza** objetos devolviendo su etiqueta, confianza y **cuadro delimitador**:

```python
detector = pipeline("object-detection", model="facebook/detr-resnet-50")
resultado = detector("oficina.jpg")

for obj in resultado:
    print(obj["label"], round(obj["score"], 2), obj["box"])
# person 0.98 {'xmin': 395, 'ymin': 152, 'xmax': 446, 'ymax': 216}
```

> 🔗 Modelo: [`facebook/detr-resnet-50`](https://huggingface.co/facebook/detr-resnet-50) — DETR (*DEtection TRansformer*) con *backbone* ResNet-50, entrenado en COCO.

Para dibujar los *boxes* sobre la imagen:

```python
from PIL import Image, ImageDraw
import random

imagen = Image.open("oficina.jpg")
draw = ImageDraw.Draw(imagen)

for obj in resultado:
    box = list(obj["box"].values())           # [xmin, ymin, xmax, ymax]
    color = tuple(random.randint(0, 255) for _ in range(3))
    draw.rectangle(box, outline=color, width=2)
    draw.text((box[0], box[1] - 10), obj["label"], fill="white")
imagen.show()
```

> 📊 Métricas típicas: **AP** (*Average Precision*), **mAP** (promedio por clase) y **AP@IoU** (con umbral de solapamiento).

### 4.3 · Segmentación de imágenes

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

### 4.4 · Zero-shot con CLIP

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

## Actividad 2 - Demo Gradio de visión (1p)

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 1p). Crea una demo Gradio de **una** tarea de visión: **detección** (DETR, dibujando los *bounding boxes*), **segmentación** (SegFormer) o **zero-shot** (CLIP).

> 💡 **Pistas**: para detección, dibuja los *boxes* con `PIL`; para CLIP, añade un `gr.Textbox` con las categorías separadas por comas.

**Entregable:** el código y una **captura** de la demo funcionando.

## Práctica (notebook)

1. **Sentimiento**: analiza 5 frases en español con el modelo correcto.
2. **Zero-shot**: clasifica 3 noticias en categorías propias.
3. **Generación**: completa un *prompt* con GPT-2 español.
4. **Visión**: clasifica, detecta (con *boxes*), segmenta y clasifica zero-shot con CLIP.
5. **Gradio**: envuelve una de las tareas en una demo (`Interface` y luego `Blocks`).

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

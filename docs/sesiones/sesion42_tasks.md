---
sesion: "42"
titulo: "Tasks: visión por computador y Gradio"
fecha: 2026-12-14
duracion: 120 min
---

# Sesión 42 · Tasks: visión por computador y Gradio (14/12/2026)

> **Objetivo:** resolver tareas de visión por computador (clasificación, detección, segmentación y zero-shot) con `pipeline` de Hugging Face y envolverlas en demos interactivas con Gradio.
>
> Formato: ~30 min de explicación · ~75 min de notebook guiado · ~15 min de reto.

!!! note "Esta sesión usa transformers v5"
    Las cuatro pipelines de visión que usamos aquí (`image-classification`, `object-detection`, `image-segmentation` y `zero-shot-image-classification`) **siguen disponibles en v5**. En v5 solo se eliminaron las pipelines *de texto a texto* (traducción, resumen, question-answering) y las de *imagen a texto* (`image-to-text`, `visual-question-answering`). Ver [Migración v4 → v5](../recursos/migracion_v5.md).

## Qué vas a aprender

| # | Al terminar la sesión serás capaz de… |
|---|---|
| 1 | Explicar qué es un *task* en Hugging Face y localizar modelos de visión en el Hub |
| 2 | Clasificar imágenes con ViT/ResNet/DeiT mediante `pipeline("image-classification")` |
| 3 | Detectar objetos (DETR) y dibujar los *bounding boxes* sobre la imagen |
| 4 | Segmentar imágenes (SegFormer) y aplicar las máscaras resultantes |
| 5 | Clasificar sin entrenar (zero-shot) con CLIP usando categorías propias |
| 6 | Envolver cualquiera de estos modelos en una demo Gradio (`Interface`/`Blocks`) |

## Cuaderno de la sesión

[Abrir en Colab](https://colab.research.google.com/github/jmperez-profesor/hf/blob/main/docs/sesiones/sesion42_tasks.ipynb){ .md-button } · [ver en el sitio](sesion42_tasks.ipynb)

## 1 · ¿Qué es un *task*?

Un ***task*** (tarea) en Hugging Face define el tipo de problema que un modelo está diseñado para resolver. La página [Tasks](https://huggingface.co/tasks) agrupa todos los modelos del Hub por su utilidad (texto, visión, audio, multimodal…), lo que facilita buscar, probar y reutilizar modelos.

En esta sesión nos centramos en las tareas de **visión por computador**:

| Task | Pipeline | ¿Qué devuelve? |
|---|---|---|
| Clasificación de imágenes | `image-classification` | Etiqueta + *score* por imagen |
| Detección de objetos | `object-detection` | Lista de objetos con *bounding box* |
| Segmentación | `image-segmentation` | Máscaras por cada objeto/superficie |
| Zero-shot de imágenes | `zero-shot-image-classification` | Etiquetas propias sin entrenar |

> 💡 En visión el equivalente del *tokenizer* es el **procesador de imagen** (`AutoImageProcessor`). Con `pipeline` no lo ves: se ocupa de redimensionar, normalizar y convertir la imagen a tensores.

## 2 · Clasificación de imágenes

Asigna una o varias **etiquetas predefinidas** a una imagen según su contenido. Los modelos más habituales están entrenados sobre **ImageNet**:

| Modelo | Arquitectura | Dataset |
|---|---|---|
| `google/vit-base-patch16-224` | Vision Transformer (ViT) | ImageNet |
| `microsoft/resnet-50` | ResNet-50 (CNN) | ImageNet |
| `facebook/deit-base-patch16-224` | DeiT | ImageNet |

```python
from transformers import pipeline

clasificador = pipeline("image-classification")   # por defecto: ViT + ImageNet
resultado = clasificador("gato.jpg")
print(resultado)
# [{'label': 'tabby, tabby cat', 'score': 0.97...}, {'label': 'tiger cat', ...}]
```

### Quick, Draw! (el juego de Google)

[Quick, Draw!](https://quickdraw.withgoogle.com/) es un juego donde una red neuronal intenta adivinar qué estás dibujando. Es un ejemplo perfecto de la importancia del **Big Data**: los garabatos se capturan como series temporales de trazos y constituyen uno de los mayores datasets de dibujos del mundo (50M+ en 345 categorías), usados para entrenar modelos como *Sketch-RNN*.

### Pictionary con Gradio

Podemos recrear un *Pictionary* usando un componente `sketchpad` de Gradio y un modelo entrenado con Quick, Draw! (un pequeño ejemplo en [nateraw/quickdraw](https://huggingface.co/spaces/nateraw/quickdraw)):

```python
import gradio as gr
import torch

# (modelo CNN entrenado con Quick, Draw! — ver Space de referencia)
def predecir(dibujo):
    # dibujo["composite"] -> escala de grises -> 28x28 -> tensor -> softmax -> top-5
    ...
    return {etiqueta: prob for etiqueta, prob in top5}

demo = gr.Interface(fn=predecir, inputs="sketchpad", outputs="label", live=True)
demo.launch()
```

## 3 · Detección de objetos

Identifica y **localiza** objetos dentro de la imagen, devolviendo para cada uno su etiqueta, su confianza y su **cuadro delimitador** (*bounding box*).

```python
from transformers import pipeline

detector = pipeline("object-detection", model="facebook/detr-resnet-50")
resultado = detector("oficina.jpg")

for obj in resultado:
    print(obj["label"], round(obj["score"], 2), obj["box"])
# person 0.98 {'xmin': 395, 'ymin': 152, 'xmax': 446, 'ymax': 216}
# chair 0.94 {'xmin': 508, 'ymin': 306, 'xmax': 661, 'ymax': 429}
# ...
```

El `pipeline` acepta una **ruta local**, un objeto `PIL.Image` o una **URL**:

```python
resultado = detector("http://bit.ly/46xv3sL")
```

### Dibujar los *bounding boxes*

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

### Métricas

- **AP** (*Average Precision*): área bajo la curva precisión-recall por clase.
- **mAP**: promedio de AP sobre todas las clases.
- **AP@IoU**: AP con un umbral de solapamiento (p. ej. `AP50` = IoU > 0,5).

> 🔗 Ampliación: comparativa **DETR vs [Ultralytics YOLO11](https://docs.ultralytics.com/es/integrations/gradio/)** (velocidad, precisión y facilidad de integración con Gradio).

## 4 · Segmentación de imágenes

Divide la imagen en **regiones**, asignando a cada píxel una clase. Devuelve una **máscara** por cada segmento detectado.

```python
from transformers import pipeline

segmentador = pipeline("image-segmentation", model="nvidia/segformer-b0-finetuned-ade-512-512")
resultado = segmentador("https://bit.ly/46iDeJQ")

for seg in resultado:
    print(seg["label"])      # wall, building, sky, person, airplane
    seg["mask"].show()       # máscara (imagen en blanco y negro)
```

Para aplicar la máscara sobre la imagen original (y quedarnos con el segmento de interés), se **invierte** con `ImageOps.invert`:

```python
from PIL import Image, ImageOps
import requests

imagen = Image.open(requests.get("https://bit.ly/46iDeJQ", stream=True).raw)

for seg in resultado:
    base = imagen.copy()
    mascara = ImageOps.invert(seg["mask"])   # invertir: el objeto queda visible
    base.paste(mascara, mask=mascara)
    base.show()
```

## 5 · Zero-shot con CLIP

Clasifica imágenes en **categorías que tú defines**, sin ningún entrenamiento previo. CLIP compara la imagen con las descripciones textuales de las etiquetas en un espacio común.

```python
from transformers import pipeline

clip = pipeline("zero-shot-image-classification")
resultado = clip("gato.jpg", candidate_labels=["gato", "perro", "coche", "avión"])

for r in resultado:
    print(r["label"], round(r["score"], 2))
# gato 0.95, perro 0.03, coche 0.01, avión 0.01
```

> 💡 El *zero-shot learning* reconoce categorías **no vistas** durante el entrenamiento apoyándose en conocimiento auxiliar (descripciones, *embeddings*). Es una variante del *transfer learning*.

## 6 · Gradio: envuelve tu modelo en una demo

Gradio convierte cualquier `pipeline` en una **app web** interactiva con pocas líneas (ya lo viste en la sesión 34, aquí lo aplicamos a visión).

La clase de alto nivel es [`Interface`](https://www.gradio.app/docs/gradio/interface), con `fn` (función), `inputs` y `outputs`:

```python
import gradio as gr

detector = pipeline("object-detection", model="facebook/detr-resnet-50")

def detecta(imagen):
    resultado = detector(imagen)
    # dibuja los bounding boxes y devuelve la imagen anotada
    ...
    return imagen_anotada

demo = gr.Interface(fn=detecta, inputs=gr.Image(type="pil"), outputs="image")
demo.launch()
```

Con [`Blocks`](https://www.gradio.app/docs/gradio/blocks) controlas el flujo y la disposición (`Row`, `Column`, `Tab`, `Accordion`), y los eventos (`click`, `change`):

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

## Ampliación · Describir imágenes (VLM) en v5

En v5 se eliminó la pipeline `image-to-text`. Para **describir imágenes** o **preguntar sobre ellas**, ahora se usa un *vision-language model* (VLM) con la pipeline `image-text-to-text`:

```python
from transformers import pipeline

# Cualquier VLM sirve; con poca memoria usa uno más pequeño
descripcion = pipeline("image-text-to-text", model="Qwen/Qwen3-VL-4B-Instruct")

mensaje = [
    {
        "role": "user",
        "content": [
            {"type": "image", "image": "gato.jpg"},
            {"type": "text", "text": "Describe esta imagen."},
        ],
    }
]
print(descripcion(mensaje)[0]["generated_text"][-1]["content"])
```

> 💡 Necesita **GPU** (son modelos grandes). Cambia el `text` por una pregunta para hacer *visual question answering*. Ver [Migración v4 → v5](../recursos/migracion_v5.md).

## Práctica (notebook)

1. **Clasifica** una imagen con ViT y muestra las 3 etiquetas más probables.
2. **Detecta** objetos en una imagen con DETR y dibuja los *bounding boxes*.
3. **Segmenta** una imagen con SegFormer y visualiza la máscara de un objeto.
4. **Clasifica sin entrenar** con CLIP usando categorías propias.
5. Envuelve el detector (paso 2) en una demo **Gradio** (`Interface` y luego `Blocks`).

## Reto · Detector de objetos con Gradio

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 2p). Crea una demo Gradio que reciba una imagen y muestre los objetos detectados (DETR) o la segmentación (SegFormer), y **pruébala en local** (en el propio Colab).

> 💡 **Pistas**: reutiliza el código del bloque 5 (`Interface` o `Blocks`), añade `examples` con una imagen de ejemplo y ejecuta `demo.launch()`. Si quieres compartirla sin Space, usa `demo.launch(share=True)`.

**Entregable:** el código (`app.py` o las celdas del notebook) y una **captura** de la demo funcionando.

### Reto opcional · Zero-shot con CLIP

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / opcional). Clasifica imágenes en categorías propias (p. ej. productos de una tienda) con CLIP y muéstralo en una demo Gradio con un campo de texto para introducir las etiquetas.

## Ejercicios de autoevaluación

**1.** ¿Qué es un *task* en Hugging Face?

??? tip "Solución"
    La clasificación del tipo de problema que un modelo resuelve (clasificación, detección, segmentación…), que agrupa los modelos del Hub y facilita su búsqueda y reutilización.

**2.** ¿Qué diferencia hay entre `image-classification` y `object-detection`?

??? tip "Solución"
    La clasificación asigna una etiqueta a toda la imagen; la detección localiza cada objeto devolviendo su *bounding box* además de la etiqueta.

**3.** ¿Qué es una máscara en segmentación?

??? tip "Solución"
    Una imagen en blanco y negro (del mismo tamaño) donde la zona blanca marca los píxeles que pertenecen al segmento/objeto detectado.

**4.** ¿Qué hace CLIP en modo zero-shot?

??? tip "Solución"
    Clasifica una imagen en categorías definidas por el usuario (texto) sin entrenar, comparando la imagen con las descripciones en un espacio común.

**5.** ¿Para qué sirve `gr.Interface(fn, inputs, outputs)`?

??? tip "Solución"
    Crea una demo web enlazando una función Python (`fn`) con componentes de entrada (`inputs`) y de salida (`outputs`), sin escribir HTML/JS.

## 🎬 Vídeos de la sesión

- [Clasificación de imágenes con Vision Transformer](https://www.youtube.com/watch?v=iPQRqNEJiz0) — Codificando Bits, ~27 min — ViT, `ViTForImageClassification` y `ViTImageProcessor`.
- [Detección de objetos con YOLO y DETR](https://huggingface.co/learn/nlp-course/chapter1/3) — NLP Course oficial (inglés).
- [De imagen a demo con Gradio](https://www.gradio.app/guides/quickstart) — Gradio Quickstart (inglés).

## Observaciones

- `%pip install transformers torch gradio timm Pillow` en el Colab (instala la **última versión** de `transformers`, es decir, **v5**; algunos modelos de visión necesitan `timm`).
- Ejecutamos la demo en **Colab** (GPU T4 gratuita) en vez de un Space con ZeroGPU: Hugging Face exige que la cuenta tenga **más de 30 días** para usar ZeroGPU, y en CPU los modelos de visión van lentos.
- Primera descarga de un modelo puede tardar; después se reutiliza desde la caché.
- Usa imágenes pequeñas para no saturar la RAM; en Colab gratuito activa la GPU T4 en *Runtime*.

## Fuentes y atribución

- Contenido adaptado de los apuntes de visión por computador del curso IABD (José Manuel Pérez) y del tutorial de **Gradio** de **Aitor Medrano** (CC BY-NC-SA 4.0): https://aitor-medrano.github.io/iabd/hf/gradio.html
- [HF Tasks — visión por computador](https://huggingface.co/tasks)
- Documentación de `pipeline`: https://huggingface.co/docs/transformers/main_classes/pipelines

---
sesion: "39"
titulo: "Datasets: limpieza, persistencia y publicación"
fecha: 2026-12-02
duracion: 120 min
---

# Sesión 39 · Datasets: limpieza, persistencia y publicación (02/12/2026)

![Mapa de los Datasets en HF](../assets/images/39/01_hf_datasets_designer.png)

El paquete **`datasets`** de Hugging Face es una potente herramienta para **acceder, compartir y procesar conjuntos de datos (datasets)** de IA para una amplia gama de tareas, que incluyen:

- Procesamiento del Lenguaje Natural (PLN)
- Visión por computador
- Procesamiento de audio

Está diseñado para manejar **grandes volúmenes de datos** de manera eficiente mediante el uso de **mapeo de memoria** y el formato [**Apache Arrow**](https://arrow.apache.org/), lo que permite trabajar con datos que superan la RAM disponible.

!!! info "Apache Arrow" 
    Apache Arrow define un formato de memoria columnar independiente del lenguaje para datos planos y anidados, organizado para operaciones analíticas eficientes en hardware moderno como CPU y GPU. El formato de memoria Arrow también admite lecturas sin copia para un acceso a datos ultrarrápido sin sobrecarga de serialización.
    
    El proyecto del formato Apache Arrow comenzó en febrero de 2016, centrándose en cargas de trabajo de análisis columnar en memoria. A diferencia de formatos de archivo como Parquet o CSV, que especifican cómo se organizan los datos en el disco, Arrow se centra en cómo se organizan los datos en la memoria.
    ![](../assets/images/39/02_hf_datasets_arrow_vs_parquet_format.png)
    
    Los creadores buscan consolidar Arrow como un formato estándar en memoria para el análisis de cargas de trabajo. Estos fundamentos atraen a numerosos colaboradores de proyectos como Pandas, Spark, Cassandra, Apache Calcite, Dremio e Ibis.

> **Objetivo:** profundizar en la librería `datasets`: cargar, limpiar, persistir y publicar un dataset en el Hub, resolviendo una actividad guiada paso a paso.
>

## Qué vas a aprender

| # | Al terminar la sesión serás capaz de… |
|---|---|
| 1 | Cargar datos locales y remotos (CSV/JSON/JSONL) y dividirlos en *splits* |
| 2 | Limpiar y transformar con `select`, `filter`, `map` y operaciones de columnas |
| 3 | Crear un dataset desde cero y pasarlo a pandas |
| 4 | Persistir en Arrow/Parquet/CSV/JSON y volver a cargarlo |
| 5 | Publicar en el Hub con `push_to_hub` y su *dataset card* |
| 6 | Trabajar con datos grandes (streaming) y multimedia (audio) |

## Cuaderno de la sesión

[Abrir en Colab](https://colab.research.google.com/github/jmperez-profesor/hf/blob/main/docs/sesiones/sesion39_datasets2.ipynb){ .md-button } · [ver en el sitio](sesion39_datasets2.ipynb)

---

## Actividad 1 · Publica un dataset de SQuAD-es

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 2.5p). Resolvemos, **paso a paso**, el reto completo: cargar, limpiar, persistir y publicar el dataset **SQuAD-es** (preguntas y respuestas en español). Cada nivel introduce un poco de teoría y a continuación lo aplicamos.

| Nivel | Tarea |
|---|---|
| 🟢 1 | Descarga y explora SQuAD-es |
| 🟢 2 | Divide *train* en train/test |
| 🟡 3 | Añade la columna `num_paragraphs` |
| 🟡 4 | Filtra (>10 párrafos) y persiste en Parquet |
| 🔴 5 | Publica en el Hub |

???+ example "¿Qué es SQuAD-es-v2.0?"
    **SQuAD-es-v2.0** es la traducción automática al español del conjunto de datos **SQuAD 2.0** (*Stanford Question Answering Dataset*), diseñada para tareas de comprensión lectora y respuesta a preguntas (*extractive question answering*) en español.

    **Características principales**

    - **Preguntas no respondibles**: al igual que SQuAD 2.0, incluye preguntas cuya respuesta no aparece en el contexto, obligando a los modelos a abstenerse o detectar cuándo no hay respuesta.
    - **Generación mediante traducción y alineación**: se construye aplicando traducción automática y alineación de respuestas (Translate-Align-Retrieve / TAR) para conservar la posición de la respuesta dentro del pasaje traducido.
    - **Variantes de tamaño**: existen versiones más amplias (más cobertura pero más ruido de traducción) y versiones filtradas reducidas (`-small`), con menos errores de alineación o traducción.

    **Recursos y uso habitual**

    - **Paper de referencia**: *Automatic Spanish Translation of the SQuAD Dataset for Multilingual Question Answering* (arXiv).
    - **Dataset en Hugging Face**: disponible en [`ccasimiro/squad_es`](https://huggingface.co/datasets/ccasimiro/squad_es).
    - **Modelos ajustados**: se usa habitualmente para hacer *fine-tuning* de modelos en español (BERT/BETO o multilingües), por ejemplo [`mrm8488/bert-base-spanish-wwm-cased-finetuned-spa-squad2-es`](https://huggingface.co/mrm8488/bert-base-spanish-wwm-cased-finetuned-spa-squad2-es).

### Nivel 1 · Descarga y explora SQuAD-es

SQuAD (*Stanford Question Answering Dataset*) son artículos de Wikipedia con preguntas y respuestas. Usamos su versión en español, que tienes **comprimida en el repositorio** (`assets/resources/`). La función [`load_dataset`](https://huggingface.co/docs/datasets/main/en/package_reference/loading_methods) carga archivos indicando el **formato** y los **datos**:

```python
from datasets import load_dataset

# Los datos están comprimidos en el repositorio (assets/resources/)
ficheros = {
    "train": "../assets/resources/train-v2.0-es.json.gz",
    "val": "../assets/resources/dev-v2.0-es.json.gz",
}

# field="data" desenvuelve el array anidado del JSON
squad = load_dataset("json", data_files=ficheros, field="data")
print(squad)
```

Salida:

```
DatasetDict({
    train: Dataset({ features: ['title', 'paragraphs'], num_rows: 442 })
    val:   Dataset({ features: ['title', 'paragraphs'], num_rows: 35 })
})
```

Cada registro tiene un `title` y una lista de `paragraphs`; dentro de cada párrafo hay `context` y `qas` (preguntas y respuestas):

```python
print(squad["train"][0]["title"])          # Beyoncé Knowles
print(squad["train"][0]["paragraphs"][0])  # {'context': ..., 'qas': [...]}
```

> 💡 **¿Por qué `field="data"`?** El JSON guarda todo bajo una clave `"data"`; ese parámetro le dice a `datasets` que desenvuelva ese nivel y trate sus elementos como filas.
>
> 💡 **Archivos comprimidos**: `datasets` descomprime automáticamente `.gz`/`.zip`/`.tar`. Comprimimos los JSON para que pesen menos en el repo (de ~45 MB a ~9 MB).

### Nivel 2 · Divide train en train/test

El dataset ya trae `train` y `val`. Para obtener también un `test`, dividimos `train` con [`train_test_split`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.train_test_split):

```python
split = squad["train"].train_test_split(test_size=0.1, seed=42)
print(split)
# DatasetDict({ train: 397, test: 45 })
```

> 💡 **`test_size`** puede ser `float` (proporción 0–1) o `int` (número absoluto). Si lo omites, se usa `0.25`.

### Nivel 3 · Añade la columna `num_paragraphs`

La función [`map`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.map) aplica una transformación a cada registro. Para crear una columna, devolvemos un diccionario con la clave nueva:

```python
def num_paragraphs(reg):
    return {"num_paragraphs": len(reg["paragraphs"])}

train = split["train"].map(num_paragraphs)
print(train[0]["num_paragraphs"])   # p. ej. 12
```

> 💡 `map` admite `batched=True` para procesar por lotes (más rápido), y convive con `add_column`, `rename_columns` y `select_columns` para gestionar columnas.

### Nivel 4 · Filtra y persiste

[`filter`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.filter) se queda con los registros que cumplen una condición:

```python
filtrado = train.filter(lambda x: x["num_paragraphs"] > 10)

# quitamos la columna auxiliar (select_columns conserva las columnas que indicas)
filtrado = filtrado.select_columns(["title", "paragraphs"])

# persistimos en Parquet
filtrado.to_parquet("squad-es.parquet")
```

> 💡 **Arrow vs Parquet**: **Arrow** es el formato **en memoria** (columnar, rápido); **Parquet** es el formato **en disco** (comprimido, para almacenar). `to_parquet`/`to_csv`/`to_json` guardan en disco; `save_to_disk` guarda en Arrow.
>
> ⚠️ En `datasets` 3.x se deprecó `remove_columns` en favor de `select_columns` (indicas las columnas que **conservas**), y `rename_column` (singular) en favor de `rename_columns`.

### Nivel 5 · Publica en el Hub

Autentícate con un **token de escritura** y publica con [`push_to_hub`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.push_to_hub):

```python
from huggingface_hub import login
login()   # token de escritura (o: hf auth login, o la variable HF_TOKEN)

filtrado.push_to_hub("tu-usuario/squad-es")                 # público
# filtrado.push_to_hub("tu-usuario/squad-es", private=True) # privado
```

Completa la **dataset card** (README) con metadatos: `size_categories`, `license`, `task_categories` y la descripción de los campos.

**Entregable:** un **PDF** con capturas del proceso (una por cada nivel) y la **URL** del dataset publicado en el Hub.

| Nivel | Qué debe verse en las capturas | Puntos |
|---|---|---|
| 🟢 1 | El `DatasetDict` cargado (`print(squad)`) | 0,5 |
| 🟢 2 | La división train/test (`print(split)`) | 0,25 |
| 🟡 3 | La columna `num_paragraphs` añadida | 0,5 |
| 🟡 4 | El filtrado (>10) y el `.parquet` generado | 0,5 |
| 🔴 5 | La URL + la *dataset card* publicada | 0,75 |

---

## Actividad 2 · Streaming de ImageNet

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 0.5p). Carga en *streaming* el dataset [imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) y muestra la **etiqueta** de los primeros 5 elementos.

```python
from datasets import load_dataset

# ⚠️ imagenet-1k es un gated dataset: acepta sus términos antes de cargarlo
imagenet = load_dataset("ILSVRC/imagenet-1k", split="train", streaming=True)
for ejemplo in imagenet.take(5):
    print(ejemplo["label"])
```

> ℹ️ Con `streaming=True` no descargas el dataset completo: recorres los ejemplos al vuelo, uno a uno.
>
> 🔄 **¿ImageNet te pide aceptar términos?** Usa [`cifar10`](https://huggingface.co/datasets/cifar10) como alternativa pública (misma idea, sin gating): `load_dataset("cifar10", streaming=True)`.

---

## Actividad 3 · Une vuelos y aeropuertos

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 1p). Tenemos un dataset de [vuelos retrasados](../assets/resources/dataset_flights.csv) y otro de [aeropuertos](../assets/resources/dataset_airports.csv). Se pide: **unir** ambos (para que los vuelos incluyan el nombre y la región del aeropuerto), persistir **sin repetidos** en Arrow y **publicar**.

```python
import pandas as pd
from datasets import Dataset

vuelos = pd.read_csv("../assets/resources/dataset_flights.csv", sep=";")
aeropuertos = pd.read_csv("../assets/resources/dataset_airports.csv", sep=";")

# unir: nombre y región del aeropuerto de salida
vuelos = vuelos.merge(
    aeropuertos[["code", "name", "region"]],
    left_on="dep_airport_code", right_on="code",
).rename(columns={"name": "dep_name", "region": "dep_region"}).drop(columns="code")

# unir: aeropuerto de llegada
vuelos = vuelos.merge(
    aeropuertos[["code", "name", "region"]],
    left_on="arr_airport_code", right_on="code",
).rename(columns={"name": "arr_name", "region": "arr_region"}).drop(columns="code")

# sin repetidos y a Dataset
vuelos = vuelos.drop_duplicates()
ds = Dataset.from_pandas(vuelos)

# persistir en Arrow
ds.save_to_disk("vuelos_aeropuertos")

# publicar (token de escritura)
# from huggingface_hub import login
# login()
# ds.push_to_hub("tu-usuario/vuelos-aeropuertos")
```

**Entregable:** la URL del dataset publicado + el código de la unión.

---

## Ampliación

### Streaming · datasets que no caben en RAM

Con `streaming=True` obtienes un [`IterableDataset`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.IterableDataset), que se recorre al vuelo sin cargarlo entero:

```python
stream = load_dataset("bigcode/the-stack-v2", "Dockerfile", split="train", streaming=True)
print(next(iter(stream)))    # primer elemento, sin cargar todo
muestra = stream.take(100)   # solo 100 ejemplos
```

> ⚠️ `bigcode/the-stack-v2` es un *gated dataset*: hay que aceptar sus términos y hacer `hf auth login` antes de cargarlo.

### Limpiar a fondo: `shuffle`, `select` y pandas

```python
barajado = train.shuffle(seed=42)          # barajar (reproducible con seed)
tres = barajado.select([5, 10, 15])        # filas concretas
df = barajado.to_pandas()                  # pasar a pandas y volver
```

> 💡 **¿Por qué `seed` fija?** La semilla hace el barajado **reproducible**: misma `seed` → mismo orden en cada ejecución. Imprescindible para comparar experimentos y depurar.

### Crear un dataset desde cero

```python
from datasets import Dataset

datos = [{"texto": "me encanta", "label": 1}, {"texto": "no me gusta", "label": 0}]
ds = Dataset.from_list(datos)   # o from_dict(...), o Dataset.from_pandas(df)
```

### Datasets de audio

```bash
pip install "datasets[audio]"
```

```python
minds = load_dataset("PolyAI/minds14", name="es-ES", split="train")
print(minds["audio"][0])   # {'array': ..., 'sampling_rate': 8000, 'path': ...}

# crear un dataset de audio propio
from datasets import Dataset, Audio
audio_ds = Dataset.from_dict({"audio": ["a.wav", "b.wav"]}).cast_column("audio", Audio())

# o desde una carpeta con metadata.csv
# ds = load_dataset("audiofolder", data_dir="ruta/a/la/carpeta")
```

---

## Ejercicios de autoevaluación

**1.** ¿Qué diferencia hay entre un `Dataset` y un `IterableDataset`?

??? tip "Solución"
    `Dataset` carga todo en memoria (acceso aleatorio); `IterableDataset` (streaming) recorre los datos al vuelo, sin cargarlos completos.

**2.** ¿Por qué `map(batched=True)` es más rápido?

??? tip "Solución"
    Procesa por lotes en vez de ejemplo a ejemplo, aprovechando la vectorización y reduciendo la sobrecarga de Python.

**3.** En `datasets` 3.x, ¿qué método sustituye a `remove_columns`?

??? tip "Solución"
    `select_columns`, que conserva las columnas indicadas (en vez de eliminar).

**4.** ¿Qué hace `push_to_hub` y qué necesitas?

??? tip "Solución"
    Sube el dataset (y su card) al Hub; necesitas un token de escritura (`login()`).

**5.** ¿Qué es `field="data"` al cargar un JSON?

??? tip "Solución"
    Desenvuelve la clave `"data"` del JSON para usar sus elementos como filas del dataset.

## 🎬 Vídeos de la sesión

- [Capítulo 5 del LLM Course oficial de HF (español)](https://huggingface.co/learn/llm-course/es/chapter5/1) — carga, `map`/`filter`, `train_test_split` y subida al Hub.
- [Capítulo 5 del NLP Course de HF](https://huggingface.co/learn/nlp-course/chapter5/1) — profundización en `datasets` (inglés).

## Observaciones

- En Colab gratuito usa subconjuntos (`shuffle` + `select`) para ir rápido.
- Los *gated datasets* (`bigcode/the-stack-v2`) requieren aceptar términos + login.

## Fuentes y atribución

- Documentación oficial de `datasets`: https://huggingface.co/docs/datasets
- Apartados adaptados de **Aitor Medrano** (CC BY-NC-SA 4.0): https://aitor-medrano.github.io/iabd/hf/datasets.html

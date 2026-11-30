---
sesion: "39"
titulo: "Datasets: limpieza, persistencia y publicación"
fecha: 2026-12-02
duracion: 120 min
---

# Sesión 39 · Datasets: limpieza, persistencia y publicación (02/12/2026)

> **Objetivo:** profundizar en la librería `datasets`: cargar desde varias fuentes, limpiar y transformar, persistir en disco y publicar en el Hub, incluyendo datos multimedia.
>
> Formato: ~30 min de explicación · ~75 min de notebook guiado · ~15 min de reto.

## Qué vas a aprender

| # | Al terminar la sesión serás capaz de… |
|---|---|
| 1 | Cargar datos locales y remotos (CSV/JSON/JSONL, comprimidos) y dividirlos en *splits* |
| 2 | Limpiar y transformar con `select`, `filter`, `map` (con *batches*) y operaciones de columnas |
| 3 | Crear un dataset desde cero (`from_dict`/`from_list`) y pasarlo a pandas |
| 4 | Persistir en Arrow/Parquet/CSV/JSON y volver a cargarlo |
| 5 | Publicar en el Hub con `push_to_hub` y completar su *dataset card* |
| 6 | Cargar y crear datasets de audio (`Audio`, `audiofolder`) |

## Cuaderno de la sesión

[Abrir en Colab](https://colab.research.google.com/github/jmperez-profesor/hf/blob/main/docs/sesiones/sesion39_datasets2.ipynb){ .md-button } · [ver en el sitio](sesion39_datasets2.ipynb)

---

## 1 · Cargar datos (local y remoto)

La función [`load_dataset`](https://huggingface.co/docs/datasets/main/en/package_reference/loading_methods) carga archivos en distintos formatos indicando el tipo y los datos:

```python
from datasets import load_dataset

# CSV & TSV
csv = load_dataset("csv", data_files="mis_datos.csv")
# Texto
txt = load_dataset("text", data_files="mis_datos.txt")
# JSON & JSONL
json = load_dataset("json", data_files="mis_datos.jsonl")
```

Para cargar **varios *splits*** a la vez, pasa un diccionario `{"train": ..., "test": ...}`:

```python
ficheros = {"train": "train.jsonl", "test": "test.jsonl"}
ds = load_dataset("json", data_files=ficheros)
# DatasetDict({ train: ..., test: ... })
```

Si el archivo está **comprimido** (`.zip`, `.gz`, `.tar`), `datasets` lo descomprime automáticamente. Y si está en una **URL remota**, se descarga solo:

```python
url = "https://.../datos/"
ds = load_dataset("json", data_files={"train": url + "train.jsonl", "val": url + "val.jsonl"})
```

### Dividir en splits

Si solo tienes un conjunto, usa [`train_test_split`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.train_test_split):

```python
dividido = ds["train"].train_test_split(test_size=0.1)
# DatasetDict({ train: 90%, test: 10% })
```

> 💡 **`test_size`** puede ser un `float` (proporción 0–1) o un `int` (número absoluto de ejemplos). Si lo omites, se usa `0.25`.

### Cargar en streaming

Si el dataset no cabe en RAM, usa `streaming=True` para obtener un [`IterableDataset`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.IterableDataset):

```python
stream = load_dataset("bigcode/the-stack-v2", "Dockerfile", split="train", streaming=True)
print(next(iter(stream)))   # primer elemento, sin cargar todo
muestra = stream.take(100)  # solo 100 ejemplos
```

> ⚠️ `bigcode/the-stack-v2` es un *gated dataset*: antes de cargarlo hay que aceptar sus términos y hacer `hf auth login`.

---

## 2 · Limpiar y transformar

De forma similar a pandas/Spark, manipulamos el contenido del `Dataset`.

```python
# barajar y coger una muestra
barajado = ds["train"].shuffle(seed=42)
```

> 💡 **¿Por qué `seed` fija?** La semilla hace el barajado **reproducible**: misma `seed` → mismo orden en cada ejecución. Imprescindible para comparar experimentos y depurar sin que cambie el orden.

### Filas: `select` y `filter`

```python
tres = barajado.select([5, 10, 15])          # posiciones concretas
seis = barajado.select(range(6))             # las 6 primeras

empieza_b = barajado.filter(lambda x: x["title"].startswith("B"))
```

### Columnas: `add_column`, `rename_columns`, `select_columns`

```python
ds = ds.add_column("nueva", ["x"] * len(ds))
ds = ds.rename_columns({"nueva": "renombrada"})   # ← rename_columns (plural)
ds = ds.select_columns(["title", "context"])      # ← select_columns (en vez de remove_columns)
```

> 💡 En `datasets` 3.x se **deprecó `remove_columns`** en favor de `select_columns` (indicas las columnas que **conservas**), y `rename_column` (singular) en favor de `rename_columns`.

### `map`: transformación a medida

```python
def minusculas(reg):
    return {"title": reg["title"].lower()}

ds = ds.map(minusculas)
```

### `map` con *batches* (mucho más rápido)

Con `batched=True`, la función recibe un **diccionario de listas**:

```python
def minusculas_batch(batch):
    return {"title": [t.lower() for t in batch["title"]]}

ds = ds.map(minusculas_batch, batched=True)
```

### Pasar a pandas

```python
df = ds.to_pandas()      # DataFrame de pandas
# ... transformaciones con pandas ...
ds2 = Dataset.from_pandas(df)
```

---

## 3 · Crear un dataset desde cero

```python
from datasets import Dataset

# desde una lista de diccionarios
datos = [{"texto": "me encanta", "label": 1}, {"texto": "no me gusta", "label": 0}]
ds = Dataset.from_list(datos)          # o from_dict(...)

print(ds)
# Dataset({ features: ['texto', 'label'], num_rows: 2 })
```

También desde un DataFrame de pandas:

```python
ds = Dataset.from_pandas(df)
```

---

## 4 · Persistir

Al cargar, `datasets` cachea en disco (formato Apache Arrow). Para **guardar** el resultado de nuestras transformaciones:

> 💡 **Arrow vs Parquet**: **Arrow** es un formato **en memoria** (columnar, acceso sin copia, rápido); **Parquet** es un formato **en disco** (comprimido, pensado para almacenar). `datasets` usa Arrow en memoria y te deja persistir a Parquet/CSV/JSON en disco.

```python
ds.save_to_disk("mi_dataset")          # Arrow (rápido, comprimido)
ds.to_parquet("mi_dataset.parquet")    # Parquet
ds.to_csv("mi_dataset.csv")            # CSV
ds.to_json("mi_dataset.jsonl")         # JSONL

# recargar
from datasets import load_from_disk
ds = load_from_disk("mi_dataset")
```

---

## 5 · Publicar en el Hub

Autentícate con un **token de escritura**:

```python
from huggingface_hub import login
login()     # o: hf auth login  (o la variable HF_TOKEN)
```

Y publica con [`push_to_hub`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.push_to_hub):

```python
ds.push_to_hub("tu-usuario/mi-dataset")              # público
# ds.push_to_hub("tu-usuario/mi-dataset", private=True)  # privado

# varios splits
train.push_to_hub("tu-usuario/mi-dataset", split="train")
val.push_to_hub("tu-usuario/mi-dataset", split="validation")
```

Completa la **dataset card** (README) con metadatos: `size_categories`, `license`, `task_categories`, descripción de campos, etc.

---

## 6 · Datasets de audio

Instala las dependencias de audio:

```bash
pip install "datasets[audio]"
```

Carga un dataset con audios:

```python
minds = load_dataset("PolyAI/minds14", name="es-ES", split="train")
print(minds["audio"][0])
# {'array': ..., 'sampling_rate': 8000, 'path': '...'}
```

Crea un dataset propio a partir de rutas de audio:

```python
from datasets import Dataset, Audio

audio_ds = Dataset.from_dict({"audio": ["a.wav", "b.wav"]}).cast_column("audio", Audio())
```

O directamente desde una carpeta con un `metadata.csv`:

```python
ds = load_dataset("audiofolder", data_dir="ruta/a/la/carpeta")
```

---

## Actividad guiada · Publica un dataset de SQuAD-es

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 2.5p). Completa los **5 niveles** sobre el dataset de **SQuAD-es** (preguntas y respuestas en español), solo con Python. Cada nivel desbloquea el siguiente.

| Nivel | Tarea |
|---|---|
| 🟢 1 | Descarga y explora SQuAD-es (datos remotos de train + validación) |
| 🟢 2 | Divide *train* en train/test con `train_test_split` |
| 🟡 3 | Añade la columna `num_paragraphs` (cantidad de párrafos) |
| 🟡 4 | Filtra los registros con **más de 10 párrafos** y persiste en **Parquet** |
| 🔴 5 | Publica en el Hub con su *dataset card* |

```python
# Plantilla de la actividad guiada
from datasets import load_dataset

url = "https://raw.githubusercontent.com/ccasimiro88/TranslateAlignRetrieve/master/SQuAD-es-v2.0/"
ficheros = {"train": url + "train-v2.0-es.json", "val": url + "dev-v2.0-es.json"}

# Nivel 1: cargar (field="data" para el JSON anidado)
squad = load_dataset("json", data_files=ficheros, field="data")

# Nivel 2: dividir train en train/test
split = squad["train"].train_test_split(test_size=0.1)

# Nivel 3: columna con la cantidad de párrafos
split["train"] = split["train"].map(lambda x: {"num_paragraphs": len(x["paragraphs"])})

# Nivel 4: filtrar >10 párrafos, quitar la columna y persistir en Parquet
filtrado = split["train"].filter(lambda x: x["num_paragraphs"] > 10)
filtrado = filtrado.select_columns(["title", "paragraphs"])   # select_columns (no remove_columns)
filtrado.to_parquet("squad-es.parquet")

# Nivel 5: publicar (necesita token de escritura)
# from huggingface_hub import login
# login()
# filtrado.push_to_hub("tu-usuario/squad-es")
```

> 🔗 Relacionado: el [**proyecto integrador de visión**](../recursos/proyecto_vision.md) usa estos mismos pasos con imágenes.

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

## 🎬 Vídeos de la sesión

- [Capítulo 5 del LLM Course oficial de HF (español)](https://huggingface.co/learn/llm-course/es/chapter5/1) — carga, `map`/`filter`, `train_test_split` y subida al Hub.
- [Capítulo 5 del NLP Course de HF](https://huggingface.co/learn/nlp-course/chapter5/1) — profundización en `datasets` (inglés).

## Observaciones

- En Colab gratuito usa subconjuntos (`shuffle` + `select`) para ir rápido.
- Los *gated datasets* (`bigcode/the-stack-v2`) requieren aceptar términos + login.

## Fuentes y atribución

- Documentación oficial de `datasets`: https://huggingface.co/docs/datasets
- Apartados adaptados de **Aitor Medrano** (CC BY-NC-SA 4.0): https://aitor-medrano.github.io/iabd/hf/datasets.html

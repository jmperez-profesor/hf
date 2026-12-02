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

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 2.5p). Resolvemos, **paso a paso**, la actividad 1 completa: cargar, limpiar, persistir y publicar el dataset **SQuAD-es** (preguntas y respuestas en español). Cada parte introduce un poco de teoría y a continuación lo aplicamos.
>
> 1. Descarga los datos de *SquadES* considerando que los datos remotos son los de entrenamiento y validación.
> 2. Con los datos de entrenamiento, divídelos en entrenamiento y pruebas.
> 3. Tras ello, sobre el dataset de entrenamiento, añade una columna a los datos de entrenamiento con la cantidad de párrafos.
> 4. Filtra los datos de entrenamiento para que el *dataset* sólo contenga aquellos registros que tienen más de 10 párrafos.
> 5. Elimina la columna con la cantidad de párrafos.
> 6. Persiste todo el dataset en formato Parquet.
> 7. Finalmente, publica en *Hugging Face*, editando la tarjeta y poniendo un documento de ejemplo en la documentación.


| Parte | Tarea |
|---|---|
| 🟢 1 | Descarga y explora SQuAD-es |
| 🟢 2 | Divide *train* en train/test |
| 🟡 3 | Añade la columna `num_paragraphs` |
| 🟡 4 | Filtra (>10 párrafos) |
| 🟡 5 | Elimina columna cantidad de párrafos |
| 🔴 6 | Persiste en Parquet |
| 🔴 7 | Publica en el Hub |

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

## 📂 Plantilla del ejercicio
```python title="actividad1.py"
from datasets import load_dataset

# Parte 1: Descargar y explorar


# Parte 2: Dividir en train/test


# Parte 3: Añadir columna con cantidad de párrafos


# Parte 4: Filtrar (más de 10 párrafos)


# Parte 5: Eliminar la columna de cantidad de párrafos


# Parte 6: Persistir en Parquet


# Parte 7: Publicar en Hugging Face

```


### Parte 1 · Descarga y explora SQuAD-es

#### Cargando datos

Para cargar datos, haremos uso de la función [`load_dataset()`](https://huggingface.co/docs/datasets/v2.18.0/en/package_reference/loading_methods#datasets.load_dataset) de la librería [*Datasets*](https://huggingface.co/docs/datasets/index). Si fuera necesaria instalarla, mediante `pip` haríamos:

``` bash
pip install datasets
```

Podemos cargar archivos con diferentes formatos indicando el formato y los datos:

``` python 
# CSV & TSV
load_dataset("csv", data_files="mis_datos.csv")
# Texto
load_dataset("text", data_files="mis_datos.txt")
# JSON & JSONL
load_dataset("json", data_files="mis_datos.jsonl")
```
Si descargamos los archivos y los colocamos en la misma carpeta que el siguiente *script*, podemos realizar una carga local de los datos:

``` python title="squad-es-local.py" linenums="1" hl_lines="3"
from datasets import load_dataset

squad_dataset = load_dataset("json", data_files="train-v2.0-es.json", field="data")

print(squad_dataset)
```

> 💡 **¿Por qué `field="data"`?** El JSON guarda todo bajo una clave `"data"`; ese parámetro le dice a `datasets` que desenvuelva ese nivel y trate sus elementos como filas.
>

Tras ejecutarlo, nos muestra que al cargar el *dataset* ha creado un *split* para *train*, con la cantidad de filas y las columnas contenidas dentro de un [`DatasetDict`](https://huggingface.co/docs/datasets/package_reference/main_classes#datasets.DatasetDict):

``` bash linenums="1"
Generating train split: 442 examples [00:00, 1211.02 examples/s]
DatasetDict({
    train: Dataset({
        features: ['title', 'paragraphs'],
        num_rows: 442
    })
})
```

Si queremos obtener más información, podemos mostrar las características:

``` python linenums="1" hl_lines="1"
print(squad_dataset["train"].features)
# {'title': Value(dtype='string', id=None),
#  'paragraphs': [
#     {'context': Value(dtype='string', id=None),
#      'qas': [
#         {'answers': [{'answer_start': Value(dtype='int64', id=None), 'text': Value(dtype='string', id=None)}],
#          'id': Value(dtype='string', id=None),
#          'is_impossible': Value(dtype='bool', id=None),
#          'plausible_answers': [{'answer_start': Value(dtype='int64', id=None), 'text': Value(dtype='string', id=None)}],
#          'question': Value(dtype='string', id=None)}]
#     }
#  ]
# }
```

Y al tratarse de un diccionario, podemos navegar mediante los corchetes para, por ejemplo, recuperar parte de los datos:

``` python linenums="1" hl_lines="1 3"
print(squad_dataset["train"][0]["title"])
# Beyoncé Knowles
print(squad_dataset["train"][0]["paragraphs"][0])
# {'context': 'Beyoncé Giselle Knowles-Carter (nacida el 4 de septiembre de 1981)..',
 # 'qas': [
    # {'answers': [{'answer_start': 246, 'text': 'a finales de 1990'}],
    #  'id': '56be85543aeaaa14008c9063', 'is_impossible': False, 'plausible_answers': None, 'question': '¿Cuándo Beyonce comenzó a ser popular?'},
    # {'answers': ...
```

Cuando cargamos un *dataset*, realmente queremos cargar los datos de entrenamiento y los de validación. Para ello, le pasaremos un diccionario con los diferentes archivos para `train` y para `val`:

``` python linenums="1"
ficheros_datos = {"train": "train-v2.0-es.json", "val": "dev-v2.0-es.json"}
squad_dataset_train = load_dataset("json", data_files=ficheros_datos, field="data")
```

Obteniendo:

``` python
DatasetDict({
    train: Dataset({
        features: ['title', 'paragraphs'],
        num_rows: 442
    })
    val: Dataset({
        features: ['title', 'paragraphs'],
        num_rows: 35
    })
})
```
Si queremos cargar únicamente una de las partes, le pasaremos el parámetro `split` con el valor deseado:

``` python linenums="1" hl_lines="1"
ficheros_datos = {"train": "train-v2.0-es.json", "val": "dev-v2.0-es.json"}
squad_dataset_train = load_dataset("json", data_files=ficheros_datos, field="data", split="train")
print(squad_dataset_train)
```

Si el *dataset* está en un archivo comprimido en *gzip*, *zip* o *tar*, la librería descomprimirá los datos automáticamente:

``` python linenums="1" hl_lines="1"
ficheros_datos = {"train": "train-v2.0-es.json.zip", "val": "dev-v2.0-es.json.zip"}
squad_dataset_trainval = load_dataset("json", data_files=ficheros_datos, field="data")
print(squad_dataset_trainval)
```

### Cargando en Pandas

Si estamos trabajando con *Pandas* y queremos cargar un archivo que está en un *dataset* de *Hugging Face*, podemos utilizar la librería de `huggingface_hub` para crear, eliminar, actualizar y recuperar información de los repositorios.

Por ejemplo, para cargar un dataset CSV con Pandas podríamos hacer:

``` python title="cargando_en_pandas.py" linenums="1" hl_lines="9"
from huggingface_hub import hf_hub_download
import pandas as pd

REPO_ID = "aitor-medrano/iabd"
FICHERO = "cp_train.csv"

# 1. Descarga UN archivo (cp_train.csv) del repo de datasets "aitor-medrano/iabd"
#    a la caché local de Hugging Face y devuelve la RUTA LOCAL de ese archivo.
ruta_local = hf_hub_download(repo_id=REPO_ID, filename=FICHERO, repo_type="dataset")

# 2. Pandas lee ESE archivo local y crea un DataFrame (en RAM).
dataset = pd.read_csv(ruta_local)

print(dataset)
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 3214 entries, 0 to 3213
# Data columns (total 3 columns):
#  #   Column   Non-Null Count  Dtype  
# ---  ------   --------------  -----  
#  0   formula  3214 non-null   object 
#  1   T        3214 non-null   float64
#  2   Cp       3214 non-null   float64
# dtypes: float64(2), object(1)
# memory usage: 75.5+ KB
```

### Cargando en streaming

Si el *dataset* ocupa varios gigas, con modelos como BERT o GPT, puede que no quepan en memoria RAM. Para ello, la librería *datasets* gestiona los datos como ficheros mapeados en memoria realizando un [*streaming*](https://huggingface.co/docs/datasets/stream) de los datos.

<figure style="align: center;">
    <img src="../assets/images/39/03hf-streaming.gif" alt="Streaming de un dataset" width="800px">
    <figcaption>Streaming de un dataset - https://huggingface.co/docs/datasets/stream</figcaption>
</figure>

Para este apartado, vamos a utilizar parte de un dataset con código encontrado en *GitHub* de los diferentes lenguajes de programación, conocido como [BigCode](https://huggingface.co/datasets/bigcode/the-stack-v2).

!!! info "Gated dataset"
    El *dataset* de *BigCode* está configurado para pedir las credenciales de los usuarios que los utilizan. Esto se conoce como un [Gated dataset](https://huggingface.co/docs/hub/datasets-gated). Es por ello que tenemos que hacer login en *Hugging Face* antes de poder descargarlo.

???+ example "¿Qué es BigCode (The Stack v2)?"
    **The Stack v2** (`bigcode/the-stack-v2`) es un dataset masivo de **código fuente** recopilado de GitHub, creado por el proyecto [BigCode](https://www.bigcode-project.org/) (colaboración de Hugging Face y ServiceNow, con Software Heritage).

    **Qué contiene**

    - Archivos de **código fuente** en más de 600 lenguajes (Python, Java, JavaScript, Dockerfile…), con su contenido y metadatos.
    - Por cada archivo guarda campos como `path` (ruta), `language`, `detected_licenses` (licencias detectadas), `license_type`, `repo_name`, `star_events_count` (estrellas del repo), fechas, etc.

    **Para qué se usa**

    - Es la base con la que se entrenan los **modelos de código** (como StarCoder), que generan o completan código.
    - En esta sesión usamos solo el subconjunto **Dockerfile** (~1 GB) para que sea manejable y para practicar *streaming*.

En nuestro caso, nos vamos a centrar en archivos `DockerFile` para que el dataset sea asumible (alrededor de 1Gb). Así pues, cargamos los datos:

``` python 
from datasets import load_dataset

bigcode_dataset = load_dataset("bigcode/the-stack-v2", "Dockerfile", split="train")
print(bigcode_dataset)
# Dataset({
#     features: ['blob_id', 'directory_id', 'path', 'content_id', 'detected_licenses', 'license_type', 'repo_name', 'snapshot_id', 'revision_id', 'branch_name', 'visit_date', 'revision_date', 'committer_date', 'github_id', 'star_events_count', 'fork_events_count', 'gha_license_id', 'gha_event_created_at', 'gha_created_at', 'gha_language', 'src_encoding', 'language', 'is_vendor', 'is_generated', 'length_bytes', 'extension'],
#     num_rows: 4155925
# })
```

> 💡 **Sin `streaming`**: `load_dataset(...)` devuelve un **`Dataset`** (estilo mapa). Descarga e indexa **todo** el dataset (~4M de filas) y permite acceder a cualquier fila directamente (`bigcode_dataset[0]`).

Y el contenido de un documento:

``` json
{
   "blob_id":"a29dd2b33082d2b98541c66ba3620ae054991503",
   "directory_id":"71568d223947f51cb007a8564e5f808e0987779e",
   "path":"/src/Dapr/GameServer.Host/Dockerfile",
   "content_id":"072b3138be512a71cf4e8bbbdb657497e808d2f6",
   "detected_licenses":[
      "MIT",
      "LicenseRef-scancode-unknown-license-reference"
   ],
   "license_type":"permissive",
   "repo_name":"devblack/OpenMU",
   "snapshot_id":"8cdc521178da47c9c7d2daa502dc71688835fd0a",
   "revision_id":"1064b0dca1a491bc28f325e42ca6b97d406d6558",
   "branch_name":"refs/heads/master",
   "visit_date":Timestamp("2023-04-07 10:56:30.043316"),
   "revision_date":Timestamp("2023-03-17 20:32:25"),
   "committer_date":Timestamp("2023-03-17 20:32:25"),
   "github_id":None,
   "star_events_count":0,
   "fork_events_count":0,
   "gha_license_id":None,
   "gha_event_created_at":None,
   "gha_created_at":None,
   "gha_language":None,
   "src_encoding":"UTF-8",
   "language":"Dockerfile",
   "is_vendor":false,
   "is_generated":false,
   "length_bytes":709,
   "extension":""
}
```
Si ahora cargamos el *dataset* mediante *streaming*, pasándole el parámetro `streaming=True`, en vez de recuperar un Dataset, obtendremos un `IterableDataset`:

``` python title="cargando_en_streaming.py"
from datasets import load_dataset

streaming_dataset = load_dataset("bigcode/the-stack-v2", "Dockerfile", split="train", streaming=True)
print(streaming_dataset)
# Resolving data files: 100%|█████████████████████████████████████████████████| 976/976 [00:00<00:00, 1064.36it/s]
# IterableDataset({
#     features: ['blob_id', 'directory_id', 'path', 'content_id', 'detected_licenses', 'license_type', 'repo_name', 'snapshot_id', 'revision_id', 'branch_name', 'visit_date', 'revision_date', 'committer_date', 'github_id', 'star_events_count', 'fork_events_count', 'gha_license_id', 'gha_event_created_at', 'gha_created_at', 'gha_language', 'src_encoding', 'language', 'is_vendor', 'is_generated', 'length_bytes', 'extension'],
#     n_shards: 1
# })
```

> 💡 **Con `streaming=True`**: devuelve un **`IterableDataset`**. No carga el dataset completo: lo recorre **al vuelo**. No puedes acceder por índice (`streaming_dataset[0]` ❌), solo **iterar** (`next(iter(...))`, `take()`, `map()`…).

Como sugiere el nombre, para acceder a los elementos del `IterableDataset` necesitamos iterar sobre él:

``` python
print(next(iter(streaming_dataset)))
```

> ⏳ **La primera vez tarda**: `next(iter(...))` es el primer acceso real al dataset, que **descarga el primer *shard***. Con `bigcode/the-stack-v2` (976 shards) puede tardar unos segundos o un par de minutos; las siguientes veces son casi instantáneas (queda cacheado). Si se queda colgado mucho rato, revisa el login del *gated dataset* (`hf auth login`).

Los elementos de un *dataset* en *streaming*  se pueden procesar al vuelo mediante la función `map` o `filter`. Por ejemplo, para pasar a mayúsculas el campo `license_type` haríamos:

``` python {linenums="1" hl_lines="7"}
def mayusLicencias(registro):
    registro["license_type"] = registro["license_type"].upper()
    return registro

mapped_dataset = streaming_dataset.map(mayusLicencias)

print(next(iter(mapped_dataset)))
# ... 'detected_licenses': ['MIT', ...], 'license_type': 'PERMISSIVE', 'repo_name': 'devblack/OpenMU' ...
```

!!! danger "Al vuelo"
    Debemos tener en cuenta que la transformación se realizará al recorrer el *dataset*, no al invocar a los métodos `map` o `filter`.

Otras opciones son utilizar las operaciones [`take()`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.IterableDataset.take), [`shuffle()`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.IterableDataset.shuffle) o [`skip()`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.IterableDataset.skip) dentro del `IterableDataset` para trabajar con muestras pequeñas de los datos cargados:

``` python {linenums="1"}
muestra = streaming_dataset.take(100)
muestra_aleatoria = streaming_dataset.shuffle(seed=42, buffer_size=1000).take(500)
rango = streaming_dataset.skip(1000).take(100)
```

Más información en <https://huggingface.co/docs/datasets/stream> y <https://huggingface.co/docs/datasets/about_mapstyle_vs_iterable>.


#### Parte 1 del ejercicio - Carga remota

Si el *dataset* está almacenado en una URL remota, podemos cargarlos directamente:

```python  title="actividad1.py" linenums="1"
from datasets import load_dataset

# Parte 1: Descargar y explorar
url = "https://raw.githubusercontent.com/ccasimiro88/TranslateAlignRetrieve/refs/heads/master/SQuAD-es-v2.0/"

ficheros_datos = {
    "train": url + "train-v2.0-es.json",
    "val": url + "dev-v2.0-es.json",
}
squad = load_dataset("json", data_files=ficheros_datos, field="data")

print(squad)
```
> 💡 **Al ejecutarlo no funcionará porque debemos instalar dos librerías relacionadas con acceso remoto como `requests` y `aiohttp`**

```bash
pip install requests aiohttp
```
> 💡 **Ejemplo extra · comprimido en remoto**: si el archivo comprimido (`.gz`/`.zip`/`.tar`) está alojado en **GitHub** o en tu plataforma (Aules, Drive…), `datasets` lo descarga y descomprime automáticamente. Por ejemplo, los mismos JSON comprimidos de este curso (de ~45 MB a ~9 MB):

```python
url = "https://raw.githubusercontent.com/jmperez-profesor/hf/main/docs/assets/resources/"
ficheros = {"train": url + "train-v2.0-es.json.gz", "val": url + "dev-v2.0-es.json.gz"}
squad_comp = load_dataset("json", data_files=ficheros, field="data")
print(squad_comp)
```

### Parte 2 · Divide train en train/test

El dataset ya trae `train` y `val`. Para obtener también un `test`, dividimos `train` con [`train_test_split`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.train_test_split):

```python
split = squad["train"].train_test_split(test_size=0.1, seed=42)
print(split)
# DatasetDict({ train: 397, test: 45 })
```

> 💡 **`test_size`** es la proporción del **test** (no del train): puede ser `float` (proporción 0–1) o `int` (número absoluto). Si lo omites, se usa `0.25`.
>
> Aquí: `test_size=0.1` → **45 filas de test** (10 %) y **397 de train** (90 %). `split["train"]` = **entrenamiento** · `split["test"]` = **pruebas**.

Si en vez de cargar por separado los datos de entrenamiento y los de test, tenemos un único conjunto de datos, podemos dividirlo mediante el método [`Dataset.train_test_split()`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.train_test_split) indicando el tamaño, por ejemplo, de los datos de test:

```python title="squad-es-split.py" 
from datasets import load_dataset

squad_dataset = load_dataset("json", data_files="train-v2.0-es.json", field="data", split="train")

squad_split_dataset = squad_dataset.train_test_split(test_size=0.1)

print(squad_split_dataset)
```
#### Tamaño de la división de prueba: ```test_size (numpy.random.Generator, opcional)``` 
- Si es `float`, debe estar entre 0.0 y 1.0 y representar la proporción del conjunto de datos que se incluirá en la división de prueba. 
- Si es `int`, representa el número absoluto de muestras de prueba. 
- Si es `None`, el valor se establece en el complemento del tamaño de entrenamiento. 
- Si `train_size` también es `None`, se establecerá en 0.25.

De manera que pasamos de un dataset de 442 filas a uno dividido en 397 para entrenamiento y 45 para test:

``` python {linenums="1"}
DatasetDict({
    train: Dataset({
        features: ['title', 'paragraphs'],
        num_rows: 397
    })
    test: Dataset({
        features: ['title', 'paragraphs'],
        num_rows: 45
    })
})
```
### Parte 3 · Añade la columna `num_paragraphs` al dataset de Entrenamiento

Antes de proceder con la manipulación debemos entender cómo se pueden limpiar los datos, filtrarlos, manipularlos y/o añadir o eliminar columnas.

De forma similar a *Pandas* o *Spark*, podemos manipular el contenido de los objetos `Dataset`.

#### Limpiando

El primer paso debería ser barajar los datos para *desordenarlos* y coger una muestra. Para ello, emplearemos [`Dataset.shuffle()`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.shuffle):

> 📌 A partir de aquí, `squad` es el dataset cargado en la Parte 1 del ejercicio, `split` la división de la Parte 2, y `train = split["train"]`.

```Python {linenums="1" hl_lines="4"}
train = split["train"]
print(train[0]["title"]) # Beyoncé Knowles

train_shuffled = train.shuffle(seed=333)
print(train_shuffled[0]["title"]) # Carnaval
```

???+ example "¿Por qué se usa seed (semilla) fija de 333 en el método shuffle()?"
    ```python
    train_shuffled = train.shuffle(seed=333)
    ```
    Se usa una semilla fija (seed) en el método shuffle() para garantizar reproducibilidad.

    **✅ ¿Qué significa esto?**

    - Cuando barajas datos, el orden resultante depende de un generador aleatorio.
    - Si no se fija una semilla, cada ejecución produce un orden distinto.
    - Al establecer `seed=333`:
        - El generador aleatorio se inicializa siempre igual.
        - El orden barajado será idéntico en cada ejecución, lo que permite reproducir experimentos.

    **✅ ¿Por qué es importante en Machine Learning?**

    - **Consistencia**: Si compartes código con otros, obtendrán el mismo resultado.
    - **Depuración**: Puedes repetir pruebas sin que el orden cambie.
    - **Comparación** justa: Cuando evalúas modelos, necesitas que los datos sean los mismos en cada experimento.

#### Seleccionando filas

Para recuperar filas, usaremos el método `Dataset.select()` pasándole un iterador con las posiciones a seleccionar:

```Python {linenums="1"}
tres_filas = train_shuffled.select([5,10,15])
seis_filas = train_shuffled.select(range(6))
```

Si queremos seleccionar las filas por algún criterio específico, debemos emplear `Dataset.filter()` y funciones *lambda*:

```Python {linenums="1"}
empieza_por_b_filas = train_shuffled.filter(lambda x: x["title"].startswith("B"))
for i in range(empieza_por_b_filas.num_rows):
    print(empieza_por_b_filas[i]["title"])
# Beidou _ Navigation _ Satellite _ System (en inglés)
# Biodiversidad
# Boston ...
```
#### Trabajando con columnas

Al trabajar con columnas, podemos añadir una nueva mediante `Dataset.add_column()`, cambiarles el nombre con `Dataset.rename_columns()` o quedarnos solo con algunas con `Dataset.select_columns()`:

``` python {linenums="1" hl_lines="2 7 12"}
nueva_columna = ["nueva"] * train_shuffled.num_rows
train_shuffled = train_shuffled.add_column(name="inicial", column=nueva_columna)
# Dataset({
#     features: ['title', 'paragraphs', 'inicial'],
#     num_rows: 397
# })
train_shuffled = train_shuffled.rename_columns({"inicial": "modificada"})
# Dataset({
#     features: ['title', 'paragraphs', 'modificada'],
#     num_rows: 397
# })
train_shuffled = train_shuffled.select_columns(["title", "paragraphs"])
# Dataset({
#     features: ['title', 'paragraphs'],
#     num_rows: 397
# })
```

#### Trabajando con map

Y la joya de la corona es la función [`Dataset.map()`](https://huggingface.co/docs/datasets/v2.18.0/en/package_reference/main_classes#datasets.Dataset.map) para aplicar una transformación a medida.
Por ejemplo, si queremos modificar todos los títulos y pasarlos a minúscula haremos:

```python title="squad-map.py"
# Reutilizamos `train` (cargado antes). No hace falta volver a cargar el dataset.
def titulo_minus(registro):
    return {"title": registro["title"].lower()}

train_minus = train.map(titulo_minus)

# Mostramos 5 elementos
print(train_minus.shuffle(seed=987)["title"][:5])
# ['marshall', 'ascensor', 'kanye', 'bbc televisión', 'florida']
```

Mediante la función `map` también podemos crear nuevas columnas a partir de los valores de otras. Por ejemplo, añadimos una nueva característica con la cantidad de párrafos y quitamos toda la información existente previamente de los párrafos:

```python {linenums="1"}
# Añadimos nueva columna
num_parrafos = train.map(lambda x: {"num_paragraphs": len(x["paragraphs"])})
# Borramos la antigua
num_parrafos = num_parrafos.select_columns(["title", "num_paragraphs"])
print(num_parrafos.shuffle(seed=987)[:5])
# {'title': ['Marshall', 'Ascensor', 'Kanye', 'BBC Televisión', 'Florida'], 'num_paragraphs': [51, 52, 79, 31, 35]}
```

¿Y si queremos ordenar los párrafos por la cantidad de párrafos? Para ello, podemos utilizar `Dataset.sort()`:

```python {linenums="1"}
num_parrafos_ordenados = num_parrafos.sort("num_paragraphs")

print(num_parrafos_ordenados[:3]) # tres primeros
# {'title': ['Tono _ (música)', 'Uva', 'Letra _ case'], 'num_paragraphs': [10, 10, 12]}

print(num_parrafos_ordenados[-3:]) # tres últimos
# {'title': ['American Idol (en inglés).', 'Nueva York', 'Budismo'], 'num_paragraphs': [127, 148, 149]}
```

#### Trabajando con *batches*

El método [`Dataset.map()`](https://huggingface.co/docs/datasets/v2.18.0/en/package_reference/main_classes#datasets.Dataset.map) admite el argumento `batched` que, si se establece en `True`, hace que envíe un lote de datos a la función `map` a la vez (el tamaño del lote es configurable mediante el parámetro `batch_size`, pero por defecto es de 1000). Al indicar `batched=True`, la función `map` recibe un diccionario con los campos del conjunto de datos, pero cada valor es ahora una lista de valores, y no un único valor, y del mismo modo, devuelve un diccionario con los campos que queremos actualizar o añadir a nuestro conjunto de datos, y una lista de valores.

Por ello, debemos modificar la función que realiza el `map` para que trabaje con un diccionario de listas.

Para el siguiente ejemplo, comparamos el tiempo de ejecución de `map` normal frente a `map` con *batches*, sobre los mismos JSON de la actividad:

```python title="squad-map-batch.py" linenums="1"
from datasets import load_dataset
import time

# URL base de los datos (constante)
URL_BASE = "https://raw.githubusercontent.com/jmperez-profesor/hf/main/docs/assets/resources/"

URL_TRAIN = URL_BASE + "train-v2.0-es.json.gz"
URL_VAL = URL_BASE + "dev-v2.0-es.json.gz"

# Cargamos los mismos JSON de la actividad (equivale a train = split["train"])
train = load_dataset(
    "json",
    data_files={"train": URL_TRAIN, "val": URL_VAL},
    field="data",
    split="train",
)

def titulo_minus(registro):
    return {"title": registro["title"].lower()}

inicio = time.time()
train_minus = train.map(titulo_minus)          # normal
# Map: 100%|...| 397/397 [00:00<00:00, ... examples/s]
fin = time.time()
print(f"map normal: {fin - inicio:.3f} s")

def titulo_minus_batch(batch):
    return {"title": [t.lower() for t in batch["title"]]}

inicio = time.time()
train_minus = train.map(titulo_minus_batch, batched=True)   # con batches (más rápido)
# Map: 100%|...| 397/397 [00:00<00:00, ... examples/s]
fin = time.time()
print(f"map con batches: {fin - inicio:.3f} s")
```

#### Uso de Pandas

Para facilitar la conversión entre diferentes formados, podemos usar el método [`Dataset.set_format()`](https://huggingface.co/docs/datasets/v2.18.0/en/package_reference/main_classes#datasets.Dataset.set_format) para modificar el formato de salida (por ejemplo, a `pandas`, `numpy`, `torch`, `tensorflow`, `jax`, ...), sin modificar el formato original del dataset (el cual es *Apache Arrow* - `arrow`).

Como ejemplo independiente, cargamos **SQuAD-es en su versión aplanada** (columnas `id`, `title`, `context`, `question`, `answers`), distinta del JSON anidado de la actividad, y lo pasamos a *Pandas*:

``` python {linenums="1"}
from datasets import load_dataset

squad_flat = load_dataset("ccasimiro/squad_es", split="train")

print(squad_flat[0])
squad_flat.set_format("pandas")
df = squad_flat[:]
print(df.shape) # (130313, 5)

# Otra forma
df2 = squad_flat.to_pandas()
print(df2.info())
# <class 'pandas.core.frame.DataFrame'>
# RangeIndex: 130313 entries, 0 to 130312
# Data columns (total 5 columns):
#  #   Column    Non-Null Count   Dtype 
# ---  ------    --------------   ----- 
#  0   id        130313 non-null  object
#  1   title     130313 non-null  object
#  2   context   130313 non-null  object
#  3   question  130313 non-null  object
#  4   answers   130313 non-null  object
# dtypes: object(5)
# memory usage: 5.0+ MB

# Y realizar consultas sobre los datos, por ejemplo, la 5 preguntas con más respuestas
print(df2.groupby("title")["answers"].count().nlargest(5))
# title
# Reina                         883
# Nueva York                    817
# American Idol (en inglés).    790
# Beyoncé Knowles               753
# Universidad                   738
```

Y para volver a tener un objeto `Dataset`, podemos utilizar el método [`Dataset.from_pandas()`](https://huggingface.co/docs/datasets/v2.18.0/en/package_reference/main_classes#datasets.Dataset.from_pandas) o resetear el *dataset* que teníamos mediante [`Dataset.reset_format()`](https://huggingface.co/docs/datasets/v2.18.0/en/package_reference/main_classes#datasets.Dataset.reset_format):

``` python {linenums="1"}
squad_transformed = Dataset.from_pandas(df)
squad_original = squad_flat.reset_format()
```
#### Parte 3 del ejercicio: Añade la columna `num_paragraphs` al dataset de entrenamiento

La función [`map`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.map) aplica una transformación a cada registro. Para crear una columna, devolvemos un diccionario con la clave nueva:

```python title="actividad1.py"
#Parte 3. Añade la columna `num_paragraphs` al dataset de Entrenamiento
def num_paragraphs(reg):
    return {"num_paragraphs": len(reg["paragraphs"])}

train = split["train"].map(num_paragraphs)
print(train[0]["num_paragraphs"])   # p. ej. 12
```

> 💡 `map` admite `batched=True` para procesar por lotes (más rápido), y convive con `add_column`, `rename_columns` y `select_columns` para gestionar columnas.

### Parte 4 · Filtra (más de 10 párrafos)

[`filter`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.filter) se queda con los registros que cumplen una condición:

```python
filtrado = train.filter(lambda x: x["num_paragraphs"] > 10)
print(filtrado)
```

### Parte 5 · Elimina la columna `num_paragraphs`

Quitamos la columna auxiliar con [`select_columns`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.select_columns) (conserva las columnas que indicas):

```python
filtrado = filtrado.select_columns(["title", "paragraphs"])
print(filtrado.column_names)   # ['title', 'paragraphs']
```

> ⚠️ En `datasets` 3.x se deprecó `remove_columns` en favor de `select_columns` (indicas las columnas que **conservas**), y `rename_column` (singular) en favor de `rename_columns`.

### Parte 6 · Persiste en Parquet

```python
filtrado.to_parquet("squad-es.parquet")
```

> 💡 **Arrow vs Parquet**: **Arrow** es el formato **en memoria** (columnar, rápido); **Parquet** es el formato **en disco** (comprimido, para almacenar). `to_parquet`/`to_csv`/`to_json` guardan en disco; `save_to_disk` guarda en Arrow.

### Parte 7 · Publica en el Hub

![Dataset squad-es de Aitor Medrano](../assets/images/39/04-hf-dataset-squad-es-aitor.png)

Ejemplo del [Dataset](https://huggingface.co/datasets/aitor-medrano/midatasetpushed) publicado por Aitor Medrano publicado en el hub de Hugging Face.

Autentícate con un **token de escritura** y publica con [`push_to_hub`](https://huggingface.co/docs/datasets/main/en/package_reference/main_classes#datasets.Dataset.push_to_hub):

```python
from huggingface_hub import login
login()   # token de escritura (o: hf auth login, o la variable HF_TOKEN)

filtrado.push_to_hub("tu-usuario/squad-es")                 # público
# filtrado.push_to_hub("tu-usuario/squad-es", private=True) # privado
```

Completa la **dataset card** (README) con metadatos: `size_categories`, `license`, `task_categories` y la descripción de los campos.

**Entregable:** un **PDF** con capturas del proceso (una por cada parte) y la **URL** del dataset publicado en el Hub.

| Parte | Qué debe verse en las capturas | Puntos |
|---|---|---|
| 🟢 1 | El `DatasetDict` cargado (`print(squad)`) | 0,5 |
| 🟢 2 | La división train/test (`print(split)`) | 0,25 |
| 🟡 3 | La columna `num_paragraphs` añadida | 0,5 |
| 🟡 4 | El filtrado (>10 párrafos) | 0,25 |
| 🟡 5 | La columna `num_paragraphs` eliminada | 0,25 |
| 🔴 6 | El `.parquet` generado | 0,25 |
| 🔴 7 | La URL + la *dataset card* publicada | 0,5 |

---

## Creando un dataset desde cero

Si en vez de cargar un *dataset*, tenemos que crear uno, el primer paso será obtener los datos.

Ya sea mediante peticiones a URL externas con la librería `requests`, accediendo a bases de datos relacionales, por ejemplo, mediante *SQLAlchemy* o a *MongoDB* mediante `PyMongo`, lo más normal es crear una estructura de datos mediante una lista o un diccionario y luego crear el *dataset* a partir del mismo.

Así pues, si en vez de cargar un *dataset* queremos crear uno desde cero, podemos hacer uso de `Dataset.from_dict()` o `Dataset.from_list()` dependiendo de donde tengamos los datos. Por ejemplo, vamos a conectarnos a *MongoDB* y creamos una lista con todos los datos. A partir de la lista, generamos un *Dataset*:

```python title="dataset-mongodb.py" 
from datasets import Dataset
from pymongo import MongoClient

cliente = MongoClient('mongodb+srv://iabd:iabdiabd@cluster0.dfaz5er.mongodb.net')

# Vamos a trabajar con la colección grades de sample_training
iabd_db = cliente.sample_training
grades_coll = iabd_db.grades

# Creamos un dataset vacío mediante una lista
documentos = []

# Recuperamos todas las calificaciones
cursor = grades_coll.find({})
for document in cursor:
    del document["_id"]  # Quitamos el ObjectId
    documentos.append(document)

print(f"Recuperados {len(documentos)} documentos de MongoDB")

print(documentos[0])  # Mostramos el primer documento

mongo_dataset = Dataset.from_list(documentos)
print(mongo_dataset)
# Dataset({
#     features: ['student_id', 'scores', 'class_id'],
#     num_rows: 100000
# })
```

O si queremos almacenar los datos de forma temporal, por ejemplo, podemos hacer uso de *Pandas*:

```Python 
df = pd.DataFrame.from_records(documentos)
df.to_json("grades-docs.jsonl", orient="records", lines=True)
jsonl_dataset = load_dataset("json", data_files="grades-docs.jsonl", split="train")
```
## Actividad 2 · Streaming de ImageNet

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 0.5p). Carga en *streaming* el dataset [imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) y muestra la **etiqueta** de los primeros 5 elementos.

> 💡 **Pistas**: usa `streaming=True` para no descargar el dataset completo (lo recorres al vuelo). `imagenet-1k` es un *gated dataset* (acepta sus términos); si no puedes acceder, usa `cifar10` como alternativa pública.

**Entregable:** en el mismo PDF, una **captura** con el código de *streaming* y la salida mostrando **las 5 etiquetas**.

---

## Actividad 3 · Une vuelos y aeropuertos

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / 1p). Tenemos un dataset de [vuelos retrasados](../assets/resources/dataset_flights.csv) y otro de [aeropuertos](../assets/resources/dataset_airports.csv). Se pide: **unir** ambos (para que los vuelos incluyan el nombre y la región del aeropuerto), persistir **sin repetidos** en Arrow y **publicar**.

> 💡 **Pistas**: los CSV usan `;` como separador. Cárgalos con `pandas` y une con `merge` por el código de aeropuerto (salida y llegada). Después: `drop_duplicates` → `Dataset.from_pandas` → `save_to_disk` (Arrow) → `push_to_hub`.

**Entregable:** en el mismo PDF, una **captura** con el código de la unión y la **URL** del dataset publicado.

---

## Actividad 4 · Une zips y estados de MongoDB (opcional)

> 🎯 (RAPIA.3 / CEPIA.3b, CEPIA.3c / opcional). Sobre la base de datos **MongoDB** de `sample_training` (disponible en los datos de muestra de *MongoAtlas*):
>
> **a)** Carga los datos de los estados de `states.js`.
> **b)** Realiza una *join* entre las colecciones `zips` y `states`.
> **c)** Persiste los datos (**sin elementos repetidos**) en un dataset en formato **JSON**.
> **d)** Publícalo en **Hugging Face**.

> 💡 **Pistas**: conéctate a `sample_training` con `pymongo` (como en el ejemplo de "Creando un dataset desde cero"). Para unir `zips` con `states`, el `zips` ya contiene el campo `state` (la abreviatura del estado); `states` relaciona cada abreviatura con el nombre completo. Carga ambas en *Pandas* y haz `merge` por el campo del estado, o resuelve la unión en Python con un diccionario. Después: elimina duplicados (`drop_duplicates` / `set`) → `Dataset.from_pandas` → `to_json` (formato JSON) → `push_to_hub`.

**Entregable:** en el mismo PDF, una **captura** con el código de la unión y la **URL** del dataset publicado.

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

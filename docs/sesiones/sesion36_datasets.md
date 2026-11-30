---
sesion: "36"
titulo: "La librería Datasets"
fecha: 2026-11-30
duracion: 120 min
---

# Sesión 36 · La librería Datasets (30/11/2026)

> **Objetivo:** cargar, transformar y publicar datos listos para entrenar.

## Qué vas a aprender

| # | Al terminar la sesión serás capaz de… |
|---|---|
| 1 | Cargar datasets del Hub y de CSV/JSON locales (`load_dataset`) |
| 2 | Transformar con `map`, `filter`, `select`, `train_test_split` y `class_encode_column` |
| 3 | Explicar Arrow, caché y streaming, y pasar datos a pandas/PyTorch |
| 4 | Crear, persistir y publicar un dataset propio en el Hub |

## Cuaderno de la sesión

[Abrir en Colab](https://colab.research.google.com/github/jmperez-profesor/hf/blob/main/docs/sesiones/sesion36_datasets.ipynb){ .md-button } · [ver en el sitio](sesion36_datasets.ipynb)

## 1 · Cargar datos

```mermaid
flowchart LR
    H[Hub / CSV / JSON] --> L[load_dataset]
    L --> T[map / filter / split]
    T --> E[Trainer]
    T --> P[push_to_hub]
```

```python
from datasets import load_dataset

dataset = load_dataset("stanfordnlp/imdb")              # desde el Hub
local = load_dataset("csv", data_files="resenas.csv")   # CSV local
remoto = load_dataset("json", data_files="https://.../datos.json")  # URL
print(dataset)   # DatasetDict con splits train/test
```

## 2 · Transformar

```python
def tokenizar(ejemplo):
    return tokenizer(ejemplo["text"], truncation=True, padding="max_length")

tokenizado = dataset.map(tokenizar, batched=True)          # aplicar a todo
filtrado = dataset.filter(lambda e: len(e["text"]) > 50)   # filtrar
subconjunto = dataset["train"].select(range(1000))         # quedarse con N filas
split = dataset["train"].train_test_split(test_size=0.2)   # particionar
split = split.class_encode_column("label")                 # label: str → int
```

- **Arrow:** formato columnar eficiente; los datos se cachean en disco.
- **Streaming:** para datasets que no caben en memoria (`load_dataset(..., streaming=True)`), devuelve un `IterableDataset` (se recorre con `next(iter(...))` y se procesa al vuelo).
- **`.to_pandas()`** lo convierte a un DataFrame de pandas; **`set_format("torch")`** pasa a tensores; **`DataCollatorWithPadding`** hace padding dinámico por lote.

## 3 · Crear, persistir y publicar

```python
from datasets import Dataset

datos = [{"texto": "me encanta", "label": 1}, {"texto": "no me gusta", "label": 0}]
ds = Dataset.from_list(datos)          # o from_dict(...)

ds.save_to_disk("mi_dataset")          # Arrow (rápido, comprimido)
ds.to_parquet("mi_dataset.parquet")    # o to_csv / to_json
from datasets import load_from_disk
ds = load_from_disk("mi_dataset")
```

Para **publicarlo en el Hub** (token de escritura):

```python 
from huggingface_hub import login
login()                                # pega tu token
ds.push_to_hub("tu-usuario/mi-dataset")
```

## Datasets en el Hub

Además, *Hugging Face* ofrece un entorno para la utilización y publicación de [*datasets*](https://huggingface.co/datasets), organizados por categorías, tamaños, lenguajes y licencias de uso:

![Datasets en Hugging Face](../assets/images/36/00_hf-datasets.png)

Por ejemplo, uno de los *datasets* más utilizados al estudiar redes neuronales es el [MNIST](https://docs.ultralytics.com/es/datasets/classify/mnist) que contiene 70.000 imágenes de 28x28 en blanco y negro con los dígitos transcritos. 

!!! info "MNIST (Modified National Institute of Standards and Technology)"
    Es un conjunto de datos de referencia estándar en visión por computadora y *machine learning* para clasificar dígitos manuscritos del 0 al 9. Se considera el equivalente al "Hola Mundo" para entrenar y probar modelos de clasificación de imágenes.

Como podemos observar, el entorno ofrece previsualización de todas las columnas, así como la posibilidad de utilizar el *dataset* con unas pocas líneas de código:

![MNIST Hugging Face](../assets/images/36/aitor_01hf-datasets-mnist.png)

Anteriormente, si queríamos usar el [**dataset**](https://huggingface.co/datasets/ylecun/mnist), podíamos pulsar sobre el botón *Use in Datasets library* y veríamos un código parecido a esto:

```python 
from datasets import load_dataset

mnist_dataset = load_dataset("ylecun/mnist")
print(mnist_dataset)
```

El problema es que el visor de datos completo no está disponible. Solo se muestra una vista previa de las filas.

![MNIST Hugging Face](../assets/images/36/aitor_01hf-datasets-mnist-error.png)

También podemos codificar el siguiente fragmento de código Python:

```python title="datasets-mnist.py" linenums="1" hl_lines="3"
from datasets import load_dataset

mnist_dataset = load_dataset("ylecun/mnist")
print(mnist_dataset)
# DatasetDict({
#     train: Dataset({
#         features: ['image', 'label'],
#         num_rows: 60000
#     })
#     test: Dataset({
#         features: ['image', 'label'],
#         num_rows: 10000
#     })
# })
```
Antes de nada debemos instalar la librería *datasets* en nuestro entorno virtual: 

```bash
pip install datasets
```

Y si queremos acceder a una imagen:

![Imagen de MNIST](../assets/images/36/aitor_5.png)

```python
imagen = mnist_dataset["train"]["image"][0]
etiqueta = mnist_dataset["train"]["label"][0]
print(etiqueta) # 5
print(imagen) #<PIL.PngImagePlugin.PngImageFile image mode=L size=28x28 at 0x7F8C4B2D1A90>
imagen.show() # Muestra la imagen del dígito 5
```

Además, al abstraer los datos dentro de la librería *datasets*, se crea la estructura de datos necesaria para entrenar los modelos más fácilmente mediante la clase [`Trainer`](https://huggingface.co/docs/transformers/main/en/trainer) que facilita realizar el mismo proceso de *fine-tuning* a diferentes modelos (esto lo estudiaremos más adelante en la sesión sobre *fine-tuning*).

### FashionMNIST: conjunto de datos de imágenes de artículos de Zalando

![Fashion-MNIST (Zalando)](../assets/images/36/00_hf_datasets_zalando.png)

[**Fashion-MNIST**](https://huggingface.co/datasets/zalando-datasets/fashion_mnist) es un conjunto de datos de imágenes de artículos de Zalando, que consta de un conjunto de entrenamiento de 60000 ejemplos y un conjunto de prueba de 10000 ejemplos. Cada ejemplo es una imagen en escala de grises de 28x28 píxeles, asociada a una etiqueta de entre 10 clases. El objetivo de Fashion-MNIST es reemplazar directamente el conjunto de datos MNIST original para la evaluación comparativa de algoritmos de aprendizaje automático. Comparte el mismo tamaño de imagen y estructura en las divisiones de entrenamiento y prueba.

Fashion-MNIST se originó en 2017 como un sustituto directo y más desafiante del clásico dataset MNIST (dígitos escritos a mano), porque este último se había vuelto demasiado fácil para los algoritmos modernos.

**¿Por qué se originó?**

Los investigadores de Zalando Research (Han Xiao, Kashif Rasul y Roland Vollgraf) crearon este conjunto de datos por tres motivos principales:

- **MNIST era demasiado fácil**. Los modelos básicos de aprendizaje automático ya superaban el 97 % de precisión y las redes convolucionales alcanzaban el 99,7 %, por lo que dejó de servir para diferenciar qué algoritmos eran realmente mejores.
- **Exceso de uso**. La comunidad científica dependía tanto de MNIST como prueba inicial ("si no funciona en MNIST, no funcionará en nada") que líderes del sector como Ian Goodfellow y François Chollet pidieron abandonarlo.
- **Falta de realismo**. Reconocer dígitos manuscritos no refleja los problemas visuales complejos del mundo real, mientras que las prendas de vestir tienen texturas y siluetas mucho más sutiles entre sí.

Para facilitar la transición, Zalando mantuvo exactamente el mismo formato que MNIST: 70.000 imágenes en escala de grises de 28×28 píxeles divididas en 10 clases.

**¿Para qué puede ser útil?**

- **Evaluación comparativa (Benchmarking)**. Permite probar y comparar rápidamente nuevas arquitecturas de redes neuronales (como CNNs o Vision Transformers) sin necesitar grandes recursos de cómputo, ya que el dataset ocupa apenas ~36 MB.
- **Educación y prototipado**. Funciona como el nuevo "Hola Mundo" de la visión por computador para enseñar clasificación multiclase, ajuste de hiperparámetros y técnicas de Transfer Learning.
- **Explicabilidad de la IA (XAI)**. Se emplea para investigar qué partes exactas de una imagen mira un modelo para distinguir prendas parecidas (por ejemplo, diferenciar una camisa de una camiseta o un abrigo de un jersey).

**Caso de uso concreto: Robótica asistencial y manipulación de prendas**

Aunque Fashion-MNIST es un dataset de laboratorio y no se usa directamente en producción sin preprocesar las fotos reales, sirve como base para entrenar sistemas de visión en entornos reales.

Un ejemplo documentado en la literatura científica (publicado en [*Sensors / PMC*](https://pmc.ncbi.nlm.nih.gov/articles/PMC9739239/)) es el desarrollo de robots de asistencia doméstica y social encargados de ayudar a personas mayores o con movilidad reducida a vestirse y organizar su ropa:

- **El problema**. Un robot necesita identificar qué tipo de prenda tiene delante (un pantalón, un jersey, una camiseta) antes de decidir por dónde agarrarla y cómo doblarla o colocarla.
- **El papel de Fashion-MNIST**. Los investigadores diseñaron y validaron una arquitectura de red neuronal convolucional profunda (denominada MCNN15) utilizando Fashion-MNIST para alcanzar una precisión del 94,04 % en el reconocimiento de siluetas.
- **Aplicación real**. Una vez validada la capacidad de la arquitectura para distinguir formas textiles complejas en Fashion-MNIST, transfirieron y adaptaron ese mismo modelo para reconocer prendas reales captadas por las cámaras del robot en entornos domésticos.


### Creando nuestro dataset

Aunque ya hemos visto cómo utilizar la librería *datasets* para cargar, filtrar y persistir *datasets*, vamos a ver cómo crear un *dataset* en *HuggingFace* para almacenar los datos. Para ello, el primer paso es crearlo desde el interfaz gráfico: 

![Crear nuevo dataset](../assets/images/36/01_hf_new_dataset.png)

Formulario para crear un nuevo Dataset: 

![Formulario nuevo dataset](../assets/images/36/02_hf_new_dataset.png)

```text
Nombre: iabd
Licencia: cc-by-nc-4.0
Visibilidad: Public
```

A continuación, podemos acceder a la pestaña de "**Files and versions**" y subiremos, por ejemplo, los datos de [`cp_train.csv`](../assets/resources/cp_train.csv), [`cp_test.csv`](../assets/resources/cp_test.csv) y [`cp_val.csv`](../assets/resources/cp_val.csv):

![Files del Dataset](../assets/images/36/03_hf_new_dataset.png)

Hacemos clic en "**+ Contribute**" y posteriormente en "**Upload files**":

![Files del Dataset](../assets/images/36/04_hf_new_dataset.png)

En este formulario debemos subir los 3 ficheros del dataset: [`cp_train.csv`](../assets/resources/cp_train.csv), [`cp_test.csv`](../assets/resources/cp_test.csv) y [`cp_val.csv`](../assets/resources/cp_val.csv). 

![Files del Dataset](../assets/images/36/05_hf_new_dataset.png)

Arrastramos los 3 ficheros a la zona "arrastrable" del formulario de subida: 

![Files del Dataset](../assets/images/36/06_hf_new_dataset.png)

Una vez subidos los ficheros, añadimos un comentario al commit y pulsamos en "**Commit changes to `main`**":

![Files del Dataset](../assets/images/36/07_hf_new_dataset.png)

Posteriormente podremos comprobar que los ficheros se han subido correctamente:

![Files del Dataset subidos](../assets/images/36/08_hf_dataset_files_uploaded.png)

Una vez añadidos los archivos, hacemos clic en "**Dataset card**" y automáticamente se mostrará la información (ya que los nombres de archivos contienen token reconocidos, como `test`, `train`, `val`...). Más información en [https://huggingface.co/docs/datasets/repository_structure](https://huggingface.co/docs/datasets/repository_structure):

![Previsualización del Dataset](../assets/images/36/09_hf_dataset_card.png)

#### Data Studio

[**Data Studio**](https://huggingface.co/docs/hub/data-studio) es la herramienta interactiva integrada en el **Hub de Hugging Face** que permite explorar, filtrar, consultar mediante SQL y editar conjuntos de datos directamente desde el navegador sin necesidad de descargarlos localmente. 

![Previsualización del Dataset](../assets/images/36/10_hf_dataset_studio.png)

**Funciones principales**

- **Edición directa de celdas**. Si tenemos permisos de escritura en un repositorio y los datos están en un único archivo .csv, .tsv o .parquet, podemos modificar valores directamente en la tabla y guardar los cambios mediante un commit sin volver a subir el archivo. [Más información](https://huggingface.co/docs/hub/es/datasets-cell-editing)

![Previsualización del Dataset](../assets/images/36/12_hf_dataset_studio.png)

- **Consola SQL en el navegador**. Ejecuta consultas SQL sobre los datos utilizando DuckDB (WebAssembly) para analizar distribuciones, filtrar valores o extraer subconjuntos específicos sin escribir código local.

![Previsualización del Dataset](../assets/images/36/11_hf_dataset_studio.png)

- **Visor de trazas de agentes (Agent Traces)**. Permite inspeccionar archivos *.jsonl* generados por herramientas como **Claude Code** o **Codex** para revisar sesiones, turnos y llamadas a herramientas paso a paso.

![Dataset Studio visor de traza agéntica](../assets/images/36/10_hf_dataset_studio.png)

- **Exploración de gran escala**. Soporta conjuntos de datos masivos; para archivos en formato Parquet muestra la totalidad de los registros, habilitando funciones avanzadas de ordenación y búsqueda rápida sobre los primeros 5 GB.

!!! info "Apache Parquet"
    Formato de almacenamiento binario y columnar (los datos se guardan por columnas en lugar de por filas).

    - **Ventajas**: Ocupa muy poco espacio en disco gracias a su alta compresión y permite leer datos a gran velocidad. Si solo necesitas consultar una columna de un archivo con cien columnas, Parquet lee únicamente esa columna ignorando el resto.
    - **Desventajas**: No es legible por humanos (si lo abres con un bloc de notas verás caracteres incomprensibles) y requiere herramientas como Python (Pandas/PyArrow), DuckDB o el propio Data Studio para visualizarlo.
    - **Uso ideal**: Datasets masivos, análisis de datos rápido y almacenamiento económico en la nube (es el estándar por defecto en Hugging Face).

![Imagen de Apache Parquet](../assets/images/36/11_hf_dataset_studio_apache_parquet.png)

!!! info "jsonl"
    Formato de texto plano basado en filas, donde cada línea del archivo es un objeto JSON independiente y válido.
    
    - **Ventajas**: Es fácil de leer por humanos y muy sencillo de generar o modificar línea por línea (puedes añadir nuevos registros al final del archivo sin tener que reescribirlo todo). Además, soporta estructuras complejas y anidadas (listas dentro de objetos).
    - **Desventajas**: Ocupa mucho más espacio que Parquet y es más lento de procesar cuando el archivo pesa varios gigabytes.
    - **Uso ideal**: Registros de actividad (logs), conversaciones para entrenar modelos de lenguaje (LLMs) y trazas de agentes de IA.

![Imagen de jsonl](../assets/images/36/11_hf_dataset_studio_jsonl.png)    

#### Editar el fichero `README.md`

Es conveniente editar el archivo `README.md` para añadir información extra como el tamaño del dataset, la licencia o fuera de los metadatos, toda la información que queramos. Para ello, accedemos a "**Files and versions**" y hacemos clic en el fichero **`README.md`**:

![Listado de archivos del Dataset](../assets/images/36/13_hf_dataset_editar_readme.png)

Podemos añadir la siguiente información extra como el tamaño del dataset, la licencia o fuera de los metadatos, toda la información que queramos como, por ejemplo, la descripción de los campos:

![Editar el fichero README.md del dataset](../assets/images/36/15_hf_dataset_editar_readme.png)

```yaml title="README.md" 
---
size_categories:
- 1K<n<10K
---

Extraído de <https://github.com/anthony-wang/BestPractices/tree/master/data>.

Campos:

* Formula (`string`)
* T (`float64`): Temperatura (K)
* CP (`float64`): Capacidad calorífica (J/mol K)
```

**Pestaña "*Files and versions*" con el fichero `README.md` modificado**: 

![Pestaña "Files and versions" con el fichero README.md modificado](../assets/images/36/16_hf_dataset_readme_modificado.png)

**Pestaña "*Dataset Card*" con el fichero `README.md` modificado**: 

![Editar el fichero README.md del dataset](../assets/images/36/17_hf_dataset_card_readme_modificado.png)

Para terminar, si queremos usar nuestro *dataset*, de la misma forma que antes, usaremos el método `load_dataset`, indicando el usuario y el nombre del dataset:

```python title="mi_dataset.py" linenums="1" hl_lines="3"
from datasets import load_dataset

iabd_dataset = load_dataset("jospertor10/iabd")  # cambia "jospertor10" por tu usuario
print(iabd_dataset)
```

Y al ejecutarlo podemos ver la descarga de las tres partes, así como los nombres de las características y la cantidad de filas de cada uno de los *splits*:

```
Downloading readme: 100%|...| 229/229 [00:00<00:00, 478kB/s]
Generating train split: 3214 examples [00:00, 148561.75 examples/s]
Generating validation split: 980 examples [00:00, 530376.51 examples/s]
Generating test split: 370 examples [00:00, 289748.41 examples/s]
DatasetDict({
    train: Dataset({
        features: ['formula', 'T', 'Cp'],
        num_rows: 3214
    })
    validation: Dataset({
        features: ['formula', 'T', 'Cp'],
        num_rows: 980
    })
    test: Dataset({
        features: ['formula', 'T', 'Cp'],
        num_rows: 370
    })
})
```
## Actividad 1 · Crea y publica un dataset del Titanic

Crea un dataset en Hugging Face a partir de los datos de entrenamiento ([`titanic_train.csv`](../assets/resources/titanic_train.csv)) y de prueba ([`titanic_test.csv`](../assets/resources/titanic_test.csv)) del [Titanic](https://www.kaggle.com/c/titanic/data):

1. En el Hub, crea un nuevo **Dataset** y sube los dos CSV (como en el apartado "Creando nuestro dataset").
2. Desde Python, recupéralo con `load_dataset` y muestra sus características:

```python
from datasets import load_dataset

titanic = load_dataset("tu-usuario/titanic")
print(titanic)                     # DatasetDict con los splits train/test
print(titanic["train"].features)   # columnas y tipos
```

**Entregable:** la URL de tu dataset + la salida de los `print` (splits y características).

*(Actividad de Aitor Medrano: RAPIA.3 / CEPIA.3b, CEPIA.3c / 2p.)*

> ⏱️ OPTATIVO: Si te sobra tiempo (o para casa), crea un *dataset* con el CSV [`FuelConsumptionCo2`](https://github.com/kvinlazy/Dataset/blob/master/FuelConsumptionCo2.csv) en tu perfil de Hugging Face junto con toda su información en el *Dataset card*.

## Ejercicios de autoevaluación

**1.** ¿Qué devuelve `load_dataset("imdb")` y qué son los *splits*?

??? tip "Solución"
    Un `DatasetDict` con los subconjuntos ya separados (p. ej. `train` y `test`).

**2.** ¿Para qué sirve `map(..., batched=True)`?

??? tip "Solución"
    Aplica una función a todos los ejemplos por lotes, mucho más rápido que ejemplo a ejemplo.

**3.** ¿Qué es Arrow y qué aporta?

??? tip "Solución"
    El formato columnar de `datasets`: eficiente en memoria/disco y con caché; junto con streaming permite datos grandes.

**4.** ¿Qué diferencia hay entre el formato **Parquet** y el **jsonl**?

??? tip "Solución"
    Parquet es binario y columnar (comprimido y rápido, pero no legible por humanos); jsonl es texto plano por filas, legible y fácil de editar, aunque ocupa más y es más lento en archivos grandes.

**5.** ¿Para qué sirve `push_to_hub` y qué necesitas para usarlo?

??? tip "Solución"
    Sube un dataset a tu repositorio del Hub. Necesitas iniciar sesión con un token de escritura (`login()`).

## 🎬 Vídeos de la sesión

- [Hugging Face: tu puerta de entrada a la IA — Parte 1](https://www.youtube.com/watch?v=49vPqhGO0GY) — DevHack, ~22 min — datasets en Colab: `load_dataset()`, splits, `features`, `map` por batches.
- [Capítulo 5 del LLM Course oficial de HF en español](https://huggingface.co/learn/llm-course/es/chapter5/1) — carga, `map`/`filter`, `train_test_split` y subida al Hub.

## Observaciones

- En Colab gratuito usa subconjuntos (`shuffle` + `select`) para ir rápido.

## Fuentes y atribución

- Documentación oficial de [`datasets`](https://huggingface.co/docs/datasets)
- Apartados para crear/persistir/publicar datasets adaptados de **Aitor Medrano** (CC BY-NC-SA 4.0) sobre [`datasets`](https://aitor-medrano.github.io/iabd/hf/datasets.html) en HF.

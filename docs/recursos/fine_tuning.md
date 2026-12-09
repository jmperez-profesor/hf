# Apunte · Fine-tuning con `Trainer` y `evaluate`

> 📌 Contenido retirado de la sesión 44 (antes "Fine-tuning, profundización y multimodal"). Se conserva aquí por si se retoma en el bloque futuro de LLMs / fine-tuning.

## Transfer learning aplicado

El **fine-tuning** reentrena un modelo preentrenado durante pocas épocas con tus datos. Regla práctica: para tareas genéricas basta con **zero-shot**; cuando tu dominio es específico, **ajusta** el modelo.

```mermaid
flowchart LR
    P[Modelo preentrenado] --> F[Fine-tuning<br/>pocas épocas, tus datos]
    F --> A[Modelo afinado<br/>resuelve TU tarea]
```

## `Trainer` y `evaluate`

```python
from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments
import evaluate, numpy as np

modelo = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=2)

args = TrainingArguments(
    output_dir="./resultados", evaluation_strategy="epoch",
    num_train_epochs=1, per_device_train_batch_size=16,
    fp16=True,                      # precisión mixta (GPU)
)

accuracy = evaluate.load("accuracy")
def metricas(eval_pred):
    logits, etiquetas = eval_pred
    return accuracy.compute(predictions=np.argmax(logits, -1), references=etiquetas)

trainer = Trainer(model=modelo, args=args,
                  train_dataset=tokenizado["train"], eval_dataset=tokenizado["test"],
                  compute_metrics=metricas)
trainer.train()
trainer.evaluate()
```

- `accelerate` + `fp16`/`bf16` aprovechan la GPU.
- Añade `evaluate.load("f1")` para clases desbalanceadas.

## Publicar

```python
modelo.push_to_hub("tu-usuario/mi-modelo")     # genera la model card
tokenizer.push_to_hub("tu-usuario/mi-modelo")
```

## Referencias

- [Capítulo 3 del NLP Course oficial de HF](https://huggingface.co/learn/nlp-course/chapter3/1) — fine-tuning de un modelo preentrenado.
- Documentación de `Trainer`: https://huggingface.co/docs/transformers/training

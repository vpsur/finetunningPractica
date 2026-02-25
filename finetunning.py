from transformers import (
    AutoImageProcessor, 
    AutoModelForImageClassification, 
    TrainingArguments, 
    Trainer
)
from datasets import load_dataset, concatenate_datasets, Image
import numpy as np
import torch
from pydantic import BaseModel, Field
from datasets import interleave_datasets
from transformers import AutoImageProcessor

class FineTuningConfig(BaseModel):
    model_name: str = "google/vit-base-patch16-224"
    batch_size: int = 16
    learning_rate: float = 5e-5
    epochs: int = 10
    image_size: int = 224
    num_labels: int = 1 

config = FineTuningConfig()

processor = AutoImageProcessor.from_pretrained(config.model_name)

def transform_fn(examples):
    # 1. Procesar imágenes a tensores (Normalización + Resize)
    inputs = processor([img.convert("RGB") for img in examples["image"]], return_tensors="pt")
    
    # 2. Preparar la etiqueta (Precio)
    # Importante: El modelo espera que 'labels' sea Float para hacer regresión
    inputs["labels"] = [float(p) for p in examples["price"]]
    return inputs


# 1. Houses Dataset (Emanuele et al. / Houses-Dataset)
# Este suele estar bajo el nombre 'denis-panchenko/houses-dataset' o similar
ds_emanuele = load_dataset("denis-panchenko/houses-dataset", split="train")

# 2. REI (Real Estate Imagery) - Para clasificación de estancias/calidad
# Usamos uno compatible como 'HuggingFaceM4/房地产-real-estate-imagery'
ds_rei = load_dataset("detection-datasets/furniture", split="train") # Ejemplo de proxy si el original es privado

# 3. Ames Housing (Versión con imágenes)
# Nota: La mayoría en HF son tabulares, pero este repo mantiene las imágenes
ds_ames = load_dataset("juliensimon/ames-housing", split="train")

def standardize_emanuele(batch):
    # Emanuele tiene 4 fotos. Aquí las aplanamos para que cada foto sea una entrada
    # O elegimos solo la fachada ('frontal') para simplificar
    return {
        "image": batch["frontal_image"], 
        "label": np.log1p(batch["price"])
    }

def standardize_ames(batch):
    return {
        "image": batch["image"],
        "label": np.log1p(batch["SalePrice"])
    }

# Aplicamos las transformaciones
ds_emanuele = ds_emanuele.map(standardize_emanuele, batched=True, remove_columns=ds_emanuele.column_names)
ds_ames = ds_ames.map(standardize_ames, batched=True, remove_columns=ds_ames.column_names)


# Combinamos los datasets (suponiendo que ya están estandarizados)
dataset_final = interleave_datasets([ds_emanuele, ds_ames], probabilities=[0.5, 0.5], seed=42)

# Añadimos el procesador de imágenes de tu Config

processor = AutoImageProcessor.from_pretrained(config.model_name)

def preprocess(example_batch):
    inputs = processor([x.convert("RGB") for x in example_batch["image"]], return_tensors="pt")
    inputs["labels"] = torch.tensor(example_batch["label"], dtype=torch.float32)
    return inputs

# Aplicamos la transformación final "on-the-fly" para no saturar la RAM
dataset_final = dataset_final.with_transform(preprocess)
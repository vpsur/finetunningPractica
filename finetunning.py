from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer, pipeline, AutoModelForCausalLM
from datasets import load_dataset, concatenate_datasets, interleave_datasets
import numpy as np
import evaluate
from pydantic import BaseModel, Field
import torch

class FineTuningConfig(BaseModel):
    model_name: str = "google/vit-base-patch16-224"
    batch_size: int = Field(default=16, gt=0)
    learning_rate: float = Field(default=5e-5, le=1e-3)
    epochs: int = 5
    image_size: int = 224


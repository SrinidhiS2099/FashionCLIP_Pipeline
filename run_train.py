# run_train.py

import os
import yaml
import torch
import pytorch_lightning as pl
import numpy as np
import random

from torch.utils.data import DataLoader
from data.loader import FashionDataset
from models.fine_tune_fashionclip import FashionCLIPTrainer
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping
from pytorch_lightning.loggers import CSVLogger

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    pl.seed_everything(seed, workers=True)

def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def collate_fn(batch):
    return {
        "image": [item["image"] for item in batch],
        "text": [item["text"] for item in batch]
    }

if __name__ == "__main__":
    config = load_config("configs/fashion.yaml")
    set_seed(config.get("seed", 42))

    model = FashionCLIPTrainer(
        model_name=config["pretrained_model"],
        learning_rate=float(config["learning_rate"]),
        freeze_image_encoder=config["freeze_image_encoder"]
    )

    dataset = FashionDataset(
        csv_file=config["dataset_file"],
        image_root=config["image_folder"],
        text_column=config["text_column"],
        image_column=config["image_column"],
        processor=model.processor
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
        pin_memory=True,
        persistent_workers=True
    )

    checkpoint_dir = os.path.join(config["output_dir"], "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    checkpoint_callback = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename="clip-text-{epoch:02d}-{train_loss:.4f}",
        monitor="train_loss",
        mode="min",
        save_top_k=1,
        save_last=True,
        save_weights_only=True
    )

    early_stop_callback = EarlyStopping(
        monitor="train_loss",
        patience=2,
        verbose=True,
        mode="min"
    )

    logger = CSVLogger(save_dir=config["output_dir"], name="logs")

    trainer = pl.Trainer(
        max_epochs=config["num_epochs"],
        precision="16-mixed",
        logger=logger,
        callbacks=[checkpoint_callback, early_stop_callback],
        log_every_n_steps=10,
        enable_progress_bar=True,
        default_root_dir=config["output_dir"],
        accumulate_grad_batches=2,
        gradient_clip_val=1.0
    )

    trainer.fit(model, dataloader)

    model.model.save_pretrained(config["save_model_dir"])
    model.processor.save_pretrained(config["save_model_dir"])
    print(f"Model saved to: {config['save_model_dir']}")

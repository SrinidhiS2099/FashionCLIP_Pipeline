import torch
from torch import nn
import pytorch_lightning as pl
from transformers import CLIPProcessor, CLIPModel


class FashionCLIPTrainer(pl.LightningModule):
    def __init__(self, model_name="patrickjohncyh/fashion-clip", learning_rate=5e-5, freeze_image_encoder=True):
        super().__init__()
        self.save_hyperparameters()

        # Load model and processor
        self.model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.tokenizer = self.processor.tokenizer
        self.feature_extractor = self.processor.feature_extractor

        self.learning_rate = float(learning_rate)
        self.loss_fn = nn.CrossEntropyLoss()
        self.device_type = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Freeze image encoder if specified
        if freeze_image_encoder:
            for param in self.model.vision_model.parameters():
                param.requires_grad = False

        self.model.to(self.device_type)

    def forward(self, batch):
        images = batch["image"]  # List of PIL images
        texts = batch["text"]    # List of strings

        # === Process text
        text_inputs = self.tokenizer(
            text=texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(self.device_type)

        # === Process images
        image_inputs = self.feature_extractor(
            images=images,
            return_tensors="pt"
        ).to(self.device_type)

        # === Encode features
        image_features = self.model.get_image_features(pixel_values=image_inputs["pixel_values"])
        text_features = self.model.get_text_features(
            input_ids=text_inputs["input_ids"],
            attention_mask=text_inputs["attention_mask"]
        )

        # === Normalize
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        text_features = text_features / text_features.norm(dim=1, keepdim=True)

        # === Compute similarity
        logits = text_features @ image_features.T
        labels = torch.arange(len(logits)).to(self.device_type)
        loss = self.loss_fn(logits, labels)
        return loss

    def training_step(self, batch, batch_idx):
        loss = self(batch)
        batch_size = len(batch["text"])  # Fix for PL MisconfigurationException
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=True, batch_size=batch_size)
        return loss

    def configure_optimizers(self):
        return torch.optim.AdamW(self.parameters(), lr=self.learning_rate)

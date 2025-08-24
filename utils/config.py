with open("configs/fashion.yaml") as f:
    config = yaml.safe_load(f)

processor = CLIPProcessor.from_pretrained(config["pretrained_model"])
dataset = FashionDataset(config["dataset_file"], processor)
dataloader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True, num_workers=2)

model = CLIPTextFineTuner(
    model_name=config["pretrained_model"],
    lr=config["learning_rate"],
    freeze_image=config["freeze_image_encoder"]
)

trainer = pl.Trainer(
    max_epochs=config["num_epochs"],
    default_root_dir=config["output_dir"],
    log_every_n_steps=10
)

trainer.fit(model, dataloader)

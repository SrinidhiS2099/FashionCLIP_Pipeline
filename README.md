# FashionCLIP Pipeline

A comprehensive fashion image search and recommendation system built using FashionCLIP (Contrastive Language-Image Pre-training for Fashion). This pipeline enables semantic search of fashion items using natural language queries.

##  Features

- **Semantic Fashion Search**: Search fashion items using natural language descriptions
- **Fine-tuned FashionCLIP Model**: Custom-trained model for fashion-specific tasks
- **FAISS Vector Search**: Fast and efficient similarity search
- **Gradio Web Interface**: User-friendly web UI for interactive search
- **Comprehensive Training Pipeline**: Complete training and evaluation setup
- **Data Preprocessing**: Automated dataset preparation and annotation

## Requirements

### System Requirements
- Python 3.8+
- CUDA-compatible GPU (recommended for training)
- 8GB+ RAM
- 10GB+ disk space

### Python Dependencies
```
torch>=1.12.1
transformers
pytorch-lightning
pandas
faiss-cpu
matplotlib
Pillow
pyyaml
gradio
numpy
scikit-learn
tqdm
```

##  Complete Setup Guide

### Step 1: Environment Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd fashion_clip_pipeline
   ```

2. **Create a virtual environment**
   ```bash
   # On Windows
   python -m venv venv
   venv\Scripts\activate
   
   # On macOS/Linux
   python -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Verify installation**
   ```bash
   python -c "import torch; print(f'PyTorch version: {torch.__version__}')"
   python -c "import transformers; print('Transformers installed successfully')"
   ```

### Step 2: Dataset Preparation

1. **Prepare your fashion images**
   - Place all fashion images in `dataset/images/` directory
   - Supported formats: JPG, PNG, JPEG
   - Recommended image size: 224x224 or larger

2. **Create annotation files** (if you have fabric/pattern annotations)
   - `dataset/fabric_ann.txt` - Fabric annotations
   - `dataset/pattern_ann.txt` - Pattern annotations
   
   Format for annotation files:
   ```
   image_name.jpg 0 1 0
   image_name2.jpg 2 3 2
   ```

3. **Run data preprocessing**
   ```bash
   python data/preprocess.py
   ```
   
   This script will:
   - Extract color information from images
   - Determine gender and category from filenames
   - Generate natural language descriptions
   - Create `dataset/fashiondata.csv` with all annotations

4. **Verify dataset creation**
   ```bash
   python -c "import pandas as pd; df = pd.read_csv('dataset/fashiondata.csv'); print(f'Dataset has {len(df)} images')"
   ```

### Step 3: Model Training

1. **Configure training parameters**
   Edit `configs/fashion.yaml` to customize:
   ```yaml
   dataset_file: dataset/fashiondata.csv
   image_folder: dataset/images/
   batch_size: 8  # Reduce if you have memory issues
   num_epochs: 2
   learning_rate: 1e-4
   device: cuda  # or cpu
   ```

2. **Start training**
   ```bash
   python run_train.py
   ```
   
   Training will:
   - Download the pre-trained FashionCLIP model
   - Fine-tune on your dataset
   - Save checkpoints in `outputs/fashion/checkpoints/`
   - Save final model in `outputs/fashion/fashionclip_model/`

3. **Monitor training progress**
   - Check `outputs/fashion/logs/` for training logs
   - Monitor loss values in the console output
   - Training typically takes 1-4 hours depending on dataset size

### Step 4: Feature Extraction

1. **Extract image embeddings**
   ```bash
   python extract.py
   ```
   
   This creates `outputs/fashion/image_embeddings.npy` containing:
   - Feature vectors for all images in your dataset
   - Used for building the FAISS search index

2. **Build FAISS search index**
   ```bash
   python build_faiss.py
   ```
   
   This creates `outputs/fashion/faiss.index` for fast similarity search.

### Step 5: Launch Web Interface

1. **Start the Gradio web app**
   ```bash
   python app.py
   ```

2. **Access the interface**
   - Open your browser to `http://localhost:7860`
   - Enter fashion queries like:
     - "red men t-shirt"
     - "blue floral dress"
     - "black leather jacket"
     - "white sneakers"
     - "denim jeans"

3. **Test the search**
   - Type your query in the text box
   - Press Enter or click Submit
   - View top matching fashion items with similarity scores

## Project Structure

```
fashion_clip_pipeline/
├── app.py                      # Gradio web interface
├── run_train.py               # Training script
├── build_faiss.py             # FAISS index builder
├── extract.py                 # Feature extraction
├── run_eval.py                # Evaluation script
├── data/preprocess.py         # Dataset preprocessing
├── configs/fashion.yaml       # Configuration file
├── data/loader.py             # Data loading utilities
├── models/fine_tune_fashionclip.py  # FashionCLIP training model
├── dataset/
│   ├── images/                # Fashion images (not in repo)
│   ├── fashiondata.csv        # Processed dataset
│   ├── demo_sample.csv        # Sample dataset for demo
│   ├── fabric_ann.txt         # Fabric annotations (optional)
│   └── pattern_ann.txt        # Pattern annotations (optional)
├── outputs/fashion/           # Model outputs (not in repo)
│   ├── checkpoints/           # Training checkpoints
│   ├── fashionclip_model/     # Saved model
│   ├── image_embeddings.npy   # Image features
│   └── faiss.index           # Search index
└── utils/
    ├── config.py              # Configuration utilities
    ├── logger.py              # Logging utilities
    └── visualize.py           # Visualization utilities
```

##  Usage Examples

### Basic Usage

1. **Quick Start with Demo Data**
   ```bash
   # Use the provided demo dataset
   cp dataset/demo_sample.csv dataset/fashiondata.csv
   python app.py
   ```

2. **Custom Dataset Training**
   ```bash
   # Full pipeline with your data
   python data/preprocess.py
   python run_train.py
   python extract.py
   python build_faiss.py
   python app.py
   ```

### Advanced Usage

1. **Evaluation and Metrics**
   ```bash
   python run_eval.py
   ```

2. **Custom Configuration**
   ```bash
   # Edit configs/fashion.yaml for your needs
   # Then run training
   python run_train.py
   ```

##  Configuration Options

Edit `configs/fashion.yaml` to customize:

### Model Settings
```yaml
pretrained_model: patrickjohncyh/fashion-clip
freeze_image_encoder: true  # Freeze image encoder during training
device: cuda  # or cpu
```

### Training Parameters
```yaml
batch_size: 8        # Reduce if you have memory issues
num_epochs: 2        # Increase for better performance
learning_rate: 1e-4  # Adjust learning rate
eval_every: 1        # Evaluation frequency
```

### Data Paths
```yaml
dataset_file: dataset/fashiondata.csv
image_folder: dataset/images/
output_dir: outputs/fashion/
```

##  Dataset Format

### Input CSV Format
The pipeline expects a CSV file with these columns:
- `image_path`: Path to image file (relative to image folder)
- `text`: Natural language description of the fashion item

Example:
```csv
image_path,text
MEN-Denim-id_00000080-01_7_additional.jpg,blue denim jeans for men
WOMEN-Dresses-id_00000001-01_1_front.jpg,red floral summer dress
```

### Generated Descriptions
The preprocessing script automatically generates descriptions like:
- "A blue men denim made of denim fabric with a solid pattern."
- "A red women dresses made of cotton fabric with a floral pattern."

##  Customization

### Adding New Datasets

1. **Prepare your images**
   ```bash
   # Place images in dataset/images/
   # Ensure consistent naming convention
   ```

2. **Create annotations** (optional)
   ```bash
   # Create fabric_ann.txt and pattern_ann.txt
   # Or modify preprocess.py for your format
   ```

3. **Run preprocessing**
   ```bash
   python data/preprocess.py
   ```

4. **Train model**
   ```bash
   python run_train.py
   ```

### Modifying Model Architecture

Edit `models/fine_tune_fashionclip.py` to:
- Change the base model
- Modify the training loss function
- Add custom layers or preprocessing
- Adjust the learning rate scheduler

### Custom Search Interface

Modify `app.py` to:
- Change the Gradio interface layout
- Add more search options
- Customize result display
- Add filtering capabilities

##  Evaluation and Metrics

Run comprehensive evaluation:
```bash
python run_eval.py
```

This computes:
- **Top-k Retrieval Accuracy**: Percentage of correct items in top-k results
- **Mean Reciprocal Rank (MRR)**: Average rank of correct items
- **Precision@k**: Precision at different k values
- **Recall@k**: Recall at different k values

##  Troubleshooting

### Common Issues and Solutions

1. **CUDA Out of Memory**
   ```bash
   # Reduce batch size in configs/fashion.yaml
   batch_size: 4  # or even 2
   ```

2. **FAISS Index Not Found**
   ```bash
   # Ensure you've run the complete pipeline
   python extract.py
   python build_faiss.py
   ```

3. **Image Loading Errors**
   ```bash
   # Check image paths in your CSV
   python -c "import pandas as pd; df = pd.read_csv('dataset/fashiondata.csv'); print(df.head())"
   ```

4. **Model Download Issues**
   ```bash
   # Ensure internet connection
   # Check Hugging Face access
   python -c "from transformers import CLIPModel; CLIPModel.from_pretrained('patrickjohncyh/fashion-clip')"
   ```

5. **Windows OpenMP Conflicts**
   ```bash
   # The pipeline includes automatic fixes
   # If issues persist, manually set:
   set KMP_DUPLICATE_LIB_OK=TRUE
   ```

### Performance Optimization

1. **For Large Datasets**
   - Use GPU with more VRAM
   - Increase batch size if memory allows
   - Use multiple workers in DataLoader

2. **For Faster Training**
   - Reduce image resolution
   - Use mixed precision training
   - Enable gradient accumulation

3. **For Better Search Quality**
   - Increase training epochs
   - Use larger model variants
   - Fine-tune both image and text encoders

##  Deployment

### Local Deployment
```bash
# Standard deployment
python app.py

# With custom port
python app.py --port 8080

# With external access
python app.py --share
```

### Production Deployment
1. **Using Docker**
   ```dockerfile
   FROM python:3.9
   COPY . /app
   WORKDIR /app
   RUN pip install -r requirements.txt
   EXPOSE 7860
   CMD ["python", "app.py"]
   ```

2. **Using Cloud Platforms**
   - Deploy on Hugging Face Spaces
   - Use Google Colab for demo
   - Deploy on AWS/GCP with GPU instances

##  Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make your changes
4. Add tests if applicable
5. Commit your changes: `git commit -m 'Add feature'`
6. Push to the branch: `git push origin feature-name`
7. Submit a pull request

##  License

This project is provided as-is for educational and research purposes. No specific license is attached to this project.

##  Acknowledgments

- [FashionCLIP](https://github.com/BrandonHanx/miniFashionClip) by Brandon Hanx
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [PyTorch Lightning](https://github.com/Lightning-AI/lightning)
- [FAISS](https://github.com/facebookresearch/faiss) by Facebook Research

##  Support

- **GitHub Issues**: Report bugs and request features
- **Documentation**: Check this README and code comments
- **Community**: Join discussions in GitHub Discussions

##  Additional Resources

- [FashionCLIP Paper](https://arxiv.org/abs/2104.02772)
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
- [PyTorch Lightning Guide](https://lightning.ai/docs/pytorch/stable/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss/wiki)

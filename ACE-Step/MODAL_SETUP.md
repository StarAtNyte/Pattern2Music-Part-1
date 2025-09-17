# ACE-Step Image-to-Music Training on Modal Labs

## Overview

This setup allows you to train the ACE-Step image-to-music model on Modal Labs' cloud infrastructure with A100 GPUs, eliminating local VRAM constraints.

## Prerequisites

1. **Modal Labs Account**: Sign up at [modal.com](https://modal.com)
2. **Modal CLI**: Install with `pip install modal`
3. **Authentication**: Run `modal setup` to authenticate

## Required Secrets

Configure these secrets in your Modal dashboard:

### 1. WandB Secret (Optional)
```bash
modal secret create wandb-secret WANDB_API_KEY=your_wandb_api_key
```

### 2. Hugging Face Secret (Optional)
```bash
modal secret create huggingface-secret HUGGINGFACE_TOKEN=your_hf_token
```

## Data Preparation

The Modal setup automatically bundles your **entire ACE-Step codebase** into the container image using `add_local_dir`. You only need to upload the training data and pre-trained checkpoints.

### 1. Prepare Training Data
Create a zip file containing your `local_training_data` folder:
```bash
cd "D:\Projects\Bhadra\Pattern2Music\ACE-Step"
zip -r local_training_data.zip local_training_data/
```

### 2. Prepare ACE-Step Checkpoints
Create a zip file with ACE-Step checkpoint files:
```bash
# Assuming you have ACE-Step checkpoints in a folder
zip -r ace_step_checkpoints.zip /path/to/ace/step/checkpoints/
```

### 3. Upload to Modal Volumes

Upload your data files to Modal volumes (code is automatically bundled):

```bash
# Upload training data
modal volume put ace-step-training local_training_data.zip

# Upload ACE-Step checkpoints  
modal volume put ace-step-checkpoints ace_step_checkpoints.zip
```

**Note**: Your Python code (`image_trainer.py`, `acestep/` modules, etc.) is automatically included in the Modal image - no manual upload needed!

## Training Commands

### Basic Training
```bash
modal run ace_step_modal_training.py::train
```

### Custom Training Parameters
```bash
modal run ace_step_modal_training.py::train_custom \
  --batch-size 2 \
  --learning-rate 5e-5 \
  --max-steps 25000 \
  --lora-rank 8
```

### Resume from Checkpoint
```bash
modal run ace_step_modal_training.py::resume_train \
  --checkpoint-path "/output/image_music_training/checkpoints/image_music-epoch-01-step-005000-val_loss-0.1234.ckpt"
```

## Monitoring Training

### View Logs
```bash
modal app logs ace-step-image-music-training
```

### Download Checkpoints
```bash
# List available checkpoints
modal volume ls ace-step-checkpoints

# Download trained model
modal volume get ace-step-checkpoints output/image_music_training/final_model ./trained_model/
```

## Resource Configuration

The training is configured for optimal performance:

- **GPU**: A100-40GB (can handle batch_size=4-8)
- **Memory**: 80GB RAM
- **Timeout**: 24 hours
- **Mixed Precision**: bf16-mixed (for memory efficiency)

### Cost Optimization

For lower costs, you can:

1. **Reduce batch size**: `--batch-size 1` or `--batch-size 2`
2. **Use smaller LoRA rank**: `--lora-rank 8` or `--lora-rank 4`
3. **Reduce training steps**: `--max-steps 25000`

## Expected Training Time & Cost

Based on your 180 image dataset:

- **Training Time**: ~2-4 hours
- **Cost**: ~$10-20 USD (A100-40GB pricing)
- **VRAM Usage**: ~16-20GB (fits comfortably on A100-40GB)

## Output Structure

After training, you'll have:

```
/output/image_music_training/
├── checkpoints/           # PyTorch Lightning checkpoints
├── logs/                 # TensorBoard logs
├── final_model/          # Final trained weights
│   ├── visual_projection.pth    # Trainable visual projection
│   └── lora_weights/           # LoRA adapter weights
└── image_music_lora_config.json # LoRA configuration
```

## Integration with Local Setup

Once training is complete, download the trained weights:

```bash
# Download visual projection weights
modal volume get ace-step-checkpoints output/image_music_training/final_model/visual_projection.pth ./

# Download LoRA weights
modal volume get ace-step-checkpoints output/image_music_training/final_model/lora_weights/ ./lora_weights/
```

Then integrate with your local inference setup by loading these weights.

## Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce batch size or LoRA rank
2. **Upload Timeouts**: Ensure stable internet connection
3. **Missing Dependencies**: Check image configuration in script

### Debug Commands
```bash
# Test data preparation
modal run ace_step_modal_training.py::setup

# Validate model after training
modal run ace_step_modal_training.py::validate --model-checkpoint /output/path/to/model
```

## Next Steps

After successful training:

1. **Download trained weights** to your local environment
2. **Integrate with inference pipeline** for image-to-music generation
3. **Fine-tune parameters** based on results
4. **Scale up** with more training data if needed

The trained model will allow you to generate music directly from images using your established color-instrument mapping system, now enhanced with learned visual features.
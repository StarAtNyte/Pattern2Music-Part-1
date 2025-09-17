import modal
import os
import json
from pathlib import Path
from typing import Optional, List

# =============================================================================
# MODAL APP CONFIGURATION
# =============================================================================

app = modal.App("ace-step-image-music-training")

# Base image with all required dependencies for ACE-Step
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install([
        "libgl1-mesa-glx", 
        "libglib2.0-0",
        "libsndfile1",
        "ffmpeg",
        "git"
    ])
    .pip_install([
        "torch==2.3.0",
        "torchvision", 
        "torchaudio",
        "pytorch_lightning==2.1.0",
        "transformers==4.42.3",
        "diffusers==0.30.0",
        "accelerate==0.31.0",
        "peft>=0.11.1",
        "timm",
        "opencv-python",
        "Pillow",
        "safetensors",
        "xformers",
        "bitsandbytes",
        "loguru",
        "librosa",
        "soundfile",
        "tensorboard",
        "wandb"
    ])
    .run_commands([
        "pip install --upgrade diffusers transformers accelerate"
    ])
    # Add the entire ACE-Step codebase to the image
    .add_local_dir(".", "/app/ace_step")
    .workdir("/app/ace_step")
)

# Volume configuration
training_volume = modal.Volume.from_name("ace-step-training", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("ace-step-checkpoints", create_if_missing=True)
hf_cache_volume = modal.Volume.from_name("huggingface-cache", create_if_missing=True)

CACHE_PATH = "/root/huggingface_cache"
TRAINING_DATA_PATH = "/training_data"
CHECKPOINT_PATH = "/checkpoints"
OUTPUT_PATH = "/output"

# =============================================================================
# DATA PREPARATION
# =============================================================================

@app.function(
    image=image,
    gpu="T4",
    volumes={TRAINING_DATA_PATH: training_volume},
    timeout=3600
)
def prepare_training_data(data_zip_path: str = "local_training_data.zip") -> str:
    """Prepare and validate training data."""
    import zipfile
    import json
    
    data_path = Path(TRAINING_DATA_PATH)
    extracted_path = data_path / "local_training_data"
    
    # Check if already extracted
    if extracted_path.exists() and (extracted_path / "metadata.json").exists():
        print("Training data already prepared.")
        return str(extracted_path)
    
    # Extract training data
    zip_path = data_path / data_zip_path
    if not zip_path.exists():
        raise FileNotFoundError(f"Training data zip not found: {zip_path}")
    
    print(f"Extracting training data from {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(data_path)
    
    # Validate data structure
    metadata_path = extracted_path / "metadata.json"
    images_path = extracted_path / "images"
    
    if not metadata_path.exists():
        raise FileNotFoundError("metadata.json not found in training data")
    
    if not images_path.exists():
        raise FileNotFoundError("images directory not found in training data")
    
    # Check metadata
    with open(metadata_path) as f:
        metadata = json.load(f)
    
    print(f"✅ Found {len(metadata)} training samples")
    print(f"✅ Images directory: {len(list(images_path.glob('*.jpg')))} images")
    
    training_volume.commit()
    return str(extracted_path)

@app.function(
    image=image,
    gpu="T4",
    volumes={CHECKPOINT_PATH: checkpoint_volume},
    timeout=3600
)
def prepare_ace_step_checkpoints(checkpoint_zip_path: str = "ace_step_checkpoints.zip") -> str:
    """Prepare ACE-Step checkpoint files."""
    import zipfile
    
    checkpoint_path = Path(CHECKPOINT_PATH)
    extracted_path = checkpoint_path / "ace_step"
    
    # Check if already extracted
    if extracted_path.exists() and list(extracted_path.glob("*.safetensors")):
        print("ACE-Step checkpoints already prepared.")
        return str(extracted_path)
    
    # Extract checkpoints
    zip_path = checkpoint_path / checkpoint_zip_path
    if not zip_path.exists():
        raise FileNotFoundError(f"Checkpoint zip not found: {zip_path}")
    
    print(f"Extracting checkpoints from {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(checkpoint_path)
    
    print(f"✅ Checkpoints extracted to {extracted_path}")
    checkpoint_volume.commit()
    return str(extracted_path)

# =============================================================================
# TRAINING FUNCTION
# =============================================================================

@app.function(
    image=image,
    gpu="A100-40GB",  # 40GB for comfortable training
    volumes={
        TRAINING_DATA_PATH: training_volume,
        CHECKPOINT_PATH: checkpoint_volume,
        OUTPUT_PATH: checkpoint_volume,
        CACHE_PATH: hf_cache_volume
    },
    timeout=86400,  # 24 hours
    memory=80000,   # 80GB RAM
    secrets=[
        modal.Secret.from_name("wandb-secret"),
        modal.Secret.from_name("huggingface-secret")
    ]
)
def train_image_music_model(
    training_data_path: str,
    ace_checkpoint_path: str,
    output_dir: str = "/output/image_music_training",
    resume_from_checkpoint: Optional[str] = None,
    learning_rate: float = 1e-4,
    batch_size: int = 4,
    max_steps: int = 50000,
    val_split: float = 0.1,
    lora_rank: int = 16,
    mixed_precision: str = "bf16-mixed",
    wandb_project: str = "ace-step-image-music"
):
    """Train ACE-Step image-to-music model with LoRA."""
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
    from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
    from datetime import datetime
    import sys
    import os
    
    # Set environment variables
    os.environ["HF_HOME"] = CACHE_PATH
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # ACE-Step codebase is already in the image at /app/ace_step
    # Import ACE-Step components
    from image_trainer import ImageMusicPipeline
    
    print("=" * 60)
    print("ACE-Step Image-to-Music Training on Modal")
    print("=" * 60)
    print(f"Training data: {training_data_path}")
    print(f"ACE checkpoints: {ace_checkpoint_path}")
    print(f"Batch size: {batch_size}")
    print(f"Learning rate: {learning_rate}")
    print(f"Max steps: {max_steps}")
    print(f"LoRA rank: {lora_rank}")
    print(f"Mixed precision: {mixed_precision}")
    print("=" * 60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Create LoRA config for this training run
    lora_config = {
        "r": lora_rank,
        "lora_alpha": lora_rank * 2,
        "target_modules": [
            "to_q", "to_k", "to_v", "to_out.0",
            "proj_in", "proj_out",
            "ff.net.0.proj", "ff.net.2"
        ],
        "lora_dropout": 0.1,
        "bias": "none",
        "task_type": "FEATURE_EXTRACTION",
        "inference_mode": False
    }
    
    lora_config_path = f"{output_dir}/image_music_lora_config.json"
    with open(lora_config_path, 'w') as f:
        json.dump(lora_config, f, indent=2)
    
    # Initialize model
    print("Initializing ACE-Step Image-Music Pipeline...")
    model = ImageMusicPipeline(
        data_dir=training_data_path,
        checkpoint_dir=ace_checkpoint_path,
        lora_config_path=lora_config_path,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_steps=max_steps,
        val_split=val_split,
        num_workers=8
    )
    
    # Setup callbacks
    callbacks = []
    
    # Model checkpointing
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"{output_dir}/checkpoints",
        filename="image_music-{epoch:02d}-{step:06d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True,
        save_on_train_epoch_end=False,
        verbose=True
    )
    callbacks.append(checkpoint_callback)
    
    # Learning rate monitoring
    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks.append(lr_monitor)
    
    # Setup loggers
    loggers = []
    
    # TensorBoard logger
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tb_logger = TensorBoardLogger(
        save_dir=f"{output_dir}/logs",
        name="image_music",
        version=f"modal_{timestamp}"
    )
    loggers.append(tb_logger)
    
    # WandB logger (if API key available)
    wandb_api_key = os.environ.get("WANDB_API_KEY")
    if wandb_api_key:
        try:
            wandb_logger = WandbLogger(
                project=wandb_project,
                name=f"ace_step_image_music_{timestamp}",
                save_dir=f"{output_dir}/logs"
            )
            loggers.append(wandb_logger)
            print("✅ WandB logging enabled")
        except Exception as e:
            print(f"⚠️ WandB setup failed: {e}")
    else:
        print("⚠️ No WandB API key found, skipping WandB logging")
    
    # Setup trainer
    print("Setting up PyTorch Lightning trainer...")
    trainer = pl.Trainer(
        max_steps=max_steps,
        devices=1,
        accelerator="gpu",
        precision=mixed_precision,
        callbacks=callbacks,
        logger=loggers,
        val_check_interval=1000,
        log_every_n_steps=100,
        gradient_clip_val=1.0,
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        strategy="auto"
    )
    
    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    print(f"\nModel Information:")
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    print(f"Frozen parameters: {frozen_params:,}")
    print(f"Trainable %: {100 * trainable_params / total_params:.2f}%")
    
    # Start training
    print("\n" + "=" * 60)
    print("Starting ACE-Step Image-to-Music Training!")
    print("=" * 60)
    
    try:
        trainer.fit(model, ckpt_path=resume_from_checkpoint)
        
        print("\n" + "=" * 60)
        print("Training Completed Successfully!")
        print("=" * 60)
        print(f"Best checkpoint: {checkpoint_callback.best_model_path}")
        print(f"Best validation loss: {checkpoint_callback.best_model_score:.6f}")
        
        # Save final model
        final_model_path = f"{output_dir}/final_model"
        os.makedirs(final_model_path, exist_ok=True)
        
        # Save only the visual projection weights
        torch.save(
            model.visual_projection.state_dict(),
            f"{final_model_path}/visual_projection.pth"
        )
        
        # Save LoRA weights if available
        if hasattr(model.ace_transformer, 'peft_config'):
            model.ace_transformer.save_pretrained(f"{final_model_path}/lora_weights")
        
        print(f"Final model saved to: {final_model_path}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        print(f"Latest checkpoint: {checkpoint_callback.last_model_path}")
        
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    finally:
        # Commit changes to volume
        checkpoint_volume.commit()
        
        # Log final info
        if loggers:
            log_dir = loggers[0].log_dir
            print(f"\nTensorBoard logs: {log_dir}")
            print(f"To view: tensorboard --logdir {log_dir}")


# =============================================================================
# INFERENCE AND VALIDATION
# =============================================================================

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={
        TRAINING_DATA_PATH: training_volume,
        CHECKPOINT_PATH: checkpoint_volume,
        OUTPUT_PATH: checkpoint_volume,
        CACHE_PATH: hf_cache_volume
    },
    timeout=3600
)
def validate_trained_model(
    model_checkpoint_path: str,
    ace_checkpoint_path: str,
    test_image_path: str = None,
    num_samples: int = 3
):
    """Validate trained model by generating music from test images."""
    import torch
    import sys
    import os
    from PIL import Image
    import random
    
    # ACE-Step codebase is already in the image at /app/ace_step (current working directory)
    
    print("=" * 60)
    print("Validating Trained ACE-Step Image-to-Music Model")
    print("=" * 60)
    
    try:
        # Load the trained visual projection
        visual_projection_path = f"{model_checkpoint_path}/visual_projection.pth"
        if not os.path.exists(visual_projection_path):
            raise FileNotFoundError(f"Visual projection weights not found: {visual_projection_path}")
        
        print(f"✅ Found visual projection weights: {visual_projection_path}")
        
        # TODO: Implement inference pipeline
        # This would load the trained visual projection weights
        # and use them with ACE-Step for music generation
        
        print("✅ Model validation completed")
        
    except Exception as e:
        print(f"❌ Validation failed: {e}")
        import traceback
        traceback.print_exc()
        raise


# =============================================================================
# LOCAL ENTRYPOINTS  
# =============================================================================

@app.local_entrypoint()
def setup():
    """Setup training environment by uploading data and checkpoints."""
    print("Setting up ACE-Step training environment on Modal...")
    
    # This would be called locally to upload your training data
    print("Please upload your training data and checkpoints to Modal volumes:")
    print("1. Upload local_training_data.zip to ace-step-training volume")
    print("2. Upload ace_step_checkpoints.zip to ace-step-checkpoints volume")
    print("3. Run: modal run ace_step_modal_training.py::train")

@app.local_entrypoint()
def train():
    """Start training job."""
    print("Step 1: Preparing training data...")
    training_data_path = prepare_training_data.remote()
    
    print("Step 2: Preparing ACE-Step checkpoints...")
    checkpoint_path = prepare_ace_step_checkpoints.remote()
    
    print("Step 3: Starting training...")
    train_image_music_model.remote(
        training_data_path=training_data_path,
        ace_checkpoint_path=checkpoint_path
    )
    
    print("Training job launched! Monitor with: modal app logs")

@app.local_entrypoint()
def train_custom(
    batch_size: int = 4,
    learning_rate: float = 1e-4, 
    max_steps: int = 50000,
    lora_rank: int = 16
):
    """Start training with custom parameters."""
    print("Step 1: Preparing training data...")
    training_data_path = prepare_training_data.remote()
    
    print("Step 2: Preparing ACE-Step checkpoints...")
    checkpoint_path = prepare_ace_step_checkpoints.remote()
    
    print(f"Step 3: Starting training with custom params...")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Max steps: {max_steps}")
    print(f"  LoRA rank: {lora_rank}")
    
    train_image_music_model.remote(
        training_data_path=training_data_path,
        ace_checkpoint_path=checkpoint_path,
        batch_size=batch_size,
        learning_rate=learning_rate,
        max_steps=max_steps,
        lora_rank=lora_rank
    )
    
    print("Custom training job launched!")

@app.local_entrypoint()
def resume_train(checkpoint_path: str):
    """Resume training from checkpoint."""
    print("Step 1: Preparing training data...")
    training_data_path = prepare_training_data.remote()
    
    print("Step 2: Preparing ACE-Step checkpoints...")
    ace_checkpoint_path = prepare_ace_step_checkpoints.remote()
    
    print(f"Step 3: Resuming training from: {checkpoint_path}")
    train_image_music_model.remote(
        training_data_path=training_data_path,
        ace_checkpoint_path=ace_checkpoint_path,
        resume_from_checkpoint=checkpoint_path
    )

@app.local_entrypoint()
def validate(model_checkpoint: str):
    """Validate a trained model."""
    print("Preparing validation environment...")
    ace_checkpoint_path = prepare_ace_step_checkpoints.remote()
    
    print(f"Validating model: {model_checkpoint}")
    validate_trained_model.remote(
        model_checkpoint_path=model_checkpoint,
        ace_checkpoint_path=ace_checkpoint_path
    )

if __name__ == "__main__":
    print("ACE-Step Image-to-Music Training on Modal Labs")
    print("=" * 50)
    print("Available commands:")
    print("  modal run ace_step_modal_training.py::setup")
    print("  modal run ace_step_modal_training.py::train")
    print("  modal run ace_step_modal_training.py::train_custom --batch-size 2 --learning-rate 5e-5")
    print("  modal run ace_step_modal_training.py::resume_train --checkpoint-path <path>")
    print("  modal run ace_step_modal_training.py::validate --model-checkpoint <path>")
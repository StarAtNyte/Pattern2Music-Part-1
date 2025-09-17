
import os
import argparse
import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from datetime import datetime
from pathlib import Path

from image_trainer import ImageMusicPipeline


def main():
    parser = argparse.ArgumentParser(description="Train Image-to-Music Pipeline")
    
    # Data arguments
    parser.add_argument("--data_dir", type=str, default="local_training_data",
                        help="Directory containing image-audio training data")
    parser.add_argument("--checkpoint_dir", type=str, required=True,
                        help="ACE-Step checkpoint directory")
    
    # Model arguments
    parser.add_argument("--lora_config", type=str, default="config/image_music_lora_config.json",
                        help="LoRA configuration file for ACE-Step fine-tuning")
    parser.add_argument("--adapter_name", type=str, default="image_adapter",
                        help="Name for the LoRA adapter")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Training batch size (adjust based on GPU memory)")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate for visual projection layer")
    parser.add_argument("--weight_decay", type=float, default=1e-2,
                        help="Weight decay for optimizer")
    parser.add_argument("--max_steps", type=int, default=50000,
                        help="Maximum number of training steps")
    parser.add_argument("--warmup_steps", type=int, default=1000,
                        help="Number of warmup steps")
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Validation split ratio (0.0-1.0)")
    
    # System arguments
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loader workers")
    parser.add_argument("--gpus", type=int, default=1,
                        help="Number of GPUs to use")
    parser.add_argument("--precision", type=str, default="bf16-mixed",
                        choices=["16-mixed", "bf16-mixed", "32"],
                        help="Training precision")
    
    # Logging arguments
    parser.add_argument("--log_every_n_steps", type=int, default=100,
                        help="Log metrics every N steps")
    parser.add_argument("--val_check_interval", type=int, default=1000,
                        help="Run validation every N steps")
    parser.add_argument("--save_top_k", type=int, default=3,
                        help="Save top K best checkpoints")
    
    # Resume training
    parser.add_argument("--resume_from_checkpoint", type=str, default=None,
                        help="Path to checkpoint to resume training from")
    
    args = parser.parse_args()
    
    # Validate arguments
    if not os.path.exists(args.data_dir):
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")
    
    if not os.path.exists(args.checkpoint_dir):
        raise FileNotFoundError(f"ACE-Step checkpoint directory not found: {args.checkpoint_dir}")
    
    if not os.path.exists(args.lora_config):
        raise FileNotFoundError(f"LoRA config file not found: {args.lora_config}")
    
    print("=" * 60)
    print("Image-to-Music Training Configuration")
    print("=" * 60)
    print(f"Data directory: {args.data_dir}")
    print(f"ACE-Step checkpoints: {args.checkpoint_dir}")
    print(f"LoRA config: {args.lora_config}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Max steps: {args.max_steps}")
    print(f"Validation split: {args.val_split}")
    print(f"Precision: {args.precision}")
    print(f"GPUs: {args.gpus}")
    print("=" * 60)
    
    # Set up directories
    os.makedirs("checkpoints/image_music", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    # Create model
    print("Initializing Image-Music Pipeline...")
    model = ImageMusicPipeline(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        lora_config_path=args.lora_config,
        adapter_name=args.adapter_name,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        max_steps=args.max_steps,
        warmup_steps=args.warmup_steps,
        val_split=args.val_split,
        num_workers=args.num_workers
    )
    
    # Setup callbacks
    callbacks = []
    
    # Model checkpointing
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/image_music",
        filename="image_music-{epoch:02d}-{step:06d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=args.save_top_k,
        save_last=True,
        save_on_train_epoch_end=False,
        verbose=True
    )
    callbacks.append(checkpoint_callback)
    
    # Learning rate monitoring
    lr_monitor = LearningRateMonitor(logging_interval="step")
    callbacks.append(lr_monitor)
    
    # Early stopping (optional)
    early_stopping = EarlyStopping(
        monitor="val_loss",
        mode="min",
        patience=10,
        verbose=True,
        min_delta=0.001
    )
    callbacks.append(early_stopping)
    
    # Logger
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger = TensorBoardLogger(
        save_dir="logs",
        name="image_music",
        version=f"exp_{timestamp}"
    )
    
    # Trainer
    print("Setting up PyTorch Lightning trainer...")
    trainer = Trainer(
        max_steps=args.max_steps,
        devices=args.gpus,
        accelerator="gpu" if args.gpus > 0 else "cpu",
        precision=args.precision,
        callbacks=callbacks,
        logger=logger,
        val_check_interval=args.val_check_interval,
        log_every_n_steps=args.log_every_n_steps,
        gradient_clip_val=1.0,
        enable_checkpointing=True,
        enable_progress_bar=True,
        enable_model_summary=True,
        deterministic=False,  # Set to True for reproducibility but slower training
        benchmark=True,  # Optimize for consistent input shapes
        strategy="auto"
    )
    
    # Print training info
    print("\nTraining Information:")
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"Frozen parameters: {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")
    
    # Check for existing checkpoints
    if args.resume_from_checkpoint:
        if not os.path.exists(args.resume_from_checkpoint):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume_from_checkpoint}")
        print(f"Resuming training from: {args.resume_from_checkpoint}")
    
    # Start training
    print("\n" + "=" * 60)
    print("Starting Image-to-Music Training!")
    print("=" * 60)
    
    try:
        trainer.fit(
            model, 
            ckpt_path=args.resume_from_checkpoint
        )
        
        print("\n" + "=" * 60)
        print("Training Completed Successfully!")
        print("=" * 60)
        print(f"Best checkpoint: {checkpoint_callback.best_model_path}")
        print(f"Best validation loss: {checkpoint_callback.best_model_score:.6f}")
        print(f"Logs saved to: {logger.log_dir}")
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        print(f"Latest checkpoint: {checkpoint_callback.last_model_path}")
        
    except Exception as e:
        print(f"\nTraining failed with error: {e}")
        raise
    
    finally:
        print(f"\nTensorBoard logs: {logger.log_dir}")
        print(f"To view training progress: tensorboard --logdir {logger.log_dir}")


if __name__ == "__main__":
    # Set environment variables for optimal performance
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    
    # Set random seeds for reproducibility (optional)
    torch.manual_seed(42)
    
    main()
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning import Trainer
from datetime import datetime
import argparse
import torch
import json
import torch.nn as nn
import torch.nn.functional as F
from pytorch_lightning.core import LightningModule
from torch.utils.data import DataLoader
from acestep.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from loguru import logger
import timm
from diffusers.pipelines.stable_diffusion_3.pipeline_stable_diffusion_3 import (
    retrieve_timesteps,
)
from diffusers.utils.torch_utils import randn_tensor
from acestep.apg_guidance import apg_forward, MomentumBuffer
import random
import os
from acestep.pipeline_ace_step import ACEStepPipeline
from image_audio_dataset import ImageAudioDataset, ImageAudioDataModule


class ImageMusicPipeline(LightningModule):
    """
    Image-to-Music training pipeline that extends ACE-Step with visual conditioning.
    Only trains a small visual projection layer while keeping ACE-Step frozen.
    """
    
    def __init__(
        self,
        learning_rate: float = 1e-4,
        num_workers: int = 4,
        train: bool = True,
        T: int = 1000,
        weight_decay: float = 1e-2,
        shift: float = 3.0,
        logit_mean: float = 0.0,
        logit_std: float = 1.0,
        timestep_densities_type: str = "logit_normal",
        checkpoint_dir: str = None,
        max_steps: int = 50000,
        warmup_steps: int = 1000,
        data_dir: str = "local_training_data",
        lora_config_path: str = None,
        adapter_name: str = "image_adapter",
        batch_size: int = 4,
        val_split: float = 0.1,
    ):
        super().__init__()

        self.save_hyperparameters()
        self.is_train = train
        self.T = T
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split

        # Initialize scheduler for flow matching
        self.scheduler = self.get_scheduler()

        # Load ACE-Step components (all frozen)
        print("Loading ACE-Step pipeline...")
        acestep_pipeline = ACEStepPipeline(checkpoint_dir)
        acestep_pipeline.load_checkpoint(acestep_pipeline.checkpoint_dir)

        # Freeze ACE-Step transformer and add LoRA
        self.ace_transformer = acestep_pipeline.ace_step_transformer.float()
        self.ace_transformer.enable_gradient_checkpointing()
        self.ace_transformer.requires_grad_(False)  # Freeze base model

        # Add LoRA adapters to ACE-Step transformer
        if lora_config_path is not None:
            try:
                from peft import LoraConfig
            except ImportError:
                raise ImportError("Please install peft library: pip install peft")
            
            with open(lora_config_path, encoding="utf-8") as f:
                lora_config = json.load(f)
            lora_config = LoraConfig(**lora_config)
            self.ace_transformer.add_adapter(adapter_config=lora_config, adapter_name=adapter_name)
            self.adapter_name = adapter_name
            print(f"Added LoRA adapter '{adapter_name}' to ACE-Step transformer")

        # Freeze DCAE (for audio encoding/decoding)
        self.dcae = acestep_pipeline.music_dcae.float()
        self.dcae.requires_grad_(False)

        # Load DINOv3 vision encoder (frozen)
        print("Loading DINOv3 vision encoder...")
        self.image_encoder = timm.create_model(
            'vit_base_patch14_dinov2.lvd142m',
            pretrained=True,
            num_classes=0  # Remove classification head
        )
        self.image_encoder.requires_grad_(False)  # Freeze vision encoder
        self.image_encoder.eval()

        # Only trainable component: Visual projection layer
        dinov3_dim = 768  # DINOv3-base embedding dimension
        ace_dim = self.ace_transformer.config.hidden_size  # ACE-Step conditioning dimension
        
        self.visual_projection = nn.Sequential(
            nn.Linear(dinov3_dim, ace_dim * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(ace_dim * 2, ace_dim)
        )
        
        print(f"Created visual projection: {dinov3_dim} -> {ace_dim}")
        print(f"Trainable parameters: {sum(p.numel() for p in self.visual_projection.parameters()):,}")

        # Set training mode
        if self.is_train:
            self.ace_transformer.train()
            self.visual_projection.train()

    def get_scheduler(self):
        """Initialize flow matching scheduler"""
        return FlowMatchEulerDiscreteScheduler(
            num_train_timesteps=self.T,
            shift=self.hparams.shift
        )

    def setup(self, stage=None):
        """Setup data loaders"""
        if stage == "fit" or stage is None:
            self.data_module = ImageAudioDataModule(
                data_dir=self.data_dir,
                batch_size=self.batch_size,
                num_workers=self.num_workers,
                val_split=self.val_split
            )

    def train_dataloader(self):
        return self.data_module.train_dataloader()
    
    def val_dataloader(self):
        return self.data_module.val_dataloader()

    def forward(self, image, timestep, return_dict=False):
        """
        Forward pass with image conditioning
        
        Args:
            image: (B, 3, 224, 224) tensor
            timestep: (B,) tensor
            return_dict: Whether to return dict
            
        Returns:
            Conditioned features for ACE-Step
        """
        batch_size = image.shape[0]
        
        # Extract frozen visual features
        with torch.no_grad():
            # DINOv3 forward pass
            visual_features = self.image_encoder.forward_features(image)  # (B, 257, 768)
            
            # Global average pooling (skip CLS token if present)
            if visual_features.shape[1] == 257:  # Has CLS token
                visual_features = visual_features[:, 1:]  # Skip CLS token
            visual_features = visual_features.mean(dim=1)  # (B, 768)

        # Project to ACE-Step conditioning space (only trainable part)
        conditioning = self.visual_projection(visual_features)  # (B, ace_dim)
        
        return conditioning

    def compute_flow_matching_loss(self, audio_latents, conditioning, timestep):
        """
        Compute flow matching loss for training
        
        Args:
            audio_latents: (B, T, F) audio features
            conditioning: (B, D) visual conditioning 
            timestep: (B,) timestep tensor
            
        Returns:
            Flow matching loss
        """
        batch_size = audio_latents.shape[0]
        
        # Sample noise
        noise = torch.randn_like(audio_latents)
        
        # Flow matching interpolation
        t = timestep.float() / self.T
        t = t.view(-1, 1, 1)  # (B, 1, 1)
        
        # Linear interpolation for flow matching
        noisy_latents = (1 - t) * noise + t * audio_latents
        
        # Prepare conditioning (expand to match sequence length)
        seq_len = audio_latents.shape[1]
        conditioning_expanded = conditioning.unsqueeze(1).expand(-1, seq_len, -1)
        
        # Predict flow through ACE-Step transformer
        model_output = self.ace_transformer(
            hidden_states=noisy_latents,
            timestep=timestep,
            encoder_hidden_states=conditioning_expanded,  # Visual conditioning
            return_dict=False
        )[0]
        
        # Flow matching target is the difference
        target = audio_latents - noise
        
        # MSE loss
        loss = F.mse_loss(model_output, target, reduction="mean")
        
        return loss

    def training_step(self, batch, batch_idx):
        """Training step"""
        image, audio_features, timestep = batch
        
        # Move to device
        image = image.to(self.device)
        audio_features = audio_features.to(self.device)
        timestep = timestep.squeeze(-1).to(self.device)  # Remove extra dimension
        
        # Forward pass: image -> visual conditioning
        conditioning = self.forward(image, timestep)
        
        # Compute flow matching loss
        loss = self.compute_flow_matching_loss(audio_features, conditioning, timestep)
        
        # Log metrics
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)
        self.log("lr", self.optimizer.param_groups[0]['lr'], on_step=True)
        
        return loss

    def validation_step(self, batch, batch_idx):
        """Validation step"""
        image, audio_features, timestep = batch
        
        # Move to device
        image = image.to(self.device)
        audio_features = audio_features.to(self.device)
        timestep = timestep.squeeze(-1).to(self.device)
        
        # Forward pass
        conditioning = self.forward(image, timestep)
        
        # Compute loss
        loss = self.compute_flow_matching_loss(audio_features, conditioning, timestep)
        
        # Log metrics
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)
        
        return loss

    def configure_optimizers(self):
        """Configure optimizer and scheduler"""
        # Only optimize visual projection parameters
        optimizer = torch.optim.AdamW(
            self.visual_projection.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay
        )
        
        # Learning rate scheduler
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.hparams.max_steps,
            eta_min=self.hparams.learning_rate * 0.1
        )
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step"
            }
        }

    def on_save_checkpoint(self, checkpoint):
        """Save only the visual projection weights"""
        # Remove large frozen components from checkpoint
        keys_to_remove = []
        for key in checkpoint['state_dict'].keys():
            if key.startswith(('ace_transformer.', 'dcae.', 'image_encoder.')):
                keys_to_remove.append(key)
        
        for key in keys_to_remove:
            checkpoint['state_dict'].pop(key, None)
            
        logger.info(f"Saved checkpoint with {len(checkpoint['state_dict'])} parameters")


def main():
    parser = argparse.ArgumentParser(description="Train Image-to-Music pipeline")
    parser.add_argument("--data_dir", type=str, default="local_training_data",
                        help="Directory containing training data")
    parser.add_argument("--checkpoint_dir", type=str, required=True,
                        help="ACE-Step checkpoint directory")
    parser.add_argument("--lora_config", type=str, default="config/image_music_lora_config.json",
                        help="LoRA configuration file")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for training")
    parser.add_argument("--learning_rate", type=float, default=1e-4,
                        help="Learning rate")
    parser.add_argument("--max_steps", type=int, default=50000,
                        help="Maximum training steps")
    parser.add_argument("--val_split", type=float, default=0.1,
                        help="Validation split ratio")
    parser.add_argument("--num_workers", type=int, default=4,
                        help="Number of data loader workers")
    parser.add_argument("--gpus", type=int, default=1,
                        help="Number of GPUs")
    parser.add_argument("--precision", type=str, default="bf16-mixed",
                        help="Training precision")
    
    args = parser.parse_args()

    # Create model
    model = ImageMusicPipeline(
        data_dir=args.data_dir,
        checkpoint_dir=args.checkpoint_dir,
        lora_config_path=args.lora_config,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        val_split=args.val_split,
        num_workers=args.num_workers
    )

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath="checkpoints/image_music",
        filename="image_music-{epoch:02d}-{val_loss:.4f}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
        save_last=True
    )

    # Logger
    logger = TensorBoardLogger(
        save_dir="logs",
        name="image_music",
        version=datetime.now().strftime("%Y%m%d_%H%M%S")
    )

    # Trainer
    trainer = Trainer(
        max_steps=args.max_steps,
        devices=args.gpus,
        accelerator="gpu",
        precision=args.precision,
        callbacks=[checkpoint_callback],
        logger=logger,
        val_check_interval=1000,
        log_every_n_steps=100,
        gradient_clip_val=1.0,
        enable_checkpointing=True
    )

    # Train
    print("Starting training...")
    trainer.fit(model)
    
    print("Training completed!")
    print(f"Best checkpoint: {checkpoint_callback.best_model_path}")


if __name__ == "__main__":
    main()
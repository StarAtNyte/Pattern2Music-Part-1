import torch
import json
import os
import torchaudio
import librosa
import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from typing import Dict, List, Tuple, Any


class ImageAudioDataset(Dataset):
    """
    Dataset for training image-to-music generation.
    Loads image-audio pairs from local_training_data directory.
    """
    
    def __init__(
        self, 
        data_dir: str = "local_training_data",
        image_size: int = 224,
        audio_duration: float = 60.0,
        sample_rate: int = 44100
    ):
        self.data_dir = Path(data_dir)
        self.image_size = image_size
        self.audio_duration = audio_duration
        self.sample_rate = sample_rate
        
        # Load metadata
        metadata_path = self.data_dir / "metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Metadata not found: {metadata_path}")
            
        with open(metadata_path, 'r', encoding='utf-8') as f:
            self.metadata = json.load(f)
        
        # Build image-audio pairs
        self.pairs = []
        self._build_pairs()
        
        # Image transforms (standard ImageNet preprocessing for DINOv3)
        self.image_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        
        print(f"Loaded {len(self.pairs)} image-audio pairs from {data_dir}")
    
    def _build_pairs(self):
        """Build list of valid image-audio pairs from metadata"""
        for image_name, data in self.metadata.items():
            if not isinstance(data, dict):
                continue
                
            # Check if we have music file reference
            if "music_file" not in data:
                continue
                
            image_path = self.data_dir / "images" / image_name
            audio_path = self.data_dir / data["music_file"]
            
            # Verify files exist
            if not image_path.exists():
                print(f"Warning: Image not found: {image_path}")
                continue
                
            if not audio_path.exists():
                print(f"Warning: Audio not found: {audio_path}")
                continue
            
            self.pairs.append({
                "image_path": image_path,
                "audio_path": audio_path,
                "image_name": image_name,
                "metadata": data
            })
    
    def __len__(self) -> int:
        return len(self.pairs)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
            image: (3, 224, 224) tensor - preprocessed image
            audio_features: (T, F) tensor - mel spectrogram features
            timestep: (1,) tensor - random timestep for flow matching
        """
        pair = self.pairs[idx]
        
        # Load and preprocess image
        image = self._load_image(pair["image_path"])
        
        # Load and preprocess audio
        audio_features = self._load_audio(pair["audio_path"])
        
        # Sample random timestep for flow matching training
        timestep = torch.randint(0, 1000, (1,), dtype=torch.long)
        
        return image, audio_features, timestep
    
    def _load_image(self, image_path: Path) -> torch.Tensor:
        """Load and preprocess image for DINOv3"""
        try:
            image = Image.open(image_path).convert('RGB')
            return self.image_transform(image)
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return blank image as fallback
            blank = Image.new('RGB', (self.image_size, self.image_size), (128, 128, 128))
            return self.image_transform(blank)
    
    def _load_audio(self, audio_path: Path) -> torch.Tensor:
        """
        Load and preprocess audio into features compatible with ACE-Step.
        This should match the format expected by your DCAE encoder.
        """
        try:
            # Load audio file
            waveform, sr = torchaudio.load(audio_path)
            
            # Convert to mono if stereo
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # Resample if needed
            if sr != self.sample_rate:
                resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
                waveform = resampler(waveform)
            
            # Trim or pad to fixed duration
            target_length = int(self.audio_duration * self.sample_rate)
            if waveform.shape[1] > target_length:
                # Trim to target length
                waveform = waveform[:, :target_length]
            elif waveform.shape[1] < target_length:
                # Pad with zeros
                pad_length = target_length - waveform.shape[1]
                waveform = torch.cat([waveform, torch.zeros(1, pad_length)], dim=1)
            
            # Convert to mel spectrogram (this should match ACE-Step's audio preprocessing)
            mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=2048,
                hop_length=512,
                n_mels=128,
                f_min=0,
                f_max=self.sample_rate // 2
            )
            
            mel_spec = mel_transform(waveform)
            
            # Convert to log scale
            mel_spec = torch.log(mel_spec + 1e-8)
            
            # Remove batch dimension and transpose to (time, freq)
            mel_spec = mel_spec.squeeze(0).transpose(0, 1)
            
            return mel_spec
            
        except Exception as e:
            print(f"Error loading audio {audio_path}: {e}")
            # Return blank audio features as fallback
            target_length = int(self.audio_duration * self.sample_rate)
            blank_waveform = torch.zeros(1, target_length)
            
            mel_transform = torchaudio.transforms.MelSpectrogram(
                sample_rate=self.sample_rate,
                n_fft=2048,
                hop_length=512,
                n_mels=128
            )
            
            mel_spec = mel_transform(blank_waveform)
            mel_spec = torch.log(mel_spec + 1e-8)
            return mel_spec.squeeze(0).transpose(0, 1)
    
    def get_metadata(self, idx: int) -> Dict[str, Any]:
        """Get metadata for a specific sample"""
        return self.pairs[idx]["metadata"]
    
    def get_image_name(self, idx: int) -> str:
        """Get image filename for a specific sample"""
        return self.pairs[idx]["image_name"]


class ImageAudioDataModule:
    """
    Data module for training with train/validation splits
    """
    
    def __init__(
        self,
        data_dir: str = "local_training_data",
        batch_size: int = 4,
        num_workers: int = 4,
        val_split: float = 0.1,
        **dataset_kwargs
    ):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.val_split = val_split
        self.dataset_kwargs = dataset_kwargs
        
        # Create full dataset
        self.full_dataset = ImageAudioDataset(data_dir, **dataset_kwargs)
        
        # Split into train/validation
        total_size = len(self.full_dataset)
        val_size = int(total_size * val_split)
        train_size = total_size - val_size
        
        self.train_dataset, self.val_dataset = torch.utils.data.random_split(
            self.full_dataset, [train_size, val_size]
        )
        
        print(f"Dataset split: {train_size} train, {val_size} validation")
    
    def train_dataloader(self):
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True
        )
    
    def val_dataloader(self):
        return torch.utils.data.DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=False
        )


if __name__ == "__main__":
    # Test the dataset
    print("Testing ImageAudioDataset...")
    
    try:
        dataset = ImageAudioDataset("local_training_data")
        print(f"Dataset loaded successfully with {len(dataset)} samples")
        
        # Test loading a sample
        if len(dataset) > 0:
            image, audio, timestep = dataset[0]
            print(f"Sample 0:")
            print(f"  Image shape: {image.shape}")
            print(f"  Audio shape: {audio.shape}")
            print(f"  Timestep: {timestep}")
            print(f"  Metadata: {dataset.get_metadata(0)}")
            print("✅ Dataset test passed!")
        else:
            print("⚠️ Dataset is empty")
            
    except Exception as e:
        print(f"❌ Dataset test failed: {e}")
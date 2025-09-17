#!/usr/bin/env python3
"""
Test script to validate the image-to-music training setup
Run this before starting actual training to catch issues early
"""

import torch
import os
import json
from pathlib import Path
from image_audio_dataset import ImageAudioDataset
from image_trainer import ImageMusicPipeline

def test_dataset():
    """Test the dataset loading and preprocessing"""
    print("=" * 50)
    print("Testing ImageAudioDataset...")
    print("=" * 50)
    
    try:
        dataset = ImageAudioDataset("local_training_data")
        print(f"✅ Dataset loaded: {len(dataset)} samples")
        
        if len(dataset) == 0:
            print("❌ Dataset is empty!")
            return False
        
        # Test loading first sample
        image, audio, timestep = dataset[0]
        print(f"✅ Sample shapes:")
        print(f"   Image: {image.shape} (expected: [3, 224, 224])")
        print(f"   Audio: {audio.shape} (expected: [T, 128])")
        print(f"   Timestep: {timestep.shape} (expected: [1])")
        
        # Test metadata
        metadata = dataset.get_metadata(0)
        print(f"✅ Sample metadata keys: {list(metadata.keys())}")
        
        # Test batch loading
        from torch.utils.data import DataLoader
        dataloader = DataLoader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(dataloader))
        
        images, audios, timesteps = batch
        print(f"✅ Batch shapes:")
        print(f"   Images: {images.shape}")
        print(f"   Audios: {audios.shape}")
        print(f"   Timesteps: {timesteps.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Dataset test failed: {e}")
        return False

def test_model_initialization():
    """Test model initialization without full training"""
    print("\n" + "=" * 50)
    print("Testing ImageMusicPipeline initialization...")
    print("=" * 50)
    
    # Check if ACE-Step checkpoint exists
    checkpoint_dirs = [
        "checkpoints",
        "/cache/checkpoints", 
        "../checkpoints"
    ]
    
    checkpoint_dir = None
    for dir_path in checkpoint_dirs:
        if os.path.exists(dir_path):
            checkpoint_dir = dir_path
            break
    
    if checkpoint_dir is None:
        print("❌ No ACE-Step checkpoint directory found")
        print("   Please provide --checkpoint_dir when running training")
        return False
    
    try:
        # Test model creation (this loads ACE-Step components)
        model = ImageMusicPipeline(
            checkpoint_dir=checkpoint_dir,
            lora_config_path="config/image_music_lora_config.json",
            data_dir="local_training_data",
            batch_size=2,
            max_steps=100  # Small for testing
        )
        
        print(f"✅ Model initialized successfully")
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        print(f"✅ Parameters:")
        print(f"   Total: {total_params:,}")
        print(f"   Trainable: {trainable_params:,}")
        print(f"   Frozen: {frozen_params:,}")
        print(f"   Trainable %: {100 * trainable_params / total_params:.2f}%")
        
        # Expected: Only visual projection should be trainable (~6M params)
        if trainable_params < 1_000_000 or trainable_params > 10_000_000:
            print(f"⚠️  Warning: Unexpected number of trainable parameters")
            print(f"   Expected ~2-6M, got {trainable_params:,}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_forward_pass():
    """Test a forward pass through the model"""
    print("\n" + "=" * 50)
    print("Testing forward pass...")
    print("=" * 50)
    
    try:
        # Create dummy data
        batch_size = 2
        image = torch.randn(batch_size, 3, 224, 224)
        audio = torch.randn(batch_size, 1000, 128)  # 1000 time steps, 128 mel bins
        timestep = torch.randint(0, 1000, (batch_size,))
        
        print(f"✅ Created dummy batch:")
        print(f"   Images: {image.shape}")
        print(f"   Audio: {audio.shape}")
        print(f"   Timesteps: {timestep.shape}")
        
        # Find checkpoint directory
        checkpoint_dirs = ["checkpoints", "/cache/checkpoints", "../checkpoints"]
        checkpoint_dir = None
        for dir_path in checkpoint_dirs:
            if os.path.exists(dir_path):
                checkpoint_dir = dir_path
                break
        
        if checkpoint_dir is None:
            print("⚠️  Skipping forward pass test - no checkpoint directory")
            return True
        
        # Initialize model
        model = ImageMusicPipeline(
            checkpoint_dir=checkpoint_dir,
            lora_config_path="config/image_music_lora_config.json",
            data_dir="local_training_data",
            batch_size=batch_size
        )
        
        model.eval()
        
        # Forward pass
        with torch.no_grad():
            conditioning = model.forward(image, timestep)
            
        print(f"✅ Forward pass successful:")
        print(f"   Conditioning shape: {conditioning.shape}")
        print(f"   Expected: [{batch_size}, {model.ace_transformer.config.hidden_size}]")
        
        # Test training step (without actual training)
        model.train()
        
        try:
            loss = model.compute_flow_matching_loss(audio, conditioning, timestep)
            print(f"✅ Loss computation successful: {loss.item():.6f}")
        except Exception as e:
            print(f"⚠️  Loss computation failed: {e}")
            return False
            
        return True
        
    except Exception as e:
        print(f"❌ Forward pass test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_config_files():
    """Test configuration files"""
    print("\n" + "=" * 50)
    print("Testing configuration files...")
    print("=" * 50)
    
    # Test LoRA config
    lora_config_path = "config/image_music_lora_config.json"
    if not os.path.exists(lora_config_path):
        print(f"❌ LoRA config not found: {lora_config_path}")
        return False
    
    try:
        with open(lora_config_path) as f:
            lora_config = json.load(f)
        
        required_keys = ["r", "lora_alpha", "target_modules", "task_type"]
        for key in required_keys:
            if key not in lora_config:
                print(f"❌ Missing key in LoRA config: {key}")
                return False
        
        print(f"✅ LoRA config valid:")
        print(f"   Rank: {lora_config['r']}")
        print(f"   Alpha: {lora_config['lora_alpha']}")
        print(f"   Target modules: {len(lora_config['target_modules'])}")
        
    except Exception as e:
        print(f"❌ LoRA config test failed: {e}")
        return False
    
    return True

def test_dependencies():
    """Test required dependencies"""
    print("\n" + "=" * 50)
    print("Testing dependencies...")
    print("=" * 50)
    
    required_packages = {
        "torch": "PyTorch",
        "torchvision": "TorchVision", 
        "torchaudio": "TorchAudio",
        "pytorch_lightning": "PyTorch Lightning",
        "timm": "TIMM (for DINOv3)",
        "peft": "PEFT (for LoRA)",
        "transformers": "Transformers",
        "diffusers": "Diffusers"
    }
    
    missing_packages = []
    
    for package, description in required_packages.items():
        try:
            __import__(package)
            print(f"✅ {description}")
        except ImportError:
            print(f"❌ {description} - Missing!")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install " + " ".join(missing_packages))
        return False
    
    return True

def main():
    """Run all tests"""
    print("🧪 Image-to-Music Training Setup Tests")
    print("=" * 60)
    
    tests = [
        ("Dependencies", test_dependencies),
        ("Configuration Files", test_config_files), 
        ("Dataset Loading", test_dataset),
        ("Model Initialization", test_model_initialization),
        ("Forward Pass", test_forward_pass)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        print(f"\n🔍 Running: {test_name}")
        try:
            success = test_func()
            results.append((test_name, success))
            
            if success:
                print(f"✅ {test_name}: PASSED")
            else:
                print(f"❌ {test_name}: FAILED")
                
        except Exception as e:
            print(f"❌ {test_name}: ERROR - {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = sum(1 for _, success in results if success)
    total = len(results)
    
    for test_name, success in results:
        status = "✅ PASS" if success else "❌ FAIL"
        print(f"{status} {test_name}")
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! Ready to start training.")
        print("\nTo start training:")
        print("python train_image_music.py --checkpoint_dir /path/to/ace-step/checkpoints")
    else:
        print(f"\n⚠️  {total - passed} tests failed. Please fix issues before training.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    exit(0 if success else 1)
import os
import time
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Any
import modal
from PIL import Image
import torch
import base64

# Modal app for batch data generation
app = modal.App("batch-image-music-data-generator")

# Reuse the image from your existing pipelines
image = (
    modal.Image.debian_slim(python_version="3.10")
    .apt_install("git", "ffmpeg", "sox", "libsndfile1")
    .pip_install([
        # ACE-Step dependencies
        "datasets==3.4.1",
        "diffusers>=0.33.0",
        "librosa==0.11.0", 
        "loguru==0.7.3",
        "matplotlib==3.10.1",
        "numpy",
        "pypinyin==0.53.0",
        "pytorch_lightning==2.5.1",
        "soundfile==0.13.1",
        "torch",
        "torchaudio", 
        "torchvision",
        "tqdm",
        "transformers==4.50.0",
        "py3langid==0.3.0",
        "hangul-romanize==0.1.0",
        "num2words==0.5.14",
        "spacy==3.8.4",
        "accelerate==1.6.0",
        "cutlet",
        "fugashi[unidic-lite]",
        "click",
        "peft",
        # Image processing dependencies  
        "Pillow",
        "opencv-python",
        "scikit-learn",
        "sentence-transformers",
        "huggingface-hub",
    ])
    .add_local_dir("./ACE-Step", remote_path="/ace-step", copy=True)
    .add_local_file("./image_to_music_modal.py", remote_path="/app/image_to_music_modal.py", copy=True)
    .add_local_file("./dinov3.py", remote_path="/app/dinov3.py", copy=True)
    .run_commands([
        "cd /ace-step && pip install -e .",
    ])
)

# Create volumes for model caching and data storage
volume = modal.Volume.from_name("training-data-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("generated-training-data", create_if_missing=True)
vocal_data_volume = modal.Volume.from_name("generated-vocal-training-data", create_if_missing=True)
image_volume = modal.Volume.from_name("curated-images", create_if_missing=True)

@app.function(
    image=image,
    gpu="A100",
    memory=80000,  # 80GB for both pipelines
    timeout=3600,  # 1 hour per batch
    volumes={
        "/cache": volume,
        "/training_data": data_volume,
        "/images": image_volume
    },
    min_containers=1,
)

def process_image_batch(image_paths: List[str], batch_start_idx: int = 0, output_dir: str = "/training_data"):
    """
    Process a batch of images from Modal volume and generate training data
    
    Args:
        image_paths: List of image file paths on the volume (relative to /images)
        batch_start_idx: Starting index for file naming
        output_dir: Directory to save training data
    
    Returns:
        Dict with generation statistics
    """
    import sys
    sys.path.append('/app')
    sys.path.append('/ace-step')
    
    # Initialize pipelines
    print("Loading Image-to-Music Description Pipeline...")
    try:
        from image_to_music_modal import ImageToMusicPipeline
        image_pipeline = ImageToMusicPipeline()
    except Exception as e:
        print(f"Failed to load image pipeline: {e}")
        return {"error": f"Failed to load image pipeline: {e}"}
    
    print("Loading ACE-Step Pipeline...")
    try:
        from acestep.pipeline_ace_step import ACEStepPipeline
        music_pipeline = ACEStepPipeline(
            checkpoint_dir="/cache/checkpoints",
            torch_compile=False,
            cpu_offload=True,
            overlapped_decode=True
        )
    except Exception as e:
        print(f"Failed to load ACE-Step pipeline: {e}")
        return {"error": f"Failed to load ACE-Step pipeline: {e}"}
    
    # Note: DINOv3 feature extraction is handled internally by ImageToMusicPipeline
    # No need to load DINOv3 separately
    print("Visual feature extraction will be handled by ImageToMusicPipeline internally")
    
    # Best quality parameters for consistent, high-quality music generation
    generation_params = {
        "audio_duration": 60.0,
        "infer_step": 100,          # High quality
        "guidance_scale": 18.0,     # Strong prompt adherence  
        "scheduler_type": "euler",   
        "cfg_type": "apg",
        "omega_scale": 15.0,        # Better quality
        "use_erg_tag": True,
        "use_erg_lyric": True, 
        "use_erg_diffusion": True,
        "guidance_interval": 0.7,   # Strong guidance
        "min_guidance_scale": 8.0,  # High minimum guidance
    }
    
    results = {
        "total_processed": 0,
        "successful": 0, 
        "failed": 0,
        "generated_files": [],
        "errors": []
    }
    
    # Create organized directory structure
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/audio", exist_ok=True)
    os.makedirs(f"{output_dir}/prompts", exist_ok=True) 
    os.makedirs(f"{output_dir}/lyrics", exist_ok=True)
    os.makedirs(f"{output_dir}/metadata", exist_ok=True)
    os.makedirs(f"{output_dir}/summaries", exist_ok=True)
    
    for idx, image_path in enumerate(image_paths):
        try:
            current_idx = batch_start_idx + idx
            print(f"\nProcessing image {current_idx + 1}/{len(image_paths)}: {image_path}")
            
            # Load image from volume  
            full_image_path = f"/images/{image_path}"
            if not os.path.exists(full_image_path):
                raise FileNotFoundError(f"Image not found: {full_image_path}")
            
            pil_image = Image.open(full_image_path).convert('RGB')
            print(f"Loaded image: {pil_image.size}")
            
            # Note: Visual feature extraction is handled internally by ImageToMusicPipeline
            # The pipeline uses DINOv3 -> VLM to generate high-quality music descriptions
            
            # Generate music description
            print("Generating music description...")
            desc_result = image_pipeline.generate_direct_music_description(pil_image)
            full_vlm_response = desc_result.description  
            
            if "[/INST]" in full_vlm_response:
                # Extract content after [/INST] tag
                music_description = full_vlm_response.split("[/INST]")[-1].strip()
            else:
                music_description = full_vlm_response
            
            # Ensure instrumental focus (remove vocal references for consistency)
            music_description_clean = music_description.replace("vocals", "").replace("vocal", "").replace("singing", "").strip()
            if "instrumental" not in music_description_clean.lower():
                music_description_clean += ", instrumental"
            
            print(f"Description: {music_description_clean[:100]}...")
            
            # Generate high-quality music
            print("Generating music...")
            music_start_time = time.time()
            
            # Generate single variation per image
            seed = 42 + current_idx
            file_suffix = f"{current_idx:06d}"
            
            output_paths = music_pipeline(
                prompt=music_description_clean,
                lyrics="[instrumental]",  # Force instrumental
                manual_seeds=[seed],
                save_path=output_dir,
                **generation_params
            )
            
            music_gen_time = time.time() - music_start_time
            print(f"Music generated in {music_gen_time:.2f}s")
            
            if output_paths and len(output_paths) > 0:
                audio_path = output_paths[0]
                
                # Create organized file structure
                base_filename = f"image_{file_suffix}"
                
                # Save audio file in audio directory
                organized_audio_path = f"{output_dir}/audio/{base_filename}.mp3"
                if audio_path != organized_audio_path:
                    os.rename(audio_path, organized_audio_path)
                
                # Save prompt file in prompts directory  
                with open(f"{output_dir}/prompts/{base_filename}.txt", "w", encoding="utf-8") as f:
                    f.write(music_description_clean)
                
                # Save lyrics file in lyrics directory
                with open(f"{output_dir}/lyrics/{base_filename}.txt", "w", encoding="utf-8") as f:
                    f.write("[instrumental]")
                
                # Save metadata in metadata directory
                metadata = {
                    "original_image_path": image_path,
                    "full_vlm_response": full_vlm_response,  # Keep full VLM response with [INST] tags
                    "original_description": music_description,  # Clean description from VLM
                    "cleaned_description": music_description_clean,  # Further cleaned for instrumental
                    "generation_params": generation_params,
                    "seed": seed,
                    "generation_time": music_gen_time,
                    "audio_file": f"audio/{base_filename}.mp3",
                    "prompt_file": f"prompts/{base_filename}.txt", 
                    "lyrics_file": f"lyrics/{base_filename}.txt",
                    "similarity_score": desc_result.similarity_score if hasattr(desc_result, 'similarity_score') else 0.0,
                    "type": "instrumental"
                }
                
                with open(f"{output_dir}/metadata/{base_filename}.json", "w", encoding="utf-8") as f:
                    json.dump(metadata, f, indent=2)
                
                results["generated_files"].append(base_filename)
                print(f"✅ Generated: {base_filename}")
            
            results["successful"] += 1
            
        except Exception as e:
            error_msg = f"Failed to process image {image_path}: {str(e)}"
            print(f"❌ {error_msg}")
            results["errors"].append(error_msg)
            results["failed"] += 1
        
        results["total_processed"] += 1
    
    # Create summaries directory
    os.makedirs(f"{output_dir}/summaries", exist_ok=True)
    
    # Save batch summary in organized folder
    batch_summary = {
        "batch_start_idx": batch_start_idx,
        "batch_size": len(image_paths),
        "results": results,
        "generation_params": generation_params,
        "timestamp": time.time()
    }
    
    with open(f"{output_dir}/summaries/batch_summary_{batch_start_idx:06d}.json", "w") as f:
        json.dump(batch_summary, f, indent=2)
    
    print(f"\n🎯 Batch Summary: {results['successful']}/{results['total_processed']} successful")
    return results

@app.function(
    image=image,
    gpu="A100",
    memory=80000,  # 80GB for both pipelines
    timeout=3600,  # 1 hour per batch
    volumes={
        "/cache": volume,
        "/vocal_training_data": vocal_data_volume,
        "/images": image_volume
    },
    min_containers=1,
)
def process_image_batch_with_lyrics(image_paths: List[str], batch_start_idx: int = 0, output_dir: str = "/vocal_training_data"):
    """
    Process a batch of images and generate vocal music with structured lyrics
    
    Args:
        image_paths: List of image file paths on the volume (relative to /images)
        batch_start_idx: Starting index for file naming
        output_dir: Directory to save vocal training data
    
    Returns:
        Dict with generation statistics
    """
    import sys
    sys.path.append('/app')
    sys.path.append('/ace-step')
    
    # Initialize pipelines
    print("Loading Image-to-Music Description Pipeline...")
    try:
        from image_to_music_modal import ImageToMusicPipeline
        image_pipeline = ImageToMusicPipeline()
    except Exception as e:
        print(f"Failed to load image pipeline: {e}")
        return {"error": f"Failed to load image pipeline: {e}"}
    
    print("Loading ACE-Step Pipeline...")
    try:
        from acestep.pipeline_ace_step import ACEStepPipeline
        music_pipeline = ACEStepPipeline(
            checkpoint_dir="/cache/checkpoints",
            torch_compile=False,
            cpu_offload=True,
            overlapped_decode=True
        )
    except Exception as e:
        print(f"Failed to load ACE-Step pipeline: {e}")
        return {"error": f"Failed to load ACE-Step pipeline: {e}"}
    
    # High quality parameters for vocal music generation
    generation_params = {
        "audio_duration": 100.0,
        "infer_step": 150,          # High quality
        "guidance_scale": 18.0,     # Strong prompt adherence  
        "scheduler_type": "euler",   
        "cfg_type": "apg",
        "omega_scale": 15.0,        # Better quality
        "use_erg_tag": True,
        "use_erg_lyric": True, 
        "use_erg_diffusion": True,
        "guidance_interval": 0.7,   # Strong guidance
        "min_guidance_scale": 8.0,  # High minimum guidance
    }
    
    results = {
        "total_processed": 0,
        "successful": 0, 
        "failed": 0,
        "generated_files": [],
        "errors": []
    }
    
    # Create organized directory structure for vocal data
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(f"{output_dir}/vocal_audio", exist_ok=True)
    os.makedirs(f"{output_dir}/lyrics", exist_ok=True)
    os.makedirs(f"{output_dir}/prompts", exist_ok=True)
    os.makedirs(f"{output_dir}/metadata", exist_ok=True)
    os.makedirs(f"{output_dir}/summaries", exist_ok=True)
    
    for idx, image_path in enumerate(image_paths):
        try:
            current_idx = batch_start_idx + idx
            print(f"\nProcessing image for vocal generation {current_idx + 1}: {image_path}")
            
            # Load image from volume
            full_image_path = f"/images/{image_path}"
            if not os.path.exists(full_image_path):
                raise FileNotFoundError(f"Image not found: {full_image_path}")
            
            pil_image = Image.open(full_image_path).convert('RGB')
            print(f"Loaded image: {pil_image.size}")
            
            # Generate music description 
            print("Generating music description...")
            desc_result = image_pipeline.generate_direct_music_description(pil_image)
            full_vlm_response = desc_result.description  # Keep full VLM response for metadata
            
            # Extract clean music description for ACE-Step (remove VLM instruction tags)
            if "[/INST]" in full_vlm_response:
                # Extract content after [/INST] tag
                music_description = full_vlm_response.split("[/INST]")[-1].strip()
            else:
                music_description = full_vlm_response
            
            # Generate contextual structured lyrics using VLM
            # This uses the same VLM that analyzed the image to create lyrics that match
            # both the visual content and the generated music description
            print("Generating VLM-based structured lyrics...")
            structured_lyrics = image_pipeline.generate_structured_lyrics(pil_image, music_description)
            
            # Generate high-quality vocal music
            print("Generating vocal music...")
            music_start_time = time.time()
            
            # Generate single variation per image
            seed = 42 + current_idx
            file_suffix = f"{current_idx:06d}"
            
            output_paths = music_pipeline(
                prompt=music_description,  # Keep the visual-based description
                lyrics=structured_lyrics,  # Use structured lyrics
                manual_seeds=[seed],
                save_path=output_dir,
                **generation_params
            )
            
            music_gen_time = time.time() - music_start_time
            print(f"Vocal music generated in {music_gen_time:.2f}s")
            
            if output_paths and len(output_paths) > 0:
                audio_path = output_paths[0]
                
                # Create organized file structure for vocal data
                base_filename = f"image_{file_suffix}_vocal"
                
                # Save audio file in vocal_audio directory
                organized_audio_path = f"{output_dir}/vocal_audio/{base_filename}.mp3"
                if audio_path != organized_audio_path:
                    os.rename(audio_path, organized_audio_path)
                
                # Save structured lyrics in lyrics directory  
                with open(f"{output_dir}/lyrics/{base_filename}.txt", "w", encoding="utf-8") as f:
                    f.write(structured_lyrics)
                
                # Save prompt file in prompts directory  
                with open(f"{output_dir}/prompts/{base_filename}.txt", "w", encoding="utf-8") as f:
                    f.write(music_description)
                
                # Save metadata in metadata directory
                metadata = {
                    "original_image_path": image_path,
                    "full_vlm_response": full_vlm_response,  # Keep full VLM response with [INST] tags
                    "clean_music_description": music_description,  # Clean description used for generation
                    "structured_lyrics": structured_lyrics,
                    "lyrics_generation_method": "vlm_generated",  # Indicate VLM-generated lyrics
                    "generation_params": generation_params,
                    "seed": seed,
                    "generation_time": music_gen_time,
                    "audio_file": f"vocal_audio/{base_filename}.mp3",
                    "lyrics_file": f"lyrics/{base_filename}.txt",
                    "prompt_file": f"prompts/{base_filename}.txt",
                    "similarity_score": desc_result.similarity_score if hasattr(desc_result, 'similarity_score') else 0.0,
                    "type": "vocal"
                }
                
                with open(f"{output_dir}/metadata/{base_filename}.json", "w", encoding="utf-8") as f:
                    json.dump(metadata, f, indent=2)
                
                results["generated_files"].append(base_filename)
                print(f"✅ Generated vocal version: {base_filename}")
            
            results["successful"] += 1
            
        except Exception as e:
            error_msg = f"Failed to process vocal generation for image {image_path}: {str(e)}"
            print(f"❌ {error_msg}")
            results["errors"].append(error_msg)
            results["failed"] += 1
        
        results["total_processed"] += 1
    
    # Create summaries directory
    os.makedirs(f"{output_dir}/summaries", exist_ok=True)
    
    # Save batch summary in organized folder
    batch_summary = {
        "batch_start_idx": batch_start_idx,
        "batch_size": len(image_paths),
        "results": results,
        "generation_params": generation_params,
        "timestamp": time.time(),
        "type": "vocal_generation"
    }
    
    with open(f"{output_dir}/summaries/vocal_batch_summary_{batch_start_idx:06d}.json", "w") as f:
        json.dump(batch_summary, f, indent=2)
    
    print(f"\n🎯 Vocal Batch Summary: {results['successful']}/{results['total_processed']} successful")
    return results

@app.function(
    image=image,
    timeout=300,
    volumes={
        "/training_data": data_volume,
        "/images": image_volume
    }
)
def list_images_in_volume(directory: str = "/images"):
    """
    List all images in the Modal volume
    
    Args:
        directory: Directory to scan for images
    
    Returns:
        List of image file paths
    """
    supported_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tiff')
    image_files = []
    
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.lower().endswith(supported_extensions):
                # Get relative path from the images directory
                rel_path = os.path.relpath(os.path.join(root, file), directory)
                image_files.append(rel_path)
    
    print(f"Found {len(image_files)} images in {directory}")
    return sorted(image_files)

@app.function(
    image=image,
    timeout=300,
    volumes={"/training_data": data_volume}
)
def prepare_ace_step_dataset(data_dir: str = "/training_data", repeat_count: int = 100):
    """
    Convert generated training data to ACE-Step Huggingface dataset format
    
    Args:
        data_dir: Directory containing generated training files
        repeat_count: Number of times to repeat data for training
    """
    import sys
    sys.path.append('/ace-step')
    
    # Use ACE-Step's existing dataset conversion script
    from convert2hf_dataset import main as convert_main
    import argparse
    
    # Create args for the converter
    class Args:
        def __init__(self):
            self.data_dir = data_dir
            self.repeat_count = repeat_count
            self.output_name = "image_to_music_dataset"
    
    args = Args()
    
    try:
        print(f"Converting {data_dir} to Huggingface dataset format...")
        convert_main(args)
        print("✅ Dataset conversion completed")
        return {"status": "success", "dataset_path": f"{data_dir}/{args.output_name}"}
    except Exception as e:
        print(f"❌ Dataset conversion failed: {e}")
        return {"status": "error", "error": str(e)}

# Local utility functions for batch processing
@app.local_entrypoint()
def generate_training_data_from_volume(
    batch_size: int = 10,
    max_images: int = 1000,
    image_directory: str = "/images",
    start_from_image: int = 145
):
    """
    Generate training data from images stored in Modal volume
    
    Args:
        batch_size: Number of images to process per batch
        max_images: Maximum number of images to process
        image_directory: Directory containing images in the volume
        start_from_image: Image index to start processing from (0-based)
    """
    # Get list of all images in the volume
    print("Scanning volume for images...")
    all_image_paths = list_images_in_volume.remote(image_directory)
    
    # Apply start_from_image offset and max_images limit
    total_available = len(all_image_paths)
    if start_from_image >= total_available:
        print(f"❌ start_from_image ({start_from_image}) exceeds total images ({total_available})")
        return {"error": f"start_from_image ({start_from_image}) exceeds total images ({total_available})"}
    
    # Slice from start_from_image
    all_image_paths = all_image_paths[start_from_image:]
    
    # Limit to requested number
    all_image_paths = all_image_paths[:max_images]
    
    print(f"Starting from image index {start_from_image}")
    print(f"Processing {len(all_image_paths)} images in batches of {batch_size}")
    
    # Process in batches
    results_summary = {
        "total_batches": 0,
        "total_successful": 0,
        "total_failed": 0,
        "batch_results": []
    }
    
    for i in range(0, len(all_image_paths), batch_size):
        batch_paths = all_image_paths[i:i+batch_size]
        batch_start_idx = start_from_image + i  # Adjust batch start index for resume
        
        print(f"\n🚀 Processing batch {i//batch_size + 1}/{(len(all_image_paths)-1)//batch_size + 1}")
        print(f"Images {batch_start_idx} to {batch_start_idx + len(batch_paths) - 1}")
        
        # Process batch on Modal
        try:
            batch_result = process_image_batch.remote(batch_paths, batch_start_idx)
            results_summary["batch_results"].append(batch_result)
            results_summary["total_successful"] += batch_result["successful"]
            results_summary["total_failed"] += batch_result["failed"]
            results_summary["total_batches"] += 1
            
            print(f"✅ Batch completed: {batch_result['successful']}/{batch_result['total_processed']} successful")
            
        except Exception as e:
            print(f"❌ Batch failed: {e}")
            results_summary["total_failed"] += len(batch_paths)
    
    print(f"\n🎯 Final Summary:")
    print(f"Total Batches: {results_summary['total_batches']}")
    print(f"Total Successful: {results_summary['total_successful']}")
    print(f"Total Failed: {results_summary['total_failed']}")
    print(f"Success Rate: {results_summary['total_successful']/(results_summary['total_successful']+results_summary['total_failed'])*100:.1f}%")
    
    # Create local summaries directory and save final summary
    os.makedirs("summaries", exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    with open(f"summaries/training_data_generation_summary_{timestamp}.json", "w") as f:
        json.dump(results_summary, f, indent=2)
    
    return results_summary

@app.local_entrypoint()
def cleanup_root_files():
    """Move any existing output files from root to organized folders."""
    import glob
    import shutil
    
    # Create summaries directory
    os.makedirs("summaries", exist_ok=True)
    
    # Move existing summary files
    summary_patterns = [
        "training_data_generation_summary*.json",
        "vocal_training_data_generation_summary*.json", 
        "batch_summary_*.json",
        "vocal_batch_summary_*.json",
        "output_*_input_params.json"
    ]
    
    moved_files = []
    for pattern in summary_patterns:
        for file_path in glob.glob(pattern):
            if os.path.isfile(file_path):
                dest_path = f"summaries/{file_path}"
                shutil.move(file_path, dest_path)
                moved_files.append(f"{file_path} -> {dest_path}")
    
    if moved_files:
        print(f"Moved {len(moved_files)} files to summaries folder:")
        for move in moved_files:
            print(f"  {move}")
    else:
        print("No files to move - root directory is clean")
    
    return moved_files

@app.local_entrypoint()
def list_volume_images():
    """List all images available in the Modal volume"""
    image_paths = list_images_in_volume.remote()
    print(f"Found {len(image_paths)} images:")
    for i, path in enumerate(image_paths[:20]):  # Show first 20
        print(f"  {i+1:3d}. {path}")
    if len(image_paths) > 20:
        print(f"  ... and {len(image_paths) - 20} more images")
    return image_paths

@app.local_entrypoint()
def generate_vocal_training_data_from_volume(
    batch_size: int = 10,
    max_images: int = 1000,
    image_directory: str = "/images"
):
    """
    Generate vocal training data with structured lyrics from images stored in Modal volume
    
    Args:
        batch_size: Number of images to process per batch
        max_images: Maximum number of images to process
        image_directory: Directory containing images in the volume
    """
    # Get list of all images in the volume
    print("Scanning volume for images (vocal generation)...")
    all_image_paths = list_images_in_volume.remote(image_directory)
    
    # Limit to requested number
    all_image_paths = all_image_paths[:max_images]
    
    print(f"Processing {len(all_image_paths)} images for vocal generation in batches of {batch_size}")
    
    # Process in batches
    results_summary = {
        "total_batches": 0,
        "total_successful": 0,
        "total_failed": 0,
        "batch_results": [],
        "type": "vocal_generation"
    }
    
    for i in range(0, len(all_image_paths), batch_size):
        batch_paths = all_image_paths[i:i+batch_size]
        batch_start_idx = i
        
        print(f"\n🎤 Processing vocal batch {i//batch_size + 1}/{(len(all_image_paths)-1)//batch_size + 1}")
        print(f"Images {batch_start_idx} to {batch_start_idx + len(batch_paths) - 1}")
        
        # Process batch on Modal for vocal generation
        try:
            batch_result = process_image_batch_with_lyrics.remote(batch_paths, batch_start_idx)
            results_summary["batch_results"].append(batch_result)
            results_summary["total_successful"] += batch_result["successful"]
            results_summary["total_failed"] += batch_result["failed"]
            results_summary["total_batches"] += 1
            
            print(f"✅ Vocal batch completed: {batch_result['successful']}/{batch_result['total_processed']} successful")
            
        except Exception as e:
            print(f"❌ Vocal batch failed: {e}")
            results_summary["total_failed"] += len(batch_paths)
    
    print(f"\n🎯 Final Vocal Generation Summary:")
    print(f"Total Batches: {results_summary['total_batches']}")
    print(f"Total Successful: {results_summary['total_successful']}")
    print(f"Total Failed: {results_summary['total_failed']}")
    print(f"Success Rate: {results_summary['total_successful']/(results_summary['total_successful']+results_summary['total_failed'])*100:.1f}%")
    
    # Create local summaries directory and save final summary
    os.makedirs("summaries", exist_ok=True)
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    with open(f"summaries/vocal_training_data_generation_summary_{timestamp}.json", "w") as f:
        json.dump(results_summary, f, indent=2)
    
    return results_summary

@app.function(
    image=image,
    gpu="A100",
    memory=40000,
    timeout=600,
    volumes={
        "/cache": volume,
        "/images": image_volume
    }
)
def test_vlm_lyrics_generation(image_path: str = None):
    """Test VLM lyrics generation with a sample image from the volume."""
    import sys
    sys.path.append('/app')
    
    try:
        from image_to_music_modal import ImageToMusicPipeline
        pipeline = ImageToMusicPipeline()
        
        # Use provided image or find a sample
        if image_path:
            full_image_path = f"/images/{image_path}"
        else:
            # Find any image in the volume
            import os
            for root, dirs, files in os.walk("/images"):
                for file in files:
                    if file.lower().endswith(('.jpg', '.jpeg', '.png', '.webp')):
                        full_image_path = os.path.join(root, file)
                        image_path = os.path.relpath(full_image_path, "/images")
                        break
                if 'full_image_path' in locals():
                    break
        
        if not os.path.exists(full_image_path):
            return {"error": f"Image not found: {full_image_path}"}
        
        # Load image
        pil_image = Image.open(full_image_path).convert('RGB')
        print(f"Testing with image: {image_path} ({pil_image.size})")
        
        # Generate music description first
        print("Generating music description...")
        desc_result = pipeline.generate_direct_music_description(pil_image)
        music_description = desc_result.description
        
        print(f"Music description: {music_description[:200]}...")
        
        # Generate VLM lyrics
        print("Generating VLM-based lyrics...")
        vlm_lyrics = pipeline.generate_structured_lyrics(pil_image, music_description)
        
        # Generate fallback lyrics for comparison
        print("Generating fallback lyrics...")
        fallback_lyrics = pipeline._generate_fallback_lyrics(music_description)
        
        result = {
            "image_path": image_path,
            "music_description": music_description,
            "vlm_lyrics": vlm_lyrics,
            "fallback_lyrics": fallback_lyrics,
            "vlm_lyrics_length": len(vlm_lyrics),
            "fallback_lyrics_length": len(fallback_lyrics)
        }
        
        print("\n" + "="*60)
        print("VLM-GENERATED LYRICS:")
        print("="*60)
        print(vlm_lyrics)
        print("\n" + "="*60)
        print("FALLBACK LYRICS:")
        print("="*60)
        print(fallback_lyrics)
        print("="*60)
        
        return result
        
    except Exception as e:
        return {"error": f"Failed to test lyrics generation: {e}"}

@app.local_entrypoint()
def test_lyrics_generation(image_path: str = None):
    """Test VLM lyrics generation locally."""
    result = test_vlm_lyrics_generation.remote(image_path)
    print("Lyrics generation test result:")
    if "error" in result:
        print(f"❌ Error: {result['error']}")
    else:
        print(f"✅ Successfully generated lyrics for {result['image_path']}")
        print(f"VLM lyrics length: {result['vlm_lyrics_length']} characters")
        print(f"Fallback lyrics length: {result['fallback_lyrics_length']} characters")
    return result

@app.local_entrypoint() 
def convert_to_ace_step_dataset():
    """Convert generated data to ACE-Step training format"""
    result = prepare_ace_step_dataset.remote()
    print("Dataset conversion result:", result)
    return result

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate training data from Modal volume images")
    parser.add_argument("--list-images", action="store_true", help="List all images in the volume")
    parser.add_argument("--generate", action="store_true", help="Generate instrumental training data from volume images")
    parser.add_argument("--generate-vocals", action="store_true", help="Generate vocal training data with lyrics from volume images")
    parser.add_argument("--test-lyrics", action="store_true", help="Test VLM lyrics generation with a sample image")
    parser.add_argument("--test-image", type=str, help="Specific image path for lyrics testing")
    parser.add_argument("--cleanup", action="store_true", help="Move existing output files to organized folders")
    parser.add_argument("--batch-size", type=int, default=5, help="Batch size for processing")
    parser.add_argument("--max-images", type=int, default=200, help="Maximum images to process")
    parser.add_argument("--start-from", type=int, default=145, help="Image index to start processing from (0-based) - defaults to 145 (image 146)")
    parser.add_argument("--convert-dataset", action="store_true", help="Convert generated data to ACE-Step format")
    
    args = parser.parse_args()
    
    if args.list_images:
        list_volume_images()
    elif args.generate:
        print(f"Starting instrumental training data generation from Modal volume")
        print(f"Batch size: {args.batch_size}, Max images: {args.max_images}, Start from: {args.start_from}")
        generate_training_data_from_volume(args.batch_size, args.max_images, start_from_image=args.start_from)
    elif args.generate_vocals:
        print(f"Starting vocal training data generation from Modal volume")
        print(f"Batch size: {args.batch_size}, Max images: {args.max_images}")
        generate_vocal_training_data_from_volume(args.batch_size, args.max_images)
    elif args.test_lyrics:
        print("Testing VLM lyrics generation...")
        test_lyrics_generation(args.test_image)
    elif args.cleanup:
        print("Cleaning up root directory...")
        cleanup_root_files()
    elif args.convert_dataset:
        print("Converting generated data to ACE-Step dataset format...")
        convert_to_ace_step_dataset()
    else:
        print("Usage examples:")
        print("  python batch_image_to_music_data_generator.py --list-images")
        print("  python batch_image_to_music_data_generator.py --generate --max-images 500")
        print("  python batch_image_to_music_data_generator.py --generate-vocals --max-images 500")
        print("  python batch_image_to_music_data_generator.py --test-lyrics")
        print("  python batch_image_to_music_data_generator.py --test-lyrics --test-image path/to/image.jpg")
        print("  python batch_image_to_music_data_generator.py --cleanup")
        print("  python batch_image_to_music_data_generator.py --convert-dataset")
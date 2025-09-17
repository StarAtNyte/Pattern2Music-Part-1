import modal
import json
import base64
import io
import os
from pathlib import Path
import torch
import numpy as np
from typing import List, Dict, Optional, Tuple
import time
from dataclasses import dataclass
import pickle
import hashlib
from fastapi import FastAPI, UploadFile, File, Form, Request, HTTPException, status
from fastapi.responses import HTMLResponse, JSONResponse
import requests
import zipfile
from PIL import Image

# Add ACE-Step imports for music generation
try:
    import sys
    sys.path.append('/ace-step')
    from acestep.pipeline_ace_step import ACEStepPipeline
except ImportError:
    print("ACE-Step not available, music generation will be disabled")
    ACEStepPipeline = None

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "ffmpeg", "sox", "libsndfile1")
    .pip_install([
        "torch>=2.1.0", "torchvision>=0.16.0", "transformers>=4.46.0",
        "accelerate", "safetensors", "Pillow", "fastapi",
        "uvicorn", "python-multipart", "numpy", "tqdm", 
        "scikit-learn", "sentence-transformers", "aiofiles", "timm",
        "requests",
        # ACE-Step dependencies
        "librosa==0.11.0", 
        "loguru==0.7.3",
        "soundfile==0.13.1",
        "torchaudio", 
        "pytorch_lightning==2.5.1",
        "datasets==3.4.1",
        "diffusers>=0.33.0",
        "matplotlib==3.10.1",
        "pypinyin==0.53.0",
        "py3langid==0.3.0",
        "hangul-romanize==0.1.0",
        "num2words==0.5.14",
        "spacy==3.8.4",
        "cutlet",
        "fugashi[unidic-lite]",
        "click",
        "peft",
        "huggingface-hub"
    ])
    .add_local_dir(".", "/app", copy = True)
    .add_local_dir("./ACE-Step", "/ace-step", copy = True)
    .run_commands([
        "mkdir -p /app/cache",
        "cd /ace-step && pip install -e ."
    ])
)

app = modal.App("image-to-music-description", image=image)

# Volumes for model caching and embeddings storage
model_volume = modal.Volume.from_name("music-model-vol", create_if_missing=True)
embeddings_volume = modal.Volume.from_name("music-embeddings-vol", create_if_missing=True)

# Model configurations  
DINOV3_MODEL = "facebook/dinov3-vitb16-pretrain-lvd1689m"  # Fallback HF model
DINOV3_DIRECT_DOWNLOAD = True  # Prefer direct download from Meta servers using fresh links

# VLM Model Options (choose one)
VLM_OPTIONS = {
    "llava_next": "llava-hf/llava-v1.6-mistral-7b-hf",  # Best overall
    "qwen2_vl": "Qwen/Qwen2-VL-7B-Instruct",           # Excellent reasoning  
    "cogvlm2": "THUDM/cogvlm2-llama3-chat-19B",        # Strong creative tasks
    "internvl": "OpenGVLab/InternVL2-8B",              # Good multimodal
    "minicpm": "openbmb/MiniCPM-V-2_6",                # Efficient & capable
    "phi3_vision": "microsoft/Phi-3-vision-128k-instruct", # Fast inference
    "blip2": "Salesforce/blip2-flan-t5-xl"             # Fallback option
}

# Default VLM (change this to experiment)
VLM_MODEL = VLM_OPTIONS["llava_next"]

@dataclass
class MusicDescriptionResult:
    description: str
    similarity_score: float
    reference_image_id: Optional[str]
    musical_elements: Dict[str, str]

class ImageToMusicPipeline:
    def __init__(self):
        self.dinov3_processor = None
        self.dinov3_model = None
        self.vlm_processor = None
        self.vlm_model = None
        self.embeddings_db = {}
        self.music_descriptions_db = {}
        
    def initialize_dinov3(self):
        """Initialize DINOv3 model for feature extraction using the proper method."""
        if self.dinov3_model is None:
            if DINOV3_DIRECT_DOWNLOAD:
                print("Loading DINOv3 model using direct download from Meta servers...")
            else:
                print(f"Loading DINOv3 model: {DINOV3_MODEL}")
            self._load_dinov3_proper()
    
    def _load_dinov3_proper(self):
        """Proper DINOv3 loading method with direct download from Meta."""
        try:
            # First try direct download from Meta using fresh links
            print(f"Attempting to load DINOv3 with direct download...")
            self._load_dinov3_direct_download()
            
        except Exception as e:
            print(f"Error loading DINOv3 with direct download: {e}")
            print("Trying Hugging Face transformers approach...")
            self._load_dinov3_huggingface()
    
    def _load_dinov3_huggingface(self):
        """Load DINOv3 from Hugging Face as fallback."""
        try:
            from transformers import AutoModel
            import os
            
            print(f"Attempting to load DINOv3 with transformers...")
            
            # Get HF token if available (needed for gated models)
            hf_token = os.getenv("HF_TOKEN", None)
            
            # Load model directly from Hugging Face (no processor needed for feature extraction)
            self.dinov3_model = AutoModel.from_pretrained(
                DINOV3_MODEL,
                token=hf_token if hf_token else None
            )
            
            # Move to CUDA and set to eval mode
            self.dinov3_model.to("cuda").eval()
            
            self.use_custom_transform = True  # Use custom transform like in dinov3.py
            print("DINOv3 model loaded successfully from Hugging Face!")
            
        except Exception as e:
            print(f"Error loading DINOv3 with transformers: {e}")
            print("Trying PyTorch Hub approach...")
            self._load_dinov3_pytorch_hub()
    
    def _load_dinov3_direct_download(self):
        """Load DINOv3 using direct download from Meta servers with fresh links."""
        try:
            import torch
            from torchvision import transforms
            import os
            import requests
            from pathlib import Path
            
            print("Loading DINOv3 via direct download from Meta...")
            
            # Create model directory
            model_dir = Path("/models/dinov3")
            model_dir.mkdir(parents=True, exist_ok=True)
            
            # Read fresh links from dinoLinks.txt
            links_file = Path("/app/dinoLinks.txt")
            if not links_file.exists():
                links_file = Path("dinoLinks.txt")
            
            if links_file.exists():
                print(f"Found DINO links file: {links_file}")
                models_to_try = self._parse_dino_links(links_file)
                
                if not models_to_try:
                    raise Exception("No valid DINO model links found in dinoLinks.txt")
                
                print(f"Available models: {list(models_to_try.keys())}")
                
                # Try models in order of preference: vitb16, vits16, vitl16, vith16plus, vit7b16
                model_preference = ['vitb16', 'vits16', 'vitl16', 'vith16plus', 'vit7b16']
                
                for model_variant in model_preference:
                    if model_variant in models_to_try:
                        try:
                            print(f"Attempting to load {model_variant}...")
                            model_info = models_to_try[model_variant]
                            success = self._download_and_load_model(model_dir, model_info, model_variant)
                            if success:
                                print(f"Successfully loaded {model_variant}!")
                                return
                        except Exception as variant_error:
                            print(f"Failed to load {model_variant}: {variant_error}")
                            continue
                
                raise Exception("All DINOv3 model variants failed to load")
            else:
                print("dinoLinks.txt not found, will use fallback loading methods")
                raise Exception("dinoLinks.txt not found")
                
        except Exception as e:
            print(f"Error with direct download: {e}")
            raise e
    
    def _parse_dino_links(self, links_file):
        """Parse dinoLinks.txt to extract model URLs and filenames."""
        with open(links_file, 'r') as f:
            content = f.read()
        
        lines = content.split('\n')
        models = {}
        
        current_filename = None
        
        for line in lines:
            line = line.strip()
            
            # Check if line is a filename
            if line.endswith('.pth') and not line.startswith('https://'):
                current_filename = line
            
            # Check if line is a URL
            elif line.startswith('https://') and current_filename:
                # Extract model variant from filename
                if 'dinov3_vitb16' in current_filename:
                    models['vitb16'] = {'filename': current_filename, 'url': line}
                elif 'dinov3_vits16' in current_filename:
                    models['vits16'] = {'filename': current_filename, 'url': line}
                elif 'dinov3_vitl16' in current_filename:
                    models['vitl16'] = {'filename': current_filename, 'url': line}
                elif 'dinov3_vith16plus' in current_filename:
                    models['vith16plus'] = {'filename': current_filename, 'url': line}
                elif 'dinov3_vit7b16' in current_filename:
                    models['vit7b16'] = {'filename': current_filename, 'url': line}
                elif 'dinov3_convnext' in current_filename:
                    # Skip ConvNeXT variants for now as they need different handling
                    pass
                
                current_filename = None
        
        return models
    
    def _download_and_load_model(self, model_dir, model_info, model_variant):
        """Download and load a specific DINOv3 model variant."""
        import torch
        from torchvision import transforms
        import requests
        
        model_filename = model_info['filename']
        model_url = model_info['url']
        model_path = model_dir / model_filename
        
        try:
            # Download model if not exists
            if not model_path.exists():
                print(f"Downloading {model_variant} model: {model_filename}")
                print(f"From URL: {model_url[:80]}...")
                
                response = requests.get(model_url, stream=True, timeout=300)
                response.raise_for_status()
                
                with open(model_path, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
                print(f"Downloaded model to: {model_path}")
            else:
                print(f"Using cached model: {model_path}")
            
            # Load the model
            print(f"Loading {model_variant} model from local file...")
            
            # Try different loading methods
            hub_model_name = f'dinov3_{model_variant}' if model_variant != 'vith16plus' else 'dinov3_vith16plus'
            
            try:
                # Try torch hub first
                self.dinov3_model = torch.hub.load('facebookresearch/dinov3', hub_model_name, pretrained=False)
                state_dict = torch.load(model_path, map_location='cpu')
                self.dinov3_model.load_state_dict(state_dict)
                print(f"Loaded {model_variant} via torch.hub")
            except Exception as hub_error:
                print(f"Hub loading failed: {hub_error}, trying timm...")
                
                # Fallback to timm
                import timm
                
                # Map model variants to timm model names
                timm_mapping = {
                    'vits16': 'vit_small_patch16_224',
                    'vitb16': 'vit_base_patch16_224', 
                    'vitl16': 'vit_large_patch16_224',
                    'vith16plus': 'vit_huge_patch16_224',
                    'vit7b16': 'vit_giant_patch16_224'
                }
                
                timm_model_name = timm_mapping.get(model_variant, 'vit_base_patch16_224')
                self.dinov3_model = timm.create_model(timm_model_name, pretrained=False, num_classes=0)
                
                state_dict = torch.load(model_path, map_location='cpu')
                self.dinov3_model.load_state_dict(state_dict, strict=False)
                print(f"Loaded {model_variant} via timm")
            
            self.dinov3_model.to("cuda").eval()
            
            # DINOv3 preprocessing transform
            normalize_stats = {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            }
            
            self.dinov3_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=normalize_stats["mean"], std=normalize_stats["std"]),
            ])
            
            self.use_custom_transform = True
            print(f"DINOv3 {model_variant} loaded via direct download successfully!")
            return True
            
        except Exception as e:
            print(f"Error loading {model_variant} model: {e}")
            # Clean up failed download
            if model_path.exists():
                try:
                    model_path.unlink()
                except:
                    pass
            return False
    
    def _load_dinov3_pytorch_hub(self):
        """Load DINOv3 using PyTorch Hub with correct model names."""
        try:
            import torch
            from torchvision import transforms
            
            print("Loading DINOv3 via PyTorch Hub...")
            
            # Try DINOv3 model from PyTorch Hub
            self.dinov3_model = torch.hub.load('facebookresearch/dinov3', 'dinov3_vitb16')
            self.dinov3_model.to("cuda").eval()
            
            # DINOv3 preprocessing transform (same as in dinov3.py)
            normalize_stats = {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            }
            
            self.dinov3_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=normalize_stats["mean"], std=normalize_stats["std"]),
            ])
            
            self.use_custom_transform = True
            print("DINOv3 loaded via PyTorch Hub successfully!")
            
        except Exception as e:
            print(f"Error loading DINOv3 via PyTorch Hub: {e}")
            print("Using DINOv2 as fallback...")
            self._load_dinov2_fallback()
    
    def _load_dinov3_direct(self):
        """Direct DINOv3 loading using safetensors/direct download."""
        try:
            import torch
            from torchvision import transforms
            import os
            
            print("Loading DINOv3 directly from Hugging Face (simplified approach)...")
            
            # Use the same approach as _load_dinov3_proper but without processor
            from transformers import AutoModel
            
            # Get HF token if available (needed for gated models)
            hf_token = os.getenv("HF_TOKEN", None)
            
            # Load model directly from Hugging Face
            self.dinov3_model = AutoModel.from_pretrained(
                DINOV3_MODEL,
                token=hf_token if hf_token else None
            )
            
            # Move to CUDA and set to eval mode
            self.dinov3_model.to("cuda").eval()
            
            # Use the same preprocessing as in dinov3.py
            normalize_stats = {
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
            }
            
            self.dinov3_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=normalize_stats["mean"], std=normalize_stats["std"]),
            ])
            
            self.use_custom_transform = True
            print("DINOv3 loaded successfully from Hugging Face!")
            
        except Exception as e:
            print(f"Error with direct loading: {e}")
            print("Trying alternative approach...")
            self._load_dinov3_alternative()
    
    def _load_dinov3_alternative(self):
        """Alternative DINOv3 loading with different model."""
        try:
            from transformers import AutoModel
            from torchvision import transforms
            import os
            
            print("Trying alternative DINOv3 model...")
            
            # Try a different DINOv3 model variant
            alternative_model = "facebook/dinov3-vitb16-pretrain-lvd142m"  # Different variant
            hf_token = os.getenv("HF_TOKEN", None)
            
            self.dinov3_model = AutoModel.from_pretrained(
                alternative_model,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
                token=hf_token if hf_token else None
            )
            self.dinov3_model.to("cuda").to(torch.float32).eval()
            
            # Create custom transform pipeline 
            self.dinov3_transform = transforms.Compose([
                transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            
            self.use_custom_transform = True
            print(f"Alternative DINOv3 model loaded: {alternative_model}")
            
        except Exception as e:
            print(f"Error with alternative DINOv3: {e}")
            print("Using DINOv2 as fallback...")
            self._load_dinov2_fallback()
    
    def _load_dinov2_fallback(self):
        """Fallback to DINOv2 which works reliably."""
        try:
            from transformers import AutoImageProcessor, AutoModel
            
            print("Loading DINOv2 as fallback...")
            
            # DINOv2 works reliably
            dinov2_model = "facebook/dinov2-base"
            self.dinov3_processor = AutoImageProcessor.from_pretrained(dinov2_model)
            self.dinov3_model = AutoModel.from_pretrained(dinov2_model)
            self.dinov3_model.to("cuda").eval()
            
            self.use_custom_transform = False
            print("DINOv2 fallback loaded successfully!")
            
        except Exception as e:
            print(f"Error with DINOv2 fallback: {e}")
            print("Using CLIP as final fallback...")
            
            # Final fallback to CLIP
            from transformers import CLIPProcessor, CLIPVisionModel
            self.dinov3_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.dinov3_model = CLIPVisionModel.from_pretrained("openai/clip-vit-base-patch32")
            self.dinov3_model.to("cuda").eval()
            self.use_custom_transform = False
            print("CLIP fallback loaded successfully!")
    
    def initialize_vlm(self):
        """Initialize Vision Language Model for music description generation."""
        if self.vlm_model is None:
            print(f"Loading VLM model: {VLM_MODEL}")
            
            # Determine model type and load accordingly
            if "llava" in VLM_MODEL.lower():
                from transformers import LlavaNextProcessor, LlavaNextForConditionalGeneration
                self.vlm_processor = LlavaNextProcessor.from_pretrained(VLM_MODEL)
                self.vlm_model = LlavaNextForConditionalGeneration.from_pretrained(
                    VLM_MODEL,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            elif "qwen2-vl" in VLM_MODEL.lower():
                from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
                self.vlm_processor = AutoProcessor.from_pretrained(VLM_MODEL)
                self.vlm_model = Qwen2VLForConditionalGeneration.from_pretrained(
                    VLM_MODEL,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            elif "cogvlm" in VLM_MODEL.lower():
                from transformers import AutoModelForCausalLM, LlamaTokenizer
                self.vlm_processor = LlamaTokenizer.from_pretrained(VLM_MODEL)
                self.vlm_model = AutoModelForCausalLM.from_pretrained(
                    VLM_MODEL,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True
                )
            elif "internvl" in VLM_MODEL.lower():
                from transformers import AutoModel, AutoTokenizer
                self.vlm_processor = AutoTokenizer.from_pretrained(VLM_MODEL, trust_remote_code=True)
                self.vlm_model = AutoModel.from_pretrained(
                    VLM_MODEL,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True
                )
            elif "minicpm" in VLM_MODEL.lower():
                from transformers import AutoModel, AutoTokenizer
                self.vlm_processor = AutoTokenizer.from_pretrained(VLM_MODEL, trust_remote_code=True)
                self.vlm_model = AutoModel.from_pretrained(
                    VLM_MODEL,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True
                )
            elif "phi" in VLM_MODEL.lower():
                from transformers import AutoModelForCausalLM, AutoProcessor
                self.vlm_processor = AutoProcessor.from_pretrained(VLM_MODEL, trust_remote_code=True)
                self.vlm_model = AutoModelForCausalLM.from_pretrained(
                    VLM_MODEL,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    trust_remote_code=True
                )
            else:  # Fallback to BLIP2
                from transformers import Blip2Processor, Blip2ForConditionalGeneration
                self.vlm_processor = Blip2Processor.from_pretrained(VLM_MODEL)
                self.vlm_model = Blip2ForConditionalGeneration.from_pretrained(
                    VLM_MODEL,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            
            print(f"VLM loaded successfully: {VLM_MODEL}")
    
    def extract_dinov3_features(self, image: Image.Image) -> np.ndarray:
        """Extract DINOv3 features from an image using proper method."""
        self.initialize_dinov3()
        
        with torch.no_grad():
            # Convert image to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Use the same preprocessing as in dinov3.py
            if getattr(self, 'use_custom_transform', False):
                # Create preprocessing transform similar to dinov3.py
                from torchvision import transforms
                
                # Use the same normalization stats as in dinov3.py for LVD dataset
                normalize_stats = {
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                }
                
                # Pad to multiple of patch size (16) without resizing
                import math
                W, H = image.size
                ps = 16  # patch size
                H_pad = int(math.ceil(H / ps) * ps)
                W_pad = int(math.ceil(W / ps) * ps)
                
                # Only pad if needed
                if (H_pad, W_pad) != (H, W):
                    from PIL import ImageOps
                    image_padded = Image.new("RGB", (W_pad, H_pad), (0, 0, 0))
                    image_padded.paste(image, (0, 0))
                else:
                    image_padded = image
                
                # Transform
                transform = transforms.Compose([
                    transforms.ToTensor(),
                    transforms.Normalize(mean=normalize_stats["mean"], std=normalize_stats["std"]),
                ])
                
                # Apply transform
                pixel_tensor = transform(image_padded).unsqueeze(0).to("cuda")  # (1,3,H,W)
                
                # Extract features - DINOv3 expects direct tensor input, not pixel_values kwarg
                outputs = self.dinov3_model(pixel_tensor)
                
                # Handle different output formats
                if hasattr(outputs, 'last_hidden_state'):
                    # Transformers-style output
                    features = outputs.last_hidden_state.squeeze(0)  # (T,D)
                    cls_features = features[0]  # CLS token (D,)
                elif isinstance(outputs, dict) and 'x_norm_clstoken' in outputs:
                    # DINOv3 hub-style output with CLS token
                    cls_features = outputs['x_norm_clstoken'].squeeze(0)  # (D,)
                elif isinstance(outputs, torch.Tensor):
                    # Direct tensor output - assume it's already the CLS token or pooled features
                    cls_features = outputs.squeeze(0)
                    if cls_features.dim() > 1:
                        # If multiple tokens, take the first (CLS token)
                        cls_features = cls_features[0]
                else:
                    # Try to extract features from the output
                    if hasattr(outputs, 'pooler_output'):
                        cls_features = outputs.pooler_output.squeeze(0)
                    elif hasattr(outputs, 'last_hidden_state'):
                        features = outputs.last_hidden_state.squeeze(0)
                        cls_features = features[0]
                    else:
                        raise ValueError(f"Unexpected output format from DINOv3: {type(outputs)}")
            else:
                # Fallback to processor approach
                inputs = self.dinov3_processor(images=image, return_tensors="pt")
                inputs = {k: v.to("cuda") for k, v in inputs.items()}
                outputs = self.dinov3_model(**inputs)
                cls_features = outputs.last_hidden_state[0, 0]  # CLS token
            
            # Convert to numpy
            if torch.is_tensor(cls_features):
                features_np = cls_features.float().cpu().numpy()
            else:
                features_np = np.array(cls_features)
        
        return features_np
    
    # Removed similarity search methods - we don't need them anymore
    
    def generate_music_description(self, image: Image.Image, similar_images: List[Tuple[str, float]]) -> MusicDescriptionResult:
        """Generate music description using VLM, considering similar images."""
        self.initialize_vlm()
        
        # Base music-focused prompt
        base_prompt = "Analyze this image and describe the musical qualities it would inspire. Focus on:\n- Tempo and rhythm patterns\n- Instrumental choices\n- Musical genre/style\n- Emotional atmosphere and mood\n- Specific musical elements that match the visual\n\nProvide a detailed musical description:"
        
        # If we have similar images, incorporate their musical elements
        context_prompt = base_prompt
        reference_id = None
        similarity_score = 0.0
        
        if similar_images:
            reference_id, similarity_score = similar_images[0]
            if reference_id in self.music_descriptions_db:
                prev_description = self.music_descriptions_db[reference_id]
                context_prompt = f"This image is similar to one that inspired: '{prev_description['description'][:150]}...'\n\n{base_prompt}\n\nCreate a related but distinct musical description that builds on similar themes:"
        
        # Generate description based on model type
        description = self._generate_with_model(image, context_prompt)
        
        # Extract musical elements
        musical_elements = self._extract_musical_elements(description)
        
        return MusicDescriptionResult(
            description=description,
            similarity_score=similarity_score,
            reference_image_id=reference_id,
            musical_elements=musical_elements
        )
    
    def generate_music_from_embeddings(self, image: Image.Image, features: np.ndarray) -> MusicDescriptionResult:
        """Generate music description using DINOv3 embeddings directly as input to VLM."""
        self.initialize_vlm()
        
        # Generate using enhanced embedding-to-text approach
        description = self._generate_with_embeddings(features)
        
        # Extract musical elements
        musical_elements = self._extract_musical_elements(description)
        
        return MusicDescriptionResult(
            description=description,
            similarity_score=0.0,
            reference_image_id=None,
            musical_elements=musical_elements
        )
    
    def _generate_with_embeddings(self, features: np.ndarray) -> str:
        """Generate music description using DINOv3 embeddings directly in VLM."""
        import torch
        
        # Try direct embedding injection into VLM first
        try:
            return self._inject_embeddings_into_vlm(features)
        except Exception as e:
            print(f"Direct VLM embedding injection failed: {e}")
            print("Falling back to enhanced text-based approach...")
            return self._generate_with_embedding_analysis_enhanced(features)
    
    def _inject_embeddings_into_vlm(self, features: np.ndarray) -> str:
        """Inject DINOv3 embeddings directly into VLM's vision processing."""
        import torch
        
        # Convert to torch tensor
        if isinstance(features, np.ndarray):
            embedding_tensor = torch.from_numpy(features).float().to("cuda")
        else:
            embedding_tensor = features.float().to("cuda")
        
        # Create the prompt for music generation
        prompt = """Analyze the visual content and create a detailed music description that captures its essence.

Generate music that includes:
- Musical genre and style that matches the visual theme
- Tempo and rhythm patterns inspired by the visual energy
- Instruments and textures that complement the visual elements
- Emotional atmosphere that reflects the visual mood
- Musical motifs that translate the visual composition
- Production techniques that enhance the aesthetic

Provide a detailed music production prompt:"""
        
        # Try different VLM architectures
        if "llava" in VLM_MODEL.lower():
            return self._inject_into_llava(embedding_tensor, prompt)
        elif "qwen" in VLM_MODEL.lower():
            return self._inject_into_qwen(embedding_tensor, prompt)
        else:
            return self._inject_generic_vlm(embedding_tensor, prompt)
    
    def _inject_into_llava(self, embeddings: torch.Tensor, prompt: str) -> str:
        try:
            model_dtype = next(self.vlm_model.parameters()).dtype
            
            # --- 1. Project DINOv3 embeddings to the LLM's embedding space ---
            dino_dim = embeddings.shape[-1]  # Should be 768
            # Handle different model config structures - LlavaNextConfig might not have hidden_size directly
            if hasattr(self.vlm_model.config, 'hidden_size'):
                llm_hidden_dim = self.vlm_model.config.hidden_size
            elif hasattr(self.vlm_model.config, 'text_config') and hasattr(self.vlm_model.config.text_config, 'hidden_size'):
                llm_hidden_dim = self.vlm_model.config.text_config.hidden_size
            else:
                # Fallback to a common size for LLMs
                llm_hidden_dim = 4096
                print(f"Could not determine hidden size from config, using default: {llm_hidden_dim}")

            # Create a simple linear adapter if it doesn't exist
            if not hasattr(self, 'dino_to_llm_adapter') or self.dino_to_llm_adapter.in_features != dino_dim:
                print(f"Creating dimension adapter: {dino_dim} -> {llm_hidden_dim}")
                self.dino_to_llm_adapter = torch.nn.Linear(
                    dino_dim,
                    llm_hidden_dim
                ).to(self.vlm_model.device, dtype=model_dtype)

            # Project the features
            # Reshape DINOv3 CLS token [768] -> [1, 1, 768] -> [1, 1, 4096]
            image_features = self.dino_to_llm_adapter(embeddings.unsqueeze(0).unsqueeze(0).to(model_dtype))
            
            # --- 2. Prepare the text prompt and find the image token placeholder ---
            # LLaVA uses a special <image> token. We need to insert our features there.
            # We also need to add the correct chat template structure.
            final_prompt = f"<image>\n{prompt}"

            input_ids = self.vlm_processor.tokenizer(final_prompt, return_tensors="pt").input_ids.to(self.vlm_model.device)
            
            # Find the position of the image token
            # Handle different processor types - some don't have image_token_index attribute
            if hasattr(self.vlm_processor, 'image_token_index'):
                image_token_index = torch.where(input_ids == self.vlm_processor.image_token_index)[1]
            else:
                # Fallback: Try to find the image token manually
                # LLaVA typically uses <image> token
                image_token = self.vlm_processor.tokenizer.convert_tokens_to_ids('<image>')
                if image_token == self.vlm_processor.tokenizer.unk_token_id:
                    # If <image> token is unknown, try <|image|> or other variants
                    image_token = self.vlm_processor.tokenizer.convert_tokens_to_ids('<|image|>')
                image_token_index = torch.where(input_ids == image_token)[1]
            if image_token_index.shape[0] == 0:
                # If we still can't find the image token, try alternative approaches
                print("Warning: Could not find image token in prompt. Using fallback method.")
                # Fallback: Insert image features at a fixed position or use alternative method
                # For now, we'll raise an error but with more context
                raise ValueError("The <image> token was not found in the prompt. Please ensure the prompt includes an image token.")

            # --- 3. Get embeddings for the text parts ---
            # Handle different model architectures
            if hasattr(self.vlm_model, 'get_input_embeddings'):
                token_embeddings = self.vlm_model.get_input_embeddings()
            elif hasattr(self.vlm_model, 'model') and hasattr(self.vlm_model.model, 'embed_tokens'):
                token_embeddings = self.vlm_model.model.embed_tokens
            else:
                # Fallback to the first module that looks like an embedding layer
                token_embeddings = next(self.vlm_model.modules())
            
            # Embeddings for tokens before the image
            text_embeds_before_image = token_embeddings(input_ids[:, :image_token_index[0]])
            
            # Embeddings for tokens after the image
            text_embeds_after_image = token_embeddings(input_ids[:, image_token_index[0] + 1:])
            
            # --- 4. Concatenate all parts to create the final inputs_embeds ---
            inputs_embeds = torch.cat([
                text_embeds_before_image,
                image_features,  # Our projected DINOv3 features
                text_embeds_after_image
            ], dim=1)

            # --- 5. Generate text using the combined embeddings ---
            with torch.no_grad():
                # Prepare generation parameters with fallbacks for different model versions
                generation_kwargs = {
                    'inputs_embeds': inputs_embeds,
                    'max_new_tokens': 300,
                    'temperature': 0.7,
                    'do_sample': True
                }
                
                # Add tokenizer-specific parameters if available
                if hasattr(self.vlm_processor.tokenizer, 'pad_token_id') and self.vlm_processor.tokenizer.pad_token_id is not None:
                    generation_kwargs['pad_token_id'] = self.vlm_processor.tokenizer.pad_token_id
                if hasattr(self.vlm_processor.tokenizer, 'eos_token_id') and self.vlm_processor.tokenizer.eos_token_id is not None:
                    generation_kwargs['eos_token_id'] = self.vlm_processor.tokenizer.eos_token_id
                
                outputs = self.vlm_model.generate(**generation_kwargs)
            
            response = self.vlm_processor.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return self._clean_response(response, prompt)

        except Exception as e:
            import traceback
            print(f"LLaVA embedding injection failed: {e}\n{traceback.format_exc()}")
            raise e
            

    def _inject_into_qwen(self, embeddings: torch.Tensor, prompt: str) -> str:
        """Inject DINOv3 embeddings into Qwen2-VL's vision pathway."""
        try:
            # Ensure embeddings match model dtype
            embeddings = embeddings.to(dtype=next(self.vlm_model.parameters()).dtype)
            
            # Qwen2-VL uses similar architecture but different interfaces
            # Prepare embeddings for Qwen's format
            if embeddings.dim() == 1:
                vision_features = embeddings.unsqueeze(0).unsqueeze(0)  # [1, 1, 768]
            else:
                vision_features = embeddings
            
            print(f"Qwen vision features shape: {vision_features.shape}, dtype: {vision_features.dtype}")
            
            # Create conversation format for Qwen2-VL
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "vision_features", "features": vision_features}  # Custom field
                    ],
                },
            ]
            
            # Try to use Qwen's processor with custom features
            try:
                # Method 1: Direct feature injection
                text_inputs = self.vlm_processor.tokenizer(
                    prompt,
                    return_tensors="pt",
                    padding=True,
                    truncation=True
                ).to("cuda")
                
                with torch.no_grad():
                    # Try various Qwen-specific parameters
                    generation_kwargs = {
                        "input_ids": text_inputs["input_ids"],
                        "attention_mask": text_inputs["attention_mask"],
                        "max_new_tokens": 300,
                        "temperature": 0.7,
                        "do_sample": True
                    }
                    
                    # Try different parameter names for Qwen
                    for param_name in ["vision_hidden_states", "image_embeds", "visual_features", "encoder_hidden_states"]:
                        try:
                            generation_kwargs[param_name] = vision_features
                            outputs = self.vlm_model.generate(**generation_kwargs)
                            response = self.vlm_processor.tokenizer.decode(outputs[0], skip_special_tokens=True)
                            return self._clean_response(response, prompt)
                        except Exception as param_error:
                            print(f"Qwen parameter {param_name} failed: {param_error}")
                            generation_kwargs.pop(param_name, None)
                            continue
                    
                    raise Exception("No compatible Qwen parameter found")
                    
            except Exception as method1_error:
                print(f"Qwen method 1 failed: {method1_error}")
                raise method1_error
                
        except Exception as e:
            print(f"Qwen embedding injection failed: {e}")
            raise e
    
    def _inject_generic_vlm(self, embeddings: torch.Tensor, prompt: str) -> str:
        """Generic VLM embedding injection approach."""
        try:
            # Ensure embeddings match model dtype
            embeddings = embeddings.to(dtype=next(self.vlm_model.parameters()).dtype)
            
            # Generic approach for other VLM architectures
            if embeddings.dim() == 1:
                vision_features = embeddings.unsqueeze(0).unsqueeze(0)
            else:
                vision_features = embeddings
            
            print(f"Generic VLM vision features shape: {vision_features.shape}, dtype: {vision_features.dtype}")
            
            text_inputs = self.vlm_processor.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to("cuda")
            
            with torch.no_grad():
                # Try common VLM parameter names
                generation_kwargs = {
                    "input_ids": text_inputs["input_ids"],
                    "attention_mask": text_inputs["attention_mask"],
                    "max_new_tokens": 300,
                    "temperature": 0.7,
                    "do_sample": True
                }
                
                # Try various embedding parameter names
                param_names = [
                    "vision_features", "image_features", "visual_embeds", "image_embeds",
                    "encoder_hidden_states", "vision_hidden_states", "visual_features",
                    "images_embeds", "vision_outputs", "image_outputs"
                ]
                
                for param_name in param_names:
                    try:
                        generation_kwargs[param_name] = vision_features
                        outputs = self.vlm_model.generate(**generation_kwargs)
                        response = self.vlm_processor.tokenizer.decode(outputs[0], skip_special_tokens=True)
                        return self._clean_response(response, prompt)
                    except Exception:
                        generation_kwargs.pop(param_name, None)
                        continue
                
                raise Exception("No compatible VLM parameter found")
                
        except Exception as e:
            print(f"Generic VLM embedding injection failed: {e}")
            raise e
    
    def _generate_with_embedding_analysis_enhanced(self, features: np.ndarray) -> str:
        """Enhanced fallback using detailed embedding analysis."""
        # Convert embeddings to detailed musical insights
        musical_insights = self._embeddings_to_musical_features(features)
        
        # Create rich prompt with embedding-derived musical characteristics
        prompt = f"""Create a detailed music production prompt based on the following semantic analysis:

{musical_insights}

Generate a comprehensive music description that includes:
- Musical genre and style that matches these characteristics
- Tempo and rhythm patterns that reflect the energy signature
- Specific instruments and sounds that complement these qualities
- Emotional atmosphere and mood that captures the essence
- Musical motifs, progressions, and arrangements
- Production techniques, effects, and sound design elements

Write this as a detailed music production prompt suitable for AI music generation:"""
        
        # Use text-only generation with rich semantic features
        return self._generate_text_only(prompt)
    
    def _embeddings_to_musical_features(self, features: np.ndarray) -> str:
        """Convert DINOv3 embeddings to detailed musical characteristics."""
        import numpy as np
        
        # Statistical analysis
        mean_val = float(np.mean(features))
        std_val = float(np.std(features))
        max_val = float(np.max(features))
        min_val = float(np.min(features))
        median_val = float(np.median(features))
        
        # Percentile analysis for energy distribution
        p25 = float(np.percentile(features, 25))
        p75 = float(np.percentile(features, 75))
        p90 = float(np.percentile(features, 90))
        
        # Feature activation patterns
        positive_ratio = float(np.sum(features > 0) / len(features))
        high_activation_ratio = float(np.sum(features > p75) / len(features))
        dynamic_range = max_val - min_val
        
        # Map to musical characteristics
        tempo_energy = "Fast" if high_activation_ratio > 0.3 else "Medium" if high_activation_ratio > 0.15 else "Slow"
        complexity = "Complex" if std_val > 0.4 else "Moderate" if std_val > 0.2 else "Simple"
        brightness = "Bright" if mean_val > 0.1 else "Neutral" if mean_val > -0.1 else "Dark"
        dynamics = "Dynamic" if dynamic_range > 3.0 else "Steady" if dynamic_range > 1.5 else "Stable"
        
        # Determine musical genre tendencies from embedding patterns
        genre_indicators = []
        if high_activation_ratio > 0.35 and std_val > 0.35:
            genre_indicators.append("Electronic/Experimental")
        if 0.15 < high_activation_ratio < 0.3 and std_val > 0.25:
            genre_indicators.append("Rock/Pop")
        if high_activation_ratio < 0.2 and mean_val < 0:
            genre_indicators.append("Ambient/Atmospheric")
        if std_val > 0.4 and abs(mean_val) < 0.1:
            genre_indicators.append("Jazz/Classical")
        
        genre_suggestion = ", ".join(genre_indicators) if genre_indicators else "Versatile"
        
        # Instrument suggestions based on activation patterns
        instruments = []
        if positive_ratio > 0.6:
            instruments.extend(["bright synths", "piano", "bells"])
        if mean_val < -0.1:
            instruments.extend(["deep bass", "strings", "atmospheric pads"])
        if std_val > 0.3:
            instruments.extend(["percussion", "dynamic instruments"])
        
        instrument_list = ", ".join(instruments) if instruments else "varied instrumentation"
        
        # Mood analysis
        if mean_val > 0.1 and high_activation_ratio > 0.25:
            mood = "Energetic and uplifting"
        elif mean_val < -0.1 and std_val < 0.25:
            mood = "Calm and contemplative"
        elif std_val > 0.4:
            mood = "Dynamic and varied"
        else:
            mood = "Balanced and neutral"
            
        analysis = f"""SEMANTIC MUSICAL CHARACTERISTICS:

🎵 TEMPO & ENERGY:
- Energy Level: {tempo_energy} (activation ratio: {high_activation_ratio:.3f})
- Rhythmic Complexity: {complexity} (variation: {std_val:.3f})
- Dynamic Range: {dynamics} (range: {dynamic_range:.2f})

🎭 MOOD & ATMOSPHERE:
- Overall Mood: {mood}
- Tonal Character: {brightness} (mean: {mean_val:.3f})
- Emotional Depth: {'Deep' if abs(mean_val) > 0.2 else 'Surface-level'}

🎼 MUSICAL STYLE:
- Genre Tendencies: {genre_suggestion}
- Harmonic Complexity: {'Rich' if std_val > 0.3 else 'Simple'}
- Textural Density: {'Dense' if positive_ratio > 0.7 else 'Sparse' if positive_ratio < 0.3 else 'Moderate'}

🎹 INSTRUMENTATION:
- Suggested Instruments: {instrument_list}
- Sound Character: {'Bright and crisp' if mean_val > 0 else 'Warm and deep'}
- Production Style: {'Layered and complex' if std_val > 0.35 else 'Clean and focused'}

📊 EMBEDDING STATISTICS:
- Feature Dimensionality: {len(features)}D semantic space
- Statistical Summary: mean={mean_val:.3f}, std={std_val:.3f}, range=[{min_val:.2f}, {max_val:.2f}]
- Distribution: P25={p25:.3f}, Median={median_val:.3f}, P75={p75:.3f}, P90={p90:.3f}"""
        
        return analysis
    
    def _generate_text_only(self, prompt: str) -> str:
        """Generate using text-only approach with LLM."""
        try:
            # Use the VLM's text generation capabilities without image input
            if "llava" in VLM_MODEL.lower():
                return self._generate_llava_text_only(prompt)
            elif "qwen" in VLM_MODEL.lower():
                return self._generate_qwen_text_only(prompt)
            else:
                return self._generate_generic_text_only(prompt)
                
        except Exception as e:
            print(f"Text-only generation failed: {e}")
            return f"A musical composition inspired by semantic visual features with {prompt.split('Energy Level: ')[1].split(' ')[0].lower()} energy, featuring dynamic instrumentation and atmospheric elements that capture the essence of the visual content."
    
    def _generate_llava_text_only(self, prompt: str) -> str:
        """Generate with LLaVA using text-only input."""
        try:
            # Use LLaVA's tokenizer and model for text generation
            inputs = self.vlm_processor.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2048
            ).to("cuda")
            
            with torch.no_grad():
                outputs = self.vlm_model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=300,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.vlm_processor.tokenizer.pad_token_id,
                    eos_token_id=self.vlm_processor.tokenizer.eos_token_id
                )
            
            response = self.vlm_processor.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return self._clean_response(response, prompt)
            
        except Exception as e:
            print(f"LLaVA text generation failed: {e}")
            raise e
    
    def _generate_qwen_text_only(self, prompt: str) -> str:
        """Generate with Qwen using text-only input."""
        try:
            inputs = self.vlm_processor.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to("cuda")
            
            with torch.no_grad():
                outputs = self.vlm_model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=300,
                    temperature=0.7,
                    do_sample=True
                )
            
            response = self.vlm_processor.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return self._clean_response(response, prompt)
            
        except Exception as e:
            print(f"Qwen text generation failed: {e}")
            raise e
    
    def _generate_generic_text_only(self, prompt: str) -> str:
        """Generic text-only generation."""
        try:
            inputs = self.vlm_processor.tokenizer(
                prompt,
                return_tensors="pt",
                padding=True,
                truncation=True
            ).to("cuda")
            
            with torch.no_grad():
                outputs = self.vlm_model.generate(
                    **inputs,
                    max_new_tokens=300,
                    temperature=0.7,
                    do_sample=True
                )
            
            response = self.vlm_processor.tokenizer.decode(outputs[0], skip_special_tokens=True)
            return self._clean_response(response, prompt)
            
        except Exception as e:
            print(f"Generic text generation failed: {e}")
            raise e
    
    # Removed old embedding methods - using enhanced text-based approach instead
    
    def _generate_with_embedding_analysis(self, image: Image.Image, features: np.ndarray) -> str:
        """Fallback: Generate using embedding analysis in text prompt."""
        # Convert embeddings to interpretable features for the prompt
        embedding_analysis = self._analyze_embeddings(features)
        
        # Create prompt that incorporates embedding insights
        prompt = f"""Based on semantic visual embeddings, create a detailed music description.

DINOv3 semantic analysis:
{embedding_analysis}

Generate music that captures:
- Musical genre and style that matches the semantic content
- Tempo and rhythm inspired by the visual energy patterns
- Instruments and textures that complement the semantic elements
- Emotional atmosphere that reflects the embedding characteristics
- Musical motifs that translate the semantic patterns
- Production techniques that enhance the overall aesthetic

Create a detailed music production prompt:"""
        
        # Generate description using image + embedding analysis
        return self._generate_with_model(image, prompt)
    
    def _analyze_embeddings(self, features: np.ndarray) -> str:
        """Analyze DINOv3 embeddings to extract semantic insights for music generation."""
        try:
            # Basic statistical analysis of the embedding vector
            mean_activation = float(np.mean(features))
            std_activation = float(np.std(features))
            max_activation = float(np.max(features))
            min_activation = float(np.min(features))
            
            # Analyze embedding patterns for music mapping
            high_energy_ratio = float(np.sum(features > np.percentile(features, 75)) / len(features))
            low_energy_ratio = float(np.sum(features < np.percentile(features, 25)) / len(features))
            
            # Map embedding characteristics to musical concepts
            analysis = f"""- Semantic complexity: {'High' if std_activation > 0.3 else 'Medium' if std_activation > 0.15 else 'Low'} (std: {std_activation:.3f})
- Visual energy: {'High' if high_energy_ratio > 0.3 else 'Medium' if high_energy_ratio > 0.2 else 'Low'} (activation ratio: {high_energy_ratio:.3f})
- Tonal balance: {'Dynamic' if abs(mean_activation) < 0.1 else 'Bright' if mean_activation > 0 else 'Dark'} (mean: {mean_activation:.3f})
- Feature richness: {'Rich' if max_activation - min_activation > 2.0 else 'Moderate' if max_activation - min_activation > 1.0 else 'Subtle'}
- Embedding dimensionality: {len(features)} semantic features"""
            
            return analysis
            
        except Exception as e:
            print(f"Error analyzing embeddings: {e}")
            return "- Visual semantic features extracted from DINOv3\n- Features contain rich semantic information for music generation"
    
    def generate_direct_music_description(self, image: Image.Image) -> MusicDescriptionResult:
        """Generate music description directly without semantic guidance."""
        self.initialize_vlm()
        
        # Focused prompt for direct music description generation
        prompt = """Analyze this image and create a detailed music description or prompt that captures its essence. 

Describe what kind of music this image would inspire, including:
- Musical genre and style
- Tempo and rhythm
- Instruments and sounds
- Emotional mood and atmosphere
- Specific musical elements that match the visual
- Production techniques or effects

Write this as a detailed music production prompt that could be used to create the perfect soundtrack for this image."""
        
        # Generate description
        description = self._generate_with_model(image, prompt)
        
        # Extract musical elements
        musical_elements = self._extract_musical_elements(description)
        
        return MusicDescriptionResult(
            description=description,
            similarity_score=0.0,
            reference_image_id=None,
            musical_elements=musical_elements
        )
    
    def generate_image_description(self, image: Image.Image) -> str:
        """Generate general image description without music focus."""
        self.initialize_vlm()
        
        # General image description prompt
        prompt = """Analyze this image and provide a detailed description of what you see. Include:

- Main subjects and objects in the image
- Setting, location, or environment
- Colors, lighting, and visual composition
- Mood and atmosphere
- Style and artistic elements
- Any notable details or textures

Provide a comprehensive visual description in paragraph form."""
        
        # Generate description
        return self._generate_with_model(image, prompt)
    
    def _generate_with_model(self, image: Image.Image, prompt: str) -> str:
        """Generate description using the appropriate model type."""
        try:
            if "llava" in VLM_MODEL.lower():
                # LLaVA Next - fix image token mismatch issue
                try:
                    # Use chat template format for LLaVA
                    conversation = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image", "image": image},
                            ],
                        },
                    ]
                    
                    # Apply chat template
                    prompt_text = self.vlm_processor.apply_chat_template(
                        conversation, tokenize=False, add_generation_prompt=True
                    )
                    
                    # Process inputs
                    inputs = self.vlm_processor(
                        text=prompt_text, 
                        images=image, 
                        return_tensors="pt"
                    ).to("cuda")
                    
                    with torch.no_grad():
                        outputs = self.vlm_model.generate(
                            **inputs,
                            max_new_tokens=800,  # Increased for longer lyrics
                            temperature=0.7,
                            do_sample=True,
                            pad_token_id=self.vlm_processor.tokenizer.pad_token_id,
                            eos_token_id=self.vlm_processor.tokenizer.eos_token_id
                        )
                    
                    response = self.vlm_processor.decode(outputs[0], skip_special_tokens=True)
                    # Clean up the response
                    response = self._clean_response(response, prompt_text)
                    return response
                    
                except Exception as llava_error:
                    print(f"LLaVA processing failed: {llava_error}")
                    # Fallback to simple text generation
                    return f"A musical composition inspired by the visual elements in this image. The piece would feature ambient textures and melodic elements that reflect the image's mood, colors, and composition."
                
            elif "qwen2-vl" in VLM_MODEL.lower():
                # Qwen2-VL
                messages = [
                    {"role": "user", "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]}
                ]
                inputs = self.vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self.vlm_processor(text=inputs, images=[image], return_tensors="pt").to("cuda")
                
                with torch.no_grad():
                    outputs = self.vlm_model.generate(
                        **inputs,
                        max_new_tokens=800,  # Increased for longer lyrics
                        temperature=0.7,
                        do_sample=True
                    )
                
                response = self.vlm_processor.decode(outputs[0], skip_special_tokens=True)
                return self._clean_response(response, prompt)
                
            elif "phi" in VLM_MODEL.lower():
                # Phi-3 Vision
                messages = [
                    {"role": "user", "content": f"<|image_1|>\n{prompt}"}
                ]
                inputs = self.vlm_processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                inputs = self.vlm_processor(text=inputs, images=[image], return_tensors="pt").to("cuda")
                
                with torch.no_grad():
                    outputs = self.vlm_model.generate(
                        **inputs,
                        max_new_tokens=800,  # Increased for longer lyrics
                        temperature=0.7,
                        do_sample=True,
                        eos_token_id=self.vlm_processor.tokenizer.eos_token_id
                    )
                
                response = self.vlm_processor.decode(outputs[0], skip_special_tokens=True)
                return self._clean_response(response, prompt)
                
            else:
                # Fallback to BLIP2 or similar
                inputs = self.vlm_processor(images=image, text=prompt, return_tensors="pt").to("cuda")
                
                with torch.no_grad():
                    outputs = self.vlm_model.generate(
                        **inputs,
                        max_length=800,  # Increased for longer lyrics
                        num_beams=5,
                        temperature=0.7,
                        do_sample=True
                    )
                
                response = self.vlm_processor.decode(outputs[0], skip_special_tokens=True)
                return self._clean_response(response, prompt)
                
        except Exception as e:
            print(f"Error generating with model: {e}")
            return f"A musical composition inspired by the visual elements, colors, and mood of this image. The piece would capture the essence and atmosphere conveyed through the visual medium."
    
    def _clean_response(self, response: str, prompt: str) -> str:
        """Clean up model response by removing prompt and unnecessary text."""
        # Remove instruction tags first (most important for lyrics)
        if "[INST]" in response and "[/INST]" in response:
            # Extract only the content after [/INST]
            parts = response.split("[/INST]")
            if len(parts) > 1:
                response = parts[-1].strip()
        
        # Remove the original prompt if it appears in response
        if prompt in response:
            response = response.replace(prompt, "").strip()
        
        # Remove common prefixes/suffixes
        prefixes_to_remove = ["assistant:", "Assistant:", "AI:", "Response:", "Answer:", "Here are", "Here is"]
        for prefix in prefixes_to_remove:
            if response.lower().startswith(prefix.lower()):
                response = response[len(prefix):].strip()
        
        # Remove special tokens that might remain
        special_tokens = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "</s>", "<s>", "[INST]", "[/INST]"]
        for token in special_tokens:
            response = response.replace(token, "").strip()
        
        # Remove any remaining instruction-like text at the beginning
        lines = response.split('\n')
        cleaned_lines = []
        skip_instruction_lines = True
        
        for line in lines:
            line = line.strip()
            # Skip lines that look like instructions
            if skip_instruction_lines and any(word in line.lower() for word in [
                'analyze', 'create', 'generate', 'write', 'follow', 'reflect', 'match', 'tell', 'use'
            ]) and not line.startswith('['):
                continue
            else:
                skip_instruction_lines = False
                if line:  # Only add non-empty lines
                    cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines).strip()
    
    def _extract_musical_elements(self, description: str) -> Dict[str, str]:
        """Extract structured musical elements from description."""
        elements = {
            "tempo": "moderate",
            "mood": "neutral",
            "genre": "ambient",
            "instruments": "synthesizer",
            "rhythm": "steady"
        }
        
        description_lower = description.lower()
        
        # Tempo detection
        if any(word in description_lower for word in ["fast", "quick", "rapid", "energetic", "upbeat"]):
            elements["tempo"] = "fast"
        elif any(word in description_lower for word in ["slow", "gentle", "calm", "peaceful", "relaxed"]):
            elements["tempo"] = "slow"
        
        # Mood detection
        if any(word in description_lower for word in ["happy", "joyful", "bright", "cheerful"]):
            elements["mood"] = "happy"
        elif any(word in description_lower for word in ["sad", "melancholy", "dark", "somber"]):
            elements["mood"] = "sad"
        elif any(word in description_lower for word in ["mysterious", "ethereal", "ambient"]):
            elements["mood"] = "mysterious"
        
        # Genre detection
        if any(word in description_lower for word in ["classical", "orchestral", "symphony"]):
            elements["genre"] = "classical"
        elif any(word in description_lower for word in ["electronic", "synth", "digital"]):
            elements["genre"] = "electronic"
        elif any(word in description_lower for word in ["jazz", "blues", "swing"]):
            elements["genre"] = "jazz"
        elif any(word in description_lower for word in ["rock", "guitar", "drums"]):
            elements["genre"] = "rock"
        
        return elements
    
    def generate_structured_lyrics(self, image: Image.Image, music_description: str) -> str:
        """Generate structured lyrics based on image analysis using VLM."""
        self.initialize_vlm()
        
        # Create a simpler, more direct prompt for lyrics generation
        lyrics_prompt = f"""Based on this image and music style, write song lyrics with verse/chorus structure.

Music: {music_description}

Write complete song lyrics using this format:
[verse]
[chorus]
[verse]
[bridge]
[verse]

Make the lyrics match the image's mood and the musical style described above."""
        
        try:
            # Generate lyrics using the VLM
            lyrics_response = self._generate_with_model(image, lyrics_prompt)
            
            # Clean up the response and ensure proper formatting
            structured_lyrics = self._format_lyrics_response(lyrics_response)
            
            return structured_lyrics
            
        except Exception as e:
            print(f"Error generating VLM lyrics: {e}")
            # Fallback to a generic but contextual structure
            return self._generate_fallback_lyrics(music_description)
    
    def _format_lyrics_response(self, lyrics_response: str) -> str:
        """Format and clean the VLM lyrics response."""
        # The response should already be cleaned by _clean_response, but do additional cleanup
        lines = lyrics_response.split('\n')
        formatted_lines = []
        
        # Look for actual lyrics content - be more permissive
        found_lyrics_start = False
        
        for line in lines:
            line = line.strip()
            
            # Skip empty lines at the beginning, but keep them within lyrics
            if not line:
                if found_lyrics_start:
                    formatted_lines.append("")
                continue
            
            # Check if this is a song structure tag
            if line.startswith('[') and ']' in line:
                found_lyrics_start = True
                formatted_lines.append(line)
            # If we've found lyrics, include all non-instruction lines
            elif found_lyrics_start:
                # Skip obvious instruction lines
                if not any(phrase in line.lower() for phrase in [
                    'analyze this', 'create lyrics', 'generate', 'write lyrics', 
                    'music description:', 'follow proper', 'reflect the visual'
                ]):
                    formatted_lines.append(line)
            # If no structure tags yet, look for lyrics that might not have tags
            elif not found_lyrics_start and len(line) > 10 and not any(phrase in line.lower() for phrase in [
                'analyze', 'create', 'generate', 'write', 'description:', 'follow', 'reflect'
            ]):
                # This might be lyrics without proper tags
                found_lyrics_start = True
                formatted_lines.append('[verse]')  # Add missing tag
                formatted_lines.append(line)
        
        # Join and ensure we have proper structure
        formatted_lyrics = '\n'.join(formatted_lines)
        
        # Validate structure - ensure we have at least verse and chorus tags
        if '[verse]' not in formatted_lyrics.lower():
            formatted_lyrics = '[verse]\n' + formatted_lyrics
        if '[chorus]' not in formatted_lyrics.lower():
            # Insert a chorus after the first verse
            lines = formatted_lyrics.split('\n')
            verse_count = 0
            insert_pos = len(lines)
            for i, line in enumerate(lines):
                if '[verse]' in line.lower():
                    verse_count += 1
                    if verse_count == 1:
                        # Find end of first verse
                        for j in range(i+1, len(lines)):
                            if lines[j].startswith('[') or j == len(lines)-1:
                                insert_pos = j
                                break
                        break
            
            # Insert chorus
            chorus_lines = ['\n[chorus]', 'In this moment we are one', 'With the beauty that we see', 'Every color tells a story', 'Setting all our spirits free']
            lines[insert_pos:insert_pos] = chorus_lines
            formatted_lyrics = '\n'.join(lines)
        
        return formatted_lyrics.strip()
    
    def _generate_fallback_lyrics(self, music_description: str) -> str:
        """Generate fallback lyrics based on music description analysis."""
        description_lower = music_description.lower()
        
        # Analyze the music description to determine theme
        if any(word in description_lower for word in ['nature', 'landscape', 'mountain', 'forest', 'ocean', 'sky']):
            return """[verse]
In nature's embrace we find our way
Where earth and sky in harmony play
Every breath of wind tells a story
Of ancient times and natural glory

[verse]
Through valleys deep and mountains high
Beneath the ever-changing sky
We walk the paths that time has made
In nature's light, we're not afraid

[chorus]
Here in the wild we come alive
Where natural rhythms help us thrive
Every leaf and stone and tree
Sings the song of being free

[verse]
The morning light breaks through the mist
By nature's beauty we are kissed
In this sacred, timeless space
We find our truth, we find our place

[bridge]
Listen to the earth's own song
It's been playing all along
In the whisper of the breeze
In the rustling of the trees

[verse]
When the day gives way to night
Stars emerge in silver light
Nature's symphony plays on
From the dusk until the dawn"""
        
        elif any(word in description_lower for word in ['city', 'urban', 'street', 'lights', 'building']):
            return """[verse]
City lights paint the night in gold
Stories in every street unfold
Concrete rhythms pulse and flow
In this place where dreamers go

[verse]
Through the maze of steel and glass
Watching all the people pass
Every face holds mystery
In this urban symphony

[chorus]
In the city we belong
Where the nights are never long
Every heartbeat synchronized
With the rhythm of our lives

[verse]
Neon signs and midnight calls
Echo through the canyon walls
Of this metropolitan dance
Where we all deserve a chance

[bridge]
Above the noise we find our voice
In this city of our choice
Every street and every door
Leads to something worth living for

[verse]
When the dawn breaks over rooftops high
And the city wakes beneath the sky
We'll remember this moment when
We were young and free again"""
        
        elif any(word in description_lower for word in ['portrait', 'person', 'face', 'human', 'classical']):
            return """[verse]
In your eyes I see the light
Of stories told through day and night
Every line upon your face
Speaks of time and inner grace

[verse]
Through the years you've walked this earth
Knowing sorrow, knowing mirth
In your smile I understand
The beauty of the human hand

[chorus]
You are more than what we see
A soul that's wild and running free
In this moment, in this frame
Nothing ever stays the same

[verse]
Wisdom gathered through the years
Through the laughter and the tears
In your presence I can feel
All the things that make us real

[bridge]
Time may change the way we look
But our hearts remain an open book
Written in the language of
Hope and dreams and endless love

[verse]
In this portrait of your soul
I can see you strong and whole
Forever captured in this light
Beautiful and burning bright"""
        
        else:
            # Generic but meaningful lyrics
            return """[verse]
Colors blend in harmony
Painting stories yet untold
Every shade and every line
Reveals treasures more than gold

[verse]
In this frame of captured time
Emotions come alive
Through the art that speaks to us
We learn how to truly thrive

[chorus]
Images become the songs
That echo in our hearts
Visual melodies unfold
Where science meets the arts

[verse]
Light and shadow dance together
Creating depth and meaning true
In this artistic revelation
Old perspectives become new

[bridge]
Beyond what eyes can clearly see
Lies a world of endless sound
Where pictures tell their stories
And lost melodies are found

[verse]
In this symphony of sight
We discover who we are
Every image holds the key
To reach for every star"""
    
    def store_image_data(self, image_id: str, features: np.ndarray, description_result: MusicDescriptionResult):
        """Store image features and music description for future similarity matching."""
        self.embeddings_db[image_id] = features
        self.music_descriptions_db[image_id] = {
            "description": description_result.description,
            "musical_elements": description_result.musical_elements,
            "timestamp": time.time()
        }
    
    def load_embeddings_database(self):
        """Load existing embeddings database from volume."""
        try:
            with open("/embeddings/embeddings_db.pkl", "rb") as f:
                self.embeddings_db = pickle.load(f)
            with open("/embeddings/descriptions_db.pkl", "rb") as f:
                self.music_descriptions_db = pickle.load(f)
            print(f"Loaded {len(self.embeddings_db)} existing embeddings")
        except FileNotFoundError:
            print("No existing embeddings database found, starting fresh")
    
    def save_embeddings_database(self):
        """Save embeddings database to volume."""
        os.makedirs("/embeddings", exist_ok=True)
        with open("/embeddings/embeddings_db.pkl", "wb") as f:
            pickle.dump(self.embeddings_db, f)
        with open("/embeddings/descriptions_db.pkl", "wb") as f:
            pickle.dump(self.music_descriptions_db, f)
        print(f"Saved {len(self.embeddings_db)} embeddings to database")

# Initialize global pipeline instance
pipeline = ImageToMusicPipeline()

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/models": model_volume, "/embeddings": embeddings_volume},
    timeout=3600,
    keep_warm=0,  # Don't keep containers warm
    secrets=[modal.Secret.from_name("huggingface-secret")]
)
def process_image_to_music(
    image_data: bytes,
    image_id: str,
    use_dinov3_embeddings: bool = True,
    include_image_description: bool = True
) -> Dict:
    """Process an image and generate both music description and image description."""
    
    # Convert image data to PIL Image
    image = Image.open(io.BytesIO(image_data)).convert("RGB")
    
    # Generate image description if requested
    image_description = ""
    if include_image_description:
        print("Generating image description...")
        image_description = pipeline.generate_image_description(image)
    
    if use_dinov3_embeddings:
        # Extract DINOv3 embeddings and use them directly for music generation
        print("Extracting DINOv3 embeddings...")
        features = pipeline.extract_dinov3_features(image)
        print(f"DINOv3 features shape: {features.shape if hasattr(features, 'shape') else type(features)}")
        
        # Generate music description using DINOv3 embeddings directly
        print("Generating music description from DINOv3 embeddings...")
        result = pipeline.generate_music_from_embeddings(image, features)
        
        return {
            "image_id": image_id,
            "music_description": result.description,
            "image_description": image_description,
            "musical_elements": result.musical_elements,
            "similarity_score": result.similarity_score,
            "reference_image_id": result.reference_image_id,
            "embeddings_shape": features.shape if hasattr(features, 'shape') else str(type(features)),
            "embeddings_used": True,
            "similar_images_count": 0
        }
    else:
        # Direct image-to-music without embeddings
        print("Generating music description directly from image...")
        result = pipeline.generate_direct_music_description(image)
        
        return {
            "image_id": image_id,
            "music_description": result.description,
            "image_description": image_description,
            "musical_elements": result.musical_elements,
            "similarity_score": result.similarity_score,
            "reference_image_id": result.reference_image_id,
            "embeddings_shape": "not_used",
            "embeddings_used": False,
            "similar_images_count": 0
        }

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/models": model_volume, "/embeddings": embeddings_volume},
    timeout=7200
)
def batch_process_images(image_folder: str = "/app/sample_images") -> List[Dict]:
    """Process multiple images in batch to build initial embeddings database."""
    
    pipeline.load_embeddings_database()
    
    results = []
    image_files = []
    
    # Find all image files
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp"]:
        image_files.extend(Path(image_folder).glob(ext))
    
    print(f"Found {len(image_files)} images to process")
    
    for i, image_path in enumerate(image_files):
        try:
            print(f"Processing {i+1}/{len(image_files)}: {image_path.name}")
            
            # Load image
            with open(image_path, "rb") as f:
                image_data = f.read()
            
            # Process image
            image_id = f"batch_{image_path.stem}_{i}"
            result = process_image_to_music.local(
                image_data=image_data,
                image_id=image_id,
                use_dinov3_embeddings=True
            )
            
            results.append(result)
            
            # Clear GPU memory
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
    
    print(f"Batch processing complete. Processed {len(results)} images.")
    return results

@app.function(
    image=image,
    volumes={"/embeddings": embeddings_volume},
    timeout=300
)
def get_database_stats() -> Dict:
    """Get statistics about the embeddings database."""
    pipeline.load_embeddings_database()
    
    total_embeddings = len(pipeline.embeddings_db)
    total_descriptions = len(pipeline.music_descriptions_db)
    
    # Analyze musical elements distribution
    element_stats = {
        "tempo": {},
        "mood": {},
        "genre": {},
    }
    
    for desc_data in pipeline.music_descriptions_db.values():
        elements = desc_data["musical_elements"]
        for key in element_stats.keys():
            value = elements.get(key, "unknown")
            element_stats[key][value] = element_stats[key].get(value, 0) + 1
    
    return {
        "total_embeddings": total_embeddings,
        "total_descriptions": total_descriptions,
        "musical_elements_distribution": element_stats,
        "database_size_mb": os.path.getsize("/embeddings/embeddings_db.pkl") / (1024*1024) if os.path.exists("/embeddings/embeddings_db.pkl") else 0
    }

@app.local_entrypoint()
def main():
    """Test the image to music description pipeline."""
    # You would typically call this with actual image data
    print("Image to Music Description Pipeline initialized!")
    print("Use batch_process_images.remote() to process sample images")
    print("Use process_image_to_music.remote() to process individual images")
    
    # Get database stats
    stats = get_database_stats.remote()
    print("Database stats:", stats)

@app.local_entrypoint()
def build_initial_database():
    """Build initial embeddings database from sample images."""
    print("Building initial embeddings database...")
    results = batch_process_images.remote()
    print(f"Initial database built with {len(results)} images")
    return results

# FastAPI Web UI
fastapi_app = FastAPI(
    title="Image to Music AI",
    description="Transform visual inspiration into musical descriptions using DINOv3 and VLM models",
    version="2.0.0"
)

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp', 'webp'}

def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Simple inline HTML UI

@fastapi_app.get("/", response_class=HTMLResponse)
async def index():
    """Main upload page with inline HTML."""
    html_content = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Image to Music AI</title>
        <style>
            body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }}
            .container {{ background: white; padding: 40px; border-radius: 15px; box-shadow: 0 10px 25px rgba(0,0,0,0.1); }}
            h1 {{ color: #333; text-align: center; margin-bottom: 10px; font-size: 2.5em; }}
            .subtitle {{ text-align: center; color: #666; margin-bottom: 30px; font-size: 1.1em; }}
            .form-group {{ margin-bottom: 25px; }}
            label {{ display: block; margin-bottom: 8px; font-weight: 600; color: #555; font-size: 14px; }}
            input[type="file"] {{ width: 100%; padding: 15px; border: 3px dashed #ddd; border-radius: 8px; background: #fafafa; transition: border-color 0.3s; }}
            input[type="file"]:hover {{ border-color: #007bff; }}
            select {{ width: 100%; padding: 12px; border: 2px solid #e1e5e9; border-radius: 8px; font-size: 14px; background: white; }}
            select:focus {{ border-color: #007bff; outline: none; }}
            button {{ background: linear-gradient(45deg, #007bff, #0056b3); color: white; padding: 15px 30px; border: none; border-radius: 8px; cursor: pointer; font-size: 16px; font-weight: 600; width: 100%; transition: transform 0.2s; }}
            button:hover {{ transform: translateY(-2px); box-shadow: 0 5px 15px rgba(0,123,255,0.4); }}
            .form-row {{ display: flex; gap: 20px; }}
            .form-row .form-group {{ flex: 1; }}
            .footer-links {{ text-align: center; margin-top: 25px; padding-top: 20px; border-top: 1px solid #eee; }}
            .footer-links a {{ color: #007bff; text-decoration: none; margin: 0 10px; }}
            .footer-links a:hover {{ text-decoration: underline; }}
            .feature-list {{ display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin: 20px 0; }}
            .feature {{ padding: 15px; background: #f8f9fa; border-radius: 8px; border-left: 4px solid #007bff; }}
            .feature h4 {{ margin: 0 0 5px 0; color: #333; }}
            .feature p {{ margin: 0; color: #666; font-size: 13px; }}
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🎵 Image to Music AI</h1>
            <p class="subtitle">Transform visual inspiration into musical descriptions and detailed image analysis</p>
            
            <div class="feature-list">
                <div class="feature">
                    <h4>🎨 Image Analysis</h4>
                    <p>Detailed visual description of your images</p>
                </div>
                <div class="feature">
                    <h4>🎼 Music Generation</h4>
                    <p>AI-powered musical inspiration from visuals</p>
                </div>
                <div class="feature">
                    <h4>🧠 DINOv3 Embeddings</h4>
                    <p>Advanced semantic feature extraction</p>
                </div>
                <div class="feature">
                    <h4>🤖 Multiple VLM Models</h4>
                    <p>Choose from various vision-language models</p>
                </div>
            </div>
            
            <form method="post" action="/upload" enctype="multipart/form-data">
                <div class="form-group">
                    <label for="file">📁 Select Image:</label>
                    <input type="file" name="file" id="file" accept="image/*" required>
                </div>
                
                <div class="form-row">
                    <div class="form-group">
                        <label for="vlm_model">🤖 Vision-Language Model:</label>
                        <select name="vlm_model" id="vlm_model">
                            {"".join(f'<option value="{k}" {"selected" if k == "llava_next" else ""}>{k.replace("_", " ").title()}</option>' for k in VLM_OPTIONS.keys())}
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="use_embeddings">⚙️ Processing Mode:</label>
                        <select name="use_embeddings" id="use_embeddings">
                            <option value="true" selected>DINOv3 Embeddings (Recommended)</option>
                            <option value="false">Direct VLM Analysis</option>
                        </select>
                    </div>
                </div>
                
                <div class="form-row">
                    <div class="form-group">
                        <label for="music_duration">🎵 Music Duration (seconds):</label>
                        <select name="music_duration" id="music_duration">
                            <option value="30">30 seconds</option>
                            <option value="60" selected>60 seconds</option>
                            <option value="90">90 seconds</option>
                            <option value="120">120 seconds</option>
                        </select>
                    </div>
                    
                    <div class="form-group">
                        <label for="music_style">🎼 Music Style:</label>
                        <select name="music_style" id="music_style">
                            <option value="instrumental" selected>Instrumental</option>
                            <option value="song">Song with Lyrics</option>
                        </select>
                    </div>
                </div>
                
                <div class="form-group">
                    <button type="submit">🚀 Analyze Image & Generate Music</button>
                </div>
            </form>
            
            <div class="footer-links">
                <a href="/stats">📊 View Statistics</a>
                <a href="/health">❤️ Health Check</a>
                <a href="/api/docs">📚 API Documentation</a>
            </div>
        </div>
        
        <script>
            document.getElementById('file').addEventListener('change', function(e) {{
                const file = e.target.files[0];
                if (file) {{
                    const label = document.querySelector('label[for="file"]');
                    label.innerHTML = '✅ Selected: ' + file.name;
                }}
            }});
        </script>
    </body>
    </html>
    """
    return HTMLResponse(html_content)

@fastapi_app.post("/upload", response_class=HTMLResponse)
async def upload_file(
    file: UploadFile = File(...),
    vlm_model: str = Form("llava_next"),
    use_embeddings: str = Form("true"),
    music_duration: str = Form("60"),
    music_style: str = Form("instrumental")
):
    """Handle image upload and processing with inline HTML results."""
    try:
        print(f"Upload received: file={file}, filename={file.filename if file else None}")
        print(f"Form data: vlm_model={vlm_model}, use_embeddings={use_embeddings}")
        
        # Validate file
        if not file or not file.filename or not allowed_file(file.filename):
            error_msg = "Please select a valid image file"
            if file and file.filename:
                error_msg = f"File type not supported: {file.filename.split('.')[-1] if '.' in file.filename else 'unknown'}"
            
            return HTMLResponse(f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Upload Error</title>
                <style>
                    body {{ font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px; }}
                    .error {{ background: #f8d7da; color: #721c24; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                    .back-btn {{ background: #007bff; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; }}
                </style>
            </head>
            <body>
                <h2>❌ Upload Error</h2>
                <div class="error">{error_msg}</div>
                <a href="/" class="back-btn">← Back to Upload</a>
            </body>
            </html>
            """)
        
        # Read and validate image data
        image_data = await file.read()
        try:
            img = Image.open(io.BytesIO(image_data))
            img.verify()
        except Exception:
            return HTMLResponse(f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Invalid Image</title>
                <style>
                    body {{ font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px; }}
                    .error {{ background: #f8d7da; color: #721c24; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                    .back-btn {{ background: #007bff; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; }}
                </style>
            </head>
            <body>
                <h2>❌ Invalid Image</h2>
                <div class="error">The uploaded file is not a valid image format.</div>
                <a href="/" class="back-btn">← Back to Upload</a>
            </body>
            </html>
            """)
        
        # Generate unique image ID
        image_hash = hashlib.md5(image_data).hexdigest()
        timestamp = int(time.time())
        image_id = f"web_{image_hash[:8]}_{timestamp}"
        
        # Convert to base64 for display
        image_b64 = base64.b64encode(image_data).decode('utf-8')
        
        # Process image (now includes image description)
        use_embeddings_bool = use_embeddings.lower() == "true"
        result = process_image_to_music.remote(
            image_data=image_data,
            image_id=image_id,
            use_dinov3_embeddings=use_embeddings_bool,
            include_image_description=True
        )
        
        # Generate music from the music description
        print("Generating music from description...")
        lyrics = "[instrumental]" if music_style == "instrumental" else ""  # Will generate lyrics based on description
        music_result = generate_music_from_description.remote(
            music_description=result.get('music_description', result.get('description', '')),
            lyrics=lyrics,
            duration=float(music_duration),
            seed=42
        )
        
        # Create inline results HTML
        audio_player_html = ""
        if music_result.get("success"):
            audio_b64 = music_result["audio_data"]
            audio_player_html = f"""
            <div class="result-card">
                <h3>🎵 Generated Music</h3>
                <audio controls style="width: 100%; margin-top: 15px;">
                    <source src="data:audio/mp3;base64,{audio_b64}" type="audio/mp3">
                    Your browser does not support the audio element.
                </audio>
                <p><strong>Duration:</strong> {music_result.get('duration', 0)} seconds</p>
                <p><strong>Seed:</strong> {music_result.get('seed', 0)}</p>
                <a href="data:audio/mp3;base64,{audio_b64}" download="generated_music.mp3" class="download-btn">📥 Download Music</a>
            </div>
            """
        else:
            audio_player_html = f"""
            <div class="result-card">
                <h3>🎵 Generated Music</h3>
                <p style="color: #dc3545;">❌ Failed to generate music: {music_result.get('error', 'Unknown error')}</p>
            </div>
            """
        
        # Create inline results HTML
        results_html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Analysis Results - Image to Music AI</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }}
                .container {{ max-width: 1200px; margin: 0 auto; background: white; border-radius: 15px; overflow: hidden; box-shadow: 0 10px 25px rgba(0,0,0,0.1); }}
                .header {{ background: linear-gradient(45deg, #007bff, #0056b3); color: white; padding: 30px; text-align: center; }}
                .content {{ padding: 30px; }}
                .image-display {{ text-align: center; margin-bottom: 30px; }}
                .image-display img {{ max-width: 400px; width: 100%; height: auto; border-radius: 10px; box-shadow: 0 4px 15px rgba(0,0,0,0.2); }}
                .results-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 30px; }}
                .result-card {{ background: #f8f9fa; padding: 25px; border-radius: 10px; border-left: 5px solid #007bff; }}
                .result-card h3 {{ margin-top: 0; color: #333; font-size: 1.5em; }}
                .result-card p {{ color: #666; line-height: 1.6; }}
                .musical-elements {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin-top: 20px; }}
                .element {{ background: white; padding: 15px; border-radius: 8px; text-align: center; }}
                .element strong {{ color: #007bff; display: block; margin-bottom: 5px; }}
                .metadata {{ background: #e9ecef; padding: 20px; border-radius: 10px; margin-top: 20px; }}
                .metadata h4 {{ margin-top: 0; color: #333; }}
                .nav-buttons {{ text-align: center; margin: 30px 0; }}
                .nav-buttons a {{ background: #007bff; color: white; padding: 12px 25px; text-decoration: none; border-radius: 8px; margin: 0 10px; display: inline-block; }}
                .nav-buttons a:hover {{ background: #0056b3; }}
                .download-btn {{ display: inline-block; background: #28a745; color: white; padding: 8px 15px; text-decoration: none; border-radius: 5px; margin-top: 10px; }}
                .download-btn:hover {{ background: #218838; }}
                @media (max-width: 768px) {{ .results-grid {{ grid-template-columns: 1fr; }} }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🎵 Analysis Results</h1>
                    <p>AI-powered image analysis and music generation</p>
                </div>
                
                <div class="content">
                    <div class="image-display">
                        <img src="data:image/jpeg;base64,{image_b64}" alt="Uploaded Image">
                        <p><strong>Image ID:</strong> {result['image_id']}</p>
                    </div>
                    
                    <div class="results-grid">
                        <div class="result-card">
                            <h3>🎨 Image Description</h3>
                            <p>{result.get('image_description', 'Image description not available.')}</p>
                        </div>
                        
                        <div class="result-card">
                            <h3>🎼 Music Description</h3>
                            <p>{result.get('music_description', result.get('description', 'Music description not available.'))}</p>
                        </div>
                        
                        {audio_player_html}
                    </div>
                    
                    <div class="musical-elements">
                        <div class="element">
                            <strong>🎵 Tempo</strong>
                            {result.get('musical_elements', {}).get('tempo', 'N/A').title()}
                        </div>
                        <div class="element">
                            <strong>🎭 Mood</strong>
                            {result.get('musical_elements', {}).get('mood', 'N/A').title()}
                        </div>
                        <div class="element">
                            <strong>🎶 Genre</strong>
                            {result.get('musical_elements', {}).get('genre', 'N/A').title()}
                        </div>
                        <div class="element">
                            <strong>🎹 Instruments</strong>
                            {result.get('musical_elements', {}).get('instruments', 'N/A').title()}
                        </div>
                        <div class="element">
                            <strong>🥁 Rhythm</strong>
                            {result.get('musical_elements', {}).get('rhythm', 'N/A').title()}
                        </div>
                    </div>
                    
                    <div class="metadata">
                        <h4>🔍 Processing Details</h4>
                        <p><strong>VLM Model:</strong> {vlm_model.replace('_', ' ').title()}</p>
                        <p><strong>Processing Mode:</strong> {"DINOv3 Embeddings" if result.get('embeddings_used', False) else "Direct VLM Analysis"}</p>
                        <p><strong>Embeddings Shape:</strong> {result.get('embeddings_shape', 'N/A')}</p>
                        <p><strong>Similarity Score:</strong> {result.get('similarity_score', 0):.3f}</p>
                        <p><strong>Music Generation:</strong> {"Success" if music_result.get("success") else "Failed"}</p>
                    </div>
                    
                    <div class="nav-buttons">
                        <a href="/">🏠 Upload Another Image</a>
                        <a href="/stats">📊 View Statistics</a>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """
        
        return HTMLResponse(results_html)
        
    except Exception as e:
        print(f"Error processing upload: {e}")
        return HTMLResponse(f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Processing Error</title>
            <style>
                body {{ font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px; }}
                .error {{ background: #f8d7da; color: #721c24; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                .back-btn {{ background: #007bff; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <h2>❌ Processing Error</h2>
            <div class="error">Error processing image: {str(e)}</div>
            <a href="/" class="back-btn">← Back to Upload</a>
        </body>
        </html>
        """)

@fastapi_app.get("/stats", response_class=HTMLResponse) 
async def stats():
    """Statistics page with inline HTML."""
    try:
        print("Loading database statistics...")
        stats_data = get_database_stats.remote()
        print(f"Stats loaded: {stats_data}")
        
        # Create charts data for musical elements
        musical_dist = stats_data.get('musical_elements_distribution', {})
        tempo_data = musical_dist.get('tempo', {})
        mood_data = musical_dist.get('mood', {})
        genre_data = musical_dist.get('genre', {})
        
        stats_html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Database Statistics - Image to Music AI</title>
            <style>
                body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; margin: 0; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); min-height: 100vh; }}
                .container {{ max-width: 1000px; margin: 0 auto; background: white; border-radius: 15px; overflow: hidden; box-shadow: 0 10px 25px rgba(0,0,0,0.1); }}
                .header {{ background: linear-gradient(45deg, #28a745, #20c997); color: white; padding: 30px; text-align: center; }}
                .content {{ padding: 30px; }}
                .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 30px; }}
                .stat-card {{ background: #f8f9fa; padding: 25px; border-radius: 10px; text-align: center; border-left: 5px solid #28a745; }}
                .stat-value {{ font-size: 2em; font-weight: bold; color: #28a745; }}
                .stat-label {{ color: #666; margin-top: 5px; }}
                .distribution-section {{ margin: 30px 0; }}
                .distribution-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 30px; }}
                .distribution-card {{ background: #f8f9fa; padding: 25px; border-radius: 10px; }}
                .distribution-card h4 {{ margin-top: 0; color: #333; }}
                .distribution-item {{ display: flex; justify-content: space-between; margin-bottom: 10px; padding: 8px; background: white; border-radius: 5px; }}
                .nav-buttons {{ text-align: center; margin: 30px 0; }}
                .nav-buttons a {{ background: #007bff; color: white; padding: 12px 25px; text-decoration: none; border-radius: 8px; margin: 0 10px; display: inline-block; }}
                .nav-buttons a:hover {{ background: #0056b3; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>📊 Database Statistics</h1>
                    <p>Overview of processed images and generated music descriptions</p>
                </div>
                
                <div class="content">
                    <div class="stats-grid">
                        <div class="stat-card">
                            <div class="stat-value">{stats_data.get('total_embeddings', 0)}</div>
                            <div class="stat-label">Total Images Processed</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">{stats_data.get('total_descriptions', 0)}</div>
                            <div class="stat-label">Music Descriptions Generated</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">{stats_data.get('database_size_mb', 0):.1f} MB</div>
                            <div class="stat-label">Database Size</div>
                        </div>
                        <div class="stat-card">
                            <div class="stat-value">{len(VLM_OPTIONS)}</div>
                            <div class="stat-label">Available VLM Models</div>
                        </div>
                    </div>
                    
                    <div class="distribution-section">
                        <h3>🎵 Musical Elements Distribution</h3>
                        <div class="distribution-grid">
                            <div class="distribution-card">
                                <h4>🥁 Tempo Distribution</h4>
                                {"".join(f'<div class="distribution-item"><span>{k.title()}</span><span>{v} images</span></div>' for k, v in tempo_data.items()) if tempo_data else '<p>No tempo data available</p>'}
                            </div>
                            
                            <div class="distribution-card">
                                <h4>🎭 Mood Distribution</h4>
                                {"".join(f'<div class="distribution-item"><span>{k.title()}</span><span>{v} images</span></div>' for k, v in mood_data.items()) if mood_data else '<p>No mood data available</p>'}
                            </div>
                            
                            <div class="distribution-card">
                                <h4>🎶 Genre Distribution</h4>
                                {"".join(f'<div class="distribution-item"><span>{k.title()}</span><span>{v} images</span></div>' for k, v in genre_data.items()) if genre_data else '<p>No genre data available</p>'}
                            </div>
                        </div>
                    </div>
                    
                    <div class="nav-buttons">
                        <a href="/">🏠 Back to Upload</a>
                        <a href="/health">❤️ Health Check</a>
                    </div>
                </div>
            </div>
        </body>
        </html>
        """
        
        return HTMLResponse(stats_html)
        
    except Exception as e:
        print(f"Error loading statistics: {e}")
        return HTMLResponse(f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Statistics Error</title>
            <style>
                body {{ font-family: Arial, sans-serif; max-width: 600px; margin: 50px auto; padding: 20px; }}
                .error {{ background: #f8d7da; color: #721c24; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                .back-btn {{ background: #007bff; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; }}
            </style>
        </head>
        <body>
            <h2>❌ Statistics Error</h2>
            <div class="error">Error loading statistics: {str(e)}</div>
            <a href="/" class="back-btn">← Back to Upload</a>
        </body>
        </html>
        """)

@fastapi_app.post("/api/upload")
async def api_upload(request: Request):
    """API endpoint for programmatic image upload."""
    try:
        data = await request.json()
        if not data or 'image' not in data:
            return JSONResponse({
                "success": False, 
                "error": "Missing image data"
            }, status_code=400)
        
        # Decode base64 image
        image_b64 = data['image']
        if ',' in image_b64:
            image_b64 = image_b64.split(',')[1]
        image_data = base64.b64decode(image_b64)
        
        # Process image
        image_hash = hashlib.md5(image_data).hexdigest()
        image_id = f"api_{image_hash[:8]}_{int(time.time())}"
        
        result = process_image_to_music.remote(
            image_data=image_data,
            image_id=image_id,
            use_dinov3_embeddings=data.get('use_embeddings', True)
        )
        
        return JSONResponse({"success": True, "data": result})
        
    except Exception as e:
        return JSONResponse({
            "success": False, 
            "error": str(e)
        }, status_code=500)

@fastapi_app.get("/health")
async def health():
    """Health check endpoint."""
    return JSONResponse({
        "status": "healthy", 
        "timestamp": int(time.time()),
        "version": "2.0.0"
    })

@fastapi_app.post("/upload-test")
async def upload_test(request: Request, file: UploadFile = File(...)):
    """Debug endpoint to test file upload."""
    try:
        content = await file.read()
        return JSONResponse({
            "success": True,
            "filename": file.filename,
            "content_type": file.content_type,
            "size": len(content)
        })
    except Exception as e:
        return JSONResponse({"success": False, "error": str(e)}, status_code=500)

@app.function(
    image=image,
    gpu="A100-40GB",
    volumes={"/models": model_volume},
    timeout=7200,
    secrets=[modal.Secret.from_name("huggingface-secret")]
)
def generate_music_from_description(
    music_description: str,
    lyrics: str = "[instrumental]",
    duration: float = 60.0,
    seed: int = 42
) -> Dict:
    """Generate music from a text description using ACE-Step pipeline."""
    try:
        if ACEStepPipeline is None:
            return {"error": "ACE-Step pipeline not available"}
        
        # Initialize ACE-Step pipeline
        print("Loading ACE-Step pipeline...")
        music_pipeline = ACEStepPipeline(
            checkpoint_dir="/models/checkpoints",
            torch_compile=False,
            cpu_offload=True,
            overlapped_decode=True
        )
        
        # Set up generation parameters
        generation_params = {
            "audio_duration": duration,
            "infer_step": 100,
            "guidance_scale": 18.0,
            "scheduler_type": "euler",
            "cfg_type": "apg",
            "omega_scale": 15.0,
            "use_erg_tag": True,
            "use_erg_lyric": True,
            "use_erg_diffusion": True,
            "guidance_interval": 0.7,
            "min_guidance_scale": 8.0,
        }
        
        # Generate music
        print(f"Generating music with description: {music_description[:100]}...")
        output_paths = music_pipeline(
            prompt=music_description,
            lyrics=lyrics,
            manual_seeds=[seed],
            save_path="/tmp",
            **generation_params
        )
        
        if output_paths and len(output_paths) > 0:
            audio_path = output_paths[0]
            # Read the generated audio file
            with open(audio_path, "rb") as f:
                audio_data = f.read()
            # Convert to base64 for transmission
            audio_b64 = base64.b64encode(audio_data).decode('utf-8')
            os.remove(audio_path)  # Clean up temporary file
            return {
                "success": True,
                "audio_data": audio_b64,
                "audio_format": "mp3",
                "duration": duration,
                "seed": seed
            }
        else:
            return {"error": "Failed to generate music"}
            
    except Exception as e:
        print(f"Error generating music: {e}")
        return {"error": f"Failed to generate music: {str(e)}"}

# Deploy FastAPI app on Modal
@app.function(
    image=image,
    volumes={"/models": model_volume, "/embeddings": embeddings_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    max_containers=10
)
@modal.concurrent(max_inputs=100)
@modal.asgi_app()
def web_ui():
    """Deploy FastAPI web UI with inline HTML interface."""
    return fastapi_app

if __name__ == "__main__":
    # Run database building
    with app.run():
        print("Building initial embeddings database...")
        results = batch_process_images.remote()
        print(f"Database built with {len(results)} images")
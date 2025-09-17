import os
import time
import base64
import tempfile
from typing import Optional, List, Dict, Any, Tuple
import modal
from fastapi import FastAPI, Form, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
import io
import numpy as np
from sklearn.cluster import KMeans
from collections import Counter

# Modal app setup
app = modal.App("image-to-music-complete")

# Create shared volume for model caching
volume = modal.Volume.from_name("image-music-cache", create_if_missing=True)

# Define the Modal image with all dependencies for both pipelines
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
        "Pillow",
        "opencv-python",
        "scikit-learn",
        "sentence-transformers",
        "webcolors",
        # FastAPI dependencies
        "fastapi",
        "uvicorn", 
        "python-multipart",
        "huggingface-hub",
        "modal",
    ])
    .add_local_dir("./ACE-Step", remote_path="/ace-step", copy=True)
    .add_local_file("./image_to_music_modal.py", remote_path="/app/image_to_music_modal.py", copy=True)
    .run_commands([
        "cd /ace-step && pip install -e .",
    ])
)

# Global pipeline instances
image_to_music_pipeline = None
ace_step_pipeline = None


# Color-to-Instrument mapping based on music theory and psychological associations
COLOR_INSTRUMENT_MAPPING = {
    # Warm colors -> rhythmic/energetic instruments
    "red": ["drums", "percussion", "electric_guitar", "trumpet"],
    "orange": ["saxophone", "brass", "electric_guitar", "percussion"],
    "yellow": ["trumpet", "flute", "electric_piano", "synthesizer"],
    
    # Cool colors -> melodic/calm instruments  
    "blue": ["piano", "strings", "harp", "acoustic_guitar"],
    "cyan": ["flute", "synthesizer", "bells", "harp"],
    "indigo": ["violin", "cello", "piano", "organ"],
    
    # Nature colors -> acoustic instruments
    "green": ["acoustic_guitar", "flute", "strings", "harp"],
    "brown": ["acoustic_guitar", "cello", "violin", "piano"],
    
    # Neutral colors -> versatile instruments
    "purple": ["synthesizer", "organ", "strings", "piano"],
    "pink": ["violin", "flute", "piano", "bells"],
    "white": ["piano", "strings", "choir", "bells"],
    "black": ["piano", "organ", "bass", "drums"],
    "gray": ["synthesizer", "piano", "strings", "ambient"]
}

def extract_dominant_colors(image: Image.Image, n_colors: int = 5) -> List[Tuple[int, int, int]]:
    """Extract dominant colors using advanced K-means with preprocessing"""
    # Resize for processing but keep reasonable resolution
    image = image.resize((200, 200))
    
    # Convert to RGB array
    data = np.array(image)
    original_shape = data.shape
    data = data.reshape((-1, 3))
    
    # Remove very similar colors to reduce noise
    try:
        from sklearn.preprocessing import StandardScaler
        
        # Normalize RGB values
        scaler = StandardScaler()
        data_normalized = scaler.fit_transform(data.astype(float))
        
        # Use multiple K-means runs with different initializations for stability
        best_kmeans = None
        best_inertia = float('inf')
        
        for _ in range(5):  # Try 5 different random initializations
            kmeans = KMeans(
                n_clusters=min(n_colors, len(np.unique(data, axis=0))), 
                random_state=None,  # Different random state each time
                n_init=20,  # More initializations per run
                max_iter=300,
                tol=1e-6
            )
            kmeans.fit(data_normalized)
            
            if kmeans.inertia_ < best_inertia:
                best_inertia = kmeans.inertia_
                best_kmeans = kmeans
        
        # Transform back to original scale
        colors = scaler.inverse_transform(best_kmeans.cluster_centers_).astype(int)
        colors = np.clip(colors, 0, 255)  # Ensure valid RGB range
        labels = best_kmeans.labels_
        
    except ImportError:
        # Fallback to standard K-means if sklearn preprocessing not available
        kmeans = KMeans(n_clusters=min(n_colors, len(np.unique(data, axis=0))), 
                       random_state=42, n_init=20, max_iter=300)
        kmeans.fit(data)
        colors = kmeans.cluster_centers_.astype(int)
        labels = kmeans.labels_
    
    # Calculate color frequencies and perceptual importance
    label_counts = Counter(labels)
    total_pixels = len(labels)
    
    # Score colors by frequency AND perceptual salience
    color_scores = []
    for i, (color, count) in enumerate([(colors[j], label_counts[j]) for j in range(len(colors))]):
        r, g, b = color
        
        # Frequency weight
        frequency_weight = count / total_pixels
        
        # Perceptual salience (avoid very dark/light and low saturation)
        brightness = (r + g + b) / 3
        saturation = (max(r, g, b) - min(r, g, b)) / 255.0
        
        # Penalize very dark, very light, or very unsaturated colors
        brightness_penalty = 1.0
        if brightness < 30 or brightness > 240:
            brightness_penalty = 0.5
        
        saturation_penalty = max(0.3, saturation)  # Minimum weight for unsaturated colors
        
        # Combined score
        perceptual_score = frequency_weight * brightness_penalty * saturation_penalty
        color_scores.append((color, perceptual_score))
    
    # Sort by perceptual score and return top colors
    color_scores.sort(key=lambda x: x[1], reverse=True)
    raw_colors = [tuple(map(int, color)) for color, _ in color_scores]
    
    # Deduplicate colors by color name to ensure diversity
    unique_colors = []
    used_color_names = set()
    
    for color in raw_colors:
        color_name = rgb_to_color_name(color)
        if color_name not in used_color_names:
            unique_colors.append(color)
            used_color_names.add(color_name)
            if len(unique_colors) >= n_colors:
                break
    
    # If we don't have enough unique named colors, add remaining colors anyway
    # but prioritize more saturated ones
    if len(unique_colors) < n_colors:
        for color in raw_colors:
            if color not in unique_colors:
                r, g, b = color
                saturation = (max(r, g, b) - min(r, g, b)) / 255.0
                if saturation > 0.2:  # Only add if reasonably saturated
                    unique_colors.append(color)
                    if len(unique_colors) >= n_colors:
                        break
    
    return unique_colors

def rgb_to_color_name(rgb: Tuple[int, int, int]) -> str:
    """Convert RGB values to nearest color name"""
    try:
        import webcolors
        # Try to get exact color name
        try:
            return webcolors.rgb_to_name(rgb)
        except ValueError:
            # Find closest color if exact match not found
            min_colours = {}
            for name in webcolors.names():
                r_c, g_c, b_c = webcolors.name_to_rgb(name)
                rd = (r_c - rgb[0]) ** 2
                gd = (g_c - rgb[1]) ** 2
                bd = (b_c - rgb[2]) ** 2
                min_colours[(rd + gd + bd)] = name
            return min_colours[min(min_colours.keys())]
    except ImportError:
        # Improved color classification using dominant channel approach
        r, g, b = rgb
        
        # Calculate brightness and saturation for better classification
        max_val = max(r, g, b)
        min_val = min(r, g, b)
        brightness = (max_val + min_val) / 2
        
        # Very dark colors
        if max_val < 50:
            return "black"
        
        # Very light colors
        elif min_val > 200 and max_val > 220:
            return "white"
            
        # Low saturation (grayscale)
        elif max_val - min_val < 30:
            return "gray"
            
        # High saturation colors - determine by dominant channel
        else:
            # Find the dominant color channel
            if r >= g and r >= b:  # Red dominant
                if g > b + 30:  # Red + Green = Orange/Yellow
                    if g >= r * 0.8:  # More yellow
                        return "yellow"
                    else:  # More orange
                        return "orange"
                elif b > g + 30:  # Red + Blue = Purple/Magenta
                    return "purple"
                else:  # Pure red
                    return "red"
                    
            elif g >= r and g >= b:  # Green dominant
                if r > b + 30:  # Green + Red = Yellow/Orange
                    return "yellow" if r >= g * 0.7 else "green"
                elif b > r + 30:  # Green + Blue = Cyan
                    return "cyan"
                else:  # Pure green
                    return "green"
                    
            else:  # Blue dominant
                if r > g + 30:  # Blue + Red = Purple/Magenta
                    if r >= b * 0.8:  # More magenta
                        return "magenta"
                    else:  # More purple
                        return "purple"
                elif g > r + 30:  # Blue + Green = Cyan
                    return "cyan"
                else:  # Pure blue
                    return "blue"

def map_colors_to_instruments(colors: List[Tuple[int, int, int]]) -> Dict[str, List[str]]:
    """Map extracted colors to instrument suggestions"""
    color_instruments = {}
    
    for rgb in colors:
        color_name = rgb_to_color_name(rgb)
        # Map to base colors if specific color not in mapping
        base_color = color_name.lower()
        if base_color not in COLOR_INSTRUMENT_MAPPING:
            # Use the same improved color detection logic
            r, g, b = rgb
            max_val = max(r, g, b)
            min_val = min(r, g, b)
            
            if max_val < 50:
                base_color = "black"
            elif min_val > 200 and max_val > 220:
                base_color = "white"
            elif max_val - min_val < 30:
                base_color = "gray"
            elif r >= g and r >= b:  # Red dominant
                if g > b + 30:
                    base_color = "yellow" if g >= r * 0.8 else "orange"
                elif b > g + 30:
                    base_color = "purple"
                else:
                    base_color = "red"
            elif g >= r and g >= b:  # Green dominant
                if r > b + 30:
                    base_color = "yellow" if r >= g * 0.7 else "green"
                elif b > r + 30:
                    base_color = "cyan"
                else:
                    base_color = "green"
            else:  # Blue dominant
                if r > g + 30:
                    base_color = "magenta" if r >= b * 0.8 else "purple"
                elif g > r + 30:
                    base_color = "cyan"
                else:
                    base_color = "blue"
        
        instruments = COLOR_INSTRUMENT_MAPPING.get(base_color, ["piano", "strings"])
        color_instruments[f"rgb({r},{g},{b})"] = {
            "color_name": base_color,
            "instruments": instruments[:3]  # Take top 3 instruments
        }
    
    return color_instruments

def shift_image_colors(image: Image.Image, hue_shift: float = 0.0, saturation_mult: float = 1.0) -> Image.Image:
    """Shift colors in an image while preserving structure
    
    Args:
        image: PIL Image
        hue_shift: Hue shift in range [-1, 1] (0 = no change)
        saturation_mult: Saturation multiplier (1.0 = no change)
    """
    # Convert to HSV for easier color manipulation
    hsv_image = image.convert('HSV')
    hsv_array = np.array(hsv_image)
    
    # Shift hue (0-255 range in PIL HSV)
    hsv_array[:, :, 0] = (hsv_array[:, :, 0] + hue_shift * 128) % 256
    
    # Adjust saturation
    hsv_array[:, :, 1] = np.clip(hsv_array[:, :, 1] * saturation_mult, 0, 255)
    
    # Convert back to RGB
    shifted_hsv = Image.fromarray(hsv_array.astype(np.uint8), 'HSV')
    return shifted_hsv.convert('RGB')

def generate_color_variations(image: Image.Image, num_variations: int = 2) -> List[Image.Image]:
    """Generate color-shifted variations of an image for training diversity"""
    variations = []
    
    # Predefined color shifts that change dominant instruments
    color_shifts = [
        {'hue_shift': 0.3, 'saturation_mult': 1.2},   # Warm to cool shift
        {'hue_shift': -0.3, 'saturation_mult': 1.1},  # Cool to warm shift
        {'hue_shift': 0.5, 'saturation_mult': 0.9},   # Complementary colors
        {'hue_shift': -0.5, 'saturation_mult': 1.3},  # High saturation shift
        {'hue_shift': 0.2, 'saturation_mult': 0.7},   # Subtle warm shift
    ]
    
    for i in range(min(num_variations, len(color_shifts))):
        shift_params = color_shifts[i]
        shifted_image = shift_image_colors(image, **shift_params)
        variations.append(shifted_image)
    
    return variations

@app.function(
    image=image,
    gpu="A100", 
    memory=40960,  # 40GB for both models
    timeout=1200,  # 20 minutes
    volumes={"/cache": volume},
    keep_warm=0,  # Don't keep containers warm
    container_idle_timeout=1800,  # 30 minutes idle timeout
)
@modal.asgi_app()
def fastapi_app():
    web_app = FastAPI()
    
    @web_app.get("/", response_class=HTMLResponse)
    def serve_ui():
        """Serve the image-to-music web UI"""
        html_content = """
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>Image to Music Generator</title>
            <style>
                body {
                    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                    max-width: 900px;
                    margin: 0 auto;
                    padding: 20px;
                    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                    min-height: 100vh;
                    color: white;
                }
                .container {
                    background: rgba(255, 255, 255, 0.1);
                    backdrop-filter: blur(10px);
                    border-radius: 15px;
                    padding: 30px;
                    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
                }
                h1 {
                    text-align: center;
                    margin-bottom: 30px;
                    font-size: 2.5em;
                    text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
                }
                .upload-area {
                    border: 3px dashed rgba(255, 255, 255, 0.3);
                    border-radius: 15px;
                    padding: 40px;
                    text-align: center;
                    margin-bottom: 30px;
                    transition: all 0.3s ease;
                    cursor: pointer;
                }
                .upload-area:hover {
                    border-color: rgba(255, 255, 255, 0.6);
                    background: rgba(255, 255, 255, 0.05);
                }
                .upload-area.dragover {
                    border-color: #4ecdc4;
                    background: rgba(78, 205, 196, 0.1);
                }
                #imagePreview {
                    max-width: 100%;
                    max-height: 300px;
                    border-radius: 10px;
                    margin: 20px 0;
                    display: none;
                }
                .form-group {
                    margin-bottom: 20px;
                }
                label {
                    display: block;
                    margin-bottom: 5px;
                    font-weight: bold;
                }
                input, textarea, select {
                    width: 100%;
                    padding: 12px;
                    border: none;
                    border-radius: 8px;
                    background: rgba(255, 255, 255, 0.2);
                    color: white;
                    font-size: 16px;
                    box-sizing: border-box;
                }
                input::placeholder, textarea::placeholder {
                    color: rgba(255, 255, 255, 0.7);
                }
                button {
                    background: linear-gradient(45deg, #ff6b6b, #4ecdc4);
                    color: white;
                    border: none;
                    padding: 15px 30px;
                    border-radius: 25px;
                    cursor: pointer;
                    font-size: 18px;
                    font-weight: bold;
                    width: 100%;
                    transition: all 0.3s ease;
                    text-transform: uppercase;
                    letter-spacing: 1px;
                }
                button:hover {
                    transform: translateY(-2px);
                    box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
                }
                button:disabled {
                    opacity: 0.6;
                    cursor: not-allowed;
                    transform: none;
                }
                .loading {
                    text-align: center;
                    margin: 20px 0;
                    font-size: 18px;
                    display: none;
                }
                .spinner {
                    border: 4px solid rgba(255, 255, 255, 0.3);
                    border-radius: 50%;
                    border-top: 4px solid #fff;
                    width: 40px;
                    height: 40px;
                    animation: spin 1s linear infinite;
                    margin: 20px auto;
                }
                @keyframes spin {
                    0% { transform: rotate(0deg); }
                    100% { transform: rotate(360deg); }
                }
                .result {
                    margin-top: 30px;
                    padding: 20px;
                    background: rgba(255, 255, 255, 0.1);
                    border-radius: 10px;
                    display: none;
                }
                .description-result {
                    margin: 20px 0;
                    padding: 15px;
                    background: rgba(255, 255, 255, 0.05);
                    border-radius: 10px;
                    border-left: 4px solid #4ecdc4;
                }
                audio {
                    width: 100%;
                    margin: 15px 0;
                }
                .error {
                    background: rgba(255, 0, 0, 0.2);
                    border: 1px solid rgba(255, 0, 0, 0.5);
                    color: #ffcccc;
                    padding: 15px;
                    border-radius: 8px;
                    margin: 15px 0;
                    display: none;
                }
                .two-column {
                    display: grid;
                    grid-template-columns: 1fr 1fr;
                    gap: 20px;
                }
                .settings-group {
                    background: rgba(255, 255, 255, 0.05);
                    padding: 20px;
                    border-radius: 10px;
                    margin-bottom: 20px;
                }
                .range-container {
                    display: flex;
                    align-items: center;
                    gap: 10px;
                }
                .range-value {
                    background: rgba(255, 255, 255, 0.2);
                    padding: 5px 10px;
                    border-radius: 5px;
                    min-width: 50px;
                    text-align: center;
                }
            </style>
        </head>
        <body>
            <div class="container">
                <h1>🎨🎵 Image to Music Generator</h1>
                <p style="text-align: center; margin-bottom: 30px; opacity: 0.9;">
                    Upload an image and generate music inspired by its visual elements, mood, and atmosphere
                </p>
                
                <form id="imageToMusicForm" enctype="multipart/form-data">
                    <!-- Image Upload Section -->
                    <div class="upload-area" id="uploadArea" onclick="document.getElementById('imageFile').click()">
                        <div id="uploadText">
                            <h3>📸 Click to Upload Image</h3>
                            <p>or drag and drop an image here</p>
                            <p style="font-size: 14px; opacity: 0.7;">Supports JPG, PNG, WebP</p>
                        </div>
                        <img id="imagePreview" alt="Preview">
                        <input type="file" id="imageFile" name="image" accept="image/*" style="display: none;" required>
                    </div>
                    
                    <!-- Music Generation Settings -->
                    <div class="settings-group">
                        <h3>🎼 Music Settings</h3>
                        <div class="two-column">
                            <div class="form-group">
                                <label for="music_type">Music Type</label>
                                <select id="music_type" name="music_type">
                                    <option value="instrumental">Instrumental Only</option>
                                    <option value="with_vocals">With Vocals</option>
                                </select>
                            </div>
                            
                            <div class="form-group">
                                <label for="duration">Duration (seconds)</label>
                                <select id="duration" name="duration">
                                    <option value="30">30 seconds</option>
                                    <option value="60" selected>60 seconds</option>
                                    <option value="90">90 seconds</option>
                                    <option value="120">120 seconds</option>
                                </select>
                            </div>
                        </div>
                    </div>
                    
                    <!-- Quality Settings -->
                    <div class="settings-group">
                        <h3>⚙️ Quality Settings</h3>
                        <div class="two-column">
                            <div class="form-group">
                                <label for="inference_steps">Quality Level</label>
                                <select id="inference_steps" name="inference_steps">
                                    <option value="27">Fast (27 steps)</option>
                                    <option value="50">Good (50 steps)</option>
                                    <option value="60" selected>High (60 steps)</option>
                                    <option value="100">Best (100 steps)</option>
                                </select>
                            </div>
                            
                            <div class="form-group">
                                <label for="guidance_scale">Prompt Adherence</label>
                                <div class="range-container">
                                    <input type="range" id="guidance_scale" name="guidance_scale" min="5" max="25" value="18" step="0.5">
                                    <span class="range-value" id="guidance_value">18.0</span>
                                </div>
                            </div>
                        </div>
                    </div>
                    
                    <!-- Optional Manual Description Override -->
                    <div class="settings-group">
                        <h3>🎯 Optional: Manual Description Override</h3>
                        <div class="form-group">
                            <label for="manual_prompt">Custom Music Description (leave empty to auto-generate from image)</label>
                            <textarea id="manual_prompt" name="manual_prompt" rows="3" placeholder="Override the AI-generated description with your own..."></textarea>
                        </div>
                    </div>
                    
                    <button type="submit" id="generateBtn">🎵 Generate Music from Image</button>
                </form>
                
                <div id="loading" class="loading">
                    <div class="spinner"></div>
                    <div id="loadingText">Analyzing image and generating music... This may take 3-7 minutes.</div>
                </div>
                
                <div id="error" class="error">
                    <strong>Error:</strong> <span id="errorMessage"></span>
                </div>
                
                <div id="result" class="result">
                    <h3>✨ Generated Music Variations (3 versions)</h3>
                    
                    <div class="description-result">
                        <h4>🎼 AI-Generated Music Description:</h4>
                        <p id="musicDescription"></p>
                    </div>
                    
                    <audio id="audioPlayer" controls>
                        Your browser does not support the audio element.
                    </audio>
                    
                    <div id="resultInfo"></div>
                    <button onclick="downloadAudio()" style="margin-top: 15px;">⬇️ Download Audio</button>
                </div>
            </div>

            <script>
                let currentAudioData = null;
                let currentFilename = null;

                // Handle file upload and preview
                const uploadArea = document.getElementById('uploadArea');
                const imageFile = document.getElementById('imageFile');
                const imagePreview = document.getElementById('imagePreview');
                const uploadText = document.getElementById('uploadText');

                // Drag and drop functionality
                uploadArea.addEventListener('dragover', function(e) {
                    e.preventDefault();
                    uploadArea.classList.add('dragover');
                });

                uploadArea.addEventListener('dragleave', function(e) {
                    e.preventDefault();
                    uploadArea.classList.remove('dragover');
                });

                uploadArea.addEventListener('drop', function(e) {
                    e.preventDefault();
                    uploadArea.classList.remove('dragover');
                    const files = e.dataTransfer.files;
                    if (files.length > 0) {
                        imageFile.files = files;
                        previewImage(files[0]);
                    }
                });

                imageFile.addEventListener('change', function(e) {
                    if (e.target.files.length > 0) {
                        previewImage(e.target.files[0]);
                    }
                });

                function previewImage(file) {
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        imagePreview.src = e.target.result;
                        imagePreview.style.display = 'block';
                        uploadText.style.display = 'none';
                    };
                    reader.readAsDataURL(file);
                }

                // Update guidance scale display
                document.getElementById('guidance_scale').addEventListener('input', function(e) {
                    document.getElementById('guidance_value').textContent = e.target.value;
                });

                function showError(message) {
                    const errorDiv = document.getElementById('error');
                    const errorMessage = document.getElementById('errorMessage');
                    errorMessage.textContent = message;
                    errorDiv.style.display = 'block';
                }

                function hideError() {
                    document.getElementById('error').style.display = 'none';
                }

                document.getElementById('imageToMusicForm').addEventListener('submit', async function(e) {
                    e.preventDefault();
                    
                    const generateBtn = document.getElementById('generateBtn');
                    const loading = document.getElementById('loading');
                    const result = document.getElementById('result');
                    const loadingText = document.getElementById('loadingText');
                    
                    // Validate image upload
                    const imageFile = document.getElementById('imageFile').files[0];
                    if (!imageFile) {
                        showError('Please upload an image first');
                        return;
                    }
                    
                    // Show loading state
                    generateBtn.disabled = true;
                    generateBtn.textContent = '🔄 Generating...';
                    loading.style.display = 'block';
                    result.style.display = 'none';
                    hideError();
                    
                    // Update loading text with progress
                    loadingText.textContent = 'Step 1/2: Analyzing image and generating music description...';
                    
                    // Collect form data
                    const formData = new FormData();
                    formData.append('image', imageFile);
                    formData.append('music_type', document.getElementById('music_type').value);
                    formData.append('duration', document.getElementById('duration').value);
                    formData.append('inference_steps', document.getElementById('inference_steps').value);
                    formData.append('guidance_scale', document.getElementById('guidance_scale').value);
                    formData.append('manual_prompt', document.getElementById('manual_prompt').value || '');
                    
                    try {
                        const response = await fetch('/generate-variations-from-image', {
                            method: 'POST',
                            body: formData
                        });
                        
                        if (!response.ok) {
                            const errorData = await response.json().catch(() => ({ detail: 'Unknown error' }));
                            throw new Error(errorData.detail || 'Generation failed');
                        }
                        
                        const data = await response.json();
                        
                        // Handle variations response
                        const variations = data.variations;
                        
                        // Display results - show all variations
                        const resultInfo = document.getElementById('resultInfo');
                        const musicDescription = document.getElementById('musicDescription');
                        const audioPlayer = document.getElementById('audioPlayer');
                        
                        // Set description from first variation
                        musicDescription.textContent = variations[0].music_description;
                        
                        // Create variation display
                        let variationsHTML = `
                            <p><strong>Total Generation Time:</strong> ${data.total_time.toFixed(2)}s</p>
                            <p><strong>Duration:</strong> ${data.duration}s</p>
                            <p><strong>Quality:</strong> ${data.inference_steps} steps, guidance ${data.guidance_scale}</p>
                            <hr style="margin: 20px 0; border: 1px solid rgba(255,255,255,0.2);">
                        `;
                        
                        // Store all variations for download
                        window.allVariations = variations;
                        
                        variations.forEach((variation, index) => {
                            // Convert base64 audio data to blob and create URL
                            const audioBytes = Uint8Array.from(atob(variation.audio_data), c => c.charCodeAt(0));
                            const audioBlob = new Blob([audioBytes], { type: 'audio/wav' });
                            const audioUrl = URL.createObjectURL(audioBlob);
                            
                            variationsHTML += `
                                <div style="background: rgba(255,255,255,0.1); padding: 15px; border-radius: 10px; margin-bottom: 15px;">
                                    <h4>🎵 Variation ${variation.variation_id} ${index === 0 ? '(Original)' : '(Color Shifted)'}</h4>
                                    <p><strong>Description:</strong> ${variation.music_description}</p>
                                    <p><strong>Dominant Colors:</strong> ${variation.dominant_colors.join(', ')}</p>
                                    <p><strong>Primary Instruments:</strong> ${variation.primary_instruments.join(', ')}</p>
                                    <p><strong>Generation Time:</strong> ${variation.generation_time.toFixed(2)}s</p>
                                    <audio controls style="width: 100%; margin: 10px 0;">
                                        <source src="${audioUrl}" type="audio/wav">
                                        Your browser does not support the audio element.
                                    </audio>
                                    <button onclick="downloadVariation(${index})" style="margin-top: 10px; padding: 8px 16px; background: rgba(78, 205, 196, 0.8); border: none; border-radius: 5px; color: white; cursor: pointer;">⬇️ Download Variation ${variation.variation_id}</button>
                                </div>
                            `;
                        });
                        
                        resultInfo.innerHTML = variationsHTML;
                        
                        // Set first variation as main audio player
                        const firstAudioBytes = Uint8Array.from(atob(variations[0].audio_data), c => c.charCodeAt(0));
                        const firstAudioBlob = new Blob([firstAudioBytes], { type: 'audio/wav' });
                        const firstAudioUrl = URL.createObjectURL(firstAudioBlob);
                        audioPlayer.src = firstAudioUrl;
                        
                        // Store for main download button
                        currentAudioData = firstAudioBytes;
                        currentFilename = variations[0].filename;
                        
                        result.style.display = 'block';
                        
                    } catch (error) {
                        console.error('Generation error:', error);
                        showError(error.message);
                    } finally {
                        // Reset loading state
                        generateBtn.disabled = false;
                        generateBtn.textContent = '🎵 Generate Music from Image';
                        loading.style.display = 'none';
                    }
                });

                function downloadAudio() {
                    if (currentAudioData && currentFilename) {
                        const blob = new Blob([currentAudioData], { type: 'audio/wav' });
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement('a');
                        a.href = url;
                        a.download = currentFilename;
                        document.body.appendChild(a);
                        a.click();
                        document.body.removeChild(a);
                        URL.revokeObjectURL(url);
                    }
                }
                
                function downloadVariation(index) {
                    if (window.allVariations && window.allVariations[index]) {
                        const variation = window.allVariations[index];
                        const audioBytes = Uint8Array.from(atob(variation.audio_data), c => c.charCodeAt(0));
                        const blob = new Blob([audioBytes], { type: 'audio/wav' });
                        const url = URL.createObjectURL(blob);
                        const a = document.createElement('a');
                        a.href = url;
                        a.download = variation.filename;
                        document.body.appendChild(a);
                        a.click();
                        document.body.removeChild(a);
                        URL.revokeObjectURL(url);
                    }
                }
            </script>
        </body>
        </html>
        """
        return HTMLResponse(content=html_content)

    @web_app.post("/generate-from-image")
    def generate_music_from_image(
        image: UploadFile = File(...),
        music_type: str = Form("instrumental"),
        duration: int = Form(60),
        inference_steps: int = Form(60),
        guidance_scale: float = Form(18.0),
        manual_prompt: str = Form("")
    ):
        """Generate music from uploaded image"""
        global image_to_music_pipeline, ace_step_pipeline
        
        try:
            total_start_time = time.time()
            
            # Initialize image-to-music pipeline if not loaded
            if image_to_music_pipeline is None:
                print("Loading Image-to-Music pipeline...")
                import sys
                sys.path.append('/app')  # Add current directory to path
                
                # Import the actual pipeline from your image_to_music_modal.py
                try:
                    from image_to_music_modal import ImageToMusicPipeline
                    image_to_music_pipeline = ImageToMusicPipeline()
                    print("Image-to-Music pipeline loaded successfully")
                except Exception as e:
                    print(f"Failed to load image pipeline: {e}")
                    # Fallback to a simple description generator
                    class SimpleImageToMusicPipeline:
                        def generate_music_description(self, image):
                            return type('obj', (object,), {
                                'description': "ambient electronic music, synthesizers, atmospheric pads, 80 bpm, peaceful, meditative, ethereal, instrumental"
                            })()
                    
                    image_to_music_pipeline = SimpleImageToMusicPipeline()
                    print("Using fallback image pipeline")
            
            # Initialize ACE-Step pipeline if not loaded
            if ace_step_pipeline is None:
                import sys
                sys.path.append('/ace-step')
                print("Loading ACE-Step pipeline...")
                from acestep.pipeline_ace_step import ACEStepPipeline
                ace_step_pipeline = ACEStepPipeline(
                    checkpoint_dir="/cache/checkpoints",
                    torch_compile=False,
                    cpu_offload=True,
                    overlapped_decode=True
                )
                print("ACE-Step pipeline loaded successfully")
            
            # Process uploaded image
            image_bytes = image.file.read()
            pil_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # Step 1: Generate music description from image
            description_start_time = time.time()
            if manual_prompt.strip():
                music_description = manual_prompt.strip()
                print("Using manual prompt override")
            else:
                result = image_to_music_pipeline.generate_direct_music_description(pil_image)
                music_description = result.description
                print(f"Generated description: {music_description[:100]}...")
            
            description_time = time.time() - description_start_time
            
            # Step 2: Generate music from description
            music_start_time = time.time()
            
            # Handle instrumental mode
            lyrics = ""
            if music_type == "instrumental":
                lyrics = "[instrumental]"
                # Ensure description includes instrumental cues
                if "instrumental" not in music_description.lower():
                    music_description += ", instrumental"
                # Remove vocal references
                music_description = music_description.replace("vocals", "").replace("vocal", "").replace("singing", "")
            
            print(f"Generating music with {inference_steps} steps, guidance {guidance_scale}")
            output_paths = ace_step_pipeline(
                prompt=music_description,
                lyrics=lyrics,
                audio_duration=float(duration),
                infer_step=int(inference_steps),
                guidance_scale=float(guidance_scale),
                scheduler_type="euler",  # Best scheduler
                cfg_type="apg",          # Best CFG type
                omega_scale=15.0,        # Higher for better quality
                use_erg_tag=True,        # Enable all ERG features for better quality
                use_erg_lyric=True,
                use_erg_diffusion=True,
                guidance_interval=0.6,   # Slightly higher for better control
                min_guidance_scale=5.0,  # Higher minimum for consistency
                save_path="/tmp"
            )
            
            music_generation_time = time.time() - music_start_time
            total_time = time.time() - total_start_time
            
            # Get the audio file
            audio_path = output_paths[0] if output_paths else None
            if not audio_path or not os.path.exists(audio_path):
                raise Exception("Music generation failed - no output file")
            
            # Read and encode audio file
            with open(audio_path, "rb") as f:
                audio_data = f.read()
            
            return JSONResponse({
                "audio_data": base64.b64encode(audio_data).decode('utf-8'),
                "music_description": music_description,
                "total_time": total_time,
                "description_time": description_time,
                "music_generation_time": music_generation_time,
                "duration": duration,
                "inference_steps": inference_steps,
                "guidance_scale": guidance_scale,
                "music_type": music_type,
                "filename": os.path.basename(audio_path)
            })
            
        except Exception as e:
            print(f"Error in image-to-music generation: {e}")
            import traceback
            traceback.print_exc()
            return JSONResponse(
                {"detail": f"Generation failed: {str(e)}"}, 
                status_code=500
            )

    @web_app.post("/generate-variations-from-image")
    def generate_music_variations_from_image(
        image: UploadFile = File(...),
        music_type: str = Form("instrumental"),
        duration: int = Form(60),
        inference_steps: int = Form(60),
        guidance_scale: float = Form(18.0),
        manual_prompt: str = Form("")
    ):
        """Generate 3 music variations (1 original + 2 color variations) from uploaded image"""
        global image_to_music_pipeline, ace_step_pipeline
        
        try:
            total_start_time = time.time()
            
            # Initialize pipelines if not loaded (same as original endpoint)
            if image_to_music_pipeline is None:
                print("Loading Image-to-Music pipeline...")
                import sys
                sys.path.append('/app')
                
                try:
                    from image_to_music_modal import ImageToMusicPipeline
                    image_to_music_pipeline = ImageToMusicPipeline()
                    print("Image-to-Music pipeline loaded successfully")
                except Exception as e:
                    print(f"Failed to load image pipeline: {e}")
                    class SimpleImageToMusicPipeline:
                        def generate_music_description(self, image):
                            return type('obj', (object,), {
                                'description': "ambient electronic music, synthesizers, atmospheric pads, 80 bpm, peaceful, meditative, ethereal, instrumental"
                            })()
                    
                    image_to_music_pipeline = SimpleImageToMusicPipeline()
                    print("Using fallback image pipeline")
            
            if ace_step_pipeline is None:
                import sys
                sys.path.append('/ace-step')
                print("Loading ACE-Step pipeline...")
                from acestep.pipeline_ace_step import ACEStepPipeline
                ace_step_pipeline = ACEStepPipeline(
                    checkpoint_dir="/cache/checkpoints",
                    torch_compile=False,
                    cpu_offload=True,
                    overlapped_decode=True
                )
                print("ACE-Step pipeline loaded successfully")
            
            # Process uploaded image
            image_bytes = image.file.read()
            original_image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            
            # Generate 2 color variations
            color_variations = generate_color_variations(original_image, num_variations=2)
            all_images = [original_image] + color_variations
            
            # Extract colors and map to instruments for each variation
            variations_data = []
            
            for idx, img in enumerate(all_images):
                print(f"Processing variation {idx + 1}/3...")
                
                # Extract dominant colors and map to instruments
                dominant_colors = extract_dominant_colors(img)
                color_instrument_mapping = map_colors_to_instruments(dominant_colors)
                
                # Get primary instruments from color mapping
                primary_instruments = []
                primary_colors = []
                for color_data in color_instrument_mapping.values():
                    primary_instruments.extend(color_data['instruments'])
                    primary_colors.append(color_data['color_name'])
                
                # Create instrument-focused description
                if manual_prompt.strip():
                    base_description = manual_prompt.strip()
                else:
                    result = image_to_music_pipeline.generate_music_description(img)
                    base_description = result.description
                
                # Enhance description with instrument emphasis
                if primary_instruments:
                    main_instruments = list(set(primary_instruments[:3]))  # Take unique top 3
                    main_color = primary_colors[0] if primary_colors else "gray"
                    instrument_emphasis = f", emphasizing {', '.join(main_instruments)}"
                    enhanced_description = base_description + instrument_emphasis
                else:
                    enhanced_description = base_description
                    main_color = "gray"
                
                # Handle instrumental mode
                lyrics = ""
                if music_type == "instrumental":
                    lyrics = "[instrumental]"
                    if "instrumental" not in enhanced_description.lower():
                        enhanced_description += ", instrumental"
                    enhanced_description = enhanced_description.replace("vocals", "").replace("vocal", "").replace("singing", "")
                
                # Generate music with deterministic seed
                music_start_time = time.time()
                seed = 42 + idx * 10  # Deterministic but different for each variation
                
                # Set deterministic seed for reproducible results
                import torch
                torch.manual_seed(seed)
                np.random.seed(seed)
                
                print(f"Generating music variation {idx + 1} with {inference_steps} steps, guidance {guidance_scale}")
                output_paths = ace_step_pipeline(
                    prompt=enhanced_description,
                    lyrics=lyrics,
                    audio_duration=float(duration),
                    infer_step=int(inference_steps),
                    guidance_scale=float(guidance_scale),
                    scheduler_type="euler",
                    cfg_type="apg",
                    omega_scale=15.0,
                    use_erg_tag=True,
                    use_erg_lyric=True,
                    use_erg_diffusion=True,
                    guidance_interval=0.6,
                    min_guidance_scale=5.0,
                    save_path="/tmp"
                )
                
                music_generation_time = time.time() - music_start_time
                
                # Get the audio file
                audio_path = output_paths[0] if output_paths else None
                if not audio_path or not os.path.exists(audio_path):
                    raise Exception(f"Music generation failed for variation {idx + 1}")
                
                # Read and encode audio file
                with open(audio_path, "rb") as f:
                    audio_data = f.read()
                
                # Create filename with color and main instrument
                main_instrument = main_instruments[0] if main_instruments else "piano"
                filename_with_metadata = f"variation_{idx + 1}_{main_color}_{main_instrument}_{os.path.basename(audio_path)}"
                
                variations_data.append({
                    "variation_id": idx + 1,
                    "audio_data": base64.b64encode(audio_data).decode('utf-8'),
                    "music_description": enhanced_description,
                    "dominant_colors": [f"rgb({r},{g},{b})" for r, g, b in dominant_colors[:3]],
                    "primary_instruments": primary_instruments[:3],
                    "generation_time": music_generation_time,
                    "filename": filename_with_metadata
                })
            
            total_time = time.time() - total_start_time
            
            return JSONResponse({
                "variations": variations_data,
                "total_time": total_time,
                "duration": duration,
                "inference_steps": inference_steps,
                "guidance_scale": guidance_scale,
                "music_type": music_type,
                "num_variations": len(variations_data)
            })
            
        except Exception as e:
            print(f"Error in music variations generation: {e}")
            import traceback
            traceback.print_exc()
            return JSONResponse(
                {"detail": f"Variations generation failed: {str(e)}"}, 
                status_code=500
            )
    
    return web_app

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(fastapi_app(), host="0.0.0.0", port=8000)
# Pattern2Music

Turn your images into unique musical compositions with AI. Pattern2Music analyzes the colors, shapes, and textures in your images and transforms them into original music using state-of-the-art computer vision and audio generation models.

## How It Works

Pattern2Music uses DINOv3, a powerful computer vision model, to extract semantic features from your images. These features are then processed through a Vision-Language Model to generate detailed musical descriptions that capture the visual essence. Finally, the ACE-Step music generation model creates the actual audio based on these descriptions.

The system also maps dominant colors in your images to specific instruments:
- Red → Drums
- Orange → Saxophone  
- Yellow → Trumpet
- Green → Acoustic Guitar
- Cyan → Flute
- Blue → Piano
- Purple → Organ
- Magenta → Violin
- White → Choir
- Black → Bass
- Gray → Synthesizer

## Features

- **Visual-to-Music Conversion**: Transform any image into a unique musical piece
- **Color-to-Instrument Mapping**: Dominant colors influence instrument selection
- **Multiple Variations**: Generate several musical interpretations of the same image
- **Customizable Settings**: Control music duration, quality, and style
- **Web Interface**: Easy-to-use web UI for uploading images and generating music
- **Manual Override**: Provide your own musical description instead of auto-generating

## Prerequisites

- Python 3.10 or later
- Git
- Conda (recommended for environment management)
- NVIDIA GPU recommended for faster processing (works on CPU but slower)

## Installation

1. Clone the repository:
```bash
git clone https://github.com/your-username/Pattern2Music.git
cd Pattern2Music
```

2. Set up a virtual environment:
```bash
conda create -n pattern2music python=3.10 -y
conda activate pattern2music
```

3. Install ACE-Step (audio generation model):
```bash
cd ACE-Step
pip install -e .
cd ..
```

4. Install Pattern2Music dependencies:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install fastapi uvicorn pillow numpy scikit-learn sentence-transformers webcolors
```

## Usage

### Web Interface (Modal Labs)

Run the web interface:
```bash
modal deploy image_to_music_complete.py
```

Then open your browser to `the link provided` to access the UI where you can:
1. Upload an image
2. Adjust music settings (duration, quality, etc.)
3. Generate multiple musical variations
4. Download the generated audio files

### Key Settings

- **Music Type**: Choose between instrumental or music with vocals
- **Duration**: Set the length of the generated music (30-120 seconds)
- **Quality Level**: Balance between generation speed and quality (27-100 steps)
- **Prompt Adherence**: Control how closely the music follows the generated description

## Technical Details

### Core Components

1. **DINOv3 Model**: Extracts semantic features from images without resizing, preserving the original composition
2. **Vision-Language Model**: Converts visual features into detailed musical descriptions
3. **ACE-Step Model**: Generates high-quality audio from textual descriptions

### Processing Pipeline

1. Image analysis with DINOv3 to extract semantic embeddings
2. VLM processing to generate music descriptions from embeddings
3. Color extraction and instrument mapping
4. ACE-Step audio generation with customizable parameters
5. Generation of multiple variations for creative exploration



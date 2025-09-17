# Image-to-Music ACE-Step Implementation Plan

## Core Insight: Minimal Training, Maximum Determinism

**Key Strategy**: Only train what needs to be learned. Everything else is algorithmic/deterministic using your existing metadata.

## Current Assets

Your `local_training_data` contains:
- **210 images** with naming pattern: `image_XXXXX_COLOR_INSTRUMENT_TYPE.jpg`
- **Metadata.json**: Perfect ground truth for color-instrument mappings
- **300+ generated outputs**: Baseline quality references from existing ACE-Step runs

### Your Existing Color-Instrument System
```json
"color_instruments": {
  "rgb(26,89,56)": {"color_name": "gray", "instrument": "synthesizer"},
  "rgb(41,125,83)": {"color_name": "green", "instrument": "acoustic_guitar"},
  "rgb(90,242,158)": {"color_name": "cyan", "instrument": "flute"}
}
```

## Implementation Strategy

### ✅ No Training Required (Deterministic)

#### 1. Perceptual Hashing → Seed Generation
```python
def get_deterministic_seed(image_path):
    # Pure algorithmic - same image always gives same hash
    hash_value = perceptual_hash(image_path)  # pHash/dHash
    return int(hash_value, 16) % (2**32)  # Convert to seed
```

#### 2. Color → Instrument Mapping  
```python
def extract_and_map_colors_to_instruments(image_path):
    # Extract colors from image (runtime)
    colors = extract_dominant_colors(image_path)  # OpenCV/scikit-learn
    
    # Map to instruments using learned mapping (trained from your metadata)
    instruments = {}
    for color in colors:
        # Use trained color→instrument model (learned from your 210 image metadata)
        instrument = self.color_instrument_classifier(color)  # Trained component
        instruments[instrument] = instruments.get(instrument, 0) + 1
            
    # Convert counts to weights  
    total = sum(instruments.values())
    return {k: v/total for k, v in instruments.items()}
```

#### 3. Routing Logic
```python
def generate_from_image(image_path):
    # DETERMINISTIC: Same image → same seed
    seed = get_deterministic_seed(image_path)
    
    # DETERMINISTIC: Color analysis → instrument weights (no metadata needed at inference)
    instrument_weights = extract_and_map_colors_to_instruments(image_path)
    
    # LEARNED: Visual semantics → musical structure/mood
    visual_features = dinov3_encoder(image_path)
    musical_conditioning = lora_projection(visual_features)  # Only trained part!
    
    # DETERMINISTIC: Generate with fixed seed + weights
    return ace_step.generate(
        conditioning=musical_conditioning,
        instrument_weights=instrument_weights,
        seed=seed
    )
```

### 🎯 Training Required (Minimal Scope)

**Only this needs training**: DINOv3 visual features → ACE-Step conditioning space

```python
class ImageToMusicLoRA(nn.Module):
    def __init__(self):
        super().__init__()
        # Frozen components
        self.dinov3 = DINOv3Model.from_pretrained("facebook/dinov3-base")
        self.dinov3.requires_grad_(False)
        
        # Only trainable part - LoRA projection
        self.visual_projection = nn.Linear(768, 3584)  # DINOv3 → ACE-Step dims
        
    def forward(self, image):
        with torch.no_grad():
            visual_features = self.dinov3(image).last_hidden_state.mean(dim=1)
        return self.visual_projection(visual_features)  # Only this trains
```

## Phase-by-Phase Implementation

### Phase 1: Deterministic Components (Week 1)

#### 1.1 Perceptual Hashing
- [ ] Install `imagehash` library
- [ ] Implement hash consistency testing across your image variants
- [ ] Validate same base image produces same hash regardless of color changes

#### 1.2 Color Extraction Pipeline
- [ ] Implement dominant color extraction using existing metadata as ground truth
- [ ] Create lookup system using your `metadata.json` structure
- [ ] Test color mapping accuracy against your 210 known images

#### 1.3 Integration with ACE-Step
- [ ] Extend `ACEStepPipeline` to accept `instrument_weights` parameter
- [ ] Modify generation to use deterministic seeds
- [ ] Test with your existing metadata to reproduce similar outputs

### Phase 2: Visual Semantic Learning (Week 2-3)

#### 2.1 LoRA Training Setup
```python
# Extend existing trainer.py
class ImageMusicPipeline(Pipeline):  # Inherits from your existing Pipeline
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Add vision components
        self.image_encoder = DINOv3Model.from_pretrained("facebook/dinov3-base")
        self.image_encoder.requires_grad_(False)
        
        # Add LoRA projection (only trainable part)
        self.visual_projection = nn.Linear(768, 3584)
```

#### 2.2 Training Data Preparation
- [ ] Create image-audio pairs from your 210 images + corresponding generated audio
- [ ] Use existing `Text2MusicDataset` structure, add image loading
- [ ] Maintain triplet structure (original, color1, color2) for consistency validation

#### 2.3 Training Loop
```python
def training_step(self, batch):
    image, audio_latents = batch
    
    # Extract visual features (frozen DINOv3)
    visual_features = self.image_encoder(image).last_hidden_state.mean(dim=1)
    
    # Project to ACE-Step space (only trainable part)
    musical_conditioning = self.visual_projection(visual_features)
    
    # Standard flow matching loss with visual conditioning
    loss = flow_matching_loss(audio_latents, musical_conditioning, timestep)
    return loss
```

### Phase 3: Integration and Validation (Week 4)

#### 3.1 End-to-End Pipeline
```python
def generate_from_image(self, image_path):
    # Load your metadata for this image
    metadata = self.load_image_metadata(image_path)
    
    # DETERMINISTIC: Hash → seed
    seed = perceptual_hash(image_path)
    
    # DETERMINISTIC: Colors → instruments (learned from your metadata)
    instrument_weights = self.extract_and_map_colors_to_instruments(image_path)
    
    # LEARNED: Image → musical conditioning
    visual_features = self.dinov3(image_path)
    musical_conditioning = self.lora_projection(visual_features)
    
    # Generate with all conditioning
    return self.ace_step.generate(
        conditioning=musical_conditioning,
        instrument_weights=instrument_weights,
        seed=seed
    )
```

#### 3.2 Validation Strategy
- [ ] Test deterministic generation: same image → identical output
- [ ] Validate instrument accuracy using your metadata ground truth
- [ ] Compare quality against your 300+ existing generated files
- [ ] Test consistency across color variants (original/color1/color2)

## Technical Specifications

### Training Scope
- **Parameters to train**: ~2M (just the visual projection layer + LoRA adapters)
- **Frozen components**: DINOv3 (86M), ACE-Step transformer (3.5B), DCAE, text encoder
- **Training time**: ~1-2 days on single GPU (minimal parameters)

### Memory Requirements
- **Training**: 16GB VRAM (most components frozen)
- **Inference**: 12GB VRAM (standard ACE-Step requirements)

### Expected Performance
- **Deterministic consistency**: 100% (hash + metadata lookup)
- **Instrument mapping accuracy**: >95% (using ground truth metadata)
- **Musical quality**: Match existing ACE-Step outputs (minimal architecture changes)

## Benefits of This Approach

1. **Fast Development**: Most components are algorithmic, not learned
2. **Perfect Reproducibility**: Deterministic hashing ensures same image → same music
3. **Leverages Existing Data**: Direct use of your metadata ground truth
4. **Minimal Training**: Only semantic understanding needs learning
5. **Explainable**: Color → instrument mapping is transparent and verifiable
6. **Quality Preservation**: Minimal changes to proven ACE-Step architecture

## Implementation Priority

**Week 1**: Deterministic components (hashing, color mapping, integration)
**Week 2-3**: LoRA training for visual semantics
**Week 4**: Integration, validation, and testing

**Total time**: 1 month instead of 3 months with end-to-end training approach.

## Next Immediate Steps

1. **Test deterministic hashing**: Validate hash consistency across your image variants
2. **Implement color lookup**: Use your metadata.json for instrument mapping
3. **Extend ACEStepPipeline**: Add seed and instrument weight parameters
4. **Validate approach**: Generate music using deterministic components only (before any training)
# Speech Background Reducer

A powerful tool to reduce background noise from speech recordings using a Hybrid solution (DSP + Deep Learning).

## Requirements

- Python 3.8+
- `ffmpeg` installed (for audio IO backend)

## Installation

1. Clone the repository.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: DeepFilterNet might require Rust toolchain if you build from source, but wheels are usually available.*

## Usage

Denoiser supports three modes:
- `fast`: Classic Spectral Subtraction. Fast, runs on CPU, no heavy deps.
- `strong`: DeepFilterNet. State-of-the-art neural speech enhancement.
- `hybrid`: Uses VAD. Applies Deep Learning on speech segments and aggressive DSP on noise segments.

### Command Line Interface

```bash
# Basic usage
python -m speech_background_reducer --in input.wav --out output.wav --mode strong

# Fast mode
python -m speech_background_reducer --in input.wav --out output.wav --mode fast

# Hybrid mode
python -m speech_background_reducer --in input.wav --out output.wav --mode hybrid
```

### Options

- `--debug_dir <path>`: Save debug plots (input/output waveforms) to this directory.
### Video Support
The tool automatically detects video files (mp4, mov, mkv, avi, webm). It extracts the audio, processes it, and remuxes it back into the video container without re-encoding the video stream.

```bash
python -m speech_background_reducer --in video.mp4 --out clean_video.mp4 --mode hybrid
```

## Web UI

A modern "Kick Ass" Web UI is included.

### Starting the Server
1. Run the FastAPI backend:
   ```bash
   uvicorn server.api:app --reload
   ```

### Starting the Frontend
1. Navigate to `ui` folder:
   ```bash
   cd ui
   ```
2. Install frontend dependencies (first time only):
   ```bash
   npm install
   ```
3. Start the dev server:
   ```bash
   npm run dev
   ```
4. Open the link shown (usually `http://localhost:5173`).

## Data Generation & Evaluation

### Generate Mixtures
Create a dataset of mixed noisy speech from clean speech and noise folders.
```bash
python scripts/make_mixtures.py --clean_dir /path/to/clean_speech --noise_dir /path/to/noise --out_dir data/mixture_dataset
```

### Run Evaluation
Evaluate the model on the generated test set.
```bash
python scripts/run_eval.py --manifest data/mixture_dataset/manifest.csv --mode strong
```

## Running Tests

```bash
pytest tests/
```

## Troubleshooting

- **Watery Speech (Musical Noise)**: In `fast` mode, this is a byproduct of spectral subtraction. Switch to `strong` mode.
- **Clipping Warning**: The tool automatically soft-clips audio to prevent distortion if levels are too high.
- **DeepFilterNet Error**: Ensure `DeepFilterNet` is installed correctly. If using `hybrid` or `strong`, this library is mandatory. 
  `pip install DeepFilterNet`

## Next Improvements
- [ ] Implement streaming inference.
- [ ] Add GPU batch processing for evaluation.
- [ ] Train a custom model.

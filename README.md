# Real-Time AR Word Search Solver

A classical Computer Vision application that detects Word Search puzzles, recognizes their letters, finds target words in eight directions, and visualizes the detected words using an Augmented Reality (AR) overlay.

The system supports webcam input, video files, and folders containing images.

## Features

- **Multiple Input Sources:** Webcam, video files, and image folders.
- **Grid Detection:** Detects the puzzle boundaries and corrects perspective distortion using homography.
- **Automatic Grid Size Estimation:** Evaluates grid dimensions from 8×8 to 16×16.
- **Classical OCR:** Recognizes uppercase English letters (A–Z) using template matching.
- **Template Generation:** Uses four OpenCV fonts with multiple scales and thicknesses.
- **Word Search:** Finds words in all eight directions.
- **OCR Correction:** Uses alternative OCR predictions to recover certain incorrectly recognized letters.
- **Visual Tracking:** Uses optical-flow-based tracking to maintain the detected grid.
- **AR Overlay:** Draws detected words and grid information on the original frame.
- **Interactive Controls:** Supports pausing, resuming, quitting, and saving snapshots.

## Technologies

- Python 3.11
- OpenCV
- NumPy
- Pytest

This project uses classical computer vision techniques. It does not use deep learning, neural networks, pretrained models, or external OCR engines.


## Project Structure

```text
AR_WordSearch_Final/
│
├── ar_wordsearch/
│   ├── ar/                 # Augmented Reality visualization
│   ├── grid/               # Grid detection and perspective correction
│   ├── io/                 # Video, webcam, and image input handling
│   ├── ocr/                # Character extraction and template matching
│   ├── preproc/            # Image preprocessing
│   ├── search/             # Eight-direction word search
│   ├── tracking/           # Optical flow and grid tracking
│   ├── __init__.py
│   ├── __main__.py         # Application entry point
│   ├── models.py           # Data models
│   └── pipeline.py         # Main processing pipeline
│
├── data/                   # Sample images and target words
├── experiments/            # Experiments and performance benchmarks
├── tests/                  # Automated tests
│
├── test_images_validation/ # Validation images
├── test_images_8x8/        # 8×8 puzzle test
├── test_images_12x12/      # 12×12 puzzle test
├── test_images_16x16/      # 16×16 puzzle test
├── test_video.mp4          # Sample video input
│
├── .gitignore
├── AI_LOG.md               # AI usage and development log
├── README.md
└── requirements.txt
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/madlenzen153-wq/AR-WordSearch-Solver.git
cd AR-WordSearch-Solver
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

The application accepts three input modes.

### 1. Webcam

```bash
python -m ar_wordsearch --source 0 --words data/words.txt
```

Add `--mirror` if the webcam image is flipped, and `--debug` to see the rectified grid.

### 2. Video file

```bash
python -m ar_wordsearch --source video --path "path/to/video.mp4"
```

### 3. Image folder

```bash
python -m ar_wordsearch --source images --path "path/to/image_folder"
```

The image-folder mode processes supported image files sequentially.

## Word List

The default word list is located at:

`data/words.txt`

To provide a custom word list:

```bash
python -m ar_wordsearch --source camera --words "path/to/words.txt"
```

Each target word should be written on a separate line. The application is designed for 5–10 target words.


## Interactive Controls

| Key | Action |
|---|---|
| `P` | Pause / Resume |
| `Q` | Quit |
| `S` | Save snapshot |
| `R` | Reset |

## Computer Vision Pipeline

1. **Input Acquisition:** Reads frames from a webcam, video, or image sequence.
2. **Preprocessing:** Applies image filtering and edge detection.
3. **Grid Detection:** Finds candidate quadrilaterals representing the puzzle.
4. **Perspective Correction:** Rectifies the detected grid using a homography transformation.
5. **Dimension Inference:** Evaluates possible grid dimensions between 8×8 and 16×16.
6. **Character Recognition:** Extracts cell glyphs and compares them against generated templates.
7. **Word Search:** Searches the recognized grid in eight directions.
8. **Tracking:** Maintains the grid position across video frames.
9. **AR Visualization:** Projects detected word locations onto the original image.

## Testing

Run the test suite with:

```bash
pytest -v
```

The project currently includes 127 passing automated tests.

The tests cover grid detection, OCR matching, rotation handling, data models, and word-search functionality.

## Experimental Results

The following are observed results from development tests, not guaranteed performance on every input.

| Test | Result |
|---|---|
| 8×8 synthetic puzzle | 8/8 words found |
| 12×12 synthetic puzzle | 8/8 words found, including one OCR correction |
| 16×16 synthetic puzzle | 8/8 words found |
| Webcam | Successfully processed live frames |
| Video input | 63 frames processed |
| Image folder | Two images processed sequentially |

### Robustness

Synthetic tests solve the puzzle at 0°, 45°, 90°, 180° and 270°. See `measurements.json` (`python experiments/report_metrics.py`).

## Limitations

- No per-cell hand occlusion masking or multi-frame letter voting.
- Replacing the sheet during tracking requires pressing `R`.
- A first detection of a strongly rotated sheet can take a few seconds.

- Recognition accuracy depends on image quality, lighting, font style, and perspective.
- Unusual or heavily distorted characters may be misclassified.
- Processing speed varies with grid size and input conditions.
- The reported experimental results are based on the tested examples and do not guarantee identical results on unseen puzzles.

## AI Usage Documentation

Development experiments, optimization decisions, and AI-assisted work are documented in `AI_LOG.md`.

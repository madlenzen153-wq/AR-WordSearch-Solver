## Experiment: Preprocessing Filters Benchmark

**Dataset:** example_1.png

### Results

| Method | Time (ms) | PSNR (dB) |
|---|---:|---:|
| Gaussian | 1.373 | 25.956 |
| Median | 17.787 | 29.820 |
| Bilateral | 19.171 | 39.028 |

### Visual observations
- All three filtered images preserved readable letters.
- No significant visual differences were observed.
- No noticeable loss of internal letter details.
- Otsu and Adaptive Thresholding did not produce visible letter merging or distortion in this test.

### Decision
- Gaussian Blur selected as the initial default due to its low execution time.
- Median and Bilateral retained as alternative filters.
- Otsu selected as the initial thresholding method.
- Adaptive Thresholding retained for non-uniform lighting conditions.

**Limitation:** Results are based on one test image. Further evaluation under noise, motion blur, and varying illumination is required.## Experiment: Preprocessing Filters Benchmark

**Dataset:** example_1.png

### Results

| Method | Time (ms) | PSNR (dB) |
|---|---:|---:|
| Gaussian | 1.373 | 25.956 |
| Median | 17.787 | 29.820 |
| Bilateral | 19.171 | 39.028 |

### Visual observations
- All three filtered images preserved readable letters.
- No significant visual differences were observed.
- No noticeable loss of internal letter details.
- Otsu and Adaptive Thresholding did not produce visible letter merging or distortion in this test.

### Decision
- Gaussian Blur selected as the initial default due to its low execution time.
- Median and Bilateral retained as alternative filters.
- Otsu selected as the initial thresholding method.
- Adaptive Thresholding retained for non-uniform lighting conditions.

**Limitation:** Results are based on one test image. Further evaluation under noise, motion blur, and varying illumination is required.## Experiment: Preprocessing Filters Benchmark

**Dataset:** example_1.png

### Results

| Method | Time (ms) | PSNR (dB) |
|---|---:|---:|
| Gaussian | 1.373 | 25.956 |
| Median | 17.787 | 29.820 |
| Bilateral | 19.171 | 39.028 |

### Visual observations
- All three filtered images preserved readable letters.
- No significant visual differences were observed.
- No noticeable loss of internal letter details.
- Otsu and Adaptive Thresholding did not produce visible letter merging or distortion in this test.

### Decision
- Gaussian Blur selected as the initial default due to its low execution time.
- Median and Bilateral retained as alternative filters.
- Otsu selected as the initial thresholding method.
- Adaptive Thresholding retained for non-uniform lighting conditions.

**Limitation:** Results are based on one test image. Further evaluation under noise, motion blur, and varying illumination is required.

## Experiment: Synthetic Motion Blur

### Results

| Kernel size | Blurred PSNR (dB) | After Gaussian PSNR (dB) | Blurred score | After Gaussian score |
|---:|---:|---:|---:|---:|
| 5 | 25.73 | 24.49 | 743.69 | 122.88 |
| 11 | 20.89 | 20.51 | 605.62 | 89.17 |
| 21 | 17.25 | 17.11 | 505.79 | 70.63 |

### Visual observations
- Kernel sizes 5 and 11: letters remained readable.
- Kernel size 21: letters became noticeably blurred but remained partially readable.
- Gaussian filtering after motion blur reduced the sharpness score and did not restore lost details.

### Decision
- Use Laplacian Variance as a blur-quality indicator.
- Avoid applying Gaussian smoothing blindly to every frame.
- Introduce blur gating before OCR: defer recognition when the frame is too blurry.
- Re-evaluate the blur threshold using real camera footage.

**Limitation:** Motion blur was synthetically generated. Real camera motion and lighting conditions still need testing.

## OCR Matching Optimization

### Objective
Improve template matching performance while preserving recognition accuracy.

### Original Method
- 26 uppercase letters.
- 48 templates per letter.
- 1248 templates in total.
- Individual cv2.matchTemplate calls.

### Optimized Method
- Vectorized NumPy similarity calculations.
- Precomputed centered template vectors.
- Precomputed template norms.
- Template bank prepared once and reused across cells.

### Validation
- 100/100 cells: identical top-1 predictions.
- 100/100 cells: identical top-3 rankings.
- Mean absolute score difference: 0.00000035.
- Maximum score difference: 0.00000143.
- 8 words successfully detected.
- ROBOT correctly reported as not found.

### Performance Benchmark
- Original average: 62.76 ms/cell.
- Optimized average: 1.08 ms/cell.
- Measured speedup: 58.19x.

### Full Grid Integration
- 100 cells processed.
- Matching time: 391.56 ms.
- Average matching time: 3.92 ms/cell.
- Total including template generation and preparation: 668.98 ms.

### Conclusion
Vectorized template matching was integrated successfully.
Recognition predictions remained unchanged in the 100-cell comparison.

## OCR Rotation-Invariant Matching

### Objective
Evaluate and implement optional rotation-invariant template matching for uppercase English letters.

### Initial Diagnostic
The original orientation-sensitive matcher was tested using rotated glyphs:

| Rotation | Correct Predictions | Accuracy |
|---|---:|---:|
| 0° | 26/26 | 100% |
| 90° | 2/26 | 7.69% |
| 180° | 7/26 | 26.92% |
| 270° | 2/26 | 7.69% |

### Implementation
- Added an optional `rotation_invariant` parameter to `match_glyph()`.
- Added support for four orientations: 0°, 90°, 180°, and 270°.
- For each letter, the highest similarity score across orientations is retained.
- Updated `recognize_cell()` to support the same option.
- Kept rotation-invariant matching disabled by default to avoid unnecessary computation on normally upright grids.

### Validation
- All 26 letters tested at 90°, 180°, and 270°.
- All 78 rotation tests passed.
- Default matching behavior verified unchanged.

### Full Test Suite
- Total tests: 119
- Passed: 119
- Failed: 0
- Execution time: 11.09 seconds.

### Conclusion
Optional rotation-invariant matching was implemented and successfully tested without changing the default recognition behavior.

## Final Integration Validation

**Date:** December 26, 2026

### Grid Detection and Word Recognition

Synthetic puzzles were tested at three representative grid sizes:

| Grid Size | Detected Words | OCR Corrections |
|---|---:|---:|
| 8×8 | 8/8 | 0 |
| 12×12 | 8/8 | 1 |
| 16×16 | 8/8 | 0 |

The 12×12 test included one OCR correction, where an incorrectly recognized letter was recovered using an alternative prediction.

The correction was also verified visually through the AR overlay.

### Input Source Validation

| Input Source | Validation Result |
|---|---|
| Webcam | Successfully opened and processed live frames |
| Video file | Successfully processed 63 frames |
| Image folder | Successfully processed two images sequentially |

Both images in the image-folder test were processed successfully.

### Video Performance

| Metric | Result |
|---|---:|
| Processed frames | 63 |
| Median processing time | 68.32 ms |
| Median processing FPS | 14.64 |
| Detected grid | 10×10 |
| Found words | 8/9 |

The measured video processing speed was close to, but slightly below, the 15 FPS target.

### Final Notes

- All three input modes were tested.
- Representative grid sizes from the required 8×8–16×16 range were validated.
- OCR correction visualization was verified.
- Existing unit tests and experimental scripts were retained for reproducibility.

## AI-assisted fixes before submission

**Tool:** Claude (AI assistant).

**Used for:** grid detection inside the paper edge, four-orientation search, false-grid rejection, angle-based corner ordering, CLI options, status bar, new tests, `experiments/report_metrics.py` and a draft of the report.

**Team review (accepted / rejected):** TO BE COMPLETED BY THE TEAM.

**Earlier AI use (per task):** TO BE COMPLETED BY THE TEAM.

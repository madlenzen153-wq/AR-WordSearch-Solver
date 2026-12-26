
import time
import cv2
import numpy as np


def apply_filter(image, method="gaussian", **kwargs):
    """
    Apply a classical image smoothing filter.

    Supported methods:
        gaussian, median, bilateral
    """
    if image is None:
        raise ValueError("Input image cannot be None")

    if method == "gaussian":
        ksize = kwargs.get("ksize", 5)
        return cv2.GaussianBlur(image, (ksize, ksize), 0)

    elif method == "median":
        ksize = kwargs.get("ksize", 5)
        return cv2.medianBlur(image, ksize)

    elif method == "bilateral":
        d = kwargs.get("d", 9)
        sigma_color = kwargs.get("sigma_color", 75)
        sigma_space = kwargs.get("sigma_space", 75)

        return cv2.bilateralFilter(
            image, d, sigma_color, sigma_space
        )

    else:
        raise ValueError(f"Unknown filter method: {method}")


def calculate_psnr(original, processed):
    """
    Calculate Peak Signal-to-Noise Ratio in decibels.
    """
    original = np.asarray(original, dtype=np.float64)
    processed = np.asarray(processed, dtype=np.float64)

    if original.shape != processed.shape:
        raise ValueError("Images must have the same dimensions")

    mse = np.mean((original - processed) ** 2)

    if mse == 0:
        return float("inf")

    return float(10 * np.log10((255 ** 2) / mse))


def benchmark_filter(image, method, **kwargs):
    """
    Apply a filter and measure its execution time.
    """
    start = time.perf_counter()

    result = apply_filter(image, method, **kwargs)

    elapsed_ms = (time.perf_counter() - start) * 1000

    return {
        "method": method,
        "time_ms": elapsed_ms,
        "result": result,
        "psnr": calculate_psnr(image, result),
    }


def apply_otsu(gray):
    """
    Otsu automatic global thresholding.
    """
    if len(gray.shape) != 2:
        raise ValueError("Otsu expects a grayscale image")

    return cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )


def apply_adaptive(gray, block_size=31, C=10):
    """
    Adaptive Gaussian thresholding.
    """
    if len(gray.shape) != 2:
        raise ValueError("Adaptive threshold expects grayscale")

    if block_size % 2 == 0 or block_size <= 1:
        raise ValueError("block_size must be odd and greater than 1")

    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        C
    )


def calculate_blur_score(image):
    """
    Estimate image sharpness using variance of Laplacian.
    Higher values usually indicate sharper images.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def apply_motion_blur(image, kernel_size=15, angle=0):
    """
    Simulate linear camera motion blur.

    angle=0   : horizontal motion
    angle=90  : vertical motion
    """
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be odd and >= 3")

    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)

    kernel[kernel_size // 2, :] = 1.0

    rotation_matrix = cv2.getRotationMatrix2D(
        (kernel_size / 2, kernel_size / 2),
        angle,
        1.0
    )

    kernel = cv2.warpAffine(
        kernel,
        rotation_matrix,
        (kernel_size, kernel_size)
    )

    total = kernel.sum()

    if total == 0:
        raise ValueError("Invalid motion blur kernel")

    kernel /= total

    return cv2.filter2D(image, -1, kernel)

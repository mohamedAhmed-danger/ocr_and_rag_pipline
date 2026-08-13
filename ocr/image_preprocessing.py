"""
Image preprocessing layer for lab prescription OCR.

Cleans up phone photos / WhatsApp screenshots before they hit Gemini:
- Fixes EXIF rotation (phones often save sideways with a rotation flag)
- Deskews the page (corrects small tilt from an angled photo)
- Denoises + boosts contrast/sharpness so faint pen strokes are clearer
- Upscales small/low-res images so handwriting isn't a blur of pixels

Setup:
    pip install opencv-python-headless pillow numpy

Usage (standalone):
    python image_preprocessing.py input.jpg output.jpg

Usage (as a library, wired into your OCR pipeline):
    from image_preprocessing import preprocess_image
    clean_path = preprocess_image("photo.jpg")   # returns path to cleaned copy
"""

import os
import sys
import cv2
import numpy as np
from PIL import Image, ImageOps, ImageEnhance


MIN_LONG_EDGE_PX = 1600   # upscale target if the image is smaller than this
MAX_SKEW_CORRECTION_DEG = 15  # don't try to "fix" anything beyond this --
                               # likely a genuine 90/180 rotation, not a tilt


def _fix_exif_orientation(pil_img: Image.Image) -> Image.Image:
    """Phones store rotation as EXIF metadata rather than rotating pixels.
    If that metadata is ignored, the image can load sideways/upside-down."""
    return ImageOps.exif_transpose(pil_img)


def _upscale_if_small(pil_img: Image.Image) -> Image.Image:
    """Boost resolution on small photos so cursive strokes aren't a blur.
    Skips images that are already large enough -- no need to upscale those."""
    w, h = pil_img.size
    long_edge = max(w, h)
    if long_edge >= MIN_LONG_EDGE_PX:
        return pil_img
    scale = MIN_LONG_EDGE_PX / long_edge
    new_size = (int(w * scale), int(h * scale))
    return pil_img.resize(new_size, Image.LANCZOS)


def _deskew(cv_img: np.ndarray) -> np.ndarray:
    """Detect and correct small rotational tilt (a few degrees, from an
    angled photo) using the minimum-area bounding rectangle of the text mass.
    This does NOT fix a full 90/180 degree sideways photo -- see note below.
    """
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)  # text becomes white on black for thresholding

    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if coords.shape[0] < 50:
        # Not enough dark content to reliably estimate an angle -- skip.
        return cv_img

    angle = cv2.minAreaRect(coords)[-1]

    # cv2.minAreaRect returns an angle in [-90, 0); normalize it to a
    # small tilt correction rather than a full rotation.
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) > MAX_SKEW_CORRECTION_DEG or abs(angle) < 0.3:
        # Either not a small tilt (likely a real 90-degree rotation, which
        # this function intentionally does not try to auto-correct -- see
        # note in preprocess_image), or negligible/noise-level skew.
        return cv_img

    (h, w) = cv_img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        cv_img, matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def _denoise_and_sharpen(cv_img: np.ndarray) -> np.ndarray:
    """Light denoising (phone camera grain / WhatsApp compression artifacts)
    followed by a mild sharpen pass so pen strokes stay crisp."""
    denoised = cv2.fastNlMeansDenoisingColored(cv_img, None, 5, 5, 7, 21)

    sharpen_kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0],
    ])
    sharpened = cv2.filter2D(denoised, -1, sharpen_kernel)
    return sharpened


def _boost_contrast(pil_img: Image.Image) -> Image.Image:
    """Increase contrast slightly so faint ballpoint-pen strokes stand out
    more clearly against the page background."""
    enhancer = ImageEnhance.Contrast(pil_img)
    return enhancer.enhance(1.25)


def preprocess_image(input_path: str, output_path: str = None) -> str:
    """
    Run the full cleanup pipeline on a prescription photo and save the
    result. Returns the path to the cleaned image.

    NOTE ON ROTATION: this function fixes EXIF-tagged rotation and small
    tilt (a few degrees, from a hand-held angled photo). It does NOT
    detect/fix a photo that is genuinely sideways with no EXIF flag (e.g.
    a screenshot of a photo, which strips EXIF data entirely -- exactly
    the WhatsApp-screenshot case we've been testing). For that case, the
    most reliable fix is asking the user to rotate the image themselves
    before upload, or adding a manual rotate-preview step in the frontend.
    Auto-detecting arbitrary 90/180/270 rotation reliably requires reading
    the text orientation itself, which needs an OCR pass -- not something
    a preprocessing filter can do cheaply/reliably on its own.
    """
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_preprocessed{ext}"

    pil_img = Image.open(input_path)
    pil_img = _fix_exif_orientation(pil_img)
    pil_img = _upscale_if_small(pil_img)
    pil_img = _boost_contrast(pil_img)

    # Convert to OpenCV format (BGR) for deskew + denoise steps
    cv_img = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)
    cv_img = _deskew(cv_img)
    cv_img = _denoise_and_sharpen(cv_img)

    # Back to PIL for saving
    result = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
    result = ImageEnhance.Sharpness(result).enhance(1.1)

    result.save(output_path, quality=95)
    return output_path


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        print("Usage: python image_preprocessing.py input.jpg [output.jpg]")
        sys.exit(1)

    inp = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) == 3 else None
    result_path = preprocess_image(inp, out)
    print(f"Preprocessed image saved to: {result_path}")
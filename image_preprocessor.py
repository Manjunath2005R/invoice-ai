"""
Image Preprocessor for Invoice AI
Handles PDF conversion, image enhancement, skew correction, and format normalization.
Supports: PDF, JPG, JPEG, PNG, TIFF, TIF, BMP, WEBP
"""

import os
import uuid
import numpy as np
import cv2
from PIL import Image, ImageOps

SUPPORTED_EXTENSIONS = {"jpg", "jpeg", "png", "tiff", "tif", "bmp", "webp", "pdf"}


def get_extension(file_path):
    ext = os.path.splitext(file_path)[1].lower().lstrip(".")
    return ext


def preprocess_file(file_path):
    """Master entry point. Converts any supported file to OCR-ready images.
    Returns list of temporary file paths (caller must delete).
    Never raises - returns empty list on total failure."""
    processed = []
    ext = get_extension(file_path)

    try:
        if ext == "pdf":
            pages = pdf_to_images(file_path)
            for page_img in pages:
                enhanced = enhance_image(page_img)
                tmp = save_temp_image(enhanced)
                if tmp:
                    processed.append(tmp)
        else:
            img = load_image(file_path)
            if img is not None:
                enhanced = enhance_image(img)
                tmp = save_temp_image(enhanced)
                if tmp:
                    processed.append(tmp)
    except Exception as e:
        print(f"[Preprocessor] Error processing {file_path}: {e}")
        # Fallback: return original file if it's an image
        if ext != "pdf":
            processed.append(file_path)

    return processed


def pdf_to_images(pdf_path, dpi=300):
    """Convert PDF pages to numpy arrays using PyMuPDF."""
    images = []
    try:
        import fitz
        doc = fitz.open(pdf_path)
        scale = dpi / 72.0
        mat = fitz.Matrix(scale, scale)

        for page_num in range(len(doc)):
            try:
                page = doc[page_num]
                pix = page.get_pixmap(matrix=mat)
                img_data = np.frombuffer(pix.samples, dtype=np.uint8)
                if pix.n == 4:  # RGBA
                    img_data = img_data.reshape(pix.h, pix.w, 4)
                    img_data = cv2.cvtColor(img_data, cv2.COLOR_RGBA2BGR)
                elif pix.n == 3:  # RGB
                    img_data = img_data.reshape(pix.h, pix.w, 3)
                    img_data = cv2.cvtColor(img_data, cv2.COLOR_RGB2BGR)
                else:  # Grayscale
                    img_data = img_data.reshape(pix.h, pix.w)
                    img_data = cv2.cvtColor(img_data, cv2.COLOR_GRAY2BGR)
                images.append(img_data)
            except Exception as e:
                print(f"[Preprocessor] Error on PDF page {page_num}: {e}")
        doc.close()
    except Exception as e:
        print(f"[Preprocessor] Error opening PDF: {e}")
    return images


def load_image(file_path):
    """Load any image format, handle EXIF rotation, return BGR numpy array."""
    try:
        pil_img = Image.open(file_path)
        pil_img = ImageOps.exif_transpose(pil_img)
        if pil_img.mode == "RGBA":
            bg = Image.new("RGB", pil_img.size, (255, 255, 255))
            bg.paste(pil_img, mask=pil_img.split()[3])
            pil_img = bg
        elif pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        img = np.array(pil_img)
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        return img
    except Exception as e:
        print(f"[Preprocessor] Error loading image {file_path}: {e}")
        # Fallback to OpenCV direct load
        try:
            return cv2.imread(file_path)
        except Exception:
            return None


def enhance_image(image):
    """Enhance image quality for better OCR results."""
    if image is None:
        return image

    try:
        img = image.copy()

        # Upscale small images
        h, w = img.shape[:2]
        if w < 1500:
            scale = 2.0
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

        # Correct skew
        img = correct_skew(img)

        # Convert to grayscale for enhancement
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Denoise
        try:
            gray = cv2.fastNlMeansDenoising(gray, h=10, templateWindowSize=7, searchWindowSize=21)
        except Exception:
            pass

        # CLAHE contrast enhancement
        try:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            gray = clahe.apply(gray)
        except Exception:
            pass

        # Sharpen
        try:
            blurred = cv2.GaussianBlur(gray, (0, 0), 3)
            gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)
        except Exception:
            pass

        # Convert back to BGR (PaddleOCR expects color images)
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        return img

    except Exception as e:
        print(f"[Preprocessor] Enhancement failed, using original: {e}")
        return image


def correct_skew(image):
    """Detect and correct image skew using Hough lines."""
    try:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()

        edges = cv2.Canny(gray, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=100,
                                minLineLength=100, maxLineGap=10)

        if lines is None or len(lines) < 5:
            return image

        angles = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0:
                continue
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(angle) < 15:
                angles.append(angle)

        if not angles:
            return image

        median_angle = np.median(angles)

        if abs(median_angle) < 0.5:
            return image

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, median_angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h),
                                 flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
        return rotated

    except Exception as e:
        print(f"[Preprocessor] Skew correction failed: {e}")
        return image


def save_temp_image(image, ext="png"):
    """Save numpy array as temporary image file."""
    try:
        tmp_path = f"temp_preprocessed_{uuid.uuid4().hex[:8]}.{ext}"
        cv2.imwrite(tmp_path, image)
        return tmp_path
    except Exception as e:
        print(f"[Preprocessor] Error saving temp image: {e}")
        return None

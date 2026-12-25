import re
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

try:
    from paddleocr import PaddleOCR
    _OCR_ENGINE = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
except Exception:
    _OCR_ENGINE = None


def check_readability(file_bytes: bytes) -> dict:
    """Q-Pixel readability check using OpenCV Laplacian blur variance and glare ratio."""
    if cv2 is None:
        return {"readability_passed": True, "blur_score": 150.0, "glare_detected": False}

    arr = np.frombuffer(file_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        return {"readability_passed": False, "blur_score": 0.0, "glare_detected": False}

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    glare_ratio = float(np.mean(gray > 245))
    glare_detected = glare_ratio > 0.25
    passed = blur_score >= 40.0 and not glare_detected

    return {
        "readability_passed": passed,
        "blur_score": round(blur_score, 2),
        "glare_detected": glare_detected,
    }


def _parse_income_from_text(text: str) -> tuple[float | None, float]:
    # Matches Indian formats like Rs. 1,80,000/- or INR 250000
    patterns = [
        r"(?:rs\.?|inr|₹)\s*([0-9][0-9,]{2,10})",
        r"annual\s+income[^0-9]{0,20}([0-9][0-9,]{2,10})",
    ]
    for pat in patterns:
        match = re.search(pat, text, flags=re.IGNORECASE)
        if match:
            raw_num = match.group(1).replace(",", "")
            if raw_num.isdigit():
                return float(raw_num), 0.90
    return None, 0.0


def extract_document_fields(file_bytes: bytes, content_type: str) -> dict:
    quality = check_readability(file_bytes) if content_type.startswith("image/") else {
        "readability_passed": True, "blur_score": 100.0, "glare_detected": False
    }

    extracted_text = ""
    method = "manual_review_fallback"

    if _OCR_ENGINE is not None and content_type.startswith("image/") and cv2 is not None:
        arr = np.frombuffer(file_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None:
            ocr_result = _OCR_ENGINE.ocr(img, cls=True)
            lines = [line[1][0] for page in (ocr_result or []) for line in (page or [])]
            extracted_text = " ".join(lines)
            method = "paddleocr_regex"

    annual_income, conf = _parse_income_from_text(extracted_text) if extracted_text else (None, 0.0)

    return {
        "quality": quality,
        "fields": {
            "annual_income": {
                "normalised_value": annual_income,
                "confidence": conf,
                "method": method,
            }
        },
        "requires_user_confirmation": True,
        "verification_note": "Information extracted for assistance only. Confirm before updating profile; issuing department verifies authenticity.",
    }

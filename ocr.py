import pytesseract
from PIL import Image

def extract_screen_text(image_path: str) -> str:
    try:
        img = Image.open(image_path)
        return pytesseract.image_to_string(img)
    except Exception as e:
        return f"[OCR Error]: {e}"

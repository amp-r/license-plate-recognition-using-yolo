import cv2
import base64
import pytesseract
from ultralytics import YOLO
import logging
import os
import platform
import subprocess

class LicensePlateDetector:
    def __init__(self, model_path="license_plate_detector.pt", ocr_available=True):
        # Load YOLOv8 model
        self.model = YOLO(model_path)
        self.ocr_available = ocr_available
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
        # Configure Tesseract
        self._configure_tesseract()

    def _configure_tesseract(self):
        """Configure Tesseract OCR based on the operating system"""
        try:
            # First, try to use tesseract from PATH
            result = subprocess.run(['tesseract', '--version'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                self.logger.info("Tesseract found in PATH")
                return
        except (subprocess.TimeoutExpired, FileNotFoundError, subprocess.SubprocessError):
            pass

        # If not found in PATH, try common installation locations
        system = platform.system().lower()
        
        if system == "windows":
            # Common Windows installation paths
            windows_paths = [
                r"C:\Program Files\Tesseract-OCR\tesseract.exe",
                r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
                r"C:\Users\{}\AppData\Local\Tesseract-OCR\tesseract.exe".format(os.getenv('USERNAME', '')),
                r"C:\tesseract\tesseract.exe"
            ]
            
            for path in windows_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    self.logger.info(f"Tesseract found at: {path}")
                    return
                    
        elif system == "darwin":  # macOS
            # Common macOS installation paths
            mac_paths = [
                "/usr/local/bin/tesseract",
                "/opt/homebrew/bin/tesseract",
                "/usr/bin/tesseract"
            ]
            
            for path in mac_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    self.logger.info(f"Tesseract found at: {path}")
                    return
                    
        elif system == "linux":
            # Common Linux installation paths
            linux_paths = [
                "/usr/bin/tesseract",
                "/usr/local/bin/tesseract",
                "/snap/bin/tesseract"
            ]
            
            for path in linux_paths:
                if os.path.exists(path):
                    pytesseract.pytesseract.tesseract_cmd = path
                    self.logger.info(f"Tesseract found at: {path}")
                    return

        # If we reach here, Tesseract wasn't found
        self.logger.warning("Tesseract OCR not found. OCR functionality will be disabled.")
        self.logger.info("To install Tesseract:")
        if system == "windows":
            self.logger.info("- Download from: https://github.com/UB-Mannheim/tesseract/wiki")
        elif system == "darwin":
            self.logger.info("- Run: brew install tesseract")
        elif system == "linux":
            self.logger.info("- Run: sudo apt-get install tesseract-ocr (Ubuntu/Debian)")
            self.logger.info("- Or: sudo yum install tesseract (CentOS/RHEL)")
        
        self.ocr_available = False

    def test_tesseract(self):
        """Test if Tesseract is working properly"""
        if not self.ocr_available:
            return False
            
        try:
            # Create a simple test image
            import numpy as np
            test_img = np.ones((50, 200, 3), dtype=np.uint8) * 255
            cv2.putText(test_img, "TEST123", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
            
            # Try OCR
            text = pytesseract.image_to_string(test_img, config="--psm 7")
            self.logger.info(f"Tesseract test successful. Detected: '{text.strip()}'")
            return True
            
        except Exception as e:
            self.logger.error(f"Tesseract test failed: {str(e)}")
            self.ocr_available = False
            return False

    def preprocess_plate(self, plate_img):
        """Preprocess plate image for better OCR results"""
        try:
            # Convert to grayscale
            if len(plate_img.shape) == 3:
                gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
            else:
                gray = plate_img

            # Resize to make characters larger for OCR (minimum height of 40 pixels)
            height, width = gray.shape
            if height < 40:
                scale_factor = 40 / height
                new_width = int(width * scale_factor)
                gray = cv2.resize(gray, (new_width, 40), interpolation=cv2.INTER_CUBIC)

            # Apply bilateral filter to reduce noise while preserving edges
            gray = cv2.bilateralFilter(gray, 9, 75, 75)

            # Apply Otsu thresholding for clean black/white text
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

            # Morphological operations to clean up the image
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

            return thresh
            
        except Exception as e:
            self.logger.error(f"Error in preprocessing: {str(e)}")
            return plate_img

    def ocr_plate(self, plate_img):
        """Extract text from plate image using Tesseract OCR"""
        if not self.ocr_available:
            self.logger.warning("OCR not available - returning empty string")
            return ""

        try:
            processed = self.preprocess_plate(plate_img)

            # OCR configs to try
            configs = [
                "--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                "--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
                "--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
            ]

            best_text = ""
            max_length = 0

            for config in configs:
                try:
                    text = pytesseract.image_to_string(processed, config=config).strip()
                    cleaned_text = "".join(ch for ch in text if ch.isalnum())

                    if len(cleaned_text) > max_length and len(cleaned_text) <= 15:
                        best_text = cleaned_text
                        max_length = len(cleaned_text)

                except Exception as e:
                    self.logger.debug(f"OCR config failed: {config}, Error: {str(e)}")
                    continue

            # Fallback: try OCR on raw crop
            if not best_text:
                raw_text = pytesseract.image_to_string(
                    plate_img,
                    config="--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
                ).strip()
                raw_text = "".join(ch for ch in raw_text if ch.isalnum())
                if raw_text:
                    best_text = raw_text

            # Reject too-short garbage results
            if best_text and len(best_text) < 4:
                best_text = "N/A"

            return best_text

        except Exception as e:
            self.logger.error(f"OCR error: {str(e)}")
            return ""

    def process_image(self, image):
        """Run YOLOv8 detection + OCR on a single image"""
        try:
            results = self.model(image)
            detections = []

            for r in results:
                if r.boxes is None:
                    continue
                    
                for box in r.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = float(box.conf[0])

                    # Validate bounding box
                    if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0:
                        continue

                    # Crop plate region with bounds checking
                    h, w = image.shape[:2]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    plate_crop = image[y1:y2, x1:x2]
                    if plate_crop.size == 0:
                        continue

                    # Extract text using OCR
                    text = self.ocr_plate(plate_crop) if self.ocr_available else "OCR_DISABLED"

                    # Encode cropped plate to base64 for frontend display
                    try:
                        _, buffer = cv2.imencode(".jpg", plate_crop)
                        plate_base64 = base64.b64encode(buffer).decode("utf-8")
                    except Exception as e:
                        self.logger.error(f"Error encoding image: {str(e)}")
                        plate_base64 = ""

                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "confidence": conf,
                        "text": text if text else "N/A",
                        "plate_image": plate_base64
                    })

            return detections
            
        except Exception as e:
            self.logger.error(f"Error processing image: {str(e)}")
            return []

    def get_status(self):
        """Get the current status of the detector"""
        return {
            "model_loaded": self.model is not None,
            "ocr_available": self.ocr_available,
            "tesseract_working": self.test_tesseract() if self.ocr_available else False
        }
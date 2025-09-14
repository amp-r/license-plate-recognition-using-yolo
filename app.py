import os
import cv2
import uuid
import logging
from flask import Flask, render_template, request, jsonify, url_for, send_from_directory
from werkzeug.utils import secure_filename
from license_plate_detector import LicensePlateDetector

# -------------------
# Flask setup
# -------------------
app = Flask(__name__)
app.secret_key = "supersecretkey"

UPLOAD_FOLDER = "static/uploads"
RESULTS_FOLDER = "static/results"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024  # 100MB max file size

# Logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize YOLOv8 License Plate Detector
try:
    detector = LicensePlateDetector(model_path="license_plate_detector (1).pt", ocr_available=True)
    logger.info("License plate detector initialized successfully")
    
    # Test the detector status
    status = detector.get_status()
    logger.info(f"Detector status: {status}")
    
    if not status["ocr_available"]:
        logger.warning("OCR is not available. Install Tesseract OCR for text recognition.")
    elif not status["tesseract_working"]:
        logger.warning("Tesseract is found but not working properly.")
        
except Exception as e:
    logger.error(f"Failed to initialize detector: {str(e)}")
    detector = None


# -------------------
# Routes
# -------------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/status", methods=["GET"])
def get_status():
    """Get the current status of the detection system"""
    if detector is None:
        return jsonify({
            "status": "error",
            "message": "Detector not initialized",
            "model_loaded": False,
            "ocr_available": False,
            "tesseract_working": False
        })
    
    status = detector.get_status()
    return jsonify({
        "status": "ok" if status["model_loaded"] else "error",
        "message": "System ready" if status["model_loaded"] else "Model not loaded",
        **status
    })


@app.route("/analyze", methods=["POST"])
def analyze_image():
    """Analyze uploaded image and detect license plates"""
    if detector is None:
        return jsonify({"error": "Detector not initialized"}), 500
        
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # Secure filename and save
        filename = secure_filename(file.filename)
        if not filename:
            return jsonify({"error": "Invalid filename"}), 400
            
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        # Read and validate image
        image = cv2.imread(filepath)
        if image is None:
            os.remove(filepath)  # Clean up invalid file
            return jsonify({"error": "Invalid image file"}), 400

        # Process image
        results = detector.process_image(image)
        
        # Clean up uploaded file
        try:
            os.remove(filepath)
        except Exception as e:
            logger.warning(f"Could not remove uploaded file: {str(e)}")

        # Add system status to results
        status = detector.get_status()
        
        return jsonify({
            "results": results,
            "system_status": {
                "ocr_available": status["ocr_available"],
                "total_detections": len(results)
            }
        })

    except Exception as e:
        logger.error(f"Error analyzing image: {str(e)}")
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500


@app.route("/analyze_video", methods=["POST"])
def analyze_video():
    """Analyze uploaded video, detect license plates frame-by-frame"""
    if detector is None:
        return jsonify({"error": "Detector not initialized"}), 500
        
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    try:
        # Unique filename
        video_id = str(uuid.uuid4())
        filename = secure_filename(file.filename)
        if not filename:
            return jsonify({"error": "Invalid filename"}), 400
            
        input_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{video_id}_{filename}")
        output_path = os.path.join(RESULTS_FOLDER, f"{video_id}.mp4")
        file.save(input_path)

        # Open video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            os.remove(input_path)  # Clean up invalid file
            return jsonify({"error": "Could not open video file"}), 400

        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Setup video writer
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_results = []
        frame_count = 0
        processed_count = 0

        logger.info(f"Processing video with {total_frames} frames")

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            # Process every 5th frame (speed optimization)
            if frame_count % 5 != 0:
                out.write(frame)
                continue

            processed_count += 1
            
            try:
                detections = detector.process_image(frame)

                # Draw detections on frame
                for det in detections:
                    x1, y1, x2, y2 = det["bbox"]
                    text = det["text"] if det["text"] and det["text"] != "N/A" else "DETECTED"
                    conf = f"{det['confidence']*100:.1f}%"

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw text background
                    label = f"{text} ({conf})"
                    (label_width, label_height), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(frame, (x1, y1 - label_height - 10), 
                                (x1 + label_width, y1), (0, 255, 0), -1)
                    
                    # Draw text
                    cv2.putText(frame, label, (x1, y1 - 5),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

                if detections:  # Only store frames with detections
                    frame_results.append({
                        "frame": frame_count,
                        "timestamp": frame_count / fps,
                        "detections": len(detections),
                        "plates": [{"text": det["text"], "confidence": det["confidence"]} 
                                 for det in detections]
                    })

            except Exception as e:
                logger.error(f"Error processing frame {frame_count}: {str(e)}")

            out.write(frame)

            # Log progress
            if processed_count % 50 == 0:
                logger.info(f"Processed {processed_count} frames, found {len(frame_results)} frames with detections")

        cap.release()
        out.release()

        # Clean up input file
        try:
            os.remove(input_path)
        except Exception as e:
            logger.warning(f"Could not remove input video: {str(e)}")

        # Get system status
        status = detector.get_status()

        logger.info(f"Video processing complete. Total detections in {len(frame_results)} frames")

        return jsonify({
            "video_url": url_for("get_result", filename=f"{video_id}.mp4"),
            "frames": frame_results,
            "summary": {
                "total_frames": total_frames,
                "processed_frames": processed_count,
                "frames_with_detections": len(frame_results),
                "total_detections": sum(frame["detections"] for frame in frame_results)
            },
            "system_status": {
                "ocr_available": status["ocr_available"]
            }
        })

    except Exception as e:
        logger.error(f"Error processing video: {str(e)}")
        # Clean up files on error
        for path in [input_path, output_path]:
            try:
                if 'path' in locals() and os.path.exists(path):
                    os.remove(path)
            except:
                pass
        return jsonify({"error": f"Video processing failed: {str(e)}"}), 500


@app.route("/results/<filename>")
def get_result(filename):
    """Serve processed result video"""
    try:
        return send_from_directory(RESULTS_FOLDER, filename)
    except Exception as e:
        logger.error(f"Error serving result file {filename}: {str(e)}")
        return jsonify({"error": "File not found"}), 404


@app.errorhandler(413)
def too_large(e):
    return jsonify({"error": "File too large"}), 413


@app.errorhandler(500)
def internal_error(e):
    logger.error(f"Internal server error: {str(e)}")
    return jsonify({"error": "Internal server error"}), 500


# -------------------
# Run
# -------------------
if __name__ == "__main__":
    # Print system status on startup
    if detector:
        status = detector.get_status()
        print("\n" + "="*50)
        print("LICENSE PLATE DETECTOR STATUS")
        print("="*50)
        print(f"Model loaded: {'✓' if status['model_loaded'] else '✗'}")
        print(f"OCR available: {'✓' if status['ocr_available'] else '✗'}")
        print(f"Tesseract working: {'✓' if status['tesseract_working'] else '✗'}")
        
        if not status['ocr_available']:
            print("\nTo enable OCR functionality, install Tesseract:")
            print("- Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki")
            print("- macOS: brew install tesseract")
            print("- Ubuntu/Debian: sudo apt-get install tesseract-ocr")
            print("- CentOS/RHEL: sudo yum install tesseract")
        print("="*50 + "\n")
    
    app.run(debug=True, host="0.0.0.0", port=5000)
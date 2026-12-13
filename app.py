
import os
import io
import threading
import logging

# Limit CPU threads
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# Persistent model directory (Railway Volume can mount at /data)
MODEL_HOME = os.environ.get("U2NET_HOME", "/data/.u2net")
os.makedirs(MODEL_HOME, exist_ok=True)
os.environ["U2NET_HOME"] = MODEL_HOME

from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
from PIL import Image, UnidentifiedImageError
from rembg import remove, new_session

app = Flask(__name__)
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RB-BG-RMV")

_session = None
_session_lock = threading.Lock()
_processing_lock = threading.Lock()

ALLOWED_FORMATS = {"PNG", "JPEG", "WEBP"}


def get_session():
    global _session

    if _session is None:
        with _session_lock:
            if _session is None:
                logger.info("Loading U2NET model...")

                _session = new_session(
                    "u2net",
                    providers=["CPUExecutionProvider"]
                )

                logger.info("U2NET model loaded successfully")

    return _session


@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "success": True,
        "service": "RB BG RMV",
        "brand": "RB Developments",
        "engine": "U2NET",
        "status": "online",
        "endpoints": ["/api/health", "/api/remove"]
    })


@app.route("/health", methods=["GET"])
@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "ok": True,
        "service": "RB BG RMV",
        "status": "running"
    })


@app.route("/remove", methods=["POST"])
@app.route("/api/remove", methods=["POST"])
def remove_background():

    if "image" not in request.files:
        return jsonify({
            "success": False,
            "error": "Upload an image using the 'image' field."
        }), 400

    file = request.files["image"]

    if not file or not file.filename:
        return jsonify({
            "success": False,
            "error": "No image selected."
        }), 400

    image_data = file.read()

    if not image_data:
        return jsonify({
            "success": False,
            "error": "Empty image."
        }), 400

    if len(image_data) > 10 * 1024 * 1024:
        return jsonify({
            "success": False,
            "error": "Maximum image size is 10 MB."
        }), 413

    try:
        image = Image.open(io.BytesIO(image_data))

        if image.format not in ALLOWED_FORMATS:
            return jsonify({
                "success": False,
                "error": "Only JPG, PNG and WEBP are supported."
            }), 400

        image.load()
        image = image.convert("RGBA")

    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({
            "success": False,
            "error": "Invalid or corrupted image."
        }), 400

    # Prevent simultaneous heavy AI processing
    if not _processing_lock.acquire(blocking=False):
        return jsonify({
            "success": False,
            "error": "Server is busy. Please try again shortly."
        }), 429

    try:
        logger.info(
            "Processing image: %s (%s bytes)",
            file.filename,
            len(image_data)
        )

        session = get_session()

        result = remove(
            image,
            session=session
        )

        output = io.BytesIO()
        result.convert("RGBA").save(
            output,
            format="PNG",
            optimize=True
        )
        output.seek(0)

        logger.info("Background removal completed")

        return send_file(
            output,
            mimetype="image/png",
            as_attachment=False,
            download_name="rb-bg-rmv.png"
        )

    except Exception as error:
        logger.exception("Background removal failed")

        return jsonify({
            "success": False,
            "error": "AI processing failed.",
            "details": str(error)
        }), 500

    finally:
        _processing_lock.release()


@app.errorhandler(413)
def too_large(error):
    return jsonify({
        "success": False,
        "error": "Image exceeds the 10 MB limit."
    }), 413


@app.errorhandler(404)
def not_found(error):
    return jsonify({
        "success": False,
        "error": "Endpoint not found."
    }), 404


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(host="0.0.0.0", port=port)

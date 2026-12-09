
import uuid

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS

from config import (
    UPLOAD_DIR,
    MAX_CONTENT_LENGTH,
    allowed_file
)

from inference import predictor
from database import (
    initialize_database,
    save_prediction,
    get_predictions
)


app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

CORS(app)

initialize_database()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/health", methods=["GET"])
def health():

    return jsonify({
        "status": "running",
        "model_loaded": predictor.model is not None
    })


@app.route("/api/predict", methods=["POST"])
def predict():

    if "file" not in request.files:
        return jsonify({
            "error": "No file uploaded."
        }), 400

    file = request.files["file"]

    if not file.filename:
        return jsonify({
            "error": "Please select a file."
        }), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": "Unsupported file format."
        }), 400

    extension = file.filename.rsplit(".", 1)[1].lower()

    media_type = (
        "video"
        if extension in {"mp4", "avi", "mov"}
        else "image"
    )

    filename = f"{uuid.uuid4().hex}.{extension}"
    file_path = UPLOAD_DIR / filename

    try:

        file.save(str(file_path))

        if media_type == "image":
            result = predictor.predict_image(file_path)
        else:
            result = predictor.predict_video(file_path)

        save_prediction(
            filename,
            media_type,
            result["disease"],
            result["confidence"]
        )

        return jsonify({
            "success": True,
            **result
        })

    except FileNotFoundError as error:

        return jsonify({
            "error": str(error)
        }), 503

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400

    finally:

        if file_path.exists():
            file_path.unlink()


@app.route("/api/history", methods=["GET"])
def history():

    return jsonify({
        "success": True,
        "records": get_predictions()
    })


if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )


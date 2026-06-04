import os
import uuid
from flask import Flask, request, render_template, send_from_directory, jsonify
from processor import process_video

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "uploads")
app.config["OUTPUT_FOLDER"] = os.path.join(os.path.dirname(__file__), "output")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024  # 500MB

os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)
os.makedirs(app.config["OUTPUT_FOLDER"], exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No video file"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    ext = os.path.splitext(file.filename)[1]
    filename = f"{uuid.uuid4().hex}{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    settings = {
        "optical_flow": request.form.get("optical_flow", "true") == "true",
        "edge_detection": request.form.get("edge_detection", "true") == "true",
        "point_tracking": request.form.get("point_tracking", "true") == "true",
        "motion_grid": request.form.get("motion_grid", "true") == "true",
        "contour_detection": request.form.get("contour_detection", "true") == "true",
        "dark_mode": request.form.get("dark_mode", "true") == "true",
        "overlay_opacity": float(request.form.get("overlay_opacity", "0.35")),
    }

    try:
        out_name = process_video(filepath, app.config["OUTPUT_FOLDER"], settings)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.remove(filepath)

    return jsonify({"filename": out_name})


@app.route("/output/<filename>")
def serve_output(filename):
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename)


@app.route("/download/<filename>")
def download(filename):
    return send_from_directory(app.config["OUTPUT_FOLDER"], filename, as_attachment=True)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5555, debug=True)

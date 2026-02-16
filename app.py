from flask import Flask, render_template, Response, request, redirect, url_for, send_from_directory
import cv2
import os
from ultralytics import YOLO

app = Flask(__name__)

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Load YOLO model
model = YOLO("best.pt")

camera = None
webcam_active = False


# --------------- WEBCAM STREAM ---------------
def generate_frames():
    global camera, webcam_active

    while webcam_active:
        success, frame = camera.read()
        if not success:
            break

        frame = cv2.resize(frame, (640, 480))

        results = model(frame)
        annotated_frame = results[0].plot()

        ret, buffer = cv2.imencode('.jpg', annotated_frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# --------------- VIDEO PROCESSING ---------------
def process_video(video_path):
    cap = cv2.VideoCapture(video_path)

    output_path = os.path.join(app.config["UPLOAD_FOLDER"], "output.mp4")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, 20.0, (640, 480))

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.resize(frame, (640, 480))

        results = model(frame)
        annotated_frame = results[0].plot()

        out.write(annotated_frame)

    cap.release()
    out.release()

    return "output.mp4"


# --------------- ROUTES ---------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/start_webcam")
def start_webcam():
    global camera, webcam_active

    if not webcam_active:
        camera = cv2.VideoCapture(0)
        webcam_active = True

    return redirect(url_for("webcam"))


@app.route("/stop_webcam")
def stop_webcam():
    global camera, webcam_active

    webcam_active = False

    if camera is not None:
        camera.release()
        camera = None

    return redirect(url_for("index"))


@app.route("/webcam")
def webcam():
    return render_template("webcam.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return redirect(url_for("index"))

    file = request.files["video"]

    if file.filename == "":
        return redirect(url_for("index"))

    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    output_filename = process_video(filepath)

    return render_template(
        "index.html",
        processed_video=url_for("uploaded_file", filename=output_filename)
    )


@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# --------------- MAIN ---------------
if __name__ == "__main__":
    app.run(debug=True)

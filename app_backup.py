"""
ROADVISION AI - Flask backend
YOLOv8 pothole detection with live camera, image/video upload,
processed-result streaming, downloads, session statistics,
and permanent SQLite detection history.
"""

import atexit
import logging
import mimetypes
import os
import sqlite3
import threading
import time
import uuid
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, request, send_file
from flask_cors import CORS
from ultralytics import YOLO
from werkzeug.utils import secure_filename

from utils import draw_box, ensure_dir

# ---------------- APP CONFIGURATION ----------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
DATABASE_PATH = os.path.join(BASE_DIR, "history.db")

CUSTOM_MODEL = os.path.join(BASE_DIR, "best_pothole.pt")

MODEL_PATH = os.environ.get(
    "ROADVISION_MODEL",
    CUSTOM_MODEL if os.path.exists(CUSTOM_MODEL) else "yolov8n.pt"
)

ALLOWED_EXTENSIONS = {
    "png", "jpg", "jpeg",
    "mp4", "avi", "mov", "mkv", "webm"
}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ROADVISION_AI")

ensure_dir(UPLOAD_FOLDER)
ensure_dir(OUTPUT_FOLDER)


# ---------------- SQLITE DATABASE ----------------

def get_db_connection():
    """Create a new SQLite connection."""
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_database():
    """Create the detection history table if it does not exist."""

    connection = get_db_connection()

    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS detection_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT UNIQUE NOT NULL,
                original_filename TEXT NOT NULL,
                filename TEXT NOT NULL,
                media_type TEXT NOT NULL,
                detections INTEGER NOT NULL DEFAULT 0,
                road_condition TEXT NOT NULL,
                frames_processed INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)

        connection.commit()

        logger.info("SQLite detection history database is ready.")

    finally:
        connection.close()


def save_history_record(
    job_id,
    original_filename,
    output_filename,
    media_type,
    detections,
    road_condition,
    frames_processed=0
):
    """Save a successfully completed detection to SQLite."""

    connection = get_db_connection()

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    try:
        cursor = connection.execute("""
            INSERT INTO detection_history (
                job_id,
                original_filename,
                filename,
                media_type,
                detections,
                road_condition,
                frames_processed,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            job_id,
            original_filename,
            output_filename,
            media_type,
            int(detections),
            road_condition,
            int(frames_processed),
            created_at
        ))

        connection.commit()

        return {
            "history_id": cursor.lastrowid,
            "created_at": created_at
        }

    finally:
        connection.close()


# Initialize database when the application starts.
init_database()


# ---------------- SHARED VARIABLES ----------------

model = None
model_lock = threading.Lock()

camera = None
camera_lock = threading.Lock()

camera_thread = None
camera_running = False

latest_camera_frame = None
latest_camera_lock = threading.Lock()

detection_active = False
confidence_threshold = 0.5

current_fps = 0.0
total_detections = 0

camera_status = "Camera has not been initialized."

upload_jobs = {}
jobs_lock = threading.Lock()

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_TARGET_FPS = 20
INFERENCE_INTERVAL = 0.12


# ---------------- HELPER FUNCTIONS ----------------

def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_model():
    global model

    if model is None:
        with model_lock:
            if model is None:
                logger.info("Loading YOLO model: %s", MODEL_PATH)
                model = YOLO(MODEL_PATH)

    return model


def assess_road(pothole_count):
    if pothole_count == 0:
        return "GOOD"

    if pothole_count <= 2:
        return "MODERATE"

    return "POOR"


def process_frame(frame, conf=None):
    current_model = get_model()

    threshold = (
        confidence_threshold
        if conf is None
        else float(conf)
    )

    output = frame.copy()

    with model_lock:
        results = current_model(
            output,
            conf=threshold,
            verbose=False
        )

    count = 0

    if results and results[0].boxes is not None:

        result = results[0]
        names = current_model.names

        for box in result.boxes:

            cls_id = int(box.cls[0].item())

            if isinstance(names, dict):
                label = names.get(cls_id, str(cls_id))
            else:
                label = names[cls_id]

            label_text = str(label).lower()

            if "pothole" not in label_text:
                continue

            xyxy = box.xyxy[0].tolist()
            score = float(box.conf[0].item())

            output = draw_box(
                output,
                xyxy,
                str(label),
                float(score)
            )

            count += 1

    return output, count


def camera_placeholder(message="Waiting for camera..."):

    frame = np.zeros(
        (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
        dtype="uint8"
    )

    cv2.putText(
        frame,
        "ROADVISION AI",
        (35, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        message[:45],
        (35, 245),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (150, 180, 220),
        1
    )

    return frame


# ---------------- CAMERA INITIALIZATION ----------------

def initialize_camera():

    global camera, camera_status

    with camera_lock:

        if camera is not None and camera.isOpened():
            return True

        backends = []

        if os.name == "nt":
            backends.append(cv2.CAP_DSHOW)

        backends.append(cv2.CAP_ANY)

        for index in (0, 1, 2):

            for backend in backends:

                cap = cv2.VideoCapture(index, backend)

                if not cap.isOpened():
                    cap.release()
                    continue

                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
                cap.set(cv2.CAP_PROP_FPS, CAMERA_TARGET_FPS)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok = False

                for _ in range(8):

                    ok, frame = cap.read()

                    if ok and frame is not None:
                        break

                    time.sleep(0.08)

                if ok:

                    camera = cap

                    camera_status = "Camera connected."

                    logger.info(
                        "Camera opened at index %s (%sx%s)",
                        index,
                        int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                        int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    )

                    return True

                cap.release()

        camera_status = (
            "Camera not found. Check that it is connected "
            "and not in use."
        )

        logger.warning(camera_status)

        return False


# ---------------- CAMERA CAPTURE THREAD ----------------

def camera_capture_loop():

    global camera_running
    global latest_camera_frame
    global current_fps
    global total_detections

    last_inference = 0.0
    last_fps_time = time.time()

    frame_counter = 0
    cached_annotated = None

    while camera_running:

        cap = camera

        if cap is None or not cap.isOpened():
            time.sleep(0.2)
            continue

        ok, frame = cap.read()

        if not ok or frame is None:
            time.sleep(0.03)
            continue

        if frame.shape[1] > CAMERA_WIDTH:

            frame = cv2.resize(
                frame,
                (CAMERA_WIDTH, CAMERA_HEIGHT),
                interpolation=cv2.INTER_AREA
            )

        now = time.time()

        if (
            detection_active
            and now - last_inference >= INFERENCE_INTERVAL
        ):

            try:

                cached_annotated, count = process_frame(frame)

                total_detections += count

                last_inference = now

            except Exception:

                logger.exception("Live inference failed")

                cached_annotated = frame.copy()

        elif not detection_active:

            cached_annotated = frame.copy()

        display_frame = (
            cached_annotated
            if cached_annotated is not None
            else frame.copy()
        )

        frame_counter += 1

        elapsed = now - last_fps_time

        if elapsed >= 1.0:

            current_fps = round(
                frame_counter / elapsed,
                1
            )

            frame_counter = 0
            last_fps_time = now

        with latest_camera_lock:
            latest_camera_frame = display_frame

    logger.info("Camera capture loop stopped.")


def start_camera_thread():

    global camera_thread
    global camera_running

    if not initialize_camera():
        return False

    if camera_thread is None or not camera_thread.is_alive():

        camera_running = True

        camera_thread = threading.Thread(
            target=camera_capture_loop,
            daemon=True
        )

        camera_thread.start()

    return True


def stop_camera_thread():

    global camera_running
    global camera
    global camera_thread

    camera_running = False

    if camera_thread and camera_thread.is_alive():
        camera_thread.join(timeout=2.0)

    with camera_lock:

        if camera is not None:
            camera.release()
            camera = None

    camera_thread = None


# ---------------- LIVE VIDEO STREAM ----------------

def gen_frames():

    while True:

        with latest_camera_lock:

            frame = (
                latest_camera_frame.copy()
                if latest_camera_frame is not None
                else None
            )

        if frame is None:
            frame = camera_placeholder(camera_status)

        ok, buffer = cv2.imencode(
            ".jpg",
            frame,
            [
                int(cv2.IMWRITE_JPEG_QUALITY),
                85
            ]
        )

        if ok:

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Cache-Control: no-cache\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )

        time.sleep(1.0 / CAMERA_TARGET_FPS)


# ---------------- JOB MANAGEMENT ----------------

def set_job(job_id, **values):

    with jobs_lock:

        if job_id in upload_jobs:
            upload_jobs[job_id].update(values)


# ---------------- IMAGE PROCESSING ----------------

def process_image_job(job_id, filepath, original_name):

    try:

        image = cv2.imread(filepath)

        if image is None:
            raise ValueError(
                "The uploaded image could not be opened."
            )

        annotated, count = process_frame(image)

        output_name = (
            "processed_" + uuid.uuid4().hex + ".jpg"
        )

        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_name
        )

        if not cv2.imwrite(output_path, annotated):
            raise RuntimeError(
                "Could not save the processed image."
            )

        condition = assess_road(count)

        # Save the completed detection to permanent history.
        history_info = save_history_record(
            job_id=job_id,
            original_filename=original_name,
            output_filename=output_name,
            media_type="image",
            detections=count,
            road_condition=condition,
            frames_processed=0
        )

        set_job(
            job_id,
            status="completed",
            original_filename=original_name,
            media_type="image",
            filename=output_name,
            image_url=f"/processed/{output_name}",
            download_url=f"/download/{output_name}",
            pothole_count=count,
            detections=count,
            road_condition=condition,
            history_id=history_info["history_id"],
            created_at=history_info["created_at"],
            progress=100
        )

    except Exception as exc:

        logger.exception("Image processing failed")

        set_job(
            job_id,
            status="failed",
            error=str(exc),
            progress=100
        )


# ---------------- VIDEO PROCESSING ----------------

def process_video_job(job_id, filepath, original_name):

    cap = None
    writer = None

    try:

        cap = cv2.VideoCapture(filepath)

        if not cap.isOpened():
            raise ValueError(
                "The uploaded video could not be opened."
            )

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps or fps < 1 or fps > 120:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if width <= 0 or height <= 0:
            raise ValueError(
                "Could not read the video dimensions."
            )

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Preserve the existing VP80 WebM output.
        output_name = (
            "processed_" + uuid.uuid4().hex + ".webm"
        )

        output_path = os.path.join(
            OUTPUT_FOLDER,
            output_name
        )

        fourcc = cv2.VideoWriter_fourcc(*"VP80")

        writer = cv2.VideoWriter(
            output_path,
            fourcc,
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError(
                "Could not create the processed WebM video. "
                "Check VP8 codec availability."
            )

        frame_count = 0
        detection_count = 0

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            annotated, count = process_frame(frame)

            writer.write(annotated)

            frame_count += 1
            detection_count += count

            if total_frames > 0:

                progress = min(
                    99,
                    int(frame_count * 100 / total_frames)
                )

            else:
                progress = 0

            set_job(
                job_id,
                progress=progress,
                frames_processed=frame_count
            )

        writer.release()
        writer = None

        cap.release()
        cap = None

        if (
            frame_count == 0
            or not os.path.isfile(output_path)
            or os.path.getsize(output_path) == 0
        ):

            raise RuntimeError(
                "No frames were processed. The output video is empty."
            )

        condition = assess_road(detection_count)

        # Save the completed video detection to permanent history.
        history_info = save_history_record(
            job_id=job_id,
            original_filename=original_name,
            output_filename=output_name,
            media_type="video",
            detections=detection_count,
            road_condition=condition,
            frames_processed=frame_count
        )

        set_job(
            job_id,
            status="completed",
            original_filename=original_name,
            media_type="video",
            filename=output_name,
            video_url=f"/stream/{output_name}",
            download_url=f"/download/{output_name}",
            frames_processed=frame_count,
            detections=detection_count,
            pothole_count=detection_count,
            road_condition=condition,
            history_id=history_info["history_id"],
            created_at=history_info["created_at"],
            progress=100
        )

    except Exception as exc:

        logger.exception("Video processing failed")

        set_job(
            job_id,
            status="failed",
            error=str(exc),
            progress=100
        )

    finally:

        if writer is not None:
            writer.release()

        if cap is not None:
            cap.release()


# ---------------- MAIN PAGE ----------------

@app.route("/")
def index():
    return render_template("dashboard.html", page="overview")

@app.route("/live")
def live_page():
    return render_template("live_detection.html")

@app.context_processor
def page_content():
    return {"titles": {"image":"Image Detection","video":"Video Detection","history":"Detection History","analytics":"Analytics","maintenance":"Maintenance Management","reports":"Reports","admin":"Administration","settings":"Settings","login":"Sign in","register":"Create account"}, "descriptions": {"image":"Upload a road image in the detection workspace to run your trained pothole model.","video":"Process road footage and review annotated WebM output.","history":"Permanent records are stored in your included SQLite history.db. Existing records are preserved.","analytics":"Review detection totals and road-condition summaries from saved records.","maintenance":"Maintenance workflow preview. Repair status tracking is not yet connected in this build.","reports":"Detection history is available as the source for reporting. PDF/CSV export is not yet implemented in this build.","admin":"Local prototype administration page. Account roles and user management are not enabled in this build.","settings":"Adjust detection confidence from the live detection workspace.","login":"Authentication is not enabled in this build. The application currently runs locally.","register":"User registration is not enabled in this build."}, "links": {"image":("/live","Open detection workspace"),"video":("/live","Open video processing"),"history":("/history","View detection API"),"analytics":("/history","Load detection records"),"maintenance":("/history","View source records"),"reports":("/history","View detection records"),"admin":("/","Return to overview"),"settings":("/live","Open detection settings"),"login":("/","Continue to overview"),"register":("/","Continue to overview")}}

@app.route("/<page>")
def content_page(page):
    allowed = {"image", "video", "history", "analytics", "maintenance", "reports", "admin", "settings", "login", "register"}
    if page not in allowed:
        return ("Page not found", 404)
    return render_template("page.html", page=page)


# ---------------- CAMERA ROUTES ----------------

@app.route("/video_feed")
def video_feed():

    if camera is None or not camera.isOpened():
        start_camera_thread()

    response = Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

    response.headers["Cache-Control"] = (
        "no-store, no-cache, must-revalidate, max-age=0"
    )

    response.headers["Pragma"] = "no-cache"

    return response


@app.route("/start", methods=["POST"])
def start_detection():

    global detection_active

    if not start_camera_thread():

        return jsonify({
            "message": camera_status,
            "error": camera_status
        }), 503

    detection_active = True

    return jsonify({
        "message": "Live pothole detection started."
    })


@app.route("/stop", methods=["POST"])
def stop_detection():

    global detection_active

    detection_active = False

    return jsonify({
        "message": (
            "Live pothole detection stopped. "
            "Camera feed remains visible."
        )
    })


@app.route("/reset_stats", methods=["POST"])
def reset_stats():

    global total_detections

    total_detections = 0

    return jsonify({
        "message": "Live detection statistics reset."
    })


# ---------------- CONFIDENCE ROUTE ----------------

@app.route("/set_confidence", methods=["POST"])
def set_confidence():

    global confidence_threshold

    data = request.get_json(silent=True) or {}

    try:

        value = float(
            data.get("confidence", 0.5)
        )

    except (TypeError, ValueError):

        return jsonify({
            "error": "Confidence must be a number."
        }), 400

    if value > 1:
        value /= 100.0

    confidence_threshold = max(
        0.10,
        min(0.90, value)
    )

    return jsonify({
        "message": (
            "Confidence threshold set to "
            f"{round(confidence_threshold * 100)}%."
        ),
        "confidence_threshold": confidence_threshold
    })


# ---------------- LIVE STATISTICS ----------------

@app.route("/get_stats")
def get_stats():

    return jsonify({

        "fps": current_fps,

        "current_fps": current_fps,

        "confidence_threshold": confidence_threshold,

        "total_detections": total_detections,

        "camera_status": camera_status

    })


# ---------------- PERMANENT DETECTION HISTORY ----------------

@app.route("/history")
def get_detection_history():

    try:

        connection = get_db_connection()

        try:

            rows = connection.execute("""
                SELECT
                    id,
                    job_id,
                    original_filename,
                    filename,
                    media_type,
                    detections,
                    road_condition,
                    frames_processed,
                    created_at
                FROM detection_history
                ORDER BY id DESC
                LIMIT 100
            """).fetchall()

            records = [
                dict(row)
                for row in rows
            ]

        finally:
            connection.close()

        return jsonify({
            "success": True,
            "total": len(records),
            "history": records
        })

    except Exception:

        logger.exception("Could not retrieve detection history")

        return jsonify({
            "success": False,
            "error": "Could not retrieve detection history."
        }), 500


# ---------------- UPLOAD ROUTE ----------------

@app.route("/upload", methods=["POST"])
def upload_file():

    if "file" not in request.files:

        return jsonify({
            "error": "No file was selected."
        }), 400

    file = request.files["file"]

    if not file or not file.filename:

        return jsonify({
            "error": "No file was selected."
        }), 400

    if not allowed_file(file.filename):

        return jsonify({
            "error": "Unsupported file type."
        }), 400

    try:
        get_model()

    except Exception as exc:

        logger.exception("Model loading failed")

        return jsonify({
            "error": f"Could not load YOLO model: {exc}"
        }), 500

    original_name = secure_filename(file.filename)

    extension = original_name.rsplit(".", 1)[1].lower()

    saved_name = (
        uuid.uuid4().hex + "." + extension
    )

    filepath = os.path.join(
        UPLOAD_FOLDER,
        saved_name
    )

    file.save(filepath)

    job_id = uuid.uuid4().hex

    media_type = (
        "image"
        if extension in {"png", "jpg", "jpeg"}
        else "video"
    )

    with jobs_lock:

        upload_jobs[job_id] = {
            "status": "processing",
            "progress": 0,
            "filename": original_name,
            "original_filename": original_name,
            "media_type": media_type
        }

    if media_type == "image":

        worker = threading.Thread(
            target=process_image_job,
            args=(job_id, filepath, original_name),
            daemon=True
        )

    else:

        worker = threading.Thread(
            target=process_video_job,
            args=(job_id, filepath, original_name),
            daemon=True
        )

    worker.start()

    return jsonify({
        "job_id": job_id,
        "status": "processing"
    }), 202


# ---------------- UPLOAD STATUS ----------------

@app.route("/upload_status/<job_id>")
def upload_status(job_id):

    with jobs_lock:

        job = upload_jobs.get(job_id)

        if job is None:

            return jsonify({
                "error": "Processing job not found."
            }), 404

        return jsonify(dict(job))


# ---------------- DOWNLOAD ROUTE ----------------

@app.route("/download/<path:filename>")
def download_file(filename):

    safe_name = secure_filename(filename)

    filepath = os.path.join(
        OUTPUT_FOLDER,
        safe_name
    )

    if not os.path.isfile(filepath):

        return jsonify({
            "error": "File not found."
        }), 404

    mime_type = (
        mimetypes.guess_type(filepath)[0]
        or "application/octet-stream"
    )

    return send_file(
        filepath,
        mimetype=mime_type,
        as_attachment=True,
        download_name=safe_name,
        conditional=True
    )


# ---------------- VIDEO STREAM ROUTE ----------------

@app.route("/stream/<path:filename>")
def stream_file(filename):

    safe_name = secure_filename(filename)

    filepath = os.path.join(
        OUTPUT_FOLDER,
        safe_name
    )

    if not os.path.isfile(filepath):

        return jsonify({
            "error": "Processed video not found."
        }), 404

    response = send_file(
        filepath,
        mimetype="video/webm",
        as_attachment=False,
        download_name=safe_name,
        conditional=True
    )

    response.headers["Accept-Ranges"] = "bytes"
    response.headers["Cache-Control"] = "no-cache"

    return response


# ---------------- PROCESSED IMAGE ROUTE ----------------

@app.route("/processed/<path:filename>")
def processed_image(filename):

    safe_name = secure_filename(filename)

    filepath = os.path.join(
        OUTPUT_FOLDER,
        safe_name
    )

    if not os.path.isfile(filepath):

        return jsonify({
            "error": "Processed image not found."
        }), 404

    return send_file(
        filepath,
        mimetype="image/jpeg",
        as_attachment=False
    )


# ---------------- ERROR HANDLING ----------------

@app.errorhandler(413)
def too_large(_error):

    return jsonify({
        "error": (
            "File is too large. "
            "Maximum upload size is 500 MB."
        )
    }), 413


# ---------------- CLEANUP ----------------

@atexit.register
def cleanup():
    stop_camera_thread()


# ---------------- RUN APPLICATION ----------------

if __name__ == "__main__":

    try:
        get_model()

    except Exception:
        logger.exception(
            "YOLO model could not be loaded at startup."
        )

    start_camera_thread()

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )
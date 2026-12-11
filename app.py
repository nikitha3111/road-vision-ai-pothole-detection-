"""
ROADVISION AI - Flask Backend
YOLOv8 pothole detection, live camera, image/video processing,
authentication, permanent detection history, road map and repairs.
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
from functools import wraps

import cv2
import numpy as np
from flask import (
    Flask, Response, jsonify, render_template, request,
    send_file, session, redirect, url_for, flash
)
from flask_cors import CORS
from ultralytics import YOLO
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash

from utils import draw_box, ensure_dir


# ============================================================
# CONFIGURATION
# ============================================================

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
app.secret_key = os.environ.get(
    "ROADVISION_SECRET_KEY",
    "local-demo-change-this-secret-before-deployment"
)

app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

CORS(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("ROADVISION_AI")

ensure_dir(UPLOAD_FOLDER)
ensure_dir(OUTPUT_FOLDER)


# ============================================================
# DATABASE
# ============================================================

def get_db_connection():
    connection = sqlite3.connect(DATABASE_PATH, timeout=10)
    connection.row_factory = sqlite3.Row
    return connection


def init_database():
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

        connection.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'User',
                is_active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )
        """)

        # New repair management table.
        connection.execute("""
            CREATE TABLE IF NOT EXISTS repair_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location TEXT NOT NULL,
                description TEXT,
                priority TEXT NOT NULL DEFAULT 'Medium',
                status TEXT NOT NULL DEFAULT 'Pending',
                latitude REAL,
                longitude REAL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)

        connection.commit()
        logger.info("ROADVISION AI database is ready.")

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
    connection = get_db_connection()

    created_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    try:
        cursor = connection.execute("""
            INSERT INTO detection_history (
                job_id, original_filename, filename,
                media_type, detections, road_condition,
                frames_processed, created_at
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


init_database()


# ============================================================
# SHARED VARIABLES
# ============================================================

model = None
model_lock = threading.Lock()

camera = None
camera_lock = threading.Lock()
camera_thread = None
camera_running = False

latest_camera_frame = None
latest_camera_lock = threading.Lock()

detection_active = False
night_mode_enabled = False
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


# ============================================================
# HELPER FUNCTIONS
# ============================================================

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


def enhance_night_frame(frame):
    """Improve visibility in low-light live frames before YOLO inference."""
    # CLAHE boosts local contrast on the luminance channel while preserving colour.
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    luminance, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    luminance = clahe.apply(luminance)
    enhanced = cv2.cvtColor(
        cv2.merge((luminance, a_channel, b_channel)),
        cv2.COLOR_LAB2BGR
    )
    # A gentle gamma lift brightens dark regions without aggressively washing out highlights.
    gamma = 0.85
    lookup = np.array([
        min(255, round(((value / 255.0) ** gamma) * 255))
        for value in range(256)
    ], dtype=np.uint8)
    return cv2.LUT(enhanced, lookup)


def process_frame(frame, conf=None):
    current_model = get_model()

    threshold = (
        confidence_threshold if conf is None else float(conf)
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

            if "pothole" not in str(label).lower():
                continue

            xyxy = box.xyxy[0].tolist()
            score = float(box.conf[0].item())

            output = draw_box(
                output, xyxy, str(label), score
            )

            count += 1

    return output, count


def camera_placeholder(message="Waiting for camera..."):
    frame = np.zeros(
        (CAMERA_HEIGHT, CAMERA_WIDTH, 3),
        dtype="uint8"
    )

    cv2.putText(
        frame, "ROADVISION AI", (35, 190),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
        (255, 255, 255), 2
    )

    cv2.putText(
        frame, message[:45], (35, 245),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (150, 180, 220), 1
    )

    return frame


def set_job(job_id, **values):
    with jobs_lock:
        if job_id in upload_jobs:
            upload_jobs[job_id].update(values)


# ============================================================
# CAMERA
# ============================================================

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
                    logger.info("Camera opened at index %s", index)
                    return True

                cap.release()

        camera_status = (
            "Camera not found. Check that it is connected "
            "and not in use."
        )

        logger.warning(camera_status)
        return False


def camera_capture_loop():
    global camera_running
    global latest_camera_frame
    global current_fps
    global total_detections


    last_inference = 0.0
    last_fps_time = time.time()
    frame_counter = 0
    cached_annotated = None
    cached_mode = None


    while camera_running:
        cap = camera

        if cap is None or not cap.isOpened():
            time.sleep(0.2)
            continue

        ok, raw_frame = cap.read()

        if not ok or raw_frame is None:
            time.sleep(0.03)
            continue

        if raw_frame.shape[1] > CAMERA_WIDTH or raw_frame.shape[0] > CAMERA_HEIGHT:
            raw_frame = cv2.resize(
                raw_frame,
                (CAMERA_WIDTH, CAMERA_HEIGHT),
                interpolation=cv2.INTER_AREA
            )


        now = time.time()
        night_enabled = night_mode_enabled
        detect_enabled = detection_active


        # Build the display/inference base on every captured frame so the
        # night-mode toggle takes effect immediately, even without detection.
        display_base = enhance_night_frame(raw_frame) if night_enabled else raw_frame.copy()

        # Invalidate cached detection frames whenever either mode changes.
        current_mode = (night_enabled, detect_enabled)
        if current_mode != cached_mode:
            cached_annotated = None
            cached_mode = current_mode
            last_inference = 0.0


        if detect_enabled and (now - last_inference >= INFERENCE_INTERVAL):
            try:
                cached_annotated, count = process_frame(display_base)
                total_detections += count
                last_inference = now
            except Exception:
                logger.exception("Live inference failed")
                cached_annotated = display_base.copy()
                last_inference = now


        # Use current enhanced image if detection is off; if on, overlay the
        # latest annotations but fall back to the current frame while inference
        # has not yet produced a fresh result.
        if detect_enabled and cached_annotated is not None:
            display_frame = cached_annotated.copy()
        else:
            display_frame = display_base.copy()


        frame_counter += 1
        elapsed = now - last_fps_time


        if elapsed >= 1.0:
            current_fps = round(frame_counter / elapsed, 1)
            frame_counter = 0
            last_fps_time = now


        with latest_camera_lock:
            latest_camera_frame = display_frame



    logger.info("Camera capture loop stopped.")

def start_camera_thread():
    global camera_thread, camera_running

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
    global camera_running, camera, camera_thread

    camera_running = False

    if camera_thread and camera_thread.is_alive():
        camera_thread.join(timeout=2.0)

    with camera_lock:
        if camera is not None:
            camera.release()
            camera = None

    camera_thread = None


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
            [int(cv2.IMWRITE_JPEG_QUALITY), 85]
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


# ============================================================
# IMAGE PROCESSING
# ============================================================

def process_image_job(job_id, filepath, original_name):
    try:
        image = cv2.imread(filepath)

        if image is None:
            raise ValueError("The uploaded image could not be opened.")

        annotated, count = process_frame(image)

        output_name = "processed_" + uuid.uuid4().hex + ".jpg"
        output_path = os.path.join(OUTPUT_FOLDER, output_name)

        if not cv2.imwrite(output_path, annotated):
            raise RuntimeError("Could not save the processed image.")

        condition = assess_road(count)

        history_info = save_history_record(
            job_id,
            original_name,
            output_name,
            "image",
            count,
            condition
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


# ============================================================
# VIDEO PROCESSING
# ============================================================

def process_video_job(job_id, filepath, original_name):
    cap = None
    writer = None

    try:
        cap = cv2.VideoCapture(filepath)

        if not cap.isOpened():
            raise ValueError("The uploaded video could not be opened.")

        fps = cap.get(cv2.CAP_PROP_FPS)

        if not fps or fps < 1 or fps > 120:
            fps = 25.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if width <= 0 or height <= 0:
            raise ValueError("Could not read video dimensions.")

        output_name = "processed_" + uuid.uuid4().hex + ".webm"
        output_path = os.path.join(OUTPUT_FOLDER, output_name)

        fourcc = cv2.VideoWriter_fourcc(*"VP80")

        writer = cv2.VideoWriter(
            output_path, fourcc, fps, (width, height)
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
                    99, int(frame_count * 100 / total_frames)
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

        history_info = save_history_record(
            job_id,
            original_name,
            output_name,
            "video",
            detection_count,
            condition,
            frame_count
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


# ============================================================
# AUTHENTICATION
# ============================================================

def get_current_user():
    user_id = session.get("user_id")

    if not user_id:
        return None

    connection = get_db_connection()

    try:
        row = connection.execute("""
            SELECT id, username, email, role, is_active, created_at
            FROM users WHERE id = ?
        """, (user_id,)).fetchone()

        if row is None or not row["is_active"]:
            session.clear()
            return None

        return dict(row)

    finally:
        connection.close()


def admin_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        user = get_current_user()

        if not user:
            return redirect(url_for("login"))

        if user["role"] != "Admin":
            return ("Administrator access required", 403)

        return fn(*args, **kwargs)

    return wrapped


@app.context_processor
def inject_user():
    return {"current_user": get_current_user()}


@app.before_request
def require_login():
    public_endpoints = {"login", "register", "static"}

    if request.endpoint in public_endpoints or request.endpoint is None:
        return None

    if not session.get("user_id"):
        if request.path.startswith("/api/") or request.is_json:
            return jsonify({
                "success": False,
                "error": "Please log in."
            }), 401

        return redirect(url_for("login"))


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        identity = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        connection = get_db_connection()

        try:
            user = connection.execute("""
                SELECT * FROM users
                WHERE username = ? OR email = ?
            """, (identity, identity)).fetchone()

        finally:
            connection.close()

        if (
            user
            and user["is_active"]
            and check_password_hash(user["password_hash"], password)
        ):
            session.clear()
            session["user_id"] = user["id"]
            return redirect(url_for("index"))

        flash("Invalid login details or inactive account.", "error")

    return render_template("page.html", page="login")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if len(username) < 3 or "@" not in email or len(password) < 8:
            flash(
                "Use a username of at least 3 characters, a valid email, "
                "and a password of at least 8 characters.",
                "error"
            )
            return render_template("page.html", page="register")

        connection = get_db_connection()

        try:
            count = connection.execute(
                "SELECT COUNT(*) FROM users"
            ).fetchone()[0]

            role = "Admin" if count == 0 else "User"

            connection.execute("""
                INSERT INTO users (
                    username, email, password_hash,
                    role, is_active, created_at
                )
                VALUES (?, ?, ?, ?, 1, ?)
            """, (
                username,
                email,
                generate_password_hash(password),
                role,
                datetime.now().astimezone().isoformat(timespec="seconds")
            ))

            connection.commit()
            flash("Account created. Please log in.", "success")
            return redirect(url_for("login"))

        except sqlite3.IntegrityError:
            flash(
                "That username or email is already registered.",
                "error"
            )

        finally:
            connection.close()

    return render_template("page.html", page="register")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ============================================================
# MAIN PAGES
# ============================================================

@app.route("/")
def index():
    return render_template("dashboard.html", page="overview")


@app.route("/live")
def live_page():
    return render_template("live_detection.html")


@app.route("/road-map")
def road_map_page():
    return render_template("road_map.html")


@app.route("/maintenance")
def repair_management_page():
    return render_template("repair_management.html")


@app.route("/<page>")
def content_page(page):
    allowed = {
        "image", "video", "history", "analytics",
        "reports", "admin", "settings"
    }

    if page not in allowed:
        return ("Page not found", 404)

    if page == "admin":
        user = get_current_user()

        if not user or user["role"] != "Admin":
            return ("Administrator access required", 403)

    return render_template("page.html", page=page)


# ============================================================
# ADMIN API
# ============================================================

@app.route("/api/admin/users", methods=["GET"])
@admin_required
def admin_users():
    connection = get_db_connection()

    try:
        rows = connection.execute("""
            SELECT id, username, email, role, is_active, created_at
            FROM users ORDER BY id
        """).fetchall()

        return jsonify({
            "success": True,
            "users": [dict(row) for row in rows]
        })

    finally:
        connection.close()


@app.route("/api/admin/users/<int:user_id>/status", methods=["POST"])
@admin_required
def admin_user_status(user_id):
    data = request.get_json(silent=True) or {}
    active = 1 if data.get("is_active") else 0

    connection = get_db_connection()

    try:
        cursor = connection.execute(
            "UPDATE users SET is_active = ? WHERE id = ?",
            (active, user_id)
        )

        connection.commit()

        return jsonify({"success": cursor.rowcount > 0})

    finally:
        connection.close()


@app.route("/api/admin/users/<int:user_id>/role", methods=["POST"])
@admin_required
def admin_user_role(user_id):
    data = request.get_json(silent=True) or {}
    role = data.get("role")

    if role not in {"Admin", "User"}:
        return jsonify({
            "success": False,
            "error": "Invalid role."
        }), 400

    if user_id == session.get("user_id") and role != "Admin":
        return jsonify({
            "success": False,
            "error": "You cannot remove your own administrator role."
        }), 400

    connection = get_db_connection()

    try:
        cursor = connection.execute(
            "UPDATE users SET role = ? WHERE id = ?",
            (role, user_id)
        )

        connection.commit()

        return jsonify({"success": cursor.rowcount > 0})

    finally:
        connection.close()


@app.route("/api/admin/users/<int:user_id>", methods=["DELETE"])
@admin_required
def admin_delete_user(user_id):
    if user_id == session.get("user_id"):
        return jsonify({
            "success": False,
            "error": "You cannot delete your own account here."
        }), 400

    connection = get_db_connection()

    try:
        cursor = connection.execute(
            "DELETE FROM users WHERE id = ?",
            (user_id,)
        )

        connection.commit()

        return jsonify({"success": cursor.rowcount > 0})

    finally:
        connection.close()


# ============================================================
# ROAD MAP API
# ============================================================

@app.route("/api/road-map", methods=["GET"])
def road_map_data():
    """
    Return repair locations with GPS coordinates.
    These are user-entered repair records, not automatically
    GPS-tagged YOLO detections.
    """

    connection = get_db_connection()

    try:
        rows = connection.execute("""
            SELECT id, location, description, priority, status,
                   latitude, longitude, created_at, updated_at
            FROM repair_records
            WHERE latitude IS NOT NULL
              AND longitude IS NOT NULL
            ORDER BY id DESC
        """).fetchall()

        return jsonify({
            "success": True,
            "locations": [dict(row) for row in rows]
        })

    finally:
        connection.close()


# ============================================================
# REPAIR MANAGEMENT API
# ============================================================

@app.route("/api/repairs", methods=["GET"])
def get_repairs():
    connection = get_db_connection()

    try:
        rows = connection.execute("""
            SELECT * FROM repair_records
            ORDER BY id DESC
        """).fetchall()

        return jsonify({
            "success": True,
            "repairs": [dict(row) for row in rows]
        })

    finally:
        connection.close()


@app.route("/api/repairs", methods=["POST"])
def create_repair():
    data = request.get_json(silent=True) or {}

    location = str(data.get("location", "")).strip()
    description = str(data.get("description", "")).strip()
    priority = str(data.get("priority", "Medium")).strip()

    latitude = data.get("latitude")
    longitude = data.get("longitude")

    if not location:
        return jsonify({
            "success": False,
            "error": "Location is required."
        }), 400

    if priority not in {"Low", "Medium", "High", "Critical"}:
        return jsonify({
            "success": False,
            "error": "Invalid priority."
        }), 400

    try:
        if latitude is not None:
            latitude = float(latitude)

            if not -90 <= latitude <= 90:
                raise ValueError()

        if longitude is not None:
            longitude = float(longitude)

            if not -180 <= longitude <= 180:
                raise ValueError()

    except (TypeError, ValueError):
        return jsonify({
            "success": False,
            "error": "Invalid GPS coordinates."
        }), 400

    now = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    connection = get_db_connection()

    try:
        cursor = connection.execute("""
            INSERT INTO repair_records (
                location, description, priority, status,
                latitude, longitude, created_at, updated_at
            )
            VALUES (?, ?, ?, 'Pending', ?, ?, ?, ?)
        """, (
            location,
            description,
            priority,
            latitude,
            longitude,
            now,
            now
        ))

        connection.commit()

        return jsonify({
            "success": True,
            "message": "Repair record created.",
            "repair_id": cursor.lastrowid
        }), 201

    finally:
        connection.close()


@app.route("/api/repairs/<int:repair_id>", methods=["PATCH"])
def update_repair(repair_id):
    data = request.get_json(silent=True) or {}

    status = data.get("status")
    priority = data.get("priority")

    allowed_statuses = {
        "Pending", "In Progress", "Completed"
    }

    allowed_priorities = {
        "Low", "Medium", "High", "Critical"
    }

    if status is None and priority is None:
        return jsonify({
            "success": False,
            "error": "Provide a status or priority to update."
        }), 400

    if status is not None and status not in allowed_statuses:
        return jsonify({
            "success": False,
            "error": "Invalid repair status."
        }), 400

    if priority is not None and priority not in allowed_priorities:
        return jsonify({
            "success": False,
            "error": "Invalid repair priority."
        }), 400

    connection = get_db_connection()

    try:
        existing = connection.execute(
            "SELECT id FROM repair_records WHERE id = ?",
            (repair_id,)
        ).fetchone()

        if existing is None:
            return jsonify({
                "success": False,
                "error": "Repair record not found."
            }), 404

        now = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )

        if status is not None:
            connection.execute("""
                UPDATE repair_records
                SET status = ?, updated_at = ?
                WHERE id = ?
            """, (status, now, repair_id))

        if priority is not None:
            connection.execute("""
                UPDATE repair_records
                SET priority = ?, updated_at = ?
                WHERE id = ?
            """, (priority, now, repair_id))

        connection.commit()

        return jsonify({
            "success": True,
            "message": "Repair record updated."
        })

    finally:
        connection.close()


@app.route("/api/repairs/<int:repair_id>", methods=["DELETE"])
def delete_repair(repair_id):
    connection = get_db_connection()

    try:
        cursor = connection.execute(
            "DELETE FROM repair_records WHERE id = ?",
            (repair_id,)
        )

        connection.commit()

        if cursor.rowcount == 0:
            return jsonify({
                "success": False,
                "error": "Repair record not found."
            }), 404

        return jsonify({
            "success": True,
            "message": "Repair record deleted."
        })

    finally:
        connection.close()


# ============================================================
# CAMERA ROUTES
# ============================================================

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


@app.route("/set_night_mode", methods=["POST"])
@app.route("/api/night-mode", methods=["POST"])
def set_night_mode():
    global night_mode_enabled

    data = request.get_json(silent=True) or {}
    enabled = data.get("enabled")

    if not isinstance(enabled, bool):
        return jsonify({
            "success": False,
            "error": "Night mode must be true or false."
        }), 400

    night_mode_enabled = enabled

    return jsonify({
        "success": True,
        "enabled": night_mode_enabled,
        "message": (
            "Night-time enhancement enabled."
            if enabled else "Night-time enhancement disabled."
        )
    }), 200


@app.route("/api/night-mode/status", methods=["GET"])
def night_mode_status():
    return jsonify({"success": True, "enabled": night_mode_enabled}), 200



# ============================================================
# CONFIDENCE AND LIVE STATISTICS
# ============================================================

@app.route("/set_confidence", methods=["POST"])
def set_confidence():
    global confidence_threshold

    data = request.get_json(silent=True) or {}

    try:
        value = float(data.get("confidence", 0.5))

    except (TypeError, ValueError):
        return jsonify({
            "error": "Confidence must be a number."
        }), 400

    if value > 1:
        value /= 100.0

    confidence_threshold = max(0.10, min(0.90, value))

    return jsonify({
        "message": (
            "Confidence threshold set to "
            f"{round(confidence_threshold * 100)}%."
        ),
        "confidence_threshold": confidence_threshold
    })


@app.route("/get_stats")
def get_stats():
    return jsonify({
        "fps": current_fps,
        "current_fps": current_fps,
        "confidence_threshold": confidence_threshold,
        "total_detections": total_detections,
        "night_mode_enabled": night_mode_enabled,
        "camera_status": camera_status
    })


# ============================================================
# PERMANENT DETECTION HISTORY
# ============================================================

@app.route("/api/history")
def get_detection_history():
    try:
        connection = get_db_connection()

        try:
            rows = connection.execute("""
                SELECT id, job_id, original_filename, filename,
                       media_type, detections, road_condition,
                       frames_processed, created_at
                FROM detection_history
                ORDER BY id DESC
                LIMIT 100
            """).fetchall()

            records = [dict(row) for row in rows]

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


# ============================================================
# FILE UPLOAD
# ============================================================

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

    saved_name = uuid.uuid4().hex + "." + extension
    filepath = os.path.join(UPLOAD_FOLDER, saved_name)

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


@app.route("/upload_status/<job_id>")
def upload_status(job_id):
    with jobs_lock:
        job = upload_jobs.get(job_id)

        if job is None:
            return jsonify({
                "error": "Processing job not found."
            }), 404

        return jsonify(dict(job))


# ============================================================
# DOWNLOAD AND PROCESSED FILES
# ============================================================

@app.route("/download/<path:filename>")
def download_file(filename):
    safe_name = secure_filename(filename)
    filepath = os.path.join(OUTPUT_FOLDER, safe_name)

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


@app.route("/stream/<path:filename>")
def stream_file(filename):
    safe_name = secure_filename(filename)
    filepath = os.path.join(OUTPUT_FOLDER, safe_name)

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


@app.route("/processed/<path:filename>")
def processed_image(filename):
    safe_name = secure_filename(filename)
    filepath = os.path.join(OUTPUT_FOLDER, safe_name)

    if not os.path.isfile(filepath):
        return jsonify({
            "error": "Processed image not found."
        }), 404

    return send_file(
        filepath,
        mimetype="image/jpeg",
        as_attachment=False
    )


# ============================================================
# ERROR HANDLING
# ============================================================

@app.errorhandler(413)
def too_large(_error):
    return jsonify({
        "error": (
            "File is too large. "
            "Maximum upload size is 500 MB."
        )
    }), 413


# ============================================================
# CLEANUP AND START
# ============================================================

@atexit.register
def cleanup():
    stop_camera_thread()


if __name__ == "__main__":
    try:
        get_model()

    except Exception:
        logger.exception(
            "YOLO model could not be loaded at startup."
        )

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False,
        threaded=True,
        use_reloader=False
    )


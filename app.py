import os
import json
import sqlite3
import datetime
import base64
import threading
import csv
import io
import numpy as np

from functools import wraps
from flask import (Flask, request, jsonify, render_template, redirect,
                   url_for, session, send_file)
from flask_cors import CORS
from werkzeug.security import generate_password_hash, check_password_hash
from google.oauth2 import id_token
from google.auth.transport import requests as google_requests

# ─── LAZY IMPORTS (chỉ load khi cần) ────────────────────────────────────────
# cv2, faiss, DeepFace, YOLO sẽ được import khi thực sự cần dùng
# Điều này giúp app khởi động nhanh hơn và dễ debug hơn

cv2 = None
faiss = None
DeepFace = None
model_yolo = None
_yolo_loaded = False

def _ensure_cv2():
    global cv2
    if cv2 is None:
        import cv2 as _cv2
        cv2 = _cv2
    return cv2

def _ensure_faiss():
    global faiss
    if faiss is None:
        import faiss as _faiss
        faiss = _faiss
    return faiss

def _ensure_deepface():
    global DeepFace
    if DeepFace is None:
        from deepface import DeepFace as _DF
        DeepFace = _DF
    return DeepFace

def _ensure_yolo():
    global model_yolo, _yolo_loaded
    if not _yolo_loaded:
        try:
            from ultralytics import YOLO
            # Thử nhiều đường dẫn
            possible_paths = [
                os.path.join(BASE_DIR, "yolov8n-face.pt"),
                os.path.join(os.getcwd(), "yolov8n-face.pt"),
                "yolov8n-face.pt",
            ]
            for yolo_path in possible_paths:
                print(f"[YOLO] Trying: {yolo_path} -> exists: {os.path.exists(yolo_path)}")
                if os.path.exists(yolo_path):
                    model_yolo = YOLO(yolo_path)
                    print(f"[YOLO] Loaded OK from {yolo_path}")
                    break
            else:
                print(f"[YOLO] NOT FOUND in any path!")
                model_yolo = None
        except ImportError:
            print("[YOLO] ultralytics not installed")
            model_yolo = None
        except Exception as e:
            print(f"[YOLO] Error: {e}")
            model_yolo = None
        _yolo_loaded = True
    return model_yolo


# ─── CONFIG ──────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "your_secret_key_here_change_in_production")
CORS(app)

BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DB_PATH          = os.path.join(BASE_DIR, "attendance.db")
FACE_DIR         = os.path.join(BASE_DIR, "face_images")
FAISS_INDEX_PATH = os.path.join(BASE_DIR, "faiss_index.bin")
FAISS_META_PATH  = os.path.join(BASE_DIR, "faiss_meta.json")
os.makedirs(FACE_DIR, exist_ok=True)
os.makedirs(os.path.join(BASE_DIR, "static", "images"), exist_ok=True)

EMBEDDING_DIM        = 512
SIMILARITY_THRESHOLD = 0.72
DETECTOR_BACKEND     = "mtcnn"

# Google OAuth config – thay YOUR_GOOGLE_CLIENT_ID bằng Client ID từ Google Cloud Console
GOOGLE_CLIENT_ID = os.environ.get(
    "GOOGLE_CLIENT_ID",
    "YOUR_GOOGLE_CLIENT_ID.apps.googleusercontent.com"
)

train_status = {"running": False, "progress": 0, "message": "Model chua duoc train."}
_recognition_busy = False

# ─── DATABASE ─────────────────────────────────────────────────────────────────

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    return conn

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            email TEXT DEFAULT '',
            google_id TEXT DEFAULT '',
            role TEXT NOT NULL DEFAULT 'user',
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS password_reset_tokens (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            token TEXT UNIQUE NOT NULL,
            expires_at TEXT NOT NULL,
            used INTEGER DEFAULT 0,
            created_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            student_code TEXT UNIQUE,
            class_name TEXT DEFAULT '',
            email TEXT DEFAULT '',
            phone TEXT DEFAULT '',
            face_image_path TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS courses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            course_code TEXT UNIQUE NOT NULL,
            course_name TEXT NOT NULL,
            teacher_id INTEGER,
            total_sessions INTEGER DEFAULT 15,
            semester TEXT DEFAULT '',
            created_at TEXT,
            FOREIGN KEY (teacher_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS enrollments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER,
            course_id INTEGER,
            enrolled_at TEXT,
            UNIQUE(student_id, course_id),
            FOREIGN KEY (student_id) REFERENCES students(id),
            FOREIGN KEY (course_id) REFERENCES courses(id)
        );
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            course_id INTEGER,
            session_number INTEGER,
            session_date TEXT,
            topic TEXT DEFAULT '',
            created_at TEXT,
            FOREIGN KEY (course_id) REFERENCES courses(id)
        );
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id INTEGER,
            student_id INTEGER,
            status TEXT DEFAULT 'absent',
            check_in_time TEXT,
            created_at TEXT,
            UNIQUE(session_id, student_id),
            FOREIGN KEY (session_id) REFERENCES sessions(id),
            FOREIGN KEY (student_id) REFERENCES students(id)
        );
    """)
    c = conn.cursor()
    # Migrate: add google_id column if missing (existing DB)
    try:
        c.execute("ALTER TABLE users ADD COLUMN google_id TEXT DEFAULT ''")
    except sqlite3.OperationalError:
        pass
    c.execute("SELECT id FROM users WHERE username = 'admin'")
    if not c.fetchone():
        c.execute("""
            INSERT INTO users (username, password, email, role, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, ('admin', generate_password_hash('admin123'), 'admin@local.com',
              'admin', datetime.datetime.now().isoformat()))
    conn.commit()
    conn.close()

def sync_attendance_for_session(session_id, course_id):
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT student_id FROM enrollments WHERE course_id = ?", (course_id,))
    now = datetime.datetime.now().isoformat()
    for row in c.fetchall():
        try:
            c.execute("""
                INSERT INTO attendance (session_id, student_id, status, created_at)
                VALUES (?, ?, 'absent', ?)
            """, (session_id, row['student_id'], now))
        except sqlite3.IntegrityError:
            pass
    conn.commit()
    conn.close()

def sync_attendance_for_course(course_id):
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT id FROM sessions WHERE course_id = ?", (course_id,))
    for row in c.fetchall():
        sync_attendance_for_session(row['id'], course_id)
    conn.close()

# ─── AUTH ─────────────────────────────────────────────────────────────────────

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated

def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'user_id' not in session:
            return redirect(url_for('login'))
        if session.get('role') != 'admin':
            return jsonify({"error": "Chi Admin moi co quyen nay"}), 403
        return f(*args, **kwargs)
    return decorated

def get_current_user():
    if 'user_id' not in session:
        return None
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE id = ?", (session['user_id'],))
    user = c.fetchone()
    user = dict(user) if user else None
    conn.close()
    return user

# ─── FAISS ───────────────────────────────────────────────────────────────────

def load_faiss():
    _faiss = _ensure_faiss()
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_META_PATH):
        index = _faiss.read_index(FAISS_INDEX_PATH)
        with open(FAISS_META_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
    else:
        index = _faiss.IndexFlatIP(EMBEDDING_DIM)
        meta = []
    return index, meta

def save_faiss(index, meta):
    _faiss = _ensure_faiss()
    _faiss.write_index(index, FAISS_INDEX_PATH)
    with open(FAISS_META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

def normalize(embedding):
    vec = np.array(embedding, dtype="float32")
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec

def register_face_to_faiss(student_id, student_code, name, face_image_path):
    _faiss = _ensure_faiss()
    _deepface = _ensure_deepface()
    try:
        result = _deepface.represent(
            img_path=face_image_path,
            model_name="Facenet512",
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        embedding = normalize(result[0]["embedding"])
        index, meta = load_faiss()
        new_meta = [m for m in meta if m["student_id"] != student_id]
        if len(new_meta) < len(meta):
            new_index = _faiss.IndexFlatIP(EMBEDDING_DIM)
            if new_meta:
                keep = [i for i, m in enumerate(meta) if m["student_id"] != student_id]
                raw = _faiss.rev_swig_ptr(index.get_xb(), index.ntotal * EMBEDDING_DIM)
                vecs = raw.reshape(index.ntotal, EMBEDDING_DIM)[keep]
                new_index.add(vecs)
            index, meta = new_index, new_meta
        index.add(np.array([embedding]))
        meta.append({"student_id": student_id, "student_code": student_code or "", "name": name})
        save_faiss(index, meta)
        return True
    except Exception as e:
        print(f"[FAISS] register error: {e}")
        return False

def match_face_faiss(face_img_array, session_id):
    _faiss = _ensure_faiss()
    _deepface = _ensure_deepface()
    try:
        result = _deepface.represent(
            img_path=face_img_array,
            model_name="Facenet512",
            detector_backend=DETECTOR_BACKEND,
            enforce_detection=False
        )
        embedding = normalize(result[0]["embedding"])
    except Exception:
        return None
    index, meta = load_faiss()
    if index.ntotal == 0:
        return None
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        SELECT s.id FROM students s
        JOIN attendance a ON s.id = a.student_id
        WHERE a.session_id = ?
    """, (session_id,))
    enrolled_ids = {row['id'] for row in c.fetchall()}
    conn.close()
    if not enrolled_ids:
        return None
    K = min(10, index.ntotal)
    sims, idxs = index.search(np.array([embedding]), K)
    for sim, idx in zip(sims[0], idxs[0]):
        if idx < 0 or idx >= len(meta):
            continue
        candidate = meta[idx]
        if candidate["student_id"] not in enrolled_ids:
            continue
        if sim >= SIMILARITY_THRESHOLD:
            return {**candidate, "confidence": float(sim)}
        break
    return None

# ─── PAGE ROUTES ──────────────────────────────────────────────────────────────
@app.route("/")
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ?", (username,))
        user = c.fetchone()
        user = dict(user) if user else None
        conn.close()
        if user and check_password_hash(user["password"], password):
            session['user_id'] = user['id']
            session['username'] = user['username']
            session['role'] = user['role']
            return redirect(url_for('dashboard'))
        return render_template("login.html", error="Ten dang nhap hoac mat khau khong dung",
                               google_client_id=GOOGLE_CLIENT_ID)
    return render_template("login.html", google_client_id=GOOGLE_CLIENT_ID)

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        email    = request.form.get("email", "").strip()
        role     = request.form.get("role", "user")
        if len(username) < 3:
            return render_template("register.html", error="Ten dang nhap phai co it nhat 3 ky tu",
                                   google_client_id=GOOGLE_CLIENT_ID)
        if len(password) < 6:
            return render_template("register.html", error="Mat khau phai co it nhat 6 ky tu",
                                   google_client_id=GOOGLE_CLIENT_ID)
        conn = get_db()
        try:
            conn.execute("""
                INSERT INTO users (username, password, email, role, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (username, generate_password_hash(password), email, role,
                  datetime.datetime.now().isoformat()))
            conn.commit()
            conn.close()
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            conn.close()
            return render_template("register.html", error="Ten dang nhap da ton tai",
                                   google_client_id=GOOGLE_CLIENT_ID)
    return render_template("register.html", google_client_id=GOOGLE_CLIENT_ID)

@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for('login'))

# ─── GOOGLE OAUTH ────────────────────────────────────────────────────────────

@app.route("/auth/google", methods=["POST"])
def auth_google():
    """Xác thực Google Sign-In token và đăng nhập/đăng ký tự động."""
    token = request.form.get("credential") or request.json.get("credential", "")
    if not token:
        return jsonify({"error": "Missing credential"}), 400
    try:
        idinfo = id_token.verify_oauth2_token(
            token, google_requests.Request(), GOOGLE_CLIENT_ID
        )
        google_id = idinfo["sub"]
        email = idinfo.get("email", "")
    except Exception as e:
        return jsonify({"error": f"Token khong hop le: {e}"}), 401

    conn = get_db()
    c = conn.cursor()
    # Tìm user theo google_id
    c.execute("SELECT * FROM users WHERE google_id = ?", (google_id,))
    user = c.fetchone()
    if not user:
        # Tìm theo email
        c.execute("SELECT * FROM users WHERE email = ?", (email,))
        user = c.fetchone()
        if user:
            # Liên kết google_id vào account hiện tại
            conn.execute("UPDATE users SET google_id = ? WHERE id = ?",
                         (google_id, user['id']))
            conn.commit()
        else:
            # Tạo tài khoản mới
            username = email.split("@")[0]
            # Đảm bảo username unique
            base = username
            suffix = 1
            while True:
                c.execute("SELECT id FROM users WHERE username = ?", (username,))
                if not c.fetchone():
                    break
                username = f"{base}{suffix}"
                suffix += 1
            conn.execute("""
                INSERT INTO users (username, password, email, google_id, role, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (username, generate_password_hash(os.urandom(24).hex()),
                  email, google_id, 'user', datetime.datetime.now().isoformat()))
            conn.commit()
            c.execute("SELECT * FROM users WHERE google_id = ?", (google_id,))
            user = c.fetchone()
    user = dict(user)
    conn.close()

    session['user_id'] = user['id']
    session['username'] = user['username']
    session['role'] = user['role']
    return jsonify({"success": True, "redirect": url_for('dashboard')})

# ─── QUÊN MẬT KHẨU ──────────────────────────────────────────────────────────

@app.route("/forgot_password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip()
        if not username or not email:
            return render_template("forgot_password.html",
                                   error="Vui long nhap day du thong tin")
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username = ? AND email = ?",
                  (username, email))
        user = c.fetchone()
        if not user:
            conn.close()
            return render_template("forgot_password.html",
                                   error="Khong tim thay tai khoan voi thong tin nay")
        # Tạo token reset
        import secrets
        token = secrets.token_urlsafe(32)
        expires = (datetime.datetime.now() +
                   datetime.timedelta(minutes=30)).isoformat()
        conn.execute("""
            INSERT INTO password_reset_tokens (user_id, token, expires_at, created_at)
            VALUES (?, ?, ?, ?)
        """, (user['id'], token, expires, datetime.datetime.now().isoformat()))
        conn.commit()
        conn.close()
        return redirect(url_for('reset_password', token=token))
    return render_template("forgot_password.html")

@app.route("/reset_password/<token>", methods=["GET", "POST"])
def reset_password(token):
    conn = get_db()
    c = conn.cursor()
    c.execute("""SELECT * FROM password_reset_tokens
                 WHERE token = ? AND used = 0""", (token,))
    reset = c.fetchone()
    if not reset:
        conn.close()
        return render_template("forgot_password.html",
                               error="Link dat lai mat khau khong hop le hoac da het han")
    # Kiểm tra hết hạn
    if datetime.datetime.fromisoformat(reset['expires_at']) < datetime.datetime.now():
        conn.close()
        return render_template("forgot_password.html",
                               error="Link dat lai mat khau da het han")
    if request.method == "POST":
        new_password = request.form.get("new_password", "")
        confirm_password = request.form.get("confirm_password", "")
        if len(new_password) < 6:
            conn.close()
            return render_template("reset_password.html", token=token,
                                   error="Mat khau phai co it nhat 6 ky tu")
        if new_password != confirm_password:
            conn.close()
            return render_template("reset_password.html", token=token,
                                   error="Mat khau xac nhan khong khop")
        conn.execute("UPDATE users SET password = ? WHERE id = ?",
                     (generate_password_hash(new_password), reset['user_id']))
        conn.execute("UPDATE password_reset_tokens SET used = 1 WHERE id = ?",
                     (reset['id'],))
        conn.commit()
        conn.close()
        return redirect(url_for('login'))
    conn.close()
    return render_template("reset_password.html", token=token)

@app.route("/dashboard")
@login_required
def dashboard():
    user = get_current_user()
    return render_template("dashboard.html", user=user)

@app.route("/add_student")
@login_required
def add_student_page():
    return render_template("add_students.html")

@app.route("/courses")
@login_required
def courses_page():
    return render_template("courses.html")

@app.route("/mark_attendance")
@login_required
def mark_attendance_page():
    return render_template("mark_attendance.html")

@app.route("/attendance_record")
@login_required
def attendance_record():
    period = request.args.get('period', 'all')
    conn = get_db()
    c = conn.cursor()
    date_filter = ""
    if period == "daily":
        date_filter = f"AND a.check_in_time >= '{datetime.date.today().isoformat()}'"
    elif period == "weekly":
        week_ago = (datetime.date.today() - datetime.timedelta(days=7)).isoformat()
        date_filter = f"AND a.check_in_time >= '{week_ago}'"
    elif period == "monthly":
        month_ago = (datetime.date.today() - datetime.timedelta(days=30)).isoformat()
        date_filter = f"AND a.check_in_time >= '{month_ago}'"
    c.execute(f"""
        SELECT a.id, s.student_code, s.name, a.check_in_time,
               ss.session_number, ss.session_date, c.course_name
        FROM attendance a
        JOIN students s ON a.student_id = s.id
        JOIN sessions ss ON a.session_id = ss.id
        JOIN courses c ON ss.course_id = c.id
        WHERE a.status = 'present' {date_filter}
        ORDER BY a.check_in_time DESC
    """)
    records = c.fetchall()
    conn.close()
    return render_template("attendance_record.html", records=records, period=period)

@app.route("/download_csv")
@login_required
def download_csv():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        SELECT s.student_code, s.name, a.status, a.check_in_time,
               ss.session_number, ss.session_date, co.course_code, co.course_name
        FROM attendance a
        JOIN students s ON a.student_id = s.id
        JOIN sessions ss ON a.session_id = ss.id
        JOIN courses co ON ss.course_id = co.id
        ORDER BY a.check_in_time DESC
    """)
    rows = c.fetchall()
    conn.close()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["Ma SV", "Ho ten", "Trang thai", "Gio diem danh",
                     "Buoi so", "Ngay hoc", "Ma HP", "Ten hoc phan"])
    for row in rows:
        writer.writerow(list(row))
    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode('utf-8-sig')),
        mimetype='text/csv',
        as_attachment=True,
        download_name=f'attendance_{datetime.date.today()}.csv'
    )

# ─── API: STUDENTS ────────────────────────────────────────────────────────────

@app.route("/add_student", methods=["POST"])
@login_required
def add_student_api():
    name         = request.form.get("name", "").strip()
    student_code = request.form.get("student_code", "").strip() or None
    class_name   = request.form.get("class_name", "")
    email        = request.form.get("email", "")
    phone        = request.form.get("phone", "")
    if not name:
        return jsonify({"error": "Thieu ho ten sinh vien"}), 400
    conn = get_db()
    try:
        now = datetime.datetime.now().isoformat()
        c = conn.cursor()
        c.execute("""
            INSERT INTO students (name, student_code, class_name, email, phone, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (name, student_code, class_name, email, phone, now))
        student_id = c.lastrowid
        conn.commit()
        conn.close()
        return jsonify({"student_id": student_id, "message": "Luu thong tin thanh cong"})
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"error": "Ma sinh vien da ton tai"}), 409

@app.route("/import_students", methods=["POST"])
@login_required
def import_students():
    """Import sinh viên từ file CSV hoặc Excel (.xlsx)."""
    file = request.files.get("file")
    if not file or not file.filename:
        return jsonify({"error": "Chua chon file"}), 400

    filename = file.filename.lower()
    try:
        if filename.endswith(".csv"):
            text = file.read().decode("utf-8-sig")
            reader = csv.DictReader(io.StringIO(text))
            rows = list(reader)
        elif filename.endswith(".xlsx"):
            import openpyxl
            wb = openpyxl.load_workbook(file, read_only=True)
            ws = wb.active
            headers = [str(cell.value or "").strip().lower() for cell in next(ws.iter_rows(min_row=1, max_row=1))]
            rows = []
            for row in ws.iter_rows(min_row=2, values_only=True):
                rows.append({headers[i]: (str(row[i]).strip() if row[i] is not None else "")
                             for i in range(len(headers))})
            wb.close()
        else:
            return jsonify({"error": "Chi ho tro file .csv va .xlsx"}), 400
    except Exception as e:
        return jsonify({"error": f"Loi doc file: {e}"}), 400

    # Map tên cột linh hoạt (hỗ trợ tiếng Việt + tiếng Anh)
    col_map = {
        "name": ["name", "ho ten", "họ tên", "ho_ten", "hovaten", "họ và tên", "ten", "tên"],
        "student_code": ["student_code", "ma sv", "mã sv", "masv", "ma_sv", "mã sinh viên",
                         "ma sinh vien", "student_id", "student id", "msv", "code"],
        "class_name": ["class_name", "class", "lop", "lớp", "ten lop", "tên lớp"],
        "email": ["email", "mail"],
        "phone": ["phone", "sdt", "số điện thoại", "so dien thoai", "dien thoai", "điện thoại"],
    }

    def find_col(row_dict, candidates):
        for key in row_dict:
            if key.lower().strip() in candidates:
                return row_dict[key]
        return ""

    conn = get_db()
    now = datetime.datetime.now().isoformat()
    added = 0
    skipped = 0
    errors = []
    for i, row in enumerate(rows, start=2):
        name = find_col(row, col_map["name"]).strip()
        if not name:
            continue
        student_code = find_col(row, col_map["student_code"]).strip() or None
        class_name = find_col(row, col_map["class_name"]).strip()
        email = find_col(row, col_map["email"]).strip()
        phone = find_col(row, col_map["phone"]).strip()
        try:
            conn.execute("""
                INSERT INTO students (name, student_code, class_name, email, phone, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            """, (name, student_code, class_name, email, phone, now))
            added += 1
        except sqlite3.IntegrityError:
            skipped += 1
            errors.append(f"Dong {i}: '{name}' (ma '{student_code}') da ton tai")
    conn.commit()
    conn.close()
    return jsonify({
        "added": added, "skipped": skipped,
        "errors": errors[:20],
        "message": f"Da them {added} sinh vien" + (f", bo qua {skipped} trung lap" if skipped else "")
    })

@app.route("/upload_face", methods=["POST"])
@login_required
def upload_face():
    student_id = request.form.get("student_id")
    images     = request.files.getlist("images[]")
    if not student_id or not images:
        return jsonify({"error": "Thieu du lieu"}), 400
    _cv2 = _ensure_cv2()
    saved = 0
    best_path = None
    paths = []
    for img in images:
        filename = f"{student_id}_{saved}_{int(datetime.datetime.now().timestamp())}.jpg"
        path = os.path.join(FACE_DIR, filename)
        img.save(path)
        paths.append(path)
        saved += 1
    # Pick the best image (skip black/dark frames from webcam warmup)
    for path in paths:
        frame = _cv2.imread(path)
        if frame is not None and frame.mean() > 10:
            best_path = path
            break
    if not best_path and paths:
        best_path = paths[-1]
    if best_path:
        conn = get_db()
        conn.execute("UPDATE students SET face_image_path = ? WHERE id = ?",
                     (best_path, student_id))
        c = conn.cursor()
        c.execute("SELECT name, student_code FROM students WHERE id = ?", (student_id,))
        stu = c.fetchone()
        conn.commit()
        conn.close()
        if stu:
            register_face_to_faiss(int(student_id), stu['student_code'], stu['name'], best_path)
    return jsonify({"saved": saved, "message": f"Da luu {saved} anh"})

@app.route("/api/students")
@login_required
def api_get_students():
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT id, name, student_code, class_name, email, phone, face_image_path, created_at FROM students ORDER BY name")
    students = [dict(row) for row in c.fetchall()]
    conn.close()
    return jsonify({"students": students})

@app.route("/students/<int:student_id>", methods=["DELETE"])
@admin_required
def delete_student(student_id):
    conn = get_db()
    conn.execute("DELETE FROM attendance WHERE student_id = ?", (student_id,))
    conn.execute("DELETE FROM enrollments WHERE student_id = ?", (student_id,))
    conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
    conn.commit()
    conn.close()
    return jsonify({"message": "Da xoa sinh vien"})

# ─── API: COURSES ─────────────────────────────────────────────────────────────

@app.route("/api/courses", methods=["GET"])
@login_required
def api_get_courses():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        SELECT c.*, u.username as teacher_name
        FROM courses c
        LEFT JOIN users u ON c.teacher_id = u.id
        ORDER BY c.created_at DESC
    """)
    courses = [dict(row) for row in c.fetchall()]
    conn.close()
    return jsonify({"courses": courses})

@app.route("/api/courses", methods=["POST"])
@login_required
def api_create_course():
    course_code    = request.form.get("course_code", "").strip()
    course_name    = request.form.get("course_name", "").strip()
    total_sessions = request.form.get("total_sessions", 15)
    semester       = request.form.get("semester", "")
    if not course_code or not course_name:
        return jsonify({"error": "Thieu thong tin hoc phan"}), 400
    conn = get_db()
    try:
        now = datetime.datetime.now().isoformat()
        c = conn.cursor()
        c.execute("""
            INSERT INTO courses (course_code, course_name, teacher_id, total_sessions, semester, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (course_code, course_name, session['user_id'], total_sessions, semester, now))
        course_id = c.lastrowid
        conn.commit()
        conn.close()
        return jsonify({"course_id": course_id, "message": "Tao hoc phan thanh cong"})
    except sqlite3.IntegrityError:
        conn.close()
        return jsonify({"error": "Ma hoc phan da ton tai"}), 409

@app.route("/api/course/<int:course_id>/stats")
@login_required
def api_course_stats(course_id):
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM courses WHERE id = ?", (course_id,))
    course = dict(c.fetchone() or {})
    c.execute("""
        SELECT s.id as student_id, s.name, s.student_code,
               SUM(CASE WHEN a.status = 'present' THEN 1 ELSE 0 END) as present,
               SUM(CASE WHEN a.status = 'absent'  THEN 1 ELSE 0 END) as absent,
               COUNT(a.id) as total
        FROM enrollments e
        JOIN students s ON e.student_id = s.id
        LEFT JOIN attendance a ON a.student_id = s.id
            AND a.session_id IN (SELECT id FROM sessions WHERE course_id = ?)
        WHERE e.course_id = ?
        GROUP BY s.id
    """, (course_id, course_id))
    students = []
    for row in c.fetchall():
        d = dict(row)
        total = d['total'] or 0
        absent = d['absent'] or 0
        d['absence_rate'] = round((absent / total * 100) if total > 0 else 0, 1)
        d['is_warning'] = d['absence_rate'] > 30
        students.append(d)
    c.execute("SELECT COUNT(*) as cnt FROM sessions WHERE course_id = ?", (course_id,))
    total_sessions_created = c.fetchone()['cnt']
    warnings_count = sum(1 for s in students if s['is_warning'])
    conn.close()
    return jsonify({
        "course": course,
        "students": students,
        "stats": {
            "total_students": len(students),
            "total_sessions_created": total_sessions_created,
            "warnings_count": warnings_count
        }
    })

# ─── API: ENROLLMENTS ─────────────────────────────────────────────────────────

@app.route("/api/enrollments", methods=["POST"])
@login_required
def api_enroll():
    course_id   = request.form.get("course_id")
    student_ids = request.form.getlist("student_ids[]")
    if not course_id or not student_ids:
        return jsonify({"error": "Thieu thong tin"}), 400
    conn = get_db()
    enrolled = 0
    skipped = 0
    now = datetime.datetime.now().isoformat()
    for sid in student_ids:
        try:
            conn.execute("INSERT INTO enrollments (student_id, course_id, enrolled_at) VALUES (?, ?, ?)",
                         (sid, course_id, now))
            enrolled += 1
        except sqlite3.IntegrityError:
            skipped += 1
    conn.commit()
    conn.close()
    sync_attendance_for_course(int(course_id))
    msg = f"Da them {enrolled} sinh vien"
    if skipped > 0:
        msg += f" ({skipped} sinh vien da co trong lop)"
    return jsonify({"enrolled": enrolled, "skipped": skipped, "message": msg})

@app.route("/api/enrollments/<int:course_id>/<int:student_id>", methods=["DELETE"])
@login_required
def api_remove_enrollment(course_id, student_id):
    conn = get_db()
    conn.execute("""
        DELETE FROM attendance WHERE student_id = ?
        AND session_id IN (SELECT id FROM sessions WHERE course_id = ?)
    """, (student_id, course_id))
    conn.execute("DELETE FROM enrollments WHERE course_id = ? AND student_id = ?",
                 (course_id, student_id))
    conn.commit()
    conn.close()
    return jsonify({"message": "Da xoa sinh vien khoi hoc phan"})

# ─── API: SESSIONS ────────────────────────────────────────────────────────────

@app.route("/api/sessions", methods=["GET"])
@login_required
def api_get_sessions():
    course_id = request.args.get("course_id")
    if not course_id:
        return jsonify({"error": "Thieu course_id"}), 400
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM sessions WHERE course_id = ? ORDER BY session_number", (course_id,))
    sessions_list = [dict(row) for row in c.fetchall()]
    conn.close()
    return jsonify({"sessions": sessions_list})

@app.route("/api/sessions", methods=["POST"])
@login_required
def api_create_session():
    course_id    = request.form.get("course_id")
    session_date = request.form.get("session_date", datetime.date.today().isoformat())
    topic        = request.form.get("topic", "")
    if not course_id:
        return jsonify({"error": "Thieu course_id"}), 400
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) as cnt FROM sessions WHERE course_id = ?", (course_id,))
    session_number = c.fetchone()['cnt'] + 1
    now = datetime.datetime.now().isoformat()
    c.execute("""
        INSERT INTO sessions (course_id, session_number, session_date, topic, created_at)
        VALUES (?, ?, ?, ?, ?)
    """, (course_id, session_number, session_date, topic, now))
    session_id = c.lastrowid
    conn.commit()
    conn.close()
    sync_attendance_for_session(session_id, int(course_id))
    return jsonify({"session_id": session_id, "message": "Tao buoi hoc thanh cong"})

# ─── API: ATTENDANCE ──────────────────────────────────────────────────────────

@app.route("/api/attendance/<int:session_id>")
@login_required
def api_get_attendance(session_id):
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        SELECT ss.*, c.course_code, c.course_name, c.id as course_id
        FROM sessions ss JOIN courses c ON ss.course_id = c.id
        WHERE ss.id = ?
    """, (session_id,))
    sess = c.fetchone()
    if not sess:
        conn.close()
        return jsonify({"error": "Buoi hoc khong ton tai"}), 404
    c.execute("""
        SELECT a.id, a.student_id, s.name, s.student_code, a.status, a.check_in_time
        FROM attendance a JOIN students s ON a.student_id = s.id
        WHERE a.session_id = ? ORDER BY s.name
    """, (session_id,))
    attendance = [dict(row) for row in c.fetchall()]
    conn.close()
    return jsonify({"session": dict(sess), "attendance": attendance})

@app.route("/api/attendance/mark", methods=["POST"])
@login_required
def api_mark_attendance():
    session_id = request.form.get("session_id")
    student_id = request.form.get("student_id")
    status     = request.form.get("status", "present")
    conn = get_db()
    now = datetime.datetime.now().isoformat() if status == "present" else None
    conn.execute("""
        UPDATE attendance SET status = ?, check_in_time = ?
        WHERE session_id = ? AND student_id = ?
    """, (status, now, session_id, student_id))
    conn.commit()
    conn.close()
    return jsonify({"message": "Cap nhat thanh cong"})

@app.route("/api/attendance/mark_face", methods=["POST"])
@login_required
def api_mark_face():
    global _recognition_busy
    if _recognition_busy:
        return jsonify({"recognized": False, "error": "busy"}), 429
    _recognition_busy = True
    try:
        session_id = request.form.get("session_id")
        image_file = request.files.get("image")
        if not session_id or not image_file:
            return jsonify({"error": "Thieu du lieu"}), 400

        _cv2 = _ensure_cv2()
        yolo = _ensure_yolo()

        if yolo is None:
            return jsonify({"recognized": False, "error": "Model YOLO chua duoc load. Kiem tra yolov8n-face.pt"}), 500

        img_data = image_file.read()
        np_arr   = np.frombuffer(img_data, np.uint8)
        frame    = _cv2.imdecode(np_arr, _cv2.IMREAD_COLOR)

        results  = yolo(frame, verbose=False)
        if not results or len(results[0].boxes.xyxy) == 0:
            return jsonify({"recognized": False, "error": "Khong phat hien khuon mat"})

        box = results[0].boxes.xyxy[0]
        x1, y1, x2, y2 = map(int, box)
        h, w = frame.shape[:2]
        bw, bh = x2 - x1, y2 - y1
        pad = 0.5
        x1p = max(0, int(x1 - bw * pad))
        y1p = max(0, int(y1 - bh * pad))
        x2p = min(w, int(x2 + bw * pad))
        y2p = min(h, int(y2 + bh * pad))
        face_crop = frame[y1p:y2p, x1p:x2p]

        matched = match_face_faiss(face_crop, int(session_id))
        if not matched:
            return jsonify({"recognized": False, "unknown": True, "error": "Nguoi la, khong co du lieu"})

        student_id = matched["student_id"]
        conn = get_db()
        c = conn.cursor()
        c.execute("SELECT status FROM attendance WHERE session_id = ? AND student_id = ?",
                  (session_id, student_id))
        row = c.fetchone()
        if not row:
            conn.close()
            return jsonify({"recognized": True, "not_enrolled": True,
                            "student_id": student_id, "name": matched["name"],
                            "student_code": matched.get("student_code", ""),
                            "confidence": matched["confidence"]})
        if row["status"] == "present":
            conn.close()
            return jsonify({"recognized": True, "already_marked": True,
                            "student_id": student_id, "name": matched["name"],
                            "student_code": matched.get("student_code", "")})
        now = datetime.datetime.now().isoformat()
        conn.execute("""
            UPDATE attendance SET status = 'present', check_in_time = ?
            WHERE session_id = ? AND student_id = ?
        """, (now, session_id, student_id))
        conn.commit()
        conn.close()
        return jsonify({"recognized": True, "marked": True,
                        "student_id": student_id, "name": matched["name"],
                        "student_code": matched.get("student_code", ""),
                        "confidence": matched["confidence"]})
    except Exception as e:
        print(f"[mark_face] Error: {e}")
        return jsonify({"recognized": False, "error": str(e)}), 500
    finally:
        _recognition_busy = False

# ─── API: DASHBOARD ───────────────────────────────────────────────────────────

@app.route("/dashboard_stats")
@login_required
def dashboard_stats():
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) as cnt FROM students")
    total_students = c.fetchone()['cnt']
    c.execute("SELECT COUNT(*) as cnt FROM courses")
    total_courses = c.fetchone()['cnt']
    c.execute("SELECT COUNT(*) as cnt FROM attendance WHERE status = 'present' AND check_in_time >= ?",
              (datetime.date.today().isoformat(),))
    today_attendance = c.fetchone()['cnt']
    conn.close()
    return jsonify({"total_students": total_students,
                    "total_courses": total_courses,
                    "today_attendance": today_attendance})

@app.route("/api/warnings")
@login_required
def api_warnings():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
        SELECT s.name, s.student_code, co.course_code,
               SUM(CASE WHEN a.status = 'absent' THEN 1 ELSE 0 END) as absent_count,
               COUNT(a.id) as total
        FROM attendance a
        JOIN students s ON a.student_id = s.id
        JOIN sessions ss ON a.session_id = ss.id
        JOIN courses co ON ss.course_id = co.id
        GROUP BY s.id, co.id
        HAVING total > 0 AND (absent_count * 1.0 / total) > 0.3
    """)
    warnings = []
    for row in c.fetchall():
        d = dict(row)
        d['absence_rate'] = round(d['absent_count'] / d['total'] * 100, 1)
        warnings.append(d)
    conn.close()
    return jsonify({"warnings": warnings})

# ─── API: USERS ───────────────────────────────────────────────────────────────

@app.route("/users")
@admin_required
def api_get_users():
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT id, username, email, role, created_at FROM users ORDER BY id")
    users = [dict(row) for row in c.fetchall()]
    conn.close()
    return jsonify({"users": users})

@app.route("/users/<int:user_id>", methods=["DELETE"])
@admin_required
def api_delete_user(user_id):
    if user_id == session.get('user_id'):
        return jsonify({"error": "Khong the xoa chinh minh"}), 400
    conn = get_db()
    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    return jsonify({"message": "Da xoa user"})

# ─── API: TRAIN MODEL ─────────────────────────────────────────────────────────

@app.route("/train_model")
@admin_required
def train_model():
    if train_status["running"]:
        return jsonify({"status": "already_running"})
    def do_train():
        global train_status
        train_status = {"running": True, "progress": 0, "message": "Dang khoi tao..."}
        try:
            conn = get_db()
            c = conn.cursor()
            c.execute("SELECT id, student_code, name, face_image_path FROM students WHERE face_image_path IS NOT NULL")
            students = c.fetchall()
            conn.close()
            total = len(students)
            if total == 0:
                train_status = {"running": False, "progress": 0,
                                "message": "Khong co sinh vien nao co anh de train."}
                return
            # Only train students not yet in FAISS
            _, meta = load_faiss()
            trained_ids = {m["student_id"] for m in meta}
            new_students = [s for s in students if s['id'] not in trained_ids]
            skipped = total - len(new_students)
            if not new_students:
                train_status = {"running": False, "progress": 100,
                                "message": f"Tat ca {total} sinh vien da duoc train truoc do."}
                return
            for i, s in enumerate(new_students):
                try:
                    register_face_to_faiss(s['id'], s['student_code'], s['name'], s['face_image_path'])
                except Exception as e:
                    print(f"[Train] Skip {s['name']}: {e}")
                progress = int((i + 1) / len(new_students) * 100)
                train_status = {"running": True, "progress": progress,
                                "message": f"Dang xu ly {i+1}/{len(new_students)}: {s['name']}"}
            train_status = {"running": False, "progress": 100,
                            "message": f"Train hoan tat! {len(new_students)} moi, {skipped} da co san."}
        except Exception as e:
            train_status = {"running": False, "progress": 0, "message": f"Loi: {str(e)}"}
    threading.Thread(target=do_train, daemon=True).start()
    return jsonify({"status": "started"})

@app.route("/train_status")
@login_required
def get_train_status():
    return jsonify(train_status)

# ─── MAIN ─────────────────────────────────────────────────────────────────────

def warmup_models():
    """Pre-load YOLO + DeepFace models ở background để lần nhận diện đầu tiên không chậm."""
    global train_status
    # Kiểm tra FAISS index đã tồn tại chưa
    if os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_META_PATH):
        try:
            index, _ = load_faiss()
            if index.ntotal > 0:
                train_status = {
                    "running": False, "progress": 100,
                    "message": f"Model da san sang ({index.ntotal} sinh vien)."
                }
                print(f"[STARTUP] FAISS index loaded: {index.ntotal} embeddings")
        except Exception as e:
            print(f"[STARTUP] FAISS load error: {e}")
    # Pre-load YOLO
    try:
        _ensure_yolo()
        print("[STARTUP] YOLO loaded")
    except Exception as e:
        print(f"[STARTUP] YOLO warmup error: {e}")
    # Pre-load DeepFace + Facenet512 (tạo dummy image để force load model)
    try:
        _ensure_cv2()
        _deepface = _ensure_deepface()
        dummy = np.zeros((160, 160, 3), dtype=np.uint8) + 128
        _deepface.represent(
            img_path=dummy, model_name="Facenet512",
            detector_backend="skip", enforce_detection=False
        )
        print("[STARTUP] DeepFace Facenet512 loaded")
    except Exception as e:
        print(f"[STARTUP] DeepFace warmup error: {e}")


if __name__ == "__main__":
    init_db()
    # Warmup models in background thread
    threading.Thread(target=warmup_models, daemon=True).start()
    print("\n" + "=" * 60)
    print("  ATTENDANCE SYSTEM - READY")
    print("=" * 60)
    print(f"  Database: {DB_PATH}")
    print(f"  Face images: {FACE_DIR}")
    print(f"  Login: admin / admin123")
    print(f"  URL: http://localhost:5000")
    print("=" * 60 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000, threaded=True)

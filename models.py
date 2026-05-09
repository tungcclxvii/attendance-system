import os
import cv2
import numpy as np
import pickle
import sqlite3
from sklearn.ensemble import RandomForestClassifier
from werkzeug.security import generate_password_hash, check_password_hash

# Paths
APP_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(APP_DIR, "attendance.db")
MODEL_PATH = os.path.join(APP_DIR, "model.pkl")
YOLO_MODEL_PATH = os.path.join(APP_DIR, "yolov8n-face.pt")

# =============== MEDIAPIPE FACE DETECTION (PRIMARY) ===============

def detect_faces_mediapipe(image, conf_threshold=0.5):
    """
    Detect faces using MediaPipe (RECOMMENDED)
    Returns list of faces: [(x1, y1, x2, y2, confidence), ...]
    """
    try:
        import mediapipe as mp
        
        # Create new detector each time to avoid issues
        mp_face = mp.solutions.face_detection.FaceDetection(
            model_selection=1, min_detection_confidence=conf_threshold
        )
        
        h, w = image.shape[:2]
        # Convert BGR to RGB
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = mp_face.process(rgb_image)
        
        faces = []
        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x1 = int(max(0, bbox.xmin * w))
                y1 = int(max(0, bbox.ymin * h))
                x2 = int(min(w, (bbox.xmin + bbox.width) * w))
                y2 = int(min(h, (bbox.ymin + bbox.height) * h))
                conf = detection.score[0] if detection.score else 0.5
                faces.append((x1, y1, x2, y2, conf))
        
        mp_face.close()
        return faces
        
    except Exception as e:
        print(f"MediaPipe detection error: {e}")
        return detect_faces_opencv_haar(image, conf_threshold)

# =============== OPENCV HAAR CASCADE (BACKUP) ===============

_haar_cascade = None

def get_haar_cascade():
    """Load OpenCV Haar Cascade for face detection"""
    global _haar_cascade
    if _haar_cascade is None:
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        _haar_cascade = cv2.CascadeClassifier(cascade_path)
        print("✅ OpenCV Haar Cascade loaded")
    return _haar_cascade

def detect_faces_opencv_haar(image, conf_threshold=0.5):
    """
    Detect faces using OpenCV Haar Cascade (BACKUP)
    Returns list of faces: [(x1, y1, x2, y2, confidence), ...]
    """
    try:
        cascade = get_haar_cascade()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        detections = cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
        
        faces = []
        for (x, y, w, h) in detections:
            faces.append((x, y, x + w, y + h, 0.9))
        
        return faces
        
    except Exception as e:
        print(f"Haar Cascade error: {e}")
        return []

# =============== YOLO FACE DETECTION (OPTIONAL) ===============

_yolo_model = None

def get_yolo_model():
    """Load YOLO model (singleton pattern)"""
    global _yolo_model
    if _yolo_model is None:
        try:
            from ultralytics import YOLO
            
            if os.path.exists(YOLO_MODEL_PATH):
                _yolo_model = YOLO(YOLO_MODEL_PATH)
                print("✅ YOLO face model loaded from:", YOLO_MODEL_PATH)
            else:
                print("⚠️ YOLO face model not found, using MediaPipe instead")
                _yolo_model = None
        except ImportError:
            print("⚠️ ultralytics not installed, using MediaPipe")
            _yolo_model = None
        except Exception as e:
            print(f"⚠️ Error loading YOLO: {e}")
            _yolo_model = None
    
    return _yolo_model

def detect_faces_yolo(image, conf_threshold=0.5):
    """
    Detect faces using YOLOv8 (if available)
    """
    model = get_yolo_model()
    
    if model is None:
        return detect_faces_mediapipe(image, conf_threshold)
    
    try:
        results = model(image, verbose=False, conf=conf_threshold)
        
        faces = []
        for result in results:
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0].cpu().numpy())
                    faces.append((int(x1), int(y1), int(x2), int(y2), conf))
        
        if len(faces) == 0:
            return detect_faces_mediapipe(image, conf_threshold)
        
        return faces
        
    except Exception as e:
        print(f"YOLO detection error: {e}")
        return detect_faces_mediapipe(image, conf_threshold)

# =============== UNIFIED FACE DETECTION ===============

def detect_faces(image, method='mediapipe', conf_threshold=0.5):
    """
    Unified face detection function - DEFAULT: MediaPipe
    """
    if method == 'yolo':
        return detect_faces_yolo(image, conf_threshold)
    elif method == 'haar':
        return detect_faces_opencv_haar(image, conf_threshold)
    elif method == 'mediapipe':
        return detect_faces_mediapipe(image, conf_threshold)
    else:  # auto
        faces = detect_faces_mediapipe(image, conf_threshold)
        if len(faces) == 0:
            faces = detect_faces_opencv_haar(image, conf_threshold)
        return faces

# =============== FACE EMBEDDING ===============

def crop_face_and_embed(bgr_image, bbox):
    """Extract face crop -> small grayscale vector (embedding)"""
    x1, y1, x2, y2 = bbox[:4]
    
    if x2 <= x1 or y2 <= y1:
        return None
    
    h, w = bgr_image.shape[:2]
    pad = int((x2 - x1) * 0.1)
    x1 = max(0, x1 - pad)
    y1 = max(0, y1 - pad)
    x2 = min(w, x2 + pad)
    y2 = min(h, y2 + pad)
    
    face = bgr_image[y1:y2, x1:x2]
    if face.size == 0:
        return None
    
    face = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    face = cv2.resize(face, (32, 32), interpolation=cv2.INTER_AREA)
    emb = face.flatten().astype(np.float32) / 255.0
    return emb

def extract_embedding_for_image(stream_or_bytes, detection_method='mediapipe'):
    """Extract face embedding from image stream"""
    data = stream_or_bytes.read()
    arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    
    if img is None:
        return None
    
    faces = detect_faces(img, method=detection_method)
    
    if not faces:
        return None
    
    emb = crop_face_and_embed(img, faces[0])
    return emb

# =============== FACE RECOGNITION MODEL ===============

def load_model_if_exists():
    """Load trained face recognition model"""
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
            print(f"✅ Model loaded. Classes: {model.classes_}")
            return model
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None

def predict_with_model(clf, emb):
    """Predict student ID from face embedding"""
    proba = clf.predict_proba([emb])[0]
    idx = np.argmax(proba)
    label = clf.classes_[idx]
    conf = float(proba[idx])
    return label, conf

def draw_faces_on_image(image, faces, labels=None, colors=None):
    """Draw bounding boxes and labels on image"""
    img_copy = image.copy()
    default_color = (0, 255, 0)
    
    for i, face in enumerate(faces):
        x1, y1, x2, y2 = face[:4]
        color = colors[i] if colors and i < len(colors) else default_color
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
        
        if labels and i < len(labels):
            label = labels[i]
            (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(img_copy, (x1, y1 - label_h - 10), (x1 + label_w, y1), color, -1)
            cv2.putText(img_copy, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    return img_copy

# =============== MODEL TRAINING ===============

def train_model_background(dataset_dir, progress_callback=None, detection_method='mediapipe'):
    """Train face recognition model"""
    print(f"\n{'='*50}")
    print("🚀 STARTING MODEL TRAINING")
    print(f"{'='*50}")
    print(f"Dataset directory: {dataset_dir}")
    print(f"Detection method: {detection_method}")
    
    X = []
    y = []
    student_dirs = [
        d for d in os.listdir(dataset_dir) 
        if os.path.isdir(os.path.join(dataset_dir, d))
    ]
    total_students = max(1, len(student_dirs))
    processed = 0
    
    print(f"\n📁 Found {total_students} student folders: {student_dirs}")
    
    if progress_callback:
        progress_callback(5, f"Found {total_students} students to process")

    for sid in student_dirs:
        folder = os.path.join(dataset_dir, sid)
        files = [
            f for f in os.listdir(folder) 
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        
        print(f"\n👤 Processing student ID={sid}, {len(files)} images")
        
        images_processed = 0
        for fn in files:
            path = os.path.join(folder, fn)
            img = cv2.imread(path)
            if img is None:
                continue
            
            faces = detect_faces(img, method=detection_method)
            
            if not faces:
                continue
            
            emb = crop_face_and_embed(img, faces[0])
            if emb is None:
                continue
            
            X.append(emb)
            y.append(int(sid))
            images_processed += 1
        
        print(f"   ✅ Processed {images_processed} images for student {sid}")
        
        processed += 1
        if progress_callback:
            pct = int((processed / total_students) * 75)
            progress_callback(pct, f"Processed {processed}/{total_students} students ({images_processed} images for {sid})")

    if len(X) == 0:
        print("\n❌ No training data found!")
        if progress_callback:
            progress_callback(0, "No training data found!")
        return False

    X = np.stack(X)
    y = np.array(y)
    
    print(f"\n📊 Training data: {len(X)} samples, {len(np.unique(y))} classes")
    print(f"   Classes (student IDs): {np.unique(y)}")
    
    if progress_callback:
        progress_callback(80, f"Training RandomForest with {len(X)} samples...")

    clf = RandomForestClassifier(
        n_estimators=200, 
        max_depth=20,
        min_samples_split=2,
        min_samples_leaf=1,
        n_jobs=-1, 
        random_state=42
    )
    clf.fit(X, y)
    
    print(f"\n✅ Model trained! Classes in model: {clf.classes_}")
    
    if progress_callback:
        progress_callback(95, "Saving model...")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    
    print(f"✅ Model saved to: {MODEL_PATH}")

    if progress_callback:
        progress_callback(100, f"Training complete! Classes: {list(clf.classes_)}")
    
    print(f"\n{'='*50}")
    print("🎉 TRAINING COMPLETE!")
    print(f"{'='*50}\n")
    
    return True

# =============== USER MODEL ===============

class User:
    """User model for JWT authentication"""
    
    @staticmethod
    def init_users_table():
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT UNIQUE NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        password_hash TEXT NOT NULL,
                        role TEXT DEFAULT 'user',
                        created_at TEXT
                    )""")
        conn.commit()
        conn.close()
    
    @staticmethod
    def create_user(username, email, password, role='user'):
        import datetime
        password_hash = generate_password_hash(password)
        created_at = datetime.datetime.utcnow().isoformat()
        
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        try:
            c.execute(
                "INSERT INTO users (username, email, password_hash, role, created_at) VALUES (?, ?, ?, ?, ?)",
                (username, email, password_hash, role, created_at)
            )
            user_id = c.lastrowid
            conn.commit()
            conn.close()
            return user_id
        except sqlite3.IntegrityError:
            conn.close()
            return None
    
    @staticmethod
    def find_by_username(username):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "SELECT id, username, email, password_hash, role, created_at FROM users WHERE username=?",
            (username,)
        )
        row = c.fetchone()
        conn.close()
        
        if row:
            return {
                'id': row[0],
                'username': row[1],
                'email': row[2],
                'password_hash': row[3],
                'role': row[4],
                'created_at': row[5]
            }
        return None
    
    @staticmethod
    def find_by_id(user_id):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute(
            "SELECT id, username, email, role, created_at FROM users WHERE id=?",
            (user_id,)
        )
        row = c.fetchone()
        conn.close()
        
        if row:
            return {
                'id': row[0],
                'username': row[1],
                'email': row[2],
                'role': row[3],
                'created_at': row[4]
            }
        return None
    
    @staticmethod
    def check_password(password_hash, password):
        return check_password_hash(password_hash, password)
    
    @staticmethod
    def email_exists(email):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id FROM users WHERE email=?", (email,))
        exists = c.fetchone() is not None
        conn.close()
        return exists
    
    @staticmethod
    def get_all_users():
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id, username, email, role, created_at FROM users ORDER BY id DESC")
        rows = c.fetchall()
        conn.close()
        
        users = []
        for row in rows:
            users.append({
                'id': row[0],
                'username': row[1],
                'email': row[2],
                'role': row[3],
                'created_at': row[4]
            })
        return users
    
    @staticmethod
    def delete_user(user_id):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("DELETE FROM users WHERE id=?", (user_id,))
        deleted = c.rowcount > 0
        conn.commit()
        conn.close()
        return deleted


# =============== DEBUG FUNCTIONS ===============

def debug_model():
    """Debug function to check model status"""
    print("\n" + "="*50)
    print("🔍 MODEL DEBUG INFO")
    print("="*50)
    
    if os.path.exists(MODEL_PATH):
        print(f"✅ Model file exists: {MODEL_PATH}")
        try:
            clf = load_model_if_exists()
            if clf:
                print(f"   Classes: {clf.classes_}")
        except Exception as e:
            print(f"❌ Error loading model: {e}")
    else:
        print(f"❌ Model file NOT found: {MODEL_PATH}")
    
    print(f"\n📁 Database: {DB_PATH}")
    if os.path.exists(DB_PATH):
        conn = sqlite3.connect(DB_PATH)
        c = conn.cursor()
        c.execute("SELECT id, name, student_code FROM students")
        students = c.fetchall()
        conn.close()
        print(f"   Students in DB: {students}")
    
    dataset_dir = os.path.join(APP_DIR, "dataset")
    print(f"\n📁 Dataset: {dataset_dir}")
    if os.path.exists(dataset_dir):
        folders = os.listdir(dataset_dir)
        print(f"   Folders: {folders}")
    
    print("="*50 + "\n")

if __name__ == "__main__":
    debug_model()

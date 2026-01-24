import os
import sqlite3
from datetime import datetime
from flask import Flask, render_template_string, request, redirect, session, url_for
import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ---------------- CONFIG ----------------
app = Flask(__name__)
app.secret_key = "supersecretkey"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
DB_NAME = "crowd_counter.db"

model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30, n_init=3, max_iou_distance=0.7)

# ---------------- DATABASE ----------------
def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE,
        password TEXT,
        is_admin INTEGER DEFAULT 0
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS uploads (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        filename TEXT,
        count INTEGER,
        timestamp TEXT
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        action TEXT,
        timestamp TEXT
    )''')
    conn.commit()
    conn.close()

init_db()

# ---------------- HELPERS ----------------
def get_db():
    conn = sqlite3.connect(DB_NAME)
    conn.row_factory = sqlite3.Row
    return conn

def log_action(action):
    conn = get_db()
    c = conn.cursor()
    c.execute("INSERT INTO logs VALUES (NULL, ?, ?)", (action, datetime.now()))
    conn.commit()
    conn.close()

def get_theme():
    return session.get("theme", "light")

def process_video(path):
    cap = cv2.VideoCapture(path)
    max_people = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame)
        count = 0
        for r in results:
            if hasattr(r, "boxes"):
                for cls in r.boxes.cls:
                    if int(cls) == 0:
                        count += 1
        max_people = max(max_people, count)
    cap.release()
    return max_people

# ---------------- THEME ROUTE ----------------
@app.route("/set_theme", methods=["POST"])
def set_theme():
    session["theme"] = request.form.get("theme", "light")
    return redirect(request.referrer or url_for("login"))

# ---------------- ROUTES ----------------
@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("admin_dashboard" if session.get("is_admin") else "user_dashboard"))
    return redirect(url_for("login"))

# ---------------- REGISTER ----------------
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        account_type = request.form["account_type"]
        admin_code = request.form.get("admin_code", "")
        is_admin = 1 if account_type == "Admin" and admin_code == "SECRETADMIN123" else 0
        conn = get_db()
        try:
            conn.execute("INSERT INTO users VALUES (NULL, ?, ?, ?)", (username, password, is_admin))
            conn.commit()
            log_action(f"{account_type} registered: {username}")
            return redirect(url_for("login"))
        except:
            return "Username already exists"
    return render_template_string(TEMPLATE_REGISTER, theme=get_theme())

# ---------------- LOGIN ----------------
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        user = get_db().execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (request.form["username"], request.form["password"])
        ).fetchone()
        if user:
            session.update({
                "user_id": user["id"],
                "username": user["username"],
                "is_admin": user["is_admin"]
            })
            log_action(f"User logged in: {user['username']}")
            return redirect(url_for("index"))
        return "Invalid credentials"
    return render_template_string(TEMPLATE_LOGIN, theme=get_theme())

# ---------------- USER DASHBOARD ----------------
@app.route("/user_dashboard", methods=["GET", "POST"])
def user_dashboard():
    if "user_id" not in session or session.get("is_admin"):
        return redirect(url_for("login"))

    conn = get_db()
    if request.method == "POST":
        file = request.files["file"]
        filename = datetime.now().strftime("%Y%m%d%H%M%S_") + file.filename
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)
        count = process_video(path)
        conn.execute("INSERT INTO uploads VALUES (NULL, ?, ?, ?, ?)",
                     (session["user_id"], filename, count, datetime.now()))
        conn.commit()
        log_action(f"User uploaded {filename}")

    uploads = conn.execute("SELECT * FROM uploads WHERE user_id=?", (session["user_id"],)).fetchall()
    return render_template_string(TEMPLATE_USER, uploads=uploads, username=session["username"], theme=get_theme())

# ---------------- ADMIN DASHBOARD ----------------
@app.route("/admin_dashboard", methods=["GET", "POST"])
def admin_dashboard():
    if "user_id" not in session or not session.get("is_admin"):
        return "Access Denied"

    conn = get_db()
    if request.method == "POST":
        file = request.files["file"]
        filename = datetime.now().strftime("%Y%m%d%H%M%S_") + file.filename
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)
        count = process_video(path)
        conn.execute("INSERT INTO uploads VALUES (NULL, ?, ?, ?, ?)",
                     (session["user_id"], filename, count, datetime.now()))
        conn.commit()
        log_action(f"Admin uploaded {filename}")

    users = conn.execute("SELECT * FROM users").fetchall()
    uploads = conn.execute("SELECT * FROM uploads").fetchall()
    logs = conn.execute("SELECT * FROM logs ORDER BY timestamp DESC").fetchall()
    return render_template_string(
        TEMPLATE_ADMIN,
        users=users,
        uploads=uploads,
        logs=logs,
        username=session["username"],
        theme=get_theme()
    )

# ---------------- LOGOUT ----------------
@app.route("/logout")
def logout():
    log_action(f"User logged out: {session.get('username')}")
    session.clear()
    return redirect(url_for("login"))

# ---------------- HTML TEMPLATES ----------------
BASE_STYLE = """
<style>
body{font-family:Arial;background:{{'#121212' if theme=='dark' else '#fff'}};color:{{'#fff' if theme=='dark' else '#000'}}}
table{width:100%;border-collapse:collapse}
td,th{border:1px solid {{'#555' if theme=='dark' else '#000'}};padding:8px}
a{color:{{'#90caf9' if theme=='dark' else 'blue'}}}
</style>
<form method="post" action="/set_theme">
<select name="theme" onchange="this.form.submit()">
<option value="light" {% if theme=='light' %}selected{% endif %}>Light</option>
<option value="dark" {% if theme=='dark' %}selected{% endif %}>Dark</option>
</select>
</form>
"""

TEMPLATE_LOGIN = BASE_STYLE + """
<h2>Login</h2>
<form method="post">
<input name="username" required>
<input type="password" name="password" required>
<input type="submit">
</form>
<a href="/register">Register</a>
"""

TEMPLATE_REGISTER = BASE_STYLE + """
<h2>Register</h2>
<form method="post">
<input name="username" required>
<input type="password" name="password" required>
<select name="account_type">
<option>User</option><option>Admin</option>
</select>
<input name="admin_code">
<input type="submit">
</form>
"""

TEMPLATE_USER = BASE_STYLE + """
<h2>User Dashboard - {{username}}</h2>
<form method="post" enctype="multipart/form-data">
<input type="file" name="file" required>
<input type="submit">
</form>
<table>
<tr><th>File</th><th>Count</th><th>Time</th></tr>
{% for u in uploads %}
<tr><td>{{u.filename}}</td><td>{{u.count}}</td><td>{{u.timestamp}}</td></tr>
{% endfor %}
</table>
<a href="/logout">Logout</a>
"""

TEMPLATE_ADMIN = BASE_STYLE + """
<h2>Admin Dashboard - {{username}}</h2>
<form method="post" enctype="multipart/form-data">
<input type="file" name="file" required>
<input type="submit">
</form>

<h3>Users</h3>
<table>
<tr><th>ID</th><th>Name</th><th>Admin</th></tr>
{% for u in users %}
<tr><td>{{u.id}}</td><td>{{u.username}}</td><td>{{u.is_admin}}</td></tr>
{% endfor %}
</table>

<h3>Uploads</h3>
<table>
<tr><th>User</th><th>File</th><th>Count</th><th>Time</th></tr>
{% for u in uploads %}
<tr><td>{{u.user_id}}</td><td>{{u.filename}}</td><td>{{u.count}}</td><td>{{u.timestamp}}</td></tr>
{% endfor %}
</table>

<h3>Logs</h3>
<table>
<tr><th>Action</th><th>Time</th></tr>
{% for l in logs %}
<tr><td>{{l.action}}</td><td>{{l.timestamp}}</td></tr>
{% endfor %}
</table>

<a href="/logout">Logout</a>
"""

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)

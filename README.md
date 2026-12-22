# SmartGate AI v4

[Open the browser demo](https://nishant3026.github.io/Number-Plate-Detection-App/) · The demo runs in your browser. Server features require the local setup below.

## Intelligent Vehicle Access Control Ecosystem — Elite Professional Edition

> **SmartGate AI** is a next-generation AI-powered intelligent vehicle access control platform designed for modern smart infrastructures. Combining YOLOv8 computer vision, real-time camera streaming, futuristic SaaS-level UI, intelligent analytics, visitor QR management, emergency blacklist monitoring, and production-grade security — it delivers an investor-demo-ready, startup-grade smart security ecosystem.

---

## ✨ Feature Highlights

| Category | Feature |
|----------|---------|
| 🤖 **AI Detection** | YOLOv8 (custom model) + EasyOCR, 5-version OCR pipeline |
| 🔐 **Security** | PBKDF2-SHA256 hashing, login lockout, session timeout, .env secrets |
| 📷 **Camera** | Browser cam, Android IP Webcam, server webcam, RTSP — all supported |
| 📊 **Analytics** | Hourly chart, 7-day trend, avg confidence, live system status bar |
| 🚨 **Blacklist Alert** | Full-width red banner, siren flash, 3-beep audio alert |
| 🪪 **Visitor QR** | QR generation, expiry time, download PNG, verification |
| ⬇ **Export** | CSV (utf-8-sig) + .xlsx Excel (blue headers, red BL rows) |
| 🌐 **PWA** | Installable, service worker, offline splash |
| 📱 **Responsive** | Mobile, tablet, laptop, desktop |
| 🧹 **Auto Cleanup** | APScheduler — expired visitors + old uploads auto-deleted |
| ⚡ **Performance** | Frame throttle, reconnect, MJPEG buffer=1, skeleton loaders |
| 🎨 **UI** | Premium glassmorphism, animated counters, scan overlay, AI pulse |

---

## 📁 Project Structure

```
SmartGate_AI_v4/
├── backend/
│   ├── app.py                             ← Flask entry point
│   ├── database.py                        ← SQLAlchemy models
│   ├── detector.py                        ← YOLOv8 + EasyOCR engine
│   ├── camera_config.py                   ← Threaded camera engine
│   ├── requirements.txt
│   ├── .env.example                       ← Copy to .env
│   ├── models/
│   │   └── license_plate_detector.pt      ← (optional) custom model
│   └── routes/
│       └── api.py                         ← All 21 REST endpoints
├── frontend/
│   ├── login.html                         ← Split-panel premium login
│   ├── dashboard.html                     ← Main control center
│   ├── vehicles.html                      ← CRUD + live search
│   ├── events.html                        ← Event log + filters
│   ├── style.css                          ← Ultimate light theme
│   ├── script.js                          ← Shared utilities
│   ├── service-worker.js                  ← PWA offline
│   ├── manifest.json
│   └── assets/icon-192.png, icon-512.png
├── db/gate_system.db                      ← SQLite (auto-created)
├── uploads/
│   ├── detections/                        ← Full frame captures
│   ├── plates/                            ← Cropped plate images
│   ├── blacklist/
│   └── visitors/
├── screenshots/                           ← Add your screenshots
├── logs/
├── setup.bat                              ← One-click Windows setup
└── run.bat                                ← One-click start
```

---

## 🚀 Quick Start (Windows)

```cmd
REM Step 1 — Setup (run once)
double-click setup.bat

REM Step 2 — Run
double-click run.bat

REM Step 3 — Open browser
http://localhost:5000
Set your own DEFAULT_ADMIN_PASSWORD and SECRET_KEY in backend/.env before starting.
```

### Manual (VS Code Terminal)
```cmd
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

---

## 🔑 Environment Variables

Copy `.env.example` to `.env` and edit:

```env
SECRET_KEY=replace-before-running
MAX_LOGIN_ATTEMPTS=5
LOCKOUT_MINUTES=15
SESSION_HOURS=8
CLEANUP_DAYS=30
DEFAULT_ADMIN_USERNAME=admin
DEFAULT_ADMIN_PASSWORD=replace-before-running
DETECTION_CONF=0.20
```

---

## 🤖 Custom YOLO Model

Place your trained model at:
```
backend/models/license_plate_detector.pt
```
If found → used automatically. Otherwise falls back to `yolov8n.pt`.
Active model shown in Dashboard system bar.

---

## 📷 Camera Setup

### Browser Webcam (Laptop)
Dashboard → Browser Cam → ▶ Start Camera → 📸 Detect Plate

### Android IP Webcam
1. Install **IP Webcam** from Google Play
2. Start server in app → note IP:Port (e.g. `192.168.1.5:8080`)
3. Dashboard → IP Webcam tab → enter IP → Connect

**Tip:** Set app quality to 40%, resolution 640×480, codec MJPEG

### Mobile Browser (HTTPS Required)
```cmd
# Install ngrok: https://ngrok.com
ngrok http 5000
# Use https://xxx.ngrok.io on mobile browser
```

---

## 🌐 API Reference

| Method | Endpoint | Auth | Description |
|--------|----------|------|-------------|
| POST | `/api/login` | ✗ | Admin login |
| POST | `/api/logout` | ✓ | Clear session |
| GET | `/api/me` | ✓ | Current admin |
| POST | `/api/change-password` | ✓ | Change password |
| GET | `/api/status` | ✓ | System + camera health |
| POST | `/api/detect-plate` | ✓ | AI detection from image |
| GET | `/api/vehicles` | ✓ | Search/filter vehicles |
| POST | `/api/register-vehicle` | ✓ | Register vehicle |
| DELETE | `/api/vehicles/<id>` | ✓ | Remove vehicle |
| GET | `/api/gate-events` | ✓ | Event log with filters |
| GET | `/api/analytics` | ✓ | Dashboard analytics |
| GET | `/api/blacklist` | ✓ | Get blacklist |
| POST | `/api/blacklist` | ✓ | Add to blacklist |
| DELETE | `/api/blacklist/<id>` | ✓ | Remove from blacklist |
| POST | `/api/visitor-pass` | ✓ | Create QR pass |
| GET | `/api/visitors` | ✓ | List passes |
| GET | `/api/export/events` | ✓ | CSV export |
| GET | `/api/export/events/xlsx` | ✓ | Excel export |
| GET | `/api/export/vehicles` | ✓ | Vehicles CSV |

---

## 📱 Mobile Access

Find PC IP:
```cmd
ipconfig
# Look for IPv4 Address: 192.168.1.X
```
Open on phone: `http://192.168.1.X:5000`

---

## 🐛 Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError` | Re-run `pip install -r requirements.txt` |
| Port 5000 busy | Change `port=5001` in `app.py` |
| Camera permission denied | Browser Settings → Allow Camera |
| YOLO slow first run | Downloads ~6MB model — wait once |
| IP camera lag | Reduce quality to 40%, res to 320×240 |
| Login fails | Check terminal — DB should show "✓ Database ready" |
| Excel fails | `pip install openpyxl` |
| Mobile camera blocked | Use ngrok HTTPS URL |

---

## 🚀 Deployment

### Local Network (works now)
All same-WiFi devices: `http://YOUR_PC_IP:5000`

### Render.com (Free Cloud)
1. Push to GitHub
2. New Web Service → connect repo
3. Build: `pip install -r backend/requirements.txt`
4. Start: `cd backend && python app.py`
5. Add env var: `SECRET_KEY=your-secret`

---

## 🔮 Future Scope
- Multi-gate / multi-camera support
- Face recognition combined with plate detection
- SMS / Telegram alerts on blacklist detection
- Raspberry Pi GPIO barrier control
- PostgreSQL / MySQL migration
- React Native mobile app
- ANPR model trained on Indian plate dataset
- WebRTC ultra-low latency streaming

---

## 🛠️ VS Code Setup

**Version:** VS Code 1.89+

**Extensions:**
- `ms-python.python` — Python
- `ms-python.vscode-pylance` — Pylance
- `rangav.vscode-thunder-client` — API testing
- `qwtel.sqlite-viewer` — SQLite browser

---

*Built with ❤️ using Flask · YOLOv8 · EasyOCR · Socket.IO · Chart.js · PWA*

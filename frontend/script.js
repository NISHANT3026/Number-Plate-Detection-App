/* ============================================================
   SmartGate AI v4 — script.js
   Shared utilities: API, toasts, alerts, camera, helpers
   ============================================================ */

/* ── API wrapper ─────────────────────────────────────────── */
async function api(url, opts = {}) {
  try {
    const r = await fetch(url, {
      credentials: "include",
      headers: { "Content-Type": "application/json", ...(opts.headers||{}) },
      ...opts,
    });
    if (r.status === 401) { window.location.href = "/"; return null; }
    return r;
  } catch {
    showToast("Connection Error", "Server unreachable", "danger");
    return null;
  }
}

/* ── Toast notifications ─────────────────────────────────── */
function showToast(title, body="", type="info", duration=5000) {
  let stack = document.getElementById("toastStack");
  if (!stack) {
    stack = document.createElement("div");
    stack.id = "toastStack"; stack.className = "toast-stack";
    document.body.appendChild(stack);
  }

  const t = document.createElement("div");
  t.className = `toast ${type}`;
  t.innerHTML = `
    <div class="toast-head">
      <span class="toast-title">${title}</span>
      <button class="toast-close" onclick="this.closest('.toast').remove()">✕</button>
    </div>
    ${body ? `<div class="toast-body">${body}</div>` : ""}
    <div class="toast-sub">${new Date().toLocaleTimeString("en-IN")}</div>`;
  stack.appendChild(t);

  if (duration > 0) {
    setTimeout(() => {
      t.style.cssText = "opacity:0;transform:translateX(24px);transition:all 0.3s ease";
      setTimeout(() => t.remove(), 300);
    }, duration);
  }
}

/* ── Blacklist emergency alert ───────────────────────────── */
function showBlacklistAlert(plate, reason="", threatLevel="medium") {
  // Play two-tone siren beep
  try {
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    const beep = (freq, start, dur) => {
      const o = ctx.createOscillator();
      const g = ctx.createGain();
      o.connect(g); g.connect(ctx.destination);
      o.frequency.value = freq;
      g.gain.setValueAtTime(0.3, ctx.currentTime + start);
      g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + start + dur);
      o.start(ctx.currentTime + start);
      o.stop(ctx.currentTime + start + dur);
    };
    beep(880, 0, 0.4); beep(660, 0.5, 0.4); beep(880, 1.0, 0.4);
  } catch(_) {}

  // Show full-width emergency banner
  let b = document.getElementById("alertBanner");
  if (!b) {
    b = document.createElement("div");
    b.id = "alertBanner"; b.className = "alert-banner";
    b.innerHTML = `
      <span class="alert-siren">🚨</span>
      <div class="alert-banner-body">
        <div class="alert-banner-title">⛔ BLACKLISTED VEHICLE DETECTED</div>
        <div id="alertPlate" class="alert-banner-plate"></div>
        <div id="alertReason" class="alert-banner-reason"></div>
      </div>
      <button class="alert-banner-close"
        onclick="document.getElementById('alertBanner').classList.remove('show')">✕</button>`;
    document.body.appendChild(b);
  }

  document.getElementById("alertPlate").textContent  = plate;
  document.getElementById("alertReason").textContent =
    reason || `Threat Level: ${(threatLevel||"unknown").toUpperCase()} — Do NOT allow entry`;
  b.classList.add("show");
  setTimeout(() => b.classList.remove("show"), 12000);
}

/* ── Modal helpers ───────────────────────────────────────── */
function openModal(id)  { document.getElementById(id)?.classList.add("open"); }
function closeModal(id) { document.getElementById(id)?.classList.remove("open"); }

document.addEventListener("click", e => {
  if (e.target.classList.contains("modal-overlay")) e.target.classList.remove("open");
});
document.addEventListener("keydown", e => {
  if (e.key === "Escape")
    document.querySelectorAll(".modal-overlay.open").forEach(m => m.classList.remove("open"));
});

/* ── Loading state helpers ───────────────────────────────── */
function setLoading(btn, on, text="Loading…") {
  if (!btn) return;
  if (on) {
    btn._orig    = btn.innerHTML;
    btn._origDis = btn.disabled;
    btn.disabled = true;
    btn.innerHTML = `<div class="spinner"></div>${text}`;
  } else if (btn._orig !== undefined) {
    btn.innerHTML = btn._orig;
    btn.disabled  = btn._origDis;
  }
}

function showCardLoading(card, text="Loading…") {
  if (!card) return;
  let ov = card.querySelector(".loading-overlay");
  if (!ov) {
    ov = document.createElement("div");
    ov.className = "loading-overlay";
    card.style.position = "relative";
    card.appendChild(ov);
  }
  ov.innerHTML = `<div class="spinner dark"></div>${text}`;
  ov.classList.add("show");
}

function hideCardLoading(card) {
  card?.querySelector(".loading-overlay")?.classList.remove("show");
}

/* ── Animated counter ────────────────────────────────────── */
function animateCounter(el, targetVal, duration=800) {
  if (!el) return;
  const start = parseInt(el.textContent) || 0;
  const target = parseInt(targetVal) || 0;
  if (start === target) { el.textContent = target; return; }

  const step  = (target - start) / (duration / 16);
  let   current = start;

  const tick = () => {
    current += step;
    if ((step > 0 && current >= target) || (step < 0 && current <= target)) {
      el.textContent = target;
      return;
    }
    el.textContent = Math.round(current);
    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ── Logout ──────────────────────────────────────────────── */
async function logout() {
  try { await api("/api/logout", { method:"POST" }); } finally { window.location.href="/"; }
}

/* ── Clock ───────────────────────────────────────────────── */
function startClock(id) {
  const el = document.getElementById(id);
  if (!el) return;
  const tick = () => el.textContent = new Date().toLocaleString("en-IN",{
    weekday:"short",day:"numeric",month:"short",year:"numeric",
    hour:"2-digit",minute:"2-digit",second:"2-digit",
  });
  tick(); setInterval(tick, 1000);
}

/* ── Socket.IO ───────────────────────────────────────────── */
function connectSocket(onPlate) {
  if (typeof io === "undefined") { console.warn("[WS] Socket.IO not loaded"); return null; }
  const socket = io({ transports:["websocket","polling"] });

  socket.on("connect", () => {
    const b = document.getElementById("wsBadge");
    if (b) { b.dataset.socketConnected="1"; b.className="s-pill live"; b.innerHTML='<div class="pulse"></div><span>LIVE</span>'; }
  });
  socket.on("disconnect", () => {
    const b = document.getElementById("wsBadge");
    if (b) { delete b.dataset.socketConnected; b.className="s-pill offline"; b.innerHTML='<div class="pulse"></div><span>OFFLINE</span>'; }
  });
  if (onPlate) socket.on("plate_detected", onPlate);
  return socket;
}

/* ── Camera helpers ──────────────────────────────────────── */
async function startBrowserCamera(videoEl) {
  if (!navigator.mediaDevices?.getUserMedia)
    throw new Error("Camera API not supported in this browser");

  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video:{ facingMode:"environment", width:{ideal:1280}, height:{ideal:720}, frameRate:{ideal:30} }, audio:false,
    });
    videoEl.srcObject = stream;
    return stream;
  } catch(e) {
    const msg = {
      NotAllowedError:  "Camera access denied — allow permission in browser settings",
      NotFoundError:    "No camera found — plug in a webcam",
      NotReadableError: "Camera in use by another app — close it and retry",
    }[e.name] || `Camera error: ${e.message}`;
    throw new Error(msg);
  }
}

function captureFromVideo(videoEl) {
  if (!videoEl.videoWidth) throw new Error("Video not ready — wait a moment");
  const c = document.createElement("canvas");
  c.width = videoEl.videoWidth; c.height = videoEl.videoHeight;
  c.getContext("2d").drawImage(videoEl, 0, 0);
  return c.toDataURL("image/jpeg", 0.85);
}

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));

async function captureBurstFromVideo(videoEl, count = 4, gapMs = 130) {
  const images = [];
  for (let i = 0; i < count; i += 1) {
    images.push(captureFromVideo(videoEl));
    if (i < count - 1) await sleep(gapMs);
  }
  return images;
}

async function detectPlateFromB64(b64) {
  const r = await api("/api/detect-plate",{ method:"POST", body:JSON.stringify({image:b64}) });
  if (!r) throw new Error("No response from server");
  return r.json();
}

async function detectPlateBurstFromB64(images) {
  const r = await api("/api/detect-plate",{ method:"POST", body:JSON.stringify({images}) });
  if (!r) throw new Error("No response from server");
  return r.json();
}

/* ── Render helpers ──────────────────────────────────────── */
function statusBadge(isBl, isAuth) {
  if (isBl)   return '<span class="badge badge-red">⚠ Blacklisted</span>';
  if (isAuth) return '<span class="badge badge-green">✓ Authorized</span>';
  return '<span class="badge badge-yellow">? Unknown</span>';
}

function confBar(pct) {
  const v = Math.min(100, Math.max(0, pct||0));
  return `<div class="conf-bar">
    <div class="conf-track"><div class="conf-fill" style="width:${v}%"></div></div>
    <span class="conf-label">${v.toFixed(0)}%</span>
  </div>`;
}

/* ── Date helpers ─────────────────────────────────────────── */
const fmtTime     = iso => iso ? new Date(iso).toLocaleTimeString("en-IN",{hour:"2-digit",minute:"2-digit"}) : "—";
const fmtDate     = iso => iso ? new Date(iso).toLocaleDateString("en-IN",{day:"2-digit",month:"short",year:"numeric"}) : "—";
const fmtDateTime = iso => iso ? new Date(iso).toLocaleString("en-IN",{day:"2-digit",month:"short",hour:"2-digit",minute:"2-digit",second:"2-digit"}) : "—";

/* ── System status updater ───────────────────────────────── */
async function refreshSystemStatus() {
  const r = await api("/api/status");
  if (!r) return;
  const d = await r.json();

  // AI engine indicator
  setSysIndicator("sysAI",
    d.model_ready ? "ok" : "warn",
    d.model_ready ? "AI Ready" : "AI Loading…");

  // Camera indicator
  const localCam = window.smartgateClientCamera?.active;
  const camRunning = localCam || d.camera?.running;
  const camLabel = localCam
    ? `${window.smartgateClientCamera.mode || "Browser"} Cam`
    : (d.camera?.running ? `Camera ${d.camera.fps||0}fps` : "Camera Off");
  setSysIndicator("sysCam",
    camRunning ? "active" : "offline",
    camLabel);

  setSysIndicator("sysDB", "ok", "Records Ready");

  setSysIndicator("sysAPI", "ok", "System Online");
  const wsBadge = document.getElementById("wsBadge");
  if (wsBadge && !wsBadge.dataset.socketConnected) {
    wsBadge.className = "s-pill live";
    wsBadge.innerHTML = '<div class="pulse"></div><span>LIVE</span>';
  }

  // FPS display
  const fpsEl = document.getElementById("fpsDisplay");
  if (fpsEl) fpsEl.textContent = localCam ? camLabel : `${d.camera?.fps||0} FPS`;

  const mb = document.getElementById("modelBadge");
  if (mb) mb.style.display = "none";
}

function setSysIndicator(id, status, label) {
  const el = document.getElementById(id);
  if (!el) return;
  const dot  = el.querySelector(".sys-dot");
  const span = el.querySelector("span");
  if (dot)  { dot.className = `sys-dot ${status}`; }
  if (span) span.textContent = label;
}

/* ── PWA install ─────────────────────────────────────────── */
let _pwa = null;
window.addEventListener("beforeinstallprompt", e => {
  e.preventDefault(); _pwa = e;
  document.getElementById("installBtn")?.style.setProperty("display","flex");
});
function installPWA() {
  if (!_pwa) return;
  _pwa.prompt();
  _pwa.userChoice.then(() => { _pwa = null; });
}

/* ── Service worker ──────────────────────────────────────── */
if ("serviceWorker" in navigator) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("/service-worker.js")
      .catch(e => console.warn("[SW] Failed:", e));
  });
}

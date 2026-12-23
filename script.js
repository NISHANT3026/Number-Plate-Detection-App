/* ============================================================
   SmartGate AI v4 — script.js
   Shared utilities: API, toasts, alerts, camera, helpers
   ============================================================ */

/* ── API wrapper ─────────────────────────────────────────── */

const sampleDate = () => new Date().toISOString();
const sampleStore = 'smartgate.sample.v2';
let records = {vehicles:['MH12AB1234','DL04CD2020','KA01XY9000'].map((plate_number,i)=>({id:i+1,plate_number,owner_name:'Demo Driver '+(i+1),owner_category:'Staff',vehicle_type:'Car',department:'Operations',make_model:'Hatchback',parking_slot:'A-'+(i+1),entry_count:1,registered_at:sampleDate()})),events:[],blocked:[],passes:[]};
function saveDemo(){try {sessionStorage.setItem(sampleStore,JSON.stringify(records))}catch{}}
function record(plate_number,visitor=false){
 const prior=records.events.find(e=>e.plate_number===plate_number);
 const is_blacklisted=records.blocked.includes(plate_number);
 const direction=prior?.direction==='ENTRY'?'EXIT':'ENTRY';
 const event={id:records.events.length+1,plate_number,is_authorized:!is_blacklisted && (visitor||records.vehicles.some(v=>v.plate_number===plate_number)),is_blacklisted,direction,event_type:is_blacklisted?'ALERT':visitor?'VISITOR':direction,timestamp:sampleDate(),detect_method:'Sample',confidence:98};
 records.events.unshift(event);saveDemo();return event;
}
try{records=JSON.parse(sessionStorage.getItem(sampleStore))||records}catch{}
if(!records.events.length){record('DL04CD2020');record('KA01XY9000')}
function demoScan(){
 const v=records.vehicles[0]||{plate_number:'MH12AB1234'};
 const e=record(v.plate_number);
 if(e.direction==='ENTRY')v.entry_count++;
 saveDemo();showDetection({...v,...e,plate:e.plate_number,owner:v.owner_name,method:'Sample'});
 showToast('Sample '+e.event_type,e.plate_number,'info');refreshDashboard();
}
async function api(url,opts={}){
 const u=new URL(url,location.origin), p=u.pathname.slice(5), get=k=>u.searchParams.get(k)||'';
 const body=JSON.parse(opts.body||'{}');
 for (const k in body)if(typeof body[k]==='string') body[k]=body[k].replace(/[<>&"'\x00-\x1f]/g,'').slice(0,100);
 const result=(v,status=200)=>new Response(JSON.stringify(v),{status});
 const fail=error=>result({error},400);
 const {events,vehicles,passes,blocked}=records;
 if(p==='me')return result({username:'Demo operator'});
 if(p==='analytics'){
  const vs=events.filter(x=>x.event_type==='VISITOR'), n=vs.filter(x=>x.direction==='ENTRY').length;
  return result({visitors_today:n,visitor_entries_today:n,visitor_exits_today:vs.length-n,recent_events:events.slice(0,8),
    hourly:Array.from({length:24},(_,hour)=>({hour,count:events.filter(e=>new Date(e.timestamp).getHours()===hour&&e.direction==='ENTRY').length})),
    weekly:[4,6,5,7,3,9,events.filter(e=>e.direction==='ENTRY').length].map((count,i)=>({date:new Date(Date.now()-(6-i)*86400000).toLocaleDateString('en',{weekday:'short'}),count}))});
 }
 if(p==='vehicles'||p==='gate-events'){
  const v=p==='vehicles', size=+get('limit')||20, start=(+get('page')-1)*size;
  const rows=v?vehicles.filter(x=>JSON.stringify(x).toLowerCase().includes(get('q').toLowerCase())&&(!get('type')||x.vehicle_type.toLowerCase()===get('type').toLowerCase())):events.filter(e=>(!get('type')||e.event_type===get('type'))&&(!get('blacklisted')||e.is_blacklisted)&&(!get('date')||e.timestamp.startsWith(get('date'))));
  if(v&&get('sort')==='name')rows.sort((a,b)=>a.owner_name.localeCompare(b.owner_name));
  return result({[v?'vehicles':'events']:rows.slice(start,start+size),total:rows.length,pages:Math.ceil(rows.length/size)});
 }
 if(p==='register-vehicle'){
  if(!/^[A-Z0-9 -]{3,16}$/i.test(body.plate_number)||vehicles.some(x=>x.plate_number===body.plate_number))return fail('Use a new sample plate.');
  vehicles.unshift({...body,id:Date.now(),registered_at:sampleDate(),entry_count:0});
 }
 if(p.startsWith('vehicles/'))records.vehicles=vehicles.filter(x=>x.id!==Number(p.split('/')[1]));
 if(p==='blacklist')blocked.push(body.plate_number);
 if(p==='visitor-pass'){
  const visitor={...body,qr_token:'demo-'+Date.now()}; passes.push(visitor);saveDemo();
  const qr=document.createElement('div');new QRCode(qr,{text:'SMARTGATE:VISITOR:'+visitor.qr_token,width:200,height:200});
  return result({visitor,qr_image:qr.querySelector('canvas').toDataURL()});
 }
 if(p==='visitor-scan'){
  const visitor=passes.find(v=>body.qr.split(':').pop()===v.qr_token);if(!visitor)return fail('Paste a visitor token created in this demo tab.');
  const event=record(visitor.plate_number||visitor.qr_token,true);return result({visitor,event,event_type:event.direction,message:'Sample visitor '+event.direction});
 }
 saveDemo();return result({success:true})
}
function exportData(table){
 const rows=records[table]; if(!rows.length)return showToast('No sample rows');
 const keys=Object.keys(rows[0]),quote=v=>'"'+String(v??'').replace(/"/g,'""').replace(/^([=+@\-\s])/,"'$1")+'"';
 const csv=[keys,...rows.map(r=>keys.map(k=>r[k]))].map(l=>l.map(quote).join(',')).join('\r\n');
 const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv'}));a.download=table+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),5000);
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
  try { await api("/api/logout", { method:"POST" }); } finally { window.location.href="./"; }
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
function connectSocket(){}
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
    d.model_ready ? "AI Ready" : "Sample data");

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

  setSysIndicator("sysAPI", "ok", "Browser demo");
  const wsBadge = document.getElementById("wsBadge");
  if (wsBadge && !wsBadge.dataset.socketConnected) {
    wsBadge.className = "s-pill live";
    wsBadge.innerHTML = '<div class="pulse"></div><span>DEMO</span>';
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

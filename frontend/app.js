const el = (id) => document.getElementById(id);

let currentSpots = [];
let drawing = false;
let startPt = null;
let dragCurrent = null;

function renderStatus(data) {
  el("kpi-free").textContent = String(data.vacant ?? 0);
  el("kpi-occupied").textContent = String(data.occupied ?? 0);
  el("kpi-total").textContent = String(data.total_spots ?? 0);
  el("kpi-rate").textContent = data.rate_available ? `${data.occupancy_pct}%` : "Unavailable";

  if (data.grafana_url) {
    el("grafana-link").href = data.grafana_url;
  }

  const chips = el("spot-chips");
  chips.innerHTML = "";
  for (const spot of data.spots || []) {
    const span = document.createElement("span");
    span.className = `chip ${spot.state}`;
    span.textContent = `${spot.spot_id}: ${spot.state}`;
    chips.appendChild(span);
  }

  const alertsList = el("alerts-list");
  const alerts = data.alerts || [];
  alertsList.innerHTML = "";
  if (alerts.length === 0) {
    const li = document.createElement("li");
    li.className = "muted";
    li.textContent = "No alerts triggered yet.";
    alertsList.appendChild(li);
  } else {
    for (const a of alerts) {
      const li = document.createElement("li");
      li.textContent = `${a.message} (${a.email_status}) — ${new Date(a.triggered_at).toLocaleTimeString()}`;
      alertsList.appendChild(li);
    }
  }
}

function connectSSE() {
  const pill = el("conn-pill");
  const es = new EventSource("/api/events");
  es.onopen = () => {
    pill.textContent = "Live SSE connected";
    pill.className = "pill ok";
  };
  es.onmessage = (evt) => {
    const msg = JSON.parse(evt.data);
    if (msg.type === "status") {
      renderStatus(msg.data);
    } else if (msg.type === "alert") {
      fetch("/api/status").then((r) => r.json()).then(renderStatus).catch(() => {});
    }
  };
  es.onerror = () => {
    pill.textContent = "Reconnecting SSE…";
    pill.className = "pill warn";
  };
}

// Video placeholder hide on frame load
const feedImg = el("video-feed");
feedImg.addEventListener("load", () => el("video-empty").classList.add("hidden"));

// --- Admin Auth ---
async function checkAuth() {
  try {
    const resp = await fetch("/auth/me");
    if (!resp.ok) throw new Error("Not signed in");
    const user = await resp.json();
    el("admin-badge").textContent = `Admin: ${user.username}`;
    el("admin-badge").classList.remove("hidden");
    el("open-login-btn").classList.add("hidden");
    el("logout-btn").classList.remove("hidden");
    el("admin-panel").classList.remove("hidden");
    await Promise.all([loadAdminSpots(), loadAdminSettings()]);
  } catch {
    el("admin-badge").classList.add("hidden");
    el("open-login-btn").classList.remove("hidden");
    el("logout-btn").classList.add("hidden");
    el("admin-panel").classList.add("hidden");
  }
}

const dialog = el("login-dialog");
el("open-login-btn").addEventListener("click", () => {
  el("login-error").textContent = "";
  dialog.showModal();
});
el("cancel-login-btn").addEventListener("click", () => dialog.close());

el("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  el("login-error").textContent = "";
  const resp = await fetch("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      username: el("login-user").value.trim(),
      password: el("login-pass").value,
    }),
  });
  if (!resp.ok) {
    el("login-error").textContent = "Invalid username or password.";
    return;
  }
  dialog.close();
  el("login-pass").value = "";
  await checkAuth();
});

el("logout-btn").addEventListener("click", async () => {
  await fetch("/auth/logout", { method: "POST" });
  await checkAuth();
});

// --- Admin Zone Canvas Editor ---
const canvas = el("zone-canvas");
const ctx = canvas.getContext("2d");

function drawZoneCanvas() {
  if (feedImg.complete && feedImg.naturalWidth > 0) {
    if (canvas.width !== feedImg.naturalWidth || canvas.height !== feedImg.naturalHeight) {
      canvas.width = feedImg.naturalWidth;
      canvas.height = feedImg.naturalHeight;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(feedImg, 0, 0, canvas.width, canvas.height);
  } else {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.fillStyle = "#1e293b";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
  }

  for (const spot of currentSpots) {
    const pts = spot.polygon;
    if (!pts || pts.length < 3) continue;
    ctx.strokeStyle = "#22c55e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(pts[0][0], pts[0][1]);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i][0], pts[i][1]);
    ctx.closePath();
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.font = "12px sans-serif";
    ctx.fillText(spot.spot_id, pts[0][0] + 4, Math.max(14, pts[0][1] - 4));
  }

  if (drawing && startPt && dragCurrent) {
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.strokeRect(
      startPt[0],
      startPt[1],
      dragCurrent[0] - startPt[0],
      dragCurrent[1] - startPt[1]
    );
  }
}

function canvasCoords(e) {
  const rect = canvas.getBoundingClientRect();
  return [
    Math.round(((e.clientX - rect.left) / rect.width) * canvas.width),
    Math.round(((e.clientY - rect.top) / rect.height) * canvas.height),
  ];
}

canvas.addEventListener("pointerdown", (e) => {
  drawing = true;
  startPt = canvasCoords(e);
  dragCurrent = startPt;
  drawZoneCanvas();
});

canvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  dragCurrent = canvasCoords(e);
  drawZoneCanvas();
});

canvas.addEventListener("pointerup", (e) => {
  if (!drawing || !startPt) return;
  drawing = false;
  const endPt = canvasCoords(e);
  const x1 = Math.min(startPt[0], endPt[0]);
  const y1 = Math.min(startPt[1], endPt[1]);
  const x2 = Math.max(startPt[0], endPt[0]);
  const y2 = Math.max(startPt[1], endPt[1]);

  if (x2 - x1 > 10 && y2 - y1 > 10) {
    const idInput = el("new-spot-id");
    const spotId = idInput.value.trim() || `P-${String(currentSpots.length + 1).padStart(2, "0")}`;
    currentSpots.push({
      spot_id: spotId,
      polygon: [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
    });
    idInput.value = "";
    renderAdminSpotsList();
  }
  drawZoneCanvas();
});

function renderAdminSpotsList() {
  const list = el("admin-spots-list");
  list.innerHTML = "";
  for (const s of currentSpots) {
    const li = document.createElement("li");
    li.textContent = `${s.spot_id} — ${JSON.stringify(s.polygon)}`;
    list.appendChild(li);
  }
}

async function loadAdminSpots() {
  const resp = await fetch("/api/spots");
  if (!resp.ok) return;
  currentSpots = (await resp.json()).map((s) => ({ spot_id: s.spot_id, polygon: s.polygon }));
  renderAdminSpotsList();
  drawZoneCanvas();
}

el("clear-last-spot-btn").addEventListener("click", () => {
  currentSpots.pop();
  renderAdminSpotsList();
  drawZoneCanvas();
});

el("clear-all-spots-btn").addEventListener("click", () => {
  currentSpots = [];
  renderAdminSpotsList();
  drawZoneCanvas();
});

function extractSpotsFromMask(img) {
  const off = document.createElement("canvas");
  off.width = img.naturalWidth;
  off.height = img.naturalHeight;
  const octx = off.getContext("2d", { willReadFrequently: true });
  octx.drawImage(img, 0, 0);

  const w = off.width;
  const h = off.height;
  const data = octx.getImageData(0, 0, w, h).data;
  const visited = new Uint8Array(w * h);
  const queue = new Int32Array(w * h);
  const boxes = [];

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const startIdx = y * w + x;
      if (visited[startIdx]) continue;
      if (data[startIdx * 4] <= 127) continue;

      let head = 0;
      let tail = 0;
      queue[tail++] = startIdx;
      visited[startIdx] = 1;

      let minX = x, maxX = x, minY = y, maxY = y;
      while (head < tail) {
        const idx = queue[head++];
        const cx = idx % w;
        const cy = (idx - cx) / w;
        if (cx < minX) minX = cx;
        if (cx > maxX) maxX = cx;
        if (cy < minY) minY = cy;
        if (cy > maxY) maxY = cy;

        const neighbors = [
          cx > 0 ? idx - 1 : -1,
          cx + 1 < w ? idx + 1 : -1,
          cy > 0 ? idx - w : -1,
          cy + 1 < h ? idx + w : -1,
        ];
        for (const nIdx of neighbors) {
          if (nIdx >= 0 && !visited[nIdx] && data[nIdx * 4] > 127) {
            visited[nIdx] = 1;
            queue[tail++] = nIdx;
          }
        }
      }

      const bw = maxX - minX + 1;
      const bh = maxY - minY + 1;
      if (bw >= 10 && bh >= 10) {
        boxes.push([minX, minY, maxX + 1, maxY + 1]);
      }
    }
  }

  const pad = Math.max(2, String(boxes.length).length);
  return boxes.map(([x1, y1, x2, y2], idx) => ({
    spot_id: `P-${String(idx + 1).padStart(pad, "0")}`,
    polygon: [[x1, y1], [x2, y1], [x2, y2], [x1, y2]],
  }));
}

el("import-mask-btn").addEventListener("click", () => {
  el("mask-file-input").value = "";
  el("mask-file-input").click();
});

el("mask-file-input").addEventListener("change", (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  const msg = el("spots-msg");
  msg.textContent = "Parsing mask…";
  msg.className = "form-msg";

  const img = new Image();
  const url = URL.createObjectURL(file);
  img.onload = () => {
    URL.revokeObjectURL(url);
    const extracted = extractSpotsFromMask(img);
    if (extracted.length === 0) {
      msg.textContent = "No white parking spot regions found in mask.";
      msg.classList.add("error");
      return;
    }
    currentSpots = extracted;
    renderAdminSpotsList();
    drawZoneCanvas();
    msg.textContent = `Loaded ${extracted.length} spot(s) from mask (${img.naturalWidth}x${img.naturalHeight}). Click "Save Zones" to persist.`;
    msg.classList.add("ok");
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    msg.textContent = "Failed to read mask image.";
    msg.classList.add("error");
  };
  img.src = url;
});

el("save-spots-btn").addEventListener("click", async () => {
  const msg = el("spots-msg");
  msg.textContent = "";
  msg.className = "form-msg";
  const resp = await fetch("/api/spots", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ spots: currentSpots }),
  });
  const body = await resp.json();
  if (!resp.ok) {
    msg.textContent = body.detail ? JSON.stringify(body.detail) : "Failed to save spots.";
    msg.classList.add("error");
    return;
  }
  msg.textContent = `Saved ${body.length} spot(s).`;
  msg.classList.add("ok");
  await loadAdminSpots();
});

// --- Admin Settings ---
async function loadAdminSettings() {
  const resp = await fetch("/api/settings");
  if (!resp.ok) return;
  const s = await resp.json();
  el("set-name").value = s.parking_name;
  el("set-type").value = s.source_type;
  el("set-uri").value = s.source_uri;
  el("set-thresh").value = s.threshold_pct;
  el("set-react").value = s.reactivation_pct;
  el("set-hold").value = s.hold_seconds;
  el("set-email").value = s.recipient_email;
}

el("settings-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = el("settings-msg");
  msg.textContent = "";
  msg.className = "form-msg";
  const payload = {
    parking_name: el("set-name").value.trim(),
    source_type: el("set-type").value,
    source_uri: el("set-uri").value.trim(),
    threshold_pct: Number(el("set-thresh").value),
    reactivation_pct: Number(el("set-react").value),
    hold_seconds: Number(el("set-hold").value),
    recipient_email: el("set-email").value.trim(),
  };
  const resp = await fetch("/api/settings", {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const body = await resp.json();
  if (!resp.ok) {
    msg.textContent = body.detail ? JSON.stringify(body.detail) : "Invalid settings.";
    msg.classList.add("error");
    return;
  }
  msg.textContent = "Settings updated.";
  msg.classList.add("ok");
});

// --- History Query (R7) ---
el("history-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const msg = el("history-msg");
  const out = el("history-results");
  msg.textContent = "";
  msg.className = "form-msg";
  out.innerHTML = "";

  const startVal = el("hist-start").value;
  const endVal = el("hist-end").value;
  if (!startVal || !endVal) {
    msg.textContent = "Please choose both start and end date/time.";
    msg.classList.add("error");
    return;
  }

  const startIso = new Date(startVal).toISOString();
  const endIso = new Date(endVal).toISOString();
  const resp = await fetch(`/api/history?start=${encodeURIComponent(startIso)}&end=${encodeURIComponent(endIso)}`);
  const body = await resp.json();
  if (!resp.ok) {
    msg.textContent = body.detail || "Invalid period.";
    msg.classList.add("error");
    return;
  }
  msg.textContent = `${body.count} observation(s) found.`;
  msg.classList.add("ok");
  for (const item of body.items.slice(-25)) {
    const row = document.createElement("div");
    row.textContent = `${item.observed_at} — ${item.spot_id}: ${item.state}`;
    out.appendChild(row);
  }
});

// Init
fetch("/api/status").then((r) => r.json()).then(renderStatus).catch(() => {});
connectSSE();
checkAuth();

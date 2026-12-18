"use strict";

const $ = (id) => document.getElementById(id);
let logSeq = 0;
let current = null; // { id, frames, idx }

async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}

function pill(el, text, cls) {
  el.textContent = text;
  el.className = "pill " + (cls || "");
}

async function refreshStatus() {
  try {
    const health = await fetch("/api/health").then((r) => r.json());
    pill($("health"), health.healthy ? "healthy" : "check hardware", health.healthy ? "ok" : "bad");
    const st = await api("GET", "/api/status");
    pill($("armed"), st.armed ? "armed" : "disarmed", st.armed ? "ok" : "warn");
    const rec = st.recorder.state;
    pill($("recorder"), rec, rec === "recording" || rec === "post_roll" ? "bad" : "");
    $("status").textContent = JSON.stringify(
      { running: st.running, frames: st.frames_processed, night_mode: st.night_mode, last: st.last_result },
      null, 2);
    const boxes = $("show-boxes").checked ? "?boxes=1&" : "?";
    $("live").src = "/api/live.png" + boxes + "t=" + Date.now();
  } catch (err) {
    $("status").textContent = String(err);
  }
}

async function refreshEvents() {
  const filter = $("filter").value;
  const data = await api("GET", "/api/events?limit=60" + (filter ? "&" + filter : ""));
  const list = $("event-list");
  list.replaceChildren();
  for (const ev of data.events) {
    const fig = document.createElement("figure");
    if (!ev.reviewed) fig.classList.add("unreviewed");
    const img = document.createElement("img");
    img.loading = "lazy";
    img.alt = ev.id;
    if (!ev.open) img.src = "/api/events/" + ev.id + "/preview.png";
    const cap = document.createElement("figcaption");
    const dirs = (ev.summary.directions || []).join(", ");
    cap.textContent = ev.started_iso.replace("T", " ").slice(0, 19) + " | " + ev.frames + " frames" +
      (ev.kept ? " | kept" : "") + (dirs ? " | " + dirs : "");
    fig.append(img, cap);
    fig.addEventListener("click", () => openEvent(ev.id));
    list.append(fig);
  }
}

async function openEvent(id) {
  const ev = await api("GET", "/api/events/" + id);
  current = { id, frames: ev.frame_list.length, idx: 0 };
  $("detail").hidden = false;
  $("detail-title").textContent = "Event " + id;
  $("detail-preview").src = ev.open ? "" : "/api/events/" + id + "/preview.png";
  $("btn-export").href = "/api/events/" + id + "/export.zip";
  $("btn-keep").textContent = ev.kept ? "Unkeep" : "Keep";
  const { frame_list, ...rest } = ev;
  $("detail-json").textContent = JSON.stringify(rest, null, 2);
  showFrame();
}

function showFrame() {
  if (!current || current.frames === 0) return;
  $("detail-frame").src = "/api/events/" + current.id + "/frames/" + current.idx + ".png";
  $("frame-label").textContent = (current.idx + 1) + " / " + current.frames;
}

async function refreshHardware() {
  const data = await api("GET", "/api/hardware");
  const rows = Object.values(data.devices).map((d) => {
    const tr = document.createElement("tr");
    const extra = Object.entries(d)
      .filter(([k]) => !["name", "kind", "state", "fault"].includes(k))
      .map(([k, v]) => k + "=" + v).join(" ");
    for (const text of [d.name, d.state + (d.fault ? " (" + d.fault + ")" : ""), extra]) {
      const td = document.createElement("td");
      td.textContent = text;
      tr.append(td);
    }
    return tr;
  });
  $("hardware").replaceChildren(...rows);
}

async function refreshLog() {
  const data = await api("GET", "/api/log?since=" + logSeq);
  for (const e of data.entries) {
    const li = document.createElement("li");
    li.className = e.level;
    li.textContent = e.iso.slice(11, 19) + " " + e.message;
    $("log").prepend(li);
  }
  logSeq = data.last_seq;
}

function on(id, fn) {
  $(id).addEventListener("click", async () => {
    try {
      await fn();
    } catch (err) {
      alert(err.message);
    }
    await Promise.all([refreshStatus(), refreshLog()]);
  });
}

on("btn-arm", () => api("POST", "/api/arm"));
on("btn-disarm", () => api("POST", "/api/disarm"));
on("btn-start", () => api("POST", "/api/monitor/start"));
on("btn-stop", () => api("POST", "/api/monitor/stop"));
on("btn-snapshot", () => api("POST", "/api/snapshots"));
on("btn-refresh", refreshEvents);
on("btn-selftest", async () => {
  const res = await api("POST", "/api/hardware/selftest");
  await refreshHardware();
  if (!res.passed) alert("Self-test failed");
});
on("btn-walk", () => api("POST", "/api/sim/object", { x: 0, y: 70, vx: 4, vy: 0 }));
on("btn-step", async () => {
  await api("POST", "/api/monitor/step", { frames: 20 });
  await refreshEvents();
});
on("btn-light-auto", () => api("POST", "/api/sim/light", { level: null }));
$("light").addEventListener("change", (e) => api("POST", "/api/sim/light", { level: Number(e.target.value) }));
$("filter").addEventListener("change", refreshEvents);
$("btn-prev").addEventListener("click", () => { if (current && current.idx > 0) { current.idx--; showFrame(); } });
$("btn-next").addEventListener("click", () => {
  if (current && current.idx < current.frames - 1) { current.idx++; showFrame(); }
});
on("btn-keep", async () => {
  const ev = await api("GET", "/api/events/" + current.id);
  await api("POST", "/api/events/" + current.id, { kept: !ev.kept });
  await openEvent(current.id);
  await refreshEvents();
});
on("btn-reviewed", async () => {
  await api("POST", "/api/events/" + current.id, { reviewed: true });
  await refreshEvents();
});
on("btn-delete", async () => {
  if (!confirm("Delete event " + current.id + "?")) return;
  await api("DELETE", "/api/events/" + current.id);
  $("detail").hidden = true;
  current = null;
  await refreshEvents();
});

refreshStatus();
refreshEvents();
refreshHardware();
refreshLog();
setInterval(refreshStatus, 1000);
setInterval(refreshLog, 3000);
setInterval(refreshEvents, 10000);

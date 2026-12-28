/* Brush Studio frontend — plain JS, no build step, no external assets. */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const clamp = (v, a, b) => Math.max(a, Math.min(b, v));
  const clone = (o) => JSON.parse(JSON.stringify(o));
  const pad2 = (n) => String(n).padStart(2, "0");
  const newId = () => "s_" + Date.now().toString(36) + "_" + Math.random().toString(36).slice(2, 6);

  const state = {
    meta: null,
    frame: 0,
    playing: false,
    loop: true,
    strokes: [],
    undo: [],
    redo: [],
    brushPx: 34,
    imgCache: new Map(),
    imgOrder: [],
    loadToken: 0,
    lastFrameIdx: -1,
    lastImg: null,
    cssW: 0,
    cssH: 0,
    pointer: null,
    drawing: null,
    tlScrub: null,
    previewBusy: false,
    detectBusy: false,
    jobRunning: false,
    jobTimer: null,
    saveChain: Promise.resolve(),
    // SAM state
    activeTool: "brush",   // "brush" | "sam"
    samBusy: false,
    samResult: null,       // pending SAM result waiting for accept/reject
    samAvailable: false,
  };

  function fmtTime(sec) {
    sec = Math.max(0, sec || 0);
    const m = Math.floor(sec / 60);
    const s = sec - m * 60;
    return pad2(m) + ":" + (s < 10 ? "0" : "") + s.toFixed(2);
  }
  function fmtShort(sec) {
    sec = Math.max(0, Math.round(sec));
    const m = Math.floor(sec / 60);
    const s = sec % 60;
    return m + ":" + pad2(s);
  }
  function fmtEta(sec) {
    if (!isFinite(sec) || sec < 0) return "";
    if (sec < 60) return Math.ceil(sec) + " s";
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    return m + " min " + s + " s";
  }

  let toastTimer = null;
  function toast(msg, warn) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.toggle("warn", !!warn);
    el.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.add("hidden"), 2800);
  }
  function setBusyMsg(text) {
    const el = $("stageMsg");
    if (!text) {
      el.classList.add("hidden");
      return;
    }
    el.textContent = text;
    el.classList.remove("hidden");
  }

  // ---------------------------------------------------------------- frames
  function frameUrl(sid, idx, w) {
    return `/api/session/${sid}/frame/${idx}?w=${w}`;
  }
  function getImage(idx, w) {
    if (!state.meta) return Promise.reject(new Error("no video"));
    const key = idx + "@" + w;
    const hit = state.imgCache.get(key);
    if (hit) return Promise.resolve(hit);
    const meta = state.meta;
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        if (state.meta === meta) {
          state.imgCache.set(key, img);
          state.imgOrder.push(key);
          while (state.imgOrder.length > 56) {
            const old = state.imgOrder.shift();
            state.imgCache.delete(old);
          }
        }
        resolve(img);
      };
      img.onerror = () => reject(new Error("frame load failed"));
      img.src = frameUrl(meta.id, idx, w);
    });
  }
  function prefetch(idx) {
    if (!state.meta || idx < 0 || idx >= state.meta.frames) return;
    if (state.imgCache.has(idx + "@720")) return;
    getImage(idx, 720).catch(() => {});
  }

  function drawVideo(img) {
    const c = $("videoCanvas");
    const ctx = c.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(img, 0, 0, c.width, c.height);
    state.lastImg = img;
  }

  function setFrame(idx, force) {
    if (!state.meta) return;
    const n = state.meta.frames;
    idx = Math.max(0, Math.min(n - 1, Math.round(idx)));
    if (!force && idx === state.frame && state.lastFrameIdx === idx) {
      return;
    }
    state.frame = idx;
    $("badge").textContent = "FRAME " + String(idx).padStart(3, "0");
    updateTransport();
    updatePlayhead();
    updateMarksCurrent();
    updateActive();
    drawOverlay();
    const tok = ++state.loadToken;
    const cached = state.imgCache.get(idx + "@720");
    if (cached) {
      drawVideo(cached);
      state.lastFrameIdx = idx;
    } else {
      getImage(idx, 720)
        .then((img) => {
          if (tok === state.loadToken) {
            drawVideo(img);
            state.lastFrameIdx = idx;
          }
        })
        .catch(() => {});
    }
    prefetch(idx + 1);
    prefetch(idx + 2);
    prefetch(idx - 1);
  }

  // ---------------------------------------------------------------- overlay
  function drawOverlay() {
    const c = $("overlayCanvas");
    const ctx = c.getContext("2d");
    const cssW = state.cssW || 1;
    const cssH = state.cssH || 1;
    ctx.setTransform(c.width / cssW, 0, 0, c.height / cssH, 0, 0);
    ctx.clearRect(0, 0, cssW, cssH);
    if (!state.meta) return;
    const f = state.frame;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (const s of state.strokes) {
      if (s.frame > f) continue;
      const rad = Math.max(2, (s.size * cssW) / 2);
      const pts = s.points.map((p) => [p[0] * cssW, p[1] * cssH]);
      if (pts.length === 1) {
        ctx.beginPath();
        ctx.arc(pts[0][0], pts[0][1], rad, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255,122,69,0.40)";
        ctx.fill();
        ctx.lineWidth = 1.2;
        ctx.strokeStyle = "rgba(255,196,166,0.85)";
        ctx.stroke();
      } else {
        ctx.beginPath();
        pts.forEach((p, i) => (i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])));
        ctx.strokeStyle = "rgba(255,122,69,0.38)";
        ctx.lineWidth = rad * 2;
        ctx.stroke();
        ctx.strokeStyle = "rgba(255,196,166,0.55)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
    if (state.pointer && !state.playing && !state.jobRunning && !state.drawing) {
      const rad = Math.max(3, state.brushPx / 2);
      ctx.beginPath();
      ctx.arc(state.pointer.px, state.pointer.py, rad, 0, Math.PI * 2);
      ctx.strokeStyle = "rgba(255,255,255,0.95)";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(state.pointer.px, state.pointer.py, 1.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(255,255,255,0.95)";
      ctx.fill();
    }
  }
  function canvasPos(ev) {
    const r = $("overlayCanvas").getBoundingClientRect();
    return {
      x: (ev.clientX - r.left) / r.width,
      y: (ev.clientY - r.top) / r.height,
      px: ev.clientX - r.left,
      py: ev.clientY - r.top,
      cssW: r.width,
      cssH: r.height,
    };
  }

  function pushUndo() {
    state.undo.push(clone(state.strokes));
    if (state.undo.length > 60) state.undo.shift();
    state.redo = [];
    updateButtons();
  }
  function undo() {
    if (!state.undo.length || !state.meta) return;
    state.redo.push(clone(state.strokes));
    state.strokes = state.undo.pop();
    afterStrokesChanged(false);
  }
  function redo() {
    if (!state.redo.length || !state.meta) return;
    state.undo.push(clone(state.strokes));
    state.strokes = state.redo.pop();
    afterStrokesChanged(false);
  }
  function removeStroke(i) {
    if (i < 0 || i >= state.strokes.length) return;
    pushUndo();
    state.strokes.splice(i, 1);
    afterStrokesChanged(false);
  }
  function clearAll() {
    if (!state.strokes.length) return;
    pushUndo();
    state.strokes = [];
    afterStrokesChanged(false);
    toast("All brush marks removed. Use Undo to bring them back.");
  }

  function afterStrokesChanged(save = true) {
    renderMarks();
    updateTimelineMarks();
    updateTimelineRange();
    updateActive();
    updateButtons();
    drawOverlay();
    if (save) queueSave();
  }

  function queueSave() {
    if (!state.meta) return Promise.resolve();
    const id = state.meta.id;
    const payload = clone(state.strokes);
    state.saveChain = state.saveChain
      .then(async () => {
        if (!state.meta || state.meta.id !== id) return;
        const r = await fetch(`/api/session/${id}/strokes`, {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ strokes: payload }),
        });
        if (!r.ok) {
          const t = await r.json().catch(() => ({}));
          throw new Error(t.error || "server refused the marks");
        }
      })
      .catch((err) => {
        toast("Could not save brush marks: " + err.message, true);
      });
    return state.saveChain;
  }

  // ---------------------------------------------------------------- painting
  function onOverlayDown(ev) {
    if (ev.button !== 0 || !state.meta || state.jobRunning) return;
    if (state.playing) pausePlayback();
    if (!state.strokes.length) $("paintHint").classList.add("hidden");
    ev.preventDefault();
    $("overlayCanvas").setPointerCapture(ev.pointerId);
    const p = canvasPos(ev);
    const size = clamp(state.brushPx / p.cssW, 0.002, 0.6);
    pushUndo();
    const stroke = {
      id: newId(),
      frame: state.frame,
      size: +size.toFixed(5),
      points: [[+clamp(p.x, 0, 1).toFixed(5), +clamp(p.y, 0, 1).toFixed(5)]],
    };
    state.strokes.push(stroke);
    state.drawing = { stroke, pointerId: ev.pointerId, lastPx: p.px, lastPy: p.py };
    state.pointer = { px: p.px, py: p.py };
    drawOverlay();
    renderMarks();
    updateTimelineMarks();
    updateTimelineRange();
    updateActive();
    updateButtons();
  }
  function onOverlayMove(ev) {
    if (!state.meta) return;
    const p = canvasPos(ev);
    state.pointer = { px: p.px, py: p.py };
    if (state.drawing && state.drawing.pointerId === ev.pointerId) {
      const dx = p.px - state.drawing.lastPx;
      const dy = p.py - state.drawing.lastPy;
      if (dx * dx + dy * dy >= 4) {
        const stroke = state.drawing.stroke;
        const nx = +clamp(p.x, 0, 1).toFixed(5);
        const ny = +clamp(p.y, 0, 1).toFixed(5);
        const last = stroke.points[stroke.points.length - 1];
        if (!last || Math.abs(last[0] - nx) + Math.abs(last[1] - ny) > 0.0008) {
          stroke.points.push([nx, ny]);
        }
        state.drawing.lastPx = p.px;
        state.drawing.lastPy = p.py;
        drawOverlay();
      }
    } else if (!state.drawing) {
      drawOverlay();
    }
  }
  function finishStroke(ev) {
    if (!state.drawing) return;
    if (ev && state.drawing.pointerId !== ev.pointerId) return;
    state.drawing = null;
    queueSave();
    renderMarks();
    updateTimelineMarks();
    updateTimelineRange();
    updateActive();
    updateButtons();
    drawOverlay();
  }

  // ---------------------------------------------------------------- brush UI
  function updateBrushUI() {
    const px = state.brushPx;
    $("brushRange").value = px;
    const videoPx = state.meta && state.cssW ? Math.round((px / state.cssW) * state.meta.width) : px;
    $("brushVal").textContent = videoPx + " px";
    const dot = $("brushDot");
    const d = Math.max(5, Math.min(46, px));
    dot.style.width = d + "px";
    dot.style.height = d + "px";
  }

  // ---------------------------------------------------------------- right panel
  function renderMarks() {
    const host = $("markList");
    host.innerHTML = "";
    const total = state.strokes.length;
    $("markCount").textContent = total;
    if (!total || !state.meta) {
      const p = document.createElement("p");
      p.className = "hint";
      p.id = "markEmpty";
      p.textContent = "No brush marks yet. Paint the watermark on the frame.";
      host.appendChild(p);
      return;
    }
    const list = state.strokes
      .map((s, i) => ({ s, i }))
      .sort((a, b) => a.s.frame - b.s.frame || a.i - b.i);
    for (const { s, i } of list) {
      const row = document.createElement("div");
      row.className = "mark-item" + (s.frame === state.frame ? " current" : "");
      row.dataset.frame = String(s.frame);
      const dot = document.createElement("span");
      dot.className = "mark-dot";
      const info = document.createElement("div");
      info.className = "mark-info";
      const f1 = document.createElement("div");
      f1.className = "mark-frame";
      f1.textContent = "Frame " + s.frame + " ";
      const tm = document.createElement("span");
      tm.className = "muted small";
      tm.textContent = "· " + fmtTime(s.frame / state.meta.fps);
      f1.appendChild(tm);
      const f2 = document.createElement("div");
      f2.className = "mark-sub";
      f2.textContent = Math.round(s.size * state.meta.width) + " px · " + s.points.length + " pts · to end";
      info.append(f1, f2);
      const jump = document.createElement("button");
      jump.className = "mini-btn";
      jump.title = "Go to this frame";
      jump.innerHTML =
        '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
      jump.addEventListener("click", (ev) => {
        ev.stopPropagation();
        pausePlayback();
        setFrame(s.frame);
      });
      const del = document.createElement("button");
      del.className = "mini-btn del";
      del.title = "Delete this mark";
      del.innerHTML =
        '<svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 6h18"/><path d="M8 6V4h8v2"/><path d="M6 6l1 14h10l1-14"/></svg>';
      del.addEventListener("click", (ev) => {
        ev.stopPropagation();
        removeStroke(i);
      });
      row.append(dot, info, jump, del);
      row.addEventListener("click", () => {
        pausePlayback();
        setFrame(s.frame);
      });
      host.appendChild(row);
    }
  }
  function updateMarksCurrent() {
    const f = state.frame;
    document.querySelectorAll("#markList .mark-item").forEach((el) => {
      el.classList.toggle("current", Number(el.dataset.frame) === f);
    });
    document.querySelectorAll("#tlMarks .mark-chip").forEach((el) => {
      el.classList.toggle("current", Number(el.dataset.frame) === f);
    });
  }
  function updateActive() {
    if (!state.meta) {
      $("activeMarks").textContent = "0";
      $("coverInfo").textContent = "—";
      return;
    }
    const f = state.frame;
    const list = state.strokes;
    const active = list.filter((s) => s.frame <= f).length;
    $("activeMarks").textContent = active + " / " + list.length;
    if (!list.length) {
      $("coverInfo").textContent = "—";
    } else {
      const first = Math.min(...list.map((s) => s.frame));
      $("coverInfo").textContent = "frame " + first + " → " + (state.meta.frames - 1);
    }
  }
  function updateButtons() {
    $("undoBtn").disabled = !state.meta || !state.undo.length || state.jobRunning;
    $("redoBtn").disabled = !state.meta || !state.redo.length || state.jobRunning;
    $("clearBtn").disabled = !state.meta || !state.strokes.length || state.jobRunning;
    $("processBtn").disabled = !state.meta || state.jobRunning;
    $("previewBtn").disabled = !state.meta || state.jobRunning || state.previewBusy;
    $("detectBtn").disabled = !state.meta || state.jobRunning || state.detectBusy;
    $("toolSam").disabled = !state.meta || !state.samAvailable || state.jobRunning;
    $("toolSam").title = state.samAvailable
      ? "SAM click (S) — click the watermark to auto-segment"
      : "SAM2 not available (checkpoint not found)";
  }

  // ---------------------------------------------------------------- transport
  function updateTransport() {
    if (!state.meta) {
      $("frameReadout").textContent = "Frame — / —";
      $("timeReadout").textContent = "00:00.00 / 00:00.00";
      $("fpsReadout").textContent = "— fps";
      $("playBtn").classList.remove("playing");
      return;
    }
    const m = state.meta;
    $("frameReadout").textContent = "Frame " + state.frame + " / " + (m.frames - 1);
    $("timeReadout").textContent =
      fmtTime(state.frame / m.fps) + " / " + fmtTime(m.duration);
    $("fpsReadout").textContent = m.fps + " fps";
    $("playBtn").classList.toggle("playing", state.playing);
    $("loopBtn").classList.toggle("on", state.loop);
  }
  function updatePlayhead() {
    if (!state.meta) return;
    const denom = Math.max(1, state.meta.frames - 1);
    $("playhead").style.left = (state.frame / denom) * 100 + "%";
  }
  function startPlayback() {
    if (!state.meta || state.playing || state.jobRunning) return;
    if (state.frame >= state.meta.frames - 1) setFrame(0);
    state.playing = true;
    state.playFrom = state.frame;
    state.playT0 = performance.now();
    updateTransport();
    drawOverlay();
    requestAnimationFrame(tickPlayback);
  }
  function pausePlayback() {
    if (!state.playing) return;
    state.playing = false;
    updateTransport();
    drawOverlay();
  }
  function togglePlay() {
    if (state.playing) pausePlayback();
    else startPlayback();
  }
  function tickPlayback(now) {
    if (!state.playing || !state.meta) return;
    const fps = state.meta.fps;
    const n = state.meta.frames;
    let f = state.playFrom + Math.floor(((now - state.playT0) / 1000) * fps);
    if (f >= n) {
      if (state.loop) {
        state.playFrom = 0;
        state.playT0 = now;
        f = 0;
      } else {
        state.playing = false;
        setFrame(n - 1, true);
        updateTransport();
        drawOverlay();
        return;
      }
    }
    if (f !== state.frame) setFrame(f);
    requestAnimationFrame(tickPlayback);
  }
  function stepFrame(delta) {
    if (!state.meta) return;
    if (state.playing) pausePlayback();
    setFrame(state.frame + delta);
  }

  // ---------------------------------------------------------------- timeline
  function buildTimeline() {
    const m = state.meta;
    const ruler = $("tlRuler");
    const thumbs = $("tlThumbs");
    ruler.innerHTML = "";
    thumbs.innerHTML = "";
    const dur = Math.max(0.001, m.duration);
    const step = dur <= 12 ? 1 : dur <= 30 ? 2 : dur <= 60 ? 5 : dur <= 180 ? 10 : 30;
    for (let t = 0; t < dur - 1e-6; t += step) {
      const tick = document.createElement("div");
      tick.className = "tl-tick";
      tick.style.left = (t / dur) * 100 + "%";
      const lab = document.createElement("span");
      lab.textContent = fmtShort(t);
      tick.appendChild(lab);
      ruler.appendChild(tick);
    }
    const count = Math.max(1, Math.min(16, m.frames));
    for (let k = 0; k < count; k++) {
      const idx = count === 1 ? 0 : Math.round((k * (m.frames - 1)) / (count - 1));
      const img = document.createElement("img");
      img.src = frameUrl(m.id, idx, 160);
      img.alt = "";
      img.draggable = false;
      thumbs.appendChild(img);
    }
    $("playhead").style.display = "block";
  }
  function updateTimelineMarks() {
    const host = $("tlMarks");
    host.innerHTML = "";
    if (!state.meta) return;
    const byFrame = new Map();
    for (const s of state.strokes) {
      if (!byFrame.has(s.frame)) byFrame.set(s.frame, 0);
      byFrame.set(s.frame, byFrame.get(s.frame) + 1);
    }
    const frames = [...byFrame.keys()].sort((a, b) => a - b);
    const denom = Math.max(1, state.meta.frames - 1);
    for (const f of frames) {
      const chip = document.createElement("button");
      chip.className = "mark-chip" + (f === state.frame ? " current" : "");
      const pct = (Math.min(f, denom) / denom) * 100;
      chip.style.left = pct + "%";
      if (pct < 5) chip.style.transform = "translateX(0)";
      else if (pct > 95) chip.style.transform = "translateX(-100%)";
      chip.dataset.frame = String(f);
      chip.textContent = fmtShort(f / state.meta.fps) + " · f" + f;
      chip.title = byFrame.get(f) + " brush mark(s) at frame " + f + " — applies from here to the end";
      host.appendChild(chip);
    }
  }
  function updateTimelineRange() {
    const r = $("tlRange");
    if (!state.meta || !state.strokes.length) {
      r.style.display = "none";
      return;
    }
    const denom = Math.max(1, state.meta.frames - 1);
    const first = Math.min(...state.strokes.map((s) => s.frame));
    const pct = (Math.min(first, denom) / denom) * 100;
    r.style.display = "block";
    r.style.left = pct + "%";
    r.style.width = Math.max(0, 100 - pct) + "%";
  }
  function tlSeek(ev) {
    if (!state.meta) return;
    const rect = $("tlBody").getBoundingClientRect();
    const ratio = clamp((ev.clientX - rect.left) / rect.width, 0, 1);
    setFrame(Math.round(ratio * (state.meta.frames - 1)));
  }

  // ---------------------------------------------------------------- modals
  function openPreviewModal() {
    $("previewModal").classList.remove("hidden");
  }
  function closePreviewModal() {
    $("previewModal").classList.add("hidden");
  }
  function closeProcessModal() {
    clearTimeout(state.jobTimer);
    const modal = $("processModal");
    modal.classList.add("hidden");
    ["resVideo", "cmpOrig", "cmpOut"].forEach((id) => {
      const v = $(id);
      try {
        v.pause();
      } catch (e) {}
    });
  }
  function showProcessState(kind) {
    $("procRunning").classList.toggle("hidden", kind !== "running");
    $("procError").classList.toggle("hidden", kind !== "error");
    $("procResult").classList.toggle("hidden", kind !== "result");
    $("procCloseX").classList.toggle("hidden", kind === "running");
  }
  function openProcessModal() {
    $("processModal").classList.remove("hidden");
  }
  function setResultTab(kind) {
    const isResult = kind === "result";
    $("tabResult").classList.toggle("active", isResult);
    $("tabCompare").classList.toggle("active", !isResult);
    $("resSingle").classList.toggle("hidden", !isResult);
    $("resCompare").classList.toggle("hidden", isResult);
    if (isResult) {
      $("cmpOrig").pause();
      $("cmpOut").pause();
    } else {
      $("resVideo").pause();
    }
  }

  // ---------------------------------------------------------------- actions
  async function previewCurrent() {
    if (!state.meta || state.previewBusy || state.jobRunning) return;
    if (state.playing) pausePlayback();
    const frame = state.frame;
    const active = state.strokes.filter((s) => s.frame <= frame).length;
    if (!active) {
      toast("Paint the watermark on this frame first.", true);
      return;
    }
    state.previewBusy = true;
    updateButtons();
    const btn = $("previewBtn");
    const old = btn.innerHTML;
    btn.textContent = "Filling frame…";
    try {
      await queueSave();
      const r = await fetch(`/api/session/${state.meta.id}/preview`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ frame, track: $("trackChk").checked }),
      });
      if (r.status === 409) {
        const t = await r.json().catch(() => ({}));
        toast(t.error || "Nothing is painted on this frame yet.", true);
        return;
      }
      if (!r.ok) {
        const t = await r.json().catch(() => ({}));
        throw new Error(t.error || "HTTP " + r.status);
      }
      const blob = await r.blob();
      const url = URL.createObjectURL(blob);
      const img = $("previewImg");
      img.onload = () => URL.revokeObjectURL(url);
      img.src = url;
      $("previewTitle").textContent = "Frame preview — frame " + frame;
      $("previewCaption").textContent =
        active + " active mark(s) · " + fmtTime(frame / state.meta.fps);
      openPreviewModal();
    } catch (e) {
      toast("Preview failed: " + e.message, true);
    } finally {
      state.previewBusy = false;
      btn.innerHTML = old;
      updateButtons();
    }
  }

  async function autoDetect() {
    if (!state.meta || state.detectBusy || state.jobRunning) return;
    if (state.playing) pausePlayback();
    state.detectBusy = true;
    updateButtons();
    const btn = $("detectBtn");
    const old = btn.innerHTML;
    btn.textContent = "Scanning frames…";
    try {
      const r = await fetch(`/api/session/${state.meta.id}/detect`);
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.error || "HTTP " + r.status);
      if (!data.found) {
        toast("No watermark detected automatically. Try painting it manually.", true);
        return;
      }
      // Convert normalised bbox into strokes covering the detected region
      // We draw a filled rectangle by adding strokes in a grid pattern
      const { nx, ny, nw, nh } = data;
      const rows = Math.max(3, Math.round(nh / 0.012));
      pushUndo();
      for (let r = 0; r <= rows; r++) {
        const y = ny + (nh * r) / rows;
        const stroke = {
          id: newId(),
          frame: 0,
          size: +Math.max(0.01, nh / rows * 1.6).toFixed(5),
          points: [
            [+nx.toFixed(5),        +y.toFixed(5)],
            [+(nx + nw).toFixed(5), +y.toFixed(5)],
          ],
        };
        state.strokes.push(stroke);
      }
      afterStrokesChanged(true);
      // Jump to frame 0 so the mask is visible immediately
      setFrame(0, true);
      toast(`Watermark detected and masked. Preview or export.`);
    } catch (e) {
      toast("Auto-detect failed: " + e.message, true);
    } finally {
      state.detectBusy = false;
      btn.innerHTML = old;
      updateButtons();
    }
  }

  // ---------------------------------------------------------------- SAM2 click-to-mask
  function setActiveTool(tool) {
    state.activeTool = tool;
    $("toolBrush").classList.toggle("active", tool === "brush");
    $("toolSam").classList.toggle("active", tool === "sam");
    const wrap = $("canvasWrap");
    wrap.classList.toggle("sam-mode", tool === "sam");
    $("paintHint").classList.toggle("hidden", tool === "sam" || !!state.strokes.length);
    $("samHint").classList.toggle("hidden", tool !== "sam");
    if (tool === "brush") clearSamPreview();
    drawOverlay();
  }

  function clearSamPreview() {
    state.samResult = null;
    const c = $("samCanvas");
    c.classList.remove("visible");
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    $("samConfirm").classList.add("hidden");
    removeSamThinking();
  }

  function removeSamThinking() {
    const el = document.getElementById("samThinking");
    if (el) el.remove();
  }

  function showSamThinking() {
    removeSamThinking();
    const el = document.createElement("div");
    el.id = "samThinking";
    el.className = "sam-thinking";
    el.innerHTML = '<div class="spin"></div><span>Segmenting…</span>';
    $("canvasWrap").appendChild(el);
  }

  function drawSamMask(rows, videoW, videoH) {
    const c = $("samCanvas");
    const ctx = c.getContext("2d");
    ctx.clearRect(0, 0, c.width, c.height);
    if (!rows || !rows.length) return;

    const scaleX = c.width  / videoW;
    const scaleY = c.height / videoH;

    ctx.fillStyle   = "rgba(34,211,166,0.35)";
    ctx.strokeStyle = "rgba(34,211,166,0.9)";
    ctx.lineWidth   = 1.5;

    for (const [rowNorm, x1Norm, x2Norm] of rows) {
      const py  = rowNorm * videoH * scaleY;
      const px1 = x1Norm  * videoW * scaleX;
      const px2 = x2Norm  * videoW * scaleX;
      ctx.fillRect(px1, py, Math.max(1, px2 - px1), Math.max(1, scaleY));
    }
    c.classList.add("visible");
  }

  async function samClick(xNorm, yNorm) {
    if (!state.meta || state.samBusy || state.jobRunning) return;
    if (state.playing) pausePlayback();
    clearSamPreview();
    state.samBusy = true;
    showSamThinking();
    try {
      const r = await fetch(`/api/session/${state.meta.id}/sam`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ x: xNorm, y: yNorm, frame: state.frame }),
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.error || "SAM failed");
      state.samResult = data;
      drawSamMask(data.rows, data.width, data.height);
      $("samConfirm").classList.remove("hidden");
      toast(`SAM segmented — score ${(data.score * 100).toFixed(0)}%. Accept or click again.`);
    } catch (e) {
      clearSamPreview();
      toast("SAM failed: " + e.message, true);
    } finally {
      state.samBusy = false;
      removeSamThinking();
    }
  }

  function acceptSamMask() {
    if (!state.samResult || !state.meta) return;
    const { bbox, width: vw, height: vh } = state.samResult;
    const { nx1, ny1, nx2, ny2 } = bbox;
    const nw = nx2 - nx1;
    const nh = ny2 - ny1;

    // Convert the SAM bbox into horizontal brush strokes covering the mask bbox.
    // Use stroke rows spaced ~1 brush-diameter apart for solid coverage.
    const strokeSize = Math.max(0.004, (nh / Math.max(1, Math.round(nh * vh / 8))) * 1.4);
    const rows = Math.max(2, Math.round(nh / strokeSize));
    pushUndo();
    for (let i = 0; i <= rows; i++) {
      const y = ny1 + (nh * i) / rows;
      state.strokes.push({
        id: newId(),
        frame: state.frame,
        size: +strokeSize.toFixed(5),
        points: [
          [+nx1.toFixed(5),        +y.toFixed(5)],
          [+(nx1 + nw).toFixed(5), +y.toFixed(5)],
        ],
      });
    }
    clearSamPreview();
    setActiveTool("brush");
    afterStrokesChanged(true);
    toast("SAM mask accepted. Preview or export.");
  }

  function retrySam() {
    clearSamPreview();
    // Stay in SAM mode so user can click again
  }

  function cancelSam() {
    clearSamPreview();
    setActiveTool("brush");
  }

  // Resize samCanvas whenever layout changes
  function syncSamCanvas() {
    const vc = $("videoCanvas");
    const sc = $("samCanvas");
    sc.width  = vc.width;
    sc.height = vc.height;
  }

  async function startExport() {
    if (!state.meta || state.jobRunning) return;
    if (!state.strokes.length) {
      toast("Paint the watermark first.", true);
      return;
    }
    if (state.playing) pausePlayback();
    await queueSave();
    const smooth = $("smoothChk").checked;
    const track = $("trackChk").checked;
    let data = null;
    try {
      const r = await fetch(`/api/session/${state.meta.id}/process`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smooth, track }),
      });
      data = await r.json().catch(() => ({}));
      if (!r.ok) {
        toast(data.error || "Could not start the export.", true);
        return;
      }
    } catch (e) {
      toast("Could not start the export: " + e.message, true);
      return;
    }
    state.jobRunning = true;
    updateButtons();
    $("procTitle").textContent = "Removing the watermark…";
    $("procSub").textContent =
      `Real-pixel fill + LaMa · ${($("deviceTag").textContent || "LaMa").toUpperCase()}` +
      (track ? " · mask tracking" : "") +
      (smooth ? " · 3-frame median smoothing" : "");
    $("procBar").style.width = "0%";
    $("procStats").textContent = "Frame 0 / " + (state.meta.frames || data.total || 0);
    $("procEta").textContent = "starting…";
    $("procCancel").disabled = false;
    $("procCancel").textContent = "Cancel";
    showProcessState("running");
    openProcessModal();
    pollJob();
  }

  function pollJob() {
    clearTimeout(state.jobTimer);
    if (!state.meta) return;
    const sid = state.meta.id;
    const step = async () => {
      if (!state.meta || state.meta.id !== sid) return;
      try {
        const r = await fetch(`/api/session/${sid}/job`);
        if (!r.ok) throw new Error("status request failed");
        const job = await r.json();
        if (!state.meta || state.meta.id !== sid) return;
        if (job.state === "running") {
          updateProcessProgress(job);
          state.jobTimer = setTimeout(step, 500);
        } else if (job.state === "done") {
          state.jobRunning = false;
          updateButtons();
          updateProcessProgress(job);
          showResult(job);
        } else if (job.state === "error") {
          state.jobRunning = false;
          updateButtons();
          showProcessError(job.error || "Processing failed.");
        } else {
          state.jobRunning = false;
          updateButtons();
          closeProcessModal();
          toast("Export canceled. The video was not changed.");
        }
      } catch (e) {
        state.jobTimer = setTimeout(step, 900);
      }
    };
    step();
  }

  function updateProcessProgress(job) {
    if (job.state === "running" && job.stage === "tracking") {
      $("procBar").style.width = "0%";
      $("procStats").textContent = "Tracking the watermark…";
      $("procEta").textContent = "finding the mask on every frame";
      return;
    }
    const total = job.total || (state.meta && state.meta.frames) || 1;
    const done = clamp(job.frame || 0, 0, total);
    const pct = total ? (done / total) * 100 : 0;
    $("procBar").style.width = pct.toFixed(1) + "%";
    if (job.state === "done") {
      const elapsed = job.elapsed || 0;
      const fps = elapsed > 0 ? (done / elapsed).toFixed(1) : "—";
      $("procStats").textContent = "Done · " + done + " / " + total + " frames";
      $("procEta").textContent = `${elapsed.toFixed(1)} s total · ${fps} frames/s`;
      return;
    }
    $("procStats").textContent = "Frame " + done + " / " + total + " · " + Math.round(pct) + "%";
    const elapsed = job.elapsed || 0;
    if (done >= 2) {
      const fps = (done / elapsed).toFixed(1);
      const remaining = (total - done) / (done / elapsed);
      $("procEta").textContent = `${fps} frames/s · about ${fmtEta(remaining)} left`;
    } else {
      $("procEta").textContent = "loading model…";
    }
  }

  function showProcessError(msg) {
    $("procTitle").textContent = "Export failed";
    $("procSub").textContent = "The video was not changed.";
    $("procErrorText").textContent = msg;
    showProcessState("error");
    openProcessModal();
  }

  function showResult(job) {
    const sid = state.meta.id;
    const bust = Date.now();
    const outUrl = `/api/session/${sid}/output?v=${bust}`;
    const srcUrl = `/api/session/${sid}/source?v=${bust}`;
    $("procTitle").textContent = "Watermark removed";
    $("procSub").textContent = "Preview the result, then download the MP4.";
    $("resVideo").src = outUrl;
    $("cmpOrig").src = srcUrl;
    $("cmpOut").src = outUrl;
    $("resDownload").href = `/api/session/${sid}/output?download=1&v=${bust}`;
    const meta = state.meta;
    const stem = (meta.name || "video").replace(/\.[^.]+$/, "");
    $("resDownload").setAttribute("download", stem + "_clean.mp4");
    $("resMeta").textContent =
      (job.frames_written || meta.frames) + " frames · " + (job.elapsed || 0).toFixed(1) + " s · audio kept";
    setResultTab("result");
    showProcessState("result");
    openProcessModal();
  }

  async function cancelExport() {
    if (!state.meta || !state.jobRunning) return;
    const btn = $("procCancel");
    btn.disabled = true;
    btn.textContent = "Stopping…";
    try {
      await fetch(`/api/session/${state.meta.id}/cancel`, { method: "POST" });
    } catch (e) {}
  }

  // ---------------------------------------------------------------- session
  function layout() {
    if (!state.meta) return;
    const stage = $("stage");
    const wrap = $("canvasWrap");
    const availW = Math.max(120, stage.clientWidth - 48);
    const availH = Math.max(120, stage.clientHeight - 40);
    const ar = state.meta.width / state.meta.height;
    let w = Math.min(availW, availH * ar);
    w = Math.max(100, Math.floor(w));
    let h = Math.floor(w / ar);
    wrap.style.width = w + "px";
    wrap.style.height = h + "px";
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    for (const id of ["videoCanvas", "overlayCanvas"]) {
      const c = $(id);
      c.width = Math.round(w * dpr);
      c.height = Math.round(h * dpr);
    }
    state.cssW = w;
    state.cssH = h;
    updateBrushUI();
    syncSamCanvas();
    const img = state.imgCache.get(state.frame + "@720");
    if (img) {
      drawVideo(img);
    } else {
      state.lastFrameIdx = -1;
      state.loadToken++;
      getImage(state.frame, 720)
        .then((im) => drawVideo(im))
        .catch(() => {});
    }
    drawOverlay();
  }

  async function loadSession(meta) {
    pausePlayback();
    state.meta = meta;
    state.frame = 0;
    state.playing = false;
    state.strokes = [];
    state.undo = [];
    state.redo = [];
    state.imgCache.clear();
    state.imgOrder = [];
    state.loadToken++;
    state.drawing = null;
    state.pointer = null;
    state.lastFrameIdx = -1;
    state.lastImg = null;
    try {
      history.replaceState(null, "", "#s=" + meta.id);
    } catch (e) {}
    $("emptyState").hidden = true;
    $("canvasWrap").hidden = false;
    $("paintHint").classList.remove("hidden");
    $("projName").textContent = meta.name;
    $("projMeta").textContent =
      meta.width + "×" + meta.height + " · " + meta.fps + " fps · " + meta.frames + " frames · " + fmtTime(meta.duration);
    buildTimeline();
    layout();
    updateTransport();
    updatePlayhead();
    renderMarks();
    updateTimelineMarks();
    updateTimelineRange();
    updateActive();
    updateButtons();
    setFrame(0, true);
    try {
      const r = await fetch(`/api/session/${meta.id}/strokes`);
      if (r.ok) {
        const d = await r.json();
        if (state.meta === meta && Array.isArray(d.strokes) && d.strokes.length) {
          state.strokes = d.strokes;
          afterStrokesChanged(false);
        }
      }
    } catch (e) {}
    // If this session was already exported, show the result right away.
    try {
      const jr = await fetch(`/api/session/${meta.id}/job`);
      if (jr.ok && state.meta === meta) {
        const job = await jr.json();
        if (job.state === "done") showResult(job);
      }
    } catch (e) {}
  }

  async function loadSample() {
    setBusyMsg("Loading sample clip…");
    try {
      const r = await fetch("/api/sample", { method: "POST" });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.error || "sample clip not available");
      await loadSession(data);
    } catch (e) {
      toast(e.message, true);
    } finally {
      setBusyMsg(null);
    }
  }

  async function uploadFile(file) {
    if (!file) return;
    if (!/^video\//.test(file.type) && !/\.(mp4|mov|mkv|webm|avi|m4v)$/i.test(file.name)) {
      toast("Choose a video file (mp4, mov, mkv, webm, avi).", true);
      return;
    }
    pausePlayback();
    const wasEmpty = $("emptyState").hidden === false;
    setBusyMsg("Uploading " + file.name + "…");
    try {
      const r = await fetch("/api/upload", {
        method: "POST",
        headers: {
          "Content-Type": "application/octet-stream",
          "X-Filename": encodeURIComponent(file.name),
        },
        body: file,
      });
      const data = await r.json().catch(() => ({}));
      if (!r.ok) throw new Error(data.error || "upload failed");
      await loadSession(data);
      toast("Loaded " + data.name);
    } catch (e) {
      toast("Import failed: " + e.message, true);
      if (wasEmpty) $("emptyState").hidden = false;
    } finally {
      setBusyMsg(null);
    }
  }

  // ---------------------------------------------------------------- events
  function bindEvents() {
    const overlay = $("overlayCanvas");
    overlay.addEventListener("pointerdown", onOverlayDown);
    overlay.addEventListener("pointermove", onOverlayMove);
    overlay.addEventListener("pointerup", finishStroke);
    overlay.addEventListener("pointercancel", finishStroke);
    overlay.addEventListener("pointerleave", () => {
      state.pointer = null;
      if (!state.drawing) drawOverlay();
    });

    // SAM click on the overlay canvas
    overlay.addEventListener("click", (ev) => {
      if (state.activeTool !== "sam" || state.samBusy || !state.meta || state.jobRunning) return;
      if (state.samResult) return; // already have a pending result — user must accept/retry first
      const p = canvasPos(ev);
      samClick(p.x, p.y);
    });

    $("importBtn").addEventListener("click", () => $("fileInput").click());
    $("fileInput").addEventListener("change", (ev) => {
      const f = ev.target.files && ev.target.files[0];
      ev.target.value = "";
      uploadFile(f);
    });
    $("sampleBtn").addEventListener("click", loadSample);
    $("processBtn").addEventListener("click", startExport);
    $("previewBtn").addEventListener("click", previewCurrent);
    $("detectBtn").addEventListener("click", autoDetect);
    $("undoBtn").addEventListener("click", undo);
    $("redoBtn").addEventListener("click", redo);
    $("clearBtn").addEventListener("click", clearAll);

    // Tool switching
    $("toolBrush").addEventListener("click", () => setActiveTool("brush"));
    $("toolSam").addEventListener("click", () => {
      if (!state.samAvailable) { toast("SAM2 checkpoint not found in checkpoints/", true); return; }
      setActiveTool(state.activeTool === "sam" ? "brush" : "sam");
    });

    // SAM confirmation bar buttons
    $("samAcceptBtn").addEventListener("click", acceptSamMask);
    $("samRetryBtn").addEventListener("click", retrySam);
    $("samCancelBtn").addEventListener("click", cancelSam);

    $("brushRange").addEventListener("input", (ev) => {
      state.brushPx = Number(ev.target.value) || 34;
      updateBrushUI();
      drawOverlay();
    });

    $("startBtn").addEventListener("click", () => {
      if (state.meta && state.meta.frames) {
        if (state.playing) pausePlayback();
        setFrame(0);
      }
    });
    $("prevBtn").addEventListener("click", () => stepFrame(-1));
    $("nextBtn").addEventListener("click", () => stepFrame(1));
    $("endBtn").addEventListener("click", () => {
      if (state.meta && state.meta.frames) {
        if (state.playing) pausePlayback();
        setFrame(state.meta.frames - 1);
      }
    });
    $("playBtn").addEventListener("click", togglePlay);
    $("loopBtn").addEventListener("click", () => {
      state.loop = !state.loop;
      updateTransport();
    });

    const tlBody = $("tlBody");
    tlBody.addEventListener("pointerdown", (ev) => {
      if (!state.meta || ev.target.closest(".mark-chip")) return;
      ev.preventDefault();
      tlBody.setPointerCapture(ev.pointerId);
      state.tlScrub = ev.pointerId;
      if (state.playing) pausePlayback();
      tlSeek(ev);
    });
    tlBody.addEventListener("pointermove", (ev) => {
      if (state.tlScrub === ev.pointerId && state.meta) {
        if (state.playing) pausePlayback();
        tlSeek(ev);
      }
    });
    const endScrub = (ev) => {
      if (state.tlScrub === ev.pointerId) state.tlScrub = null;
    };
    tlBody.addEventListener("pointerup", endScrub);
    tlBody.addEventListener("pointercancel", endScrub);
    $("tlMarks").addEventListener("click", (ev) => {
      const chip = ev.target.closest(".mark-chip");
      if (!chip || !state.meta) return;
      ev.stopPropagation();
      if (state.playing) pausePlayback();
      setFrame(Number(chip.dataset.frame));
    });

    $("previewClose").addEventListener("click", closePreviewModal);
    $("previewClose2").addEventListener("click", closePreviewModal);
    $("previewModal").addEventListener("pointerdown", (ev) => {
      if (ev.target === $("previewModal")) closePreviewModal();
    });
    $("procCancel").addEventListener("click", cancelExport);
    $("procCloseX").addEventListener("click", closeProcessModal);
    $("procClose").addEventListener("click", closeProcessModal);
    $("procErrorClose").addEventListener("click", closeProcessModal);
    $("tabResult").addEventListener("click", () => setResultTab("result"));
    $("tabCompare").addEventListener("click", () => setResultTab("compare"));

    window.addEventListener("resize", () => { layout(); syncSamCanvas(); });

    window.addEventListener("keydown", (ev) => {
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.key === "Escape") {
        if (!$("previewModal").classList.contains("hidden")) closePreviewModal();
        else if (!$("processModal").classList.contains("hidden") && !state.jobRunning) closeProcessModal();
        return;
      }
      if (!$("previewModal").classList.contains("hidden")) {
        return;
      }
      const mod = ev.ctrlKey || ev.metaKey;
      if (mod && ev.key.toLowerCase() === "z") {
        ev.preventDefault();
        if (ev.shiftKey) redo();
        else undo();
        return;
      }
      if (mod && ev.key.toLowerCase() === "y") {
        ev.preventDefault();
        redo();
        return;
      }
      if (mod) return;
      if (ev.key === " ") {
        ev.preventDefault();
        togglePlay();
      } else if (ev.key === "b" || ev.key === "B") {
        setActiveTool("brush");
      } else if (ev.key === "s" || ev.key === "S") {
        if (state.samAvailable && state.meta && !state.jobRunning)
          setActiveTool(state.activeTool === "sam" ? "brush" : "sam");
      } else if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        stepFrame(ev.shiftKey ? -10 : -1);
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        stepFrame(ev.shiftKey ? 10 : 1);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        if (state.meta) setFrame(0);
      } else if (ev.key === "End") {
        ev.preventDefault();
        if (state.meta) setFrame(state.meta.frames - 1);
      }
    });

    // drag and drop import
    let dragDepth = 0;
    window.addEventListener("dragenter", (ev) => {
      if (ev.dataTransfer && [...ev.dataTransfer.types].includes("Files")) {
        dragDepth++;
        $("dropOverlay").classList.remove("hidden");
      }
    });
    window.addEventListener("dragover", (ev) => ev.preventDefault());
    window.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (!dragDepth) $("dropOverlay").classList.add("hidden");
    });
    window.addEventListener("drop", (ev) => {
      ev.preventDefault();
      dragDepth = 0;
      $("dropOverlay").classList.add("hidden");
      const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
      if (f && !state.jobRunning) uploadFile(f);
    });
  }

  function init() {
    bindEvents();
    updateBrushUI();
    updateTransport();
    updateButtons();
    // Fetch device info and update the tag in the header
    fetch("/api/info")
      .then((r) => r.ok ? r.json() : null)
      .then((info) => {
        if (!info) return;
        if (info.device) {
          $("deviceTag").textContent = info.device.toUpperCase() + " · LaMa";
        }
        state.samAvailable = !!info.sam2;
        if (info.sam2) {
          $("deviceTag").textContent = (info.device || "mps").toUpperCase() + " · LaMa · SAM2";
        }
        updateButtons();
      })
      .catch(() => {});
    const match = /^#s=([a-f0-9]{12})$/.exec(location.hash || "");
    if (match) {
      fetch("/api/session/" + match[1])
        .then((r) => (r.ok ? r.json() : null))
        .then((meta) => (meta ? loadSession(meta) : loadSample()))
        .catch(() => loadSample());
    } else {
      loadSample();
    }
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();

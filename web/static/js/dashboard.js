const studioAlert = document.getElementById("studioAlert");
const tabStudio = document.getElementById("tabStudio");
const tabHistory = document.getElementById("tabHistory");
const studioSection = document.getElementById("studioSection");
const historySection = document.getElementById("historySection");
const recModeSelect = document.getElementById("recModeSelect");

function showError(msg) {
  studioAlert.textContent = msg;
  studioAlert.classList.remove("hidden");
}
function hideError() {
  studioAlert.classList.add("hidden");
}

document.getElementById("logoutBtn").onclick = async () => {
  await fetch("/api/auth/logout", { method: "POST" });
  window.location.href = "/login";
};

tabStudio.onclick = () => {
  tabStudio.classList.add("active");
  tabHistory.classList.remove("active");
  studioSection.classList.remove("hidden");
  historySection.classList.add("hidden");
};
tabHistory.onclick = () => {
  tabHistory.classList.add("active");
  tabStudio.classList.remove("active");
  historySection.classList.remove("hidden");
  studioSection.classList.add("hidden");
  loadHistory();
};

const modeButtons = document.querySelectorAll("[data-mode]");
const modePanels = {
  canvas: document.getElementById("modeCanvas"),
  sample: document.getElementById("modeSample"),
  upload: document.getElementById("modeUpload"),
};

modeButtons.forEach((btn) => {
  btn.onclick = () => {
    modeButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const m = btn.dataset.mode;
    Object.entries(modePanels).forEach(([k, el]) => el.classList.toggle("hidden", k !== m));
    hideError();
  };
});

// High-DPI Interactive Drawing Canvas with Undo Stack
const canvas = document.getElementById("drawCanvas");
const ctx = canvas.getContext("2d");
const brushSlider = document.getElementById("brushSlider");
const brushVal = document.getElementById("brushVal");
const undoStack = [];

function resetCanvas() {
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}
function pushUndo() {
  if (undoStack.length > 20) undoStack.shift();
  undoStack.push(canvas.toDataURL("image/png"));
}
resetCanvas();

brushSlider.oninput = () => { brushVal.textContent = brushSlider.value; };
document.getElementById("clearCanvasBtn").onclick = () => { pushUndo(); resetCanvas(); };
document.getElementById("undoCanvasBtn").onclick = () => {
  if (!undoStack.length) return;
  const img = new Image();
  img.onload = () => ctx.drawImage(img, 0, 0);
  img.src = undoStack.pop();
};

let drawing = false;
function getCanvasPos(e) {
  const rect = canvas.getBoundingClientRect();
  return {
    x: (e.clientX - rect.left) * (canvas.width / rect.width),
    y: (e.clientY - rect.top) * (canvas.height / rect.height),
  };
}
canvas.addEventListener("pointerdown", (e) => {
  pushUndo();
  drawing = true;
  canvas.setPointerCapture(e.pointerId);
  const p = getCanvasPos(e);
  ctx.beginPath();
  ctx.moveTo(p.x, p.y);
});
canvas.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const p = getCanvasPos(e);
  ctx.lineWidth = Number(brushSlider.value);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.strokeStyle = "#0f172a";
  ctx.lineTo(p.x, p.y);
  ctx.stroke();
});
const stopDraw = () => { drawing = false; ctx.closePath(); };
canvas.addEventListener("pointerup", stopDraw);
canvas.addEventListener("pointercancel", stopDraw);

document.getElementById("recognizeCanvasBtn").onclick = async () => {
  const fd = new FormData();
  fd.append("image_data_url", canvas.toDataURL("image/png"));
  fd.append("recognition_mode", recModeSelect.value);
  fd.append("source_type", "canvas");
  await runPredict(fd, "recognizeCanvasBtn");
};

// Samples
const sampleSelect = document.getElementById("sampleSelect");
const samplePreview = document.getElementById("samplePreview");
async function loadSamples() {
  const res = await fetch("/api/samples");
  if (!res.ok) return;
  const data = await res.json();
  sampleSelect.innerHTML = "";
  data.samples.forEach((s) => {
    const opt = document.createElement("option");
    opt.value = s.name;
    opt.dataset.word = s.is_word ? "1" : "0";
    opt.textContent = s.name;
    sampleSelect.appendChild(opt);
  });
  if (data.samples.length) {
    samplePreview.src = `/api/samples/${encodeURIComponent(data.samples[0].name)}`;
  }
}
sampleSelect.onchange = () => {
  const opt = sampleSelect.selectedOptions[0];
  if (opt) {
    samplePreview.src = `/api/samples/${encodeURIComponent(opt.value)}`;
    recModeSelect.value = opt.dataset.word === "1" ? "word" : "char";
  }
};
document.getElementById("recognizeSampleBtn").onclick = async () => {
  if (!sampleSelect.value) return;
  const fd = new FormData();
  fd.append("sample_name", sampleSelect.value);
  fd.append("recognition_mode", recModeSelect.value);
  fd.append("source_type", "sample");
  await runPredict(fd, "recognizeSampleBtn");
};

// Upload
let uploadedFile = null;
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("imageFileInput");
const uploadPreviewBox = document.getElementById("uploadPreviewBox");
const uploadPreview = document.getElementById("uploadPreview");
const recognizeUploadBtn = document.getElementById("recognizeUploadBtn");

function onSelectFile(file) {
  if (!file) return;
  uploadedFile = file;
  uploadPreview.src = URL.createObjectURL(file);
  uploadPreviewBox.classList.remove("hidden");
  recognizeUploadBtn.disabled = false;
}
dropzone.onclick = () => fileInput.click();
fileInput.onchange = (e) => onSelectFile(e.target.files[0]);
dropzone.ondragover = (e) => { e.preventDefault(); dropzone.classList.add("dragover"); };
dropzone.ondragleave = () => dropzone.classList.remove("dragover");
dropzone.ondrop = (e) => {
  e.preventDefault(); dropzone.classList.remove("dragover");
  if (e.dataTransfer.files.length) onSelectFile(e.dataTransfer.files[0]);
};
recognizeUploadBtn.onclick = async () => {
  if (!uploadedFile) return;
  const fd = new FormData();
  fd.append("file", uploadedFile);
  fd.append("recognition_mode", recModeSelect.value);
  fd.append("source_type", "upload");
  await runPredict(fd, "recognizeUploadBtn");
};

async function runPredict(formData, btnId) {
  hideError();
  const btn = document.getElementById(btnId);
  const oldText = btn.textContent;
  btn.disabled = true;
  btn.textContent = "Running Vision Model...";
  try {
    const res = await fetch("/api/predict", { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Recognition failed");
    renderResult(data);
    loadHistory();
  } catch (err) {
    showError(err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = oldText;
  }
}

function renderResult(data) {
  document.getElementById("resultPlaceholder").classList.add("hidden");
  document.getElementById("resultBody").classList.remove("hidden");
  document.getElementById("resLatency").textContent = `${data.latency_ms} ms · ${data.model_arch.toUpperCase()}`;
  document.getElementById("resText").textContent = data.predicted_text || "(none)";
  document.getElementById("resConfidence").textContent = `${(data.confidence * 100).toFixed(2)}%`;

  const charPanel = document.getElementById("charOutputPanel");
  const wordPanel = document.getElementById("wordOutputPanel");

  if (data.mode === "char") {
    document.getElementById("resModeLabel").textContent = "Predicted Character";
    charPanel.classList.remove("hidden");
    wordPanel.classList.add("hidden");
    document.getElementById("tensorPreview").src = data.preview_url;

    const bars = document.getElementById("topKBars");
    bars.innerHTML = "";
    (data.top_k || []).forEach((item) => {
      const pct = (item.confidence * 100).toFixed(2);
      bars.innerHTML += `
        <div class="prob-row">
          <span class="ocr-chip">'${item.character}'</span>
          <div class="prob-track"><div class="prob-fill" style="width: ${pct}%;"></div></div>
          <span class="muted" style="text-align: right;">${pct}%</span>
        </div>
      `;
    });
  } else {
    document.getElementById("resModeLabel").textContent = "Segmented Word / Sequence";
    charPanel.classList.add("hidden");
    wordPanel.classList.remove("hidden");
    const overlay = document.getElementById("wordOverlayImg");
    if (data.overlay_url) {
      overlay.src = data.overlay_url;
      overlay.classList.remove("hidden");
    } else {
      overlay.classList.add("hidden");
    }

    const tbody = document.getElementById("wordCharsTable");
    tbody.innerHTML = "";
    (data.characters || []).forEach((c) => {
      tbody.innerHTML += `
        <tr>
          <td>#${c.position}</td>
          <td><img src="${c.crop_url}" style="width: 34px; height: 34px; image-rendering: pixelated; border-radius: 4px;" /></td>
          <td><span class="ocr-chip">'${c.character}'</span></td>
          <td>${(c.confidence * 100).toFixed(2)}%</td>
        </tr>
      `;
    });
  }
}

async function loadHistory() {
  const res = await fetch("/api/history");
  if (!res.ok) return;
  const data = await res.json();
  const preds = data.predictions || [];
  document.getElementById("myTotalCount").textContent = preds.length;
  if (preds.length) {
    document.getElementById("myLastText").textContent = preds[0].predicted_text;
    document.getElementById("myLastConf").textContent = `${(preds[0].confidence * 100).toFixed(1)}% · ${preds[0].recognition_mode}`;
  }

  const tbody = document.getElementById("historyTableBody");
  tbody.innerHTML = "";
  if (!preds.length) {
    tbody.innerHTML = '<tr><td colspan="10" class="muted" style="text-align: center;">No OCR records yet.</td></tr>';
    return;
  }
  preds.forEach((p) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>#${p.id}</td>
      <td>${p.input_label}</td>
      <td>${p.source_type}</td>
      <td>${p.recognition_mode}</td>
      <td><span class="ocr-chip">${p.predicted_text}</span></td>
      <td>${(p.confidence * 100).toFixed(2)}%</td>
      <td>${p.model_arch}</td>
      <td>${p.latency_ms} ms</td>
      <td class="muted">${p.created_at}</td>
      <td><button class="btn btn-sm btn-danger" data-del="${p.id}">Delete</button></td>
    `;
    tbody.appendChild(tr);
  });
  tbody.querySelectorAll("[data-del]").forEach((btn) => {
    btn.onclick = async () => {
      await fetch(`/api/history/${btn.dataset.del}`, { method: "DELETE" });
      loadHistory();
    };
  });
}

document.getElementById("refreshHistoryBtn").onclick = loadHistory;
loadSamples();
loadHistory();

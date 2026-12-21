const adminAlert = document.getElementById("adminAlert");
const tabButtons = document.querySelectorAll("[data-admtab]");
const tabSections = {
  logs: document.getElementById("admTabLogs"),
  users: document.getElementById("admTabUsers"),
  model: document.getElementById("admTabModel"),
  audit: document.getElementById("admTabAudit"),
};
let cachedPredictions = [];

function showAdminAlert(msg, isError = true) {
  adminAlert.textContent = msg;
  adminAlert.className = `alert ${isError ? "alert-error" : "alert-success"}`;
  adminAlert.classList.remove("hidden");
}

document.getElementById("logoutBtn").onclick = async () => {
  await fetch("/api/auth/logout", { method: "POST" });
  window.location.href = "/login";
};

tabButtons.forEach((btn) => {
  btn.onclick = () => {
    tabButtons.forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    const target = btn.dataset.admtab;
    Object.entries(tabSections).forEach(([k, el]) => el.classList.toggle("hidden", k !== target));
    adminAlert.classList.add("hidden");
  };
});

async function loadAdminOverview() {
  const res = await fetch("/api/admin/overview");
  if (!res.ok) { showAdminAlert("Failed to load admin overview."); return; }
  const data = await res.json();
  const stats = data.stats || {};
  const mm = data.model_metrics || {};

  document.getElementById("admUsersCount").textContent = stats.total_users ?? 0;
  document.getElementById("admActiveUsers").textContent = `${stats.active_users ?? 0} active accounts`;
  document.getElementById("admPredCount").textContent = stats.total_predictions ?? 0;
  document.getElementById("admAvgConf").textContent = `Avg Confidence: ${((stats.avg_confidence || 0) * 100).toFixed(1)}%`;
  document.getElementById("admModelAcc").textContent = mm.test_accuracy ? `${(mm.test_accuracy * 100).toFixed(2)}%` : "—";
  document.getElementById("admModelArch").textContent = mm.architecture ? `${mm.architecture.toUpperCase()} · ${mm.num_classes} classes` : "—";
  document.getElementById("admAvgLatency").textContent = `${stats.avg_latency_ms || 0} ms`;

  const breakdown = document.getElementById("modeBreakdown");
  breakdown.innerHTML = "";
  (stats.mode_distribution || []).forEach((item) => {
    const chip = document.createElement("span");
    chip.className = "user-pill";
    chip.textContent = `${item.mode.toUpperCase()} mode: ${item.count}`;
    breakdown.appendChild(chip);
  });

  cachedPredictions = data.predictions || [];
  renderPredictionsTable();
  renderUsersTable(data.users || []);
  renderAuditTable(data.audit_logs || []);
  document.getElementById("admClassReport").textContent = data.classification_report || "No report.";
}

function renderPredictionsTable() {
  const q = document.getElementById("logFilterInput").value.trim().toLowerCase();
  const tbody = document.getElementById("admPredTable");
  tbody.innerHTML = "";
  const filtered = cachedPredictions.filter(
    (p) => !q || p.username.toLowerCase().includes(q) || p.predicted_text.toLowerCase().includes(q) || p.input_label.toLowerCase().includes(q)
  );
  if (!filtered.length) {
    tbody.innerHTML = '<tr><td colspan="11" class="muted" style="text-align: center;">No matching logs.</td></tr>';
    return;
  }
  filtered.forEach((p) => {
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td>#${p.id}</td>
      <td><strong>${p.username}</strong></td>
      <td>${p.input_label}</td>
      <td>${p.source_type}</td>
      <td>${p.recognition_mode}</td>
      <td><span class="ocr-chip">${p.predicted_text}</span></td>
      <td>${(p.confidence * 100).toFixed(2)}%</td>
      <td>${p.model_arch}</td>
      <td>${p.latency_ms} ms</td>
      <td class="muted">${p.created_at}</td>
      <td><button class="btn btn-sm btn-danger" data-delpred="${p.id}">Delete</button></td>
    `;
    tbody.appendChild(tr);
  });
  tbody.querySelectorAll("[data-delpred]").forEach((btn) => {
    btn.onclick = async () => {
      const r = await fetch(`/api/admin/predictions/${btn.dataset.delpred}`, { method: "DELETE" });
      if (r.ok) loadAdminOverview();
    };
  });
}
document.getElementById("logFilterInput").oninput = renderPredictionsTable;

function renderUsersTable(users) {
  const tbody = document.getElementById("admUsersTable");
  tbody.innerHTML = "";
  users.forEach((u) => {
    const active = Boolean(u.is_active);
    const nextRole = u.role === "admin" ? "user" : "admin";
    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td><strong>${u.username}</strong></td>
      <td>${u.full_name}<div class="muted">${u.email}</div></td>
      <td><span class="role-badge ${u.role}">${u.role}</span></td>
      <td><span class="status-pill ${active ? "active" : "inactive"}">${active ? "Active" : "Disabled"}</span></td>
      <td class="muted">${u.last_login || "Never"}</td>
      <td style="display: flex; gap: 6px; flex-wrap: wrap;">
        <button class="btn btn-sm" data-toggle-active="${u.id}" data-next="${!active}">${active ? "Disable" : "Enable"}</button>
        <button class="btn btn-sm" data-toggle-role="${u.id}" data-nextrole="${nextRole}">Make ${nextRole}</button>
        <button class="btn btn-sm btn-danger" data-deluser="${u.id}">Delete</button>
      </td>
    `;
    tbody.appendChild(tr);
  });

  tbody.querySelectorAll("[data-toggle-active]").forEach((btn) => {
    btn.onclick = async () => {
      const r = await fetch(`/api/admin/users/${btn.dataset.toggleActive}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ is_active: btn.dataset.next === "true" }),
      });
      const d = await r.json();
      if (!r.ok) showAdminAlert(d.detail || "Update failed"); else loadAdminOverview();
    };
  });
  tbody.querySelectorAll("[data-toggle-role]").forEach((btn) => {
    btn.onclick = async () => {
      const r = await fetch(`/api/admin/users/${btn.dataset.toggleRole}`, {
        method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ role: btn.dataset.nextrole }),
      });
      const d = await r.json();
      if (!r.ok) showAdminAlert(d.detail || "Role change failed"); else loadAdminOverview();
    };
  });
  tbody.querySelectorAll("[data-deluser]").forEach((btn) => {
    btn.onclick = async () => {
      const r = await fetch(`/api/admin/users/${btn.dataset.deluser}`, { method: "DELETE" });
      const d = await r.json();
      if (!r.ok) showAdminAlert(d.detail || "Delete failed"); else loadAdminOverview();
    };
  });
}

function renderAuditTable(audits) {
  const tbody = document.getElementById("admAuditTable");
  tbody.innerHTML = "";
  audits.forEach((a) => {
    tbody.innerHTML += `
      <tr>
        <td>#${a.id}</td>
        <td><strong>${a.actor}</strong></td>
        <td><span class="role-badge user">${a.action}</span></td>
        <td>${a.details}</td>
        <td class="muted">${a.created_at}</td>
      </tr>
    `;
  });
}

document.getElementById("adminCreateUserForm").onsubmit = async (e) => {
  e.preventDefault();
  const res = await fetch("/api/admin/users", {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      full_name: document.getElementById("newFullName").value,
      username: document.getElementById("newUsername").value,
      email: document.getElementById("newEmail").value,
      password: document.getElementById("newPassword").value,
      role: document.getElementById("newRole").value,
    }),
  });
  const data = await res.json();
  if (!res.ok) { showAdminAlert(data.detail || "Could not create user"); return; }
  showAdminAlert(`Account '${data.user.username}' created successfully.`, false);
  e.target.reset();
  loadAdminOverview();
};

loadAdminOverview();

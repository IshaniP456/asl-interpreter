// ---------------------------------------------------------------------------
// Talking to the backend filing cabinet — with a safety net.
//
// If the backend server is running, we use it (signs are shared + persistent).
// If it's NOT running (e.g. you only started the frontend), we quietly fall
// back to the browser's own localStorage so the app still works offline.
// ---------------------------------------------------------------------------

const LS_KEY = "asl-signs";

function loadLocal() {
  try {
    return JSON.parse(localStorage.getItem(LS_KEY)) || [];
  } catch {
    return [];
  }
}
function saveLocal(signs) {
  localStorage.setItem(LS_KEY, JSON.stringify(signs));
}

// Get every known sign: [{ label, samples: [[...],...] }, ...]
export async function loadSigns() {
  try {
    const res = await fetch("/api/signs");
    if (!res.ok) throw new Error("bad status");
    return await res.json();
  } catch {
    return loadLocal(); // backend down -> use local copy
  }
}

// Save a sign (label + its sample fingerprints).
export async function addSign(label, samples) {
  try {
    const res = await fetch("/api/signs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, samples }),
    });
    if (!res.ok) throw new Error("bad status");
    return await res.json();
  } catch {
    const signs = loadLocal();
    const existing = signs.find((s) => s.label === label);
    if (existing) existing.samples.push(...samples);
    else signs.push({ label, samples });
    saveLocal(signs);
    return { ok: true, offline: true };
  }
}

// Edit a sign: rename and/or replace its samples.
// payload: { newLabel?, samples? }
export async function updateSign(label, payload) {
  try {
    const res = await fetch(`/api/signs/${encodeURIComponent(label)}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) throw new Error("bad status");
    return await res.json();
  } catch {
    const signs = loadLocal();
    const sign = signs.find((s) => s.label === label);
    if (sign) {
      if (Array.isArray(payload.samples) && payload.samples.length) {
        sign.samples = payload.samples;
      }
      if (payload.newLabel && payload.newLabel !== label) {
        const target = signs.find((s) => s.label === payload.newLabel);
        if (target) {
          target.samples.push(...sign.samples);
          signs.splice(signs.indexOf(sign), 1);
        } else {
          sign.label = payload.newLabel;
        }
      }
    }
    saveLocal(signs);
    return { ok: true, offline: true };
  }
}

export async function deleteSign(label) {
  try {
    const res = await fetch(`/api/signs/${encodeURIComponent(label)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error("bad status");
    return await res.json();
  } catch {
    saveLocal(loadLocal().filter((s) => s.label !== label));
    return { ok: true, offline: true };
  }
}

// ---------------------------------------------------------------------------
// Talking to the backend filing cabinet — with a safety net.
//
// If the backend server is running, we use it (signs are shared + persistent).
// If it's NOT running (e.g. you only started the frontend), we quietly fall
// back to the browser's own localStorage so the app still works offline.
// ---------------------------------------------------------------------------

const LS_KEY = "asl-signs";
const LS_MOTION_KEY = "asl-motion-signs";

function loadLocal(key = LS_KEY) {
  try {
    return JSON.parse(localStorage.getItem(key)) || [];
  } catch {
    return [];
  }
}
function saveLocal(signs, key = LS_KEY) {
  localStorage.setItem(key, JSON.stringify(signs));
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

// Turn recognized signs (+ each sign's candidate words) into an English
// sentence via Claude on the backend. Throws if AI clean-up isn't available.
export async function completeTranscript(transcript, slots) {
  const res = await fetch("/api/complete", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ transcript, slots }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.message || "AI clean-up failed");
  }
  return (await res.json()).text;
}

// --- MOTION signs: [{ label, sequences: [[frame,...], ...] }, ...] ----------

export async function loadMotionSigns() {
  try {
    const res = await fetch("/api/motion-signs");
    if (!res.ok) throw new Error("bad status");
    return await res.json();
  } catch {
    return loadLocal(LS_MOTION_KEY);
  }
}

export async function addMotionSign(label, sequences) {
  try {
    const res = await fetch("/api/motion-signs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ label, sequences }),
    });
    if (!res.ok) throw new Error("bad status");
    return await res.json();
  } catch {
    const signs = loadLocal(LS_MOTION_KEY);
    const existing = signs.find((s) => s.label === label);
    if (existing) existing.sequences.push(...sequences);
    else signs.push({ label, sequences });
    saveLocal(signs, LS_MOTION_KEY);
    return { ok: true, offline: true };
  }
}

export async function deleteMotionSign(label) {
  try {
    const res = await fetch(`/api/motion-signs/${encodeURIComponent(label)}`, {
      method: "DELETE",
    });
    if (!res.ok) throw new Error("bad status");
    return await res.json();
  } catch {
    saveLocal(loadLocal(LS_MOTION_KEY).filter((s) => s.label !== label), LS_MOTION_KEY);
    return { ok: true, offline: true };
  }
}

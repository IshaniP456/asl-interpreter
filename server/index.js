// ---------------------------------------------------------------------------
// The backend = a simple "filing cabinet" for the signs people teach the app.
//
// It does exactly 3 things:
//   1. Hand back every sign it knows            (GET  /api/signs)
//   2. File a new sign someone just taught it   (POST /api/signs)
//   3. Throw a sign away                        (DELETE /api/signs/:label)
//
// Signs are stored in a plain JSON file (signs.json). No database needed for a
// hackathon — a file is the simplest filing cabinet that works.
// ---------------------------------------------------------------------------

import express from "express";
import cors from "cors";
import { readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DB_FILE = join(__dirname, "signs.json");             // static signs
const MOTION_FILE = join(__dirname, "motion-signs.json");  // motion signs
const PORT = process.env.PORT || 3001;

// --- tiny helpers to read/write a JSON "database" file ---------------------
async function loadDB(file = DB_FILE) {
  if (!existsSync(file)) return { signs: [] };
  try {
    return JSON.parse(await readFile(file, "utf8"));
  } catch {
    return { signs: [] };
  }
}
async function saveDB(db, file = DB_FILE) {
  await writeFile(file, JSON.stringify(db, null, 2));
}

const app = express();
app.use(cors());                       // let the website (different port) talk to us
app.use(express.json({ limit: "10mb" })); // sign samples are a bit chunky

// Health check so you can confirm the server is alive in a browser tab.
app.get("/api/health", (_req, res) => res.json({ ok: true }));

// 1. Get everything we know.
app.get("/api/signs", async (_req, res) => {
  const db = await loadDB();
  res.json(db.signs);
});

// 2. Teach the app a new sign (or add more examples to an existing one).
//    Body: { label: "A", samples: [[63 numbers], [63 numbers], ...] }
app.post("/api/signs", async (req, res) => {
  const { label, samples } = req.body || {};
  if (!label || !Array.isArray(samples) || samples.length === 0) {
    return res.status(400).json({ error: "need a label and at least one sample" });
  }
  const db = await loadDB();
  const existing = db.signs.find((s) => s.label === label);
  if (existing) {
    existing.samples.push(...samples);
  } else {
    db.signs.push({ label, samples });
  }
  await saveDB(db);
  res.json({ ok: true, label, total: (existing?.samples.length ?? samples.length) });
});

// 2b. Edit a sign: rename it and/or replace its samples.
//     Body: { newLabel?: "B", samples?: [[...],...] }
app.put("/api/signs/:label", async (req, res) => {
  const { newLabel, samples } = req.body || {};
  const db = await loadDB();
  const sign = db.signs.find((s) => s.label === req.params.label);
  if (!sign) return res.status(404).json({ error: "no such sign" });

  // Replace the hand-shape samples if new ones were recorded.
  if (Array.isArray(samples) && samples.length) sign.samples = samples;

  // Rename if asked. If the new name already exists, merge into it.
  if (newLabel && newLabel !== sign.label) {
    const target = db.signs.find((s) => s.label === newLabel);
    if (target) {
      target.samples.push(...sign.samples);
      db.signs = db.signs.filter((s) => s !== sign);
    } else {
      sign.label = newLabel;
    }
  }

  await saveDB(db);
  res.json({ ok: true, label: newLabel || req.params.label });
});

// 3. Forget a sign.
app.delete("/api/signs/:label", async (req, res) => {
  const db = await loadDB();
  const before = db.signs.length;
  db.signs = db.signs.filter((s) => s.label !== req.params.label);
  await saveDB(db);
  res.json({ ok: true, removed: before - db.signs.length });
});

// ---------------------------------------------------------------------------
// MOTION signs — same shape, but each sign stores `sequences` (flipbooks)
// instead of `samples` (single poses).
// ---------------------------------------------------------------------------

app.get("/api/motion-signs", async (_req, res) => {
  const db = await loadDB(MOTION_FILE);
  res.json(db.signs);
});

app.post("/api/motion-signs", async (req, res) => {
  const { label, sequences } = req.body || {};
  if (!label || !Array.isArray(sequences) || sequences.length === 0) {
    return res.status(400).json({ error: "need a label and at least one sequence" });
  }
  const db = await loadDB(MOTION_FILE);
  const existing = db.signs.find((s) => s.label === label);
  if (existing) existing.sequences.push(...sequences);
  else db.signs.push({ label, sequences });
  await saveDB(db, MOTION_FILE);
  res.json({ ok: true, label });
});

app.delete("/api/motion-signs/:label", async (req, res) => {
  const db = await loadDB(MOTION_FILE);
  const before = db.signs.length;
  db.signs = db.signs.filter((s) => s.label !== req.params.label);
  await saveDB(db, MOTION_FILE);
  res.json({ ok: true, removed: before - db.signs.length });
});

app.listen(PORT, () => {
  console.log(`🧠 ASL sign server listening on http://localhost:${PORT}`);
});

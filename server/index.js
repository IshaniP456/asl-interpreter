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
const DB_FILE = join(__dirname, "signs.json");
const PORT = process.env.PORT || 3001;

// --- tiny helpers to read/write the JSON "database" ------------------------
async function loadDB() {
  if (!existsSync(DB_FILE)) return { signs: [] };
  try {
    return JSON.parse(await readFile(DB_FILE, "utf8"));
  } catch {
    return { signs: [] };
  }
}
async function saveDB(db) {
  await writeFile(DB_FILE, JSON.stringify(db, null, 2));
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

app.listen(PORT, () => {
  console.log(`🧠 ASL sign server listening on http://localhost:${PORT}`);
});

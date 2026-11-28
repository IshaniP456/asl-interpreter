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
import Anthropic from "@anthropic-ai/sdk";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
const execFileAsync = promisify(execFile);
import { readFile, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";

const __dirname = dirname(fileURLToPath(import.meta.url));
const DB_FILE = join(__dirname, "signs.json");             // static signs
const MOTION_FILE = join(__dirname, "motion-signs.json");  // motion signs
const PORT = process.env.PORT || 3001;

// AI clean-up uses Claude. Two auth paths, tried in order per request:
//   1. ANTHROPIC_API_KEY env var — a plain API key.
//   2. `ant auth login` profile — we shell out to the ant CLI for a fresh
//      (auto-refreshed) OAuth token and attach the required oauth beta header.
// If neither works, the endpoint reports it and the feature stays off.
const ANT_BINS = ["ant", "/opt/homebrew/bin/ant", "/usr/local/bin/ant"];

async function antAccessToken() {
  for (const bin of ANT_BINS) {
    try {
      const { stdout } = await execFileAsync(bin, [
        "auth", "print-credentials", "--access-token",
      ]);
      const token = stdout.trim();
      if (token) return token;
    } catch {
      // try the next candidate path
    }
  }
  return null;
}

async function getAnthropicClient() {
  if (process.env.ANTHROPIC_API_KEY) return new Anthropic();
  const token = await antAccessToken();
  if (token) {
    return new Anthropic({
      authToken: token,
      defaultHeaders: { "anthropic-beta": "oauth-2025-04-20" },
    });
  }
  return null;
}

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

// ---------------------------------------------------------------------------
// AI clean-up: turn a sequence of recognized signs (with each sign's candidate
// words) into one natural English sentence, using Claude to pick the best
// candidate per position and add small connecting words.
//   Body: { transcript: "mother who", slots: [["mother",...],["who","deaf",...]] }
// ---------------------------------------------------------------------------
app.post("/api/complete", async (req, res) => {
  const anthropic = await getAnthropicClient();
  if (!anthropic) {
    return res.status(503).json({
      error: "no_api_key",
      message: "AI clean-up is off. Run `ant auth login` (or set ANTHROPIC_API_KEY) on the server machine.",
    });
  }
  const { transcript, slots } = req.body || {};
  const hasSlots = Array.isArray(slots) && slots.length > 0;
  if (!transcript && !hasSlots) {
    return res.status(400).json({ error: "nothing to clean up" });
  }

  const candidateText = hasSlots
    ? slots.map((c, i) => `  ${i + 1}. ${Array.isArray(c) ? c.join(", ") : c}`).join("\n")
    : "(none provided)";

  const system =
    "You turn a sequence of recognized American Sign Language signs into ONE natural English sentence. " +
    "ASL grammar drops small words and uses a different order than English. The sign recognizer is imperfect, " +
    "so for each position you are given its top candidate words (best first) — pick the candidate that best fits " +
    "a sensible sentence, reorder as needed, and add small connecting words (is, a, the, I, am, my) to make it read naturally. " +
    "Output ONLY the final English sentence — no preamble, no quotes, no explanation.";

  const user =
    `Recognized signs in order: ${transcript || "(use the candidates)"}\n\n` +
    `Per-sign candidate words (position: options, best first):\n${candidateText}\n\n` +
    "Most likely English sentence:";

  try {
    const msg = await anthropic.messages.create({
      model: "claude-opus-4-8",
      max_tokens: 200,
      system,
      messages: [{ role: "user", content: user }],
    });
    const text = msg.content
      .filter((b) => b.type === "text")
      .map((b) => b.text)
      .join("")
      .trim();
    res.json({ text });
  } catch (err) {
    console.error("AI clean-up failed:", err?.message || err);
    res.status(500).json({ error: "completion_failed", message: String(err?.message || err) });
  }
});

app.listen(PORT, () => {
  console.log(`🧠 ASL sign server listening on http://localhost:${PORT}`);
});

# 🤟 ASL Interpreter

A web app that watches your webcam, recognises ASL hand shapes, shows the
translation on the right, and can **speak it out loud**. You can also **teach
it your own signs** — including custom name-signs — with one button.

> **Honest scope:** real ASL is hand shape **+ motion + facial expression +
> grammar**, which is an unsolved research problem. This app nails the part that
> works reliably today: static **hand shapes** (the ASL alphabet / fingerspelling)
> plus any custom sign you teach it. Motion-based signs are a future upgrade.

---

## How it works (the donkey version)

| Piece | Tool | What it does |
|-------|------|--------------|
| See the hand | **MediaPipe Hand Landmarker** (Google, runs in your browser) | Turns your hand into 21 dots (x/y/z) |
| Make it comparable | `lib/landmarks.js` | Slides + scales the dots so the same sign always looks the same |
| Recognise it | `lib/classifier.js` (**KNN**) | Remembers taught signs and votes on the closest match |
| Say it | **Web Speech API** (browser built-in) | Reads the translation aloud, free |
| Remember signs | **Node + Express** (`server/`) | Stores custom signs in `signs.json` |
| The website | **React + Vite** (`client/`) | The two-panel UI |

**Why teach-your-own instead of a giant pre-trained model?** KNN lets you add a
new sign *instantly* (no retraining) — which is exactly what custom name-signs
need. A name is just another label you taught it.

---

## Run it (two terminals)

**1. Backend** (the sign filing cabinet):
```bash
cd server
npm install
npm start          # -> http://localhost:3001
```

**2. Frontend** (the website):
```bash
cd client
npm install
npm run dev        # -> http://localhost:5173
```

Open **http://localhost:5173**, allow camera access, and go.
> The frontend works even if the backend is off (it falls back to browser
> localStorage) — but run both so your signs persist properly.

---

## How to use it

1. Click **“＋ Add sign / name”**.
2. Type a label (a letter like `A`, a word like `hello`, or a name like `Ishani`).
3. Hold the hand shape and hit **● Record** — it grabs ~2s of samples.
4. Repeat for each sign you want. (For fingerspelling, teach `A`–`Z`.)
5. Now just sign — hold a shape steady for ~0.4s and it “types” into the
   translation. Toggle **Auto-speak** to hear it live, or hit **🔊 Speak**.

---

## Tuning (in `client/src/App.jsx`)

- `CONFIDENCE_GATE` — how sure it must be before guessing (raise if jumpy).
- `STABLE_FRAMES` — how long you hold a sign before it commits (raise to slow down).

## Roadmap
- [ ] Built-in ASL alphabet guide (reference images)
- [ ] Pre-trained alphabet model so it works before you teach it
- [ ] Motion/sequence signs (words with movement) via a few-frame model

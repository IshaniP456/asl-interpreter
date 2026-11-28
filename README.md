# ASL Interpreter

A web app that reads American Sign Language from a webcam, displays the
translation, and can speak it aloud. Users can teach the app their own signs —
including custom name-signs — with a single button.

> **Scope.** Full ASL combines hand shape, motion, facial expression, and
> grammar, which remains an open research problem. This app covers the parts
> that work reliably today: static **hand shapes** (the ASL alphabet /
> fingerspelling), custom taught signs, and **motion signs** taught by example
> and matched with Dynamic Time Warping. It does not interpret facial grammar
> or continuous, unsegmented signing.

---

## How it works

| Piece | Tool | Role |
|-------|------|------|
| Hand detection | MediaPipe Hand Landmarker (Google, in-browser) | Converts each frame into 21 hand landmarks (x/y/z) |
| Normalization | `lib/landmarks.js` | Translates + scales landmarks so the same shape looks the same regardless of position or hand size |
| Static recognition | `lib/classifier.js` (KNN) | Matches a single-frame landmark "fingerprint" against taught examples |
| Motion recognition | `lib/sequence.js` + `lib/motionClassifier.js` (DTW) | Matches a sequence of frames against taught motion examples, tolerant of speed differences |
| Speech | Web Speech API (browser built-in) | Reads the translation aloud |
| Storage | Node + Express (`server/`) | Persists taught signs to `signs.json` and `motion-signs.json` |
| UI | React + Vite (`client/`) | Two-panel interface: video left, translation right |

A key design choice is **teaching by example** rather than relying on a large
pre-trained model. Both the KNN (static) and DTW (motion) classifiers let a new
sign be added instantly with no retraining, which is what custom name-signs
require — a name is just another label.

---

## Running locally (two terminals)

**Backend** (sign storage):
```bash
cd server
npm install
npm start          # http://localhost:3001
```

**Frontend** (web app):
```bash
cd client
npm install
npm run dev        # http://localhost:5173
```

**Word model** (optional, recognizes 100 common ASL words; third terminal):
```bash
cd ml
python3.11 -m venv venv && venv/bin/python -m pip install -r requirements.txt   # first time
venv/bin/python scripts/api.py   # http://localhost:5002
```
Uses `ml/release/wlasl100` by default; `ASL_MODEL_DIR=release/wlasl300` for 300 words.

Open http://localhost:5173 and allow camera access. The translation panel shows
"Word model: 100 words" with a green dot when the word model is reachable.

> Without the word model the app works as before (letters, taught signs,
> motion signs). The frontend also works with the backend off (it falls back to browser
> localStorage), but running both lets taught signs persist properly.

---

## Usage

**Static signs (hand shapes).** Click `＋ Add sign / name`, type a label (a
letter such as `A`, a word such as `hello`, or a name such as `John`), hold the
hand shape, and record about two seconds of samples. To sign, hold a shape
steady for roughly half a second and it is added to the translation.

**Motion signs.** Click `🌀 Motion sign`, type a label, press record, perform the
full movement, then stop. Record the same motion a few times for better
accuracy. While signing, holding still types a letter and moving types a motion
word — the app detects movement to tell them apart.

**Train from a video clip.** Click `🎞 From video`, choose a short clip showing
one sign, and the app scans it frame by frame to extract samples. Best for the
alphabet and still hand shapes.

**Editing.** In `＋ Add sign / name`, each taught sign has an edit control to
rename it (keeping the trained shape) or re-record it (keeping the name).

**Output.** Toggle auto-speak to hear each committed word, or use the Speak
button to read the whole translation.

**Camera.** The video panel has a control to turn the camera off, which fully
releases the webcam.

**Recognition mode.** A toggle at the top switches between `Letters` (A–Z
fingerspelling), `Words` (the trained word model), and `My signs` (only custom
taught signs). Only the selected recognizer is active, so they don't interfere.

**AI clean-up.** In `Words` mode, recognized words auto-type into the transcript.
Clicking `✨ AI clean up` sends the recognized sequence (plus each sign's top
candidate words) to Claude, which returns a natural English sentence — see below
to enable it.

---

## Enable AI clean-up (optional)

The `✨ AI clean up` button calls the Claude API from the backend. It is optional:
if auth isn't configured, the button reports it and everything else still works.
Auth is per-machine and never committed — each developer sets up their own.

The backend authenticates per request via either:

1. **An `ant` CLI login (no key to manage):**
   ```bash
   brew install anthropics/tap/ant   # macOS; see docs for other OSes
   ant auth login                     # sign in with your own Anthropic account
   ```
   Restart the backend afterward. The server shells out to `ant` for a fresh
   (auto-refreshing) OAuth token, so it won't expire mid-session.

2. **An API key:** create one at console.anthropic.com and start the backend with
   it:
   ```bash
   ANTHROPIC_API_KEY=sk-ant-... npm start
   ```

Uses `claude-opus-4-8`; each click is one small request billed to your account.

---

## Tuning

Static (`client/src/App.jsx`):
- `CONFIDENCE_GATE` — how sure the classifier must be before it guesses.
- `STABLE_FRAMES` — how long a shape is held before it commits.

Motion segmentation (`client/src/App.jsx`):
- `MOTION_START` — frame-to-frame movement that begins a gesture.
- `QUIET_FRAMES` — consecutive still frames that end a gesture.
- `MOTION_CONFIDENCE` — how close the DTW match must be to commit.

Motion matching (`client/src/lib/motionClassifier.js`):
- `SEQ_LEN` — fixed length every gesture is resampled to.
- `MATCH_DISTANCE` — DTW distance threshold for a confident match.

---

## Roadmap

- [ ] Built-in ASL alphabet reference guide
- [ ] Pre-seeded alphabet so recognition works before any training
- [ ] Trained sequence model (e.g. on WLASL) for a large motion vocabulary

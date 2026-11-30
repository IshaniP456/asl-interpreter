# Demo guide

Everything needed to run a demo that works: which signs to use, a rehearsed
script, a backup video plan, and what to do if something goes wrong.

> **Status:** the word list below is chosen from **dataset results**. Every
> sign must be **confirmed on a live webcam** before demo day. Tick the
> "Live" column (3 out of 3 tries) and drop anything that fails.

---

## 1. Demo sign list

### Words (trained model, 100-word vocabulary)
Ranked by accuracy on held-out WLASL clips (val + test) for the current model
(v2: hand shape + movement). Distinct movements were preferred, so the model is
unlikely to mix them up with each other.

| # | Word | Dataset top-1 | Dataset top-5 | Live (3/3)? |
|---|---|---|---|---|
| 1 | help | 100% (5 clips) | 100% | ☐ |
| 2 | who | 80% (5 clips) | 100% | ☐ |
| 3 | yes | 80% (5 clips) | 100% | ☐ |
| 4 | no | 80% (5 clips) | 80% | ☐ |
| 5 | apple | 100% (4 clips) | 100% | ☐ |
| 6 | computer | 86% (7 clips) | 100% | ☐ |
| 7 | how | 100% (4 clips) | 100% | ☐ |
| 8 | basketball | 100% (4 clips) | 100% | ☐ |
| 9 | accident | 100% (4 clips) | 100% | ☐ |
| 10 | pull | 100% (4 clips) | 100% | ☐ |
| 11 | cousin | 100% (5 clips) | 100% | ☐ |
| 12 | fish | 100% (4 clips) | 100% | ☐ |
| 13 | bird | 100% (4 clips) | 100% | ☐ |
| 14 | year | 100% (5 clips) | 100% | ☐ |
| 15 | tall | 100% (4 clips) | 100% | ☐ |

**Backups** (if any above fail live): dog, laugh, but, room, son, brown, dark, like, change.
**Avoid on stage:** candy (often confused), finish, now, hot, deaf.

### Letters (built-in alphabet)
- **Use:** A, B, C, D, E, G, H, L, O, P, Q, U, V, W, X, Y (90-100% on new people)
- **Avoid:** R, N, S, T, K, F, Z (often confused with similar fist shapes)
- Words you can spell with safe letters: **LOVE**, **HELP**, **CODE**, **HOPE**, **GLOW**

### Taught signs (already in `server/signs.json`)
- **Hello**, **my name is**, **have**, **dog**

---

## 2. Demo script (about 3 minutes)

| Time | Say | Do |
|---|---|---|
| 0:00 | "Hundreds of thousands of people in the US use ASL, but most hearing people can't understand it. We built a web app that reads ASL from a normal webcam and turns it into text and speech." | App open, camera on, hands down. |
| 0:20 | "It knows the alphabet out of the box. No setup." | Fingerspell **L-O-V-E**, holding each letter about 1 second. |
| 0:40 | "It also knows 100 common words. This part is a neural network we trained on thousands of videos of real signers." | Sign **help**, **who**, **yes**. Point at the top-5 suggestions. |
| 1:10 | "If the first guess is wrong, it shows its top five, and you can tap the right one." | Point at the chips (tap one if needed). |
| 1:25 | "And you can teach it anything, like your own name sign, in seconds." | **＋ Add sign / name**, type a name, record 2 s, then sign it. |
| 1:50 | "It can speak the sentence too." | Turn on **Auto-speak**, or press **🔊 Speak**. |
| 2:05 | "How it works: every hand becomes 21 points, a vector of 63 numbers. Letters are found by nearest vectors; words by a model that reads a sequence of them. The camera image never leaves the laptop." | Optional: show the README results table. |
| 2:30 | "Results: 81% top-5 on 100 words, 83% on the alphabet for people it never saw. Limits: one sign at a time, no facial grammar." | — |
| 2:50 | "Thank you!" | — |

**Rules for demo day**
- Sign **only** words with a ✓ in the Live column.
- Sign slowly and clearly, about **1-2 seconds per word**, then **drop your hands**
  (that tells the app the word is finished).
- Good light on your hands, plain background, upper body in frame.
- If a word fails once, move on. Don't retry three times on stage.

---

## 3. Backup video (record before demo day)

Record the demo once on a good day, so a bad camera or Wi-Fi can't sink the
presentation.

**How to record (Mac):** QuickTime Player → File → **New Screen Recording** →
record the browser window. Turn on the microphone if narrating.

**Shot list (about 90 seconds)**
1. The app open, title visible, green "Word model" dot showing (3 s)
2. Fingerspell **L-O-V-E**: letters appear in the transcript (15 s)
3. Sign **help**, **who**, **yes**: words appear, top-5 chips visible (25 s)
4. Teach a name sign and sign it (25 s)
5. Press **🔊 Speak** (5 s)
6. Scroll the README **Results** table (10 s)

Save it as `demo.mp4`. Keep it on the laptop **and** in Google Drive. Don't
commit large videos to git.

---

## 4. Setup checklist (morning of the demo)

- [ ] `git pull` on the demo laptop
- [ ] Terminal 1: `cd server && npm start`
- [ ] Terminal 2: `cd client && npm run dev`
- [ ] Terminal 3: `cd ml && venv/bin/python scripts/api.py`
- [ ] Open http://localhost:5173 and allow the camera
- [ ] Green dot: "Word model: 100 words"
- [ ] Panel says it knows 30+ signs (alphabet + taught signs)
- [ ] Run through the script once
- [ ] Backup video ready to play

## 5. If something goes wrong

| Problem | Fix |
|---|---|
| Word model dot is grey | Terminal 3 isn't running; start `scripts/api.py` |
| Camera is black | Close Zoom/FaceTime/Photo Booth; reload the page |
| Letters type themselves while you sign words | Sign words with clear movement, then drop your hands |
| Words don't appear | Move more clearly; check the dot is green |
| Wrong word typed | Tap the right one in the top-5 chips, or use ⌫ Delete |
| Anything else | Play the backup video |

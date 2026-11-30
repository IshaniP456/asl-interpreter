// ---------------------------------------------------------------------------
// App = the conductor. It owns:
//   - the KNN bouncer (classifier)
//   - the running transcript
//   - the "is a sign being held steady?" logic that decides when to commit a
//     letter/word (so a quick flicker doesn't spam the sentence)
// ---------------------------------------------------------------------------

import { useEffect, useRef, useState } from "react";
import CameraPanel from "./components/CameraPanel.jsx";
import TranslationPanel from "./components/TranslationPanel.jsx";
import LearnPanel from "./components/LearnPanel.jsx";
import TrainModal from "./components/TrainModal.jsx";
import VideoTrainModal from "./components/VideoTrainModal.jsx";
import MotionTrainModal from "./components/MotionTrainModal.jsx";
import { KNNClassifier } from "./lib/classifier.js";
import { MotionClassifier } from "./lib/motionClassifier.js";
import { movementEnergy } from "./lib/sequence.js";
import {
  loadSigns, addSign, updateSign, deleteSign,
  loadMotionSigns, addMotionSign, deleteMotionSign,
  completeTranscript,
} from "./lib/api.js";
import { speak } from "./lib/speech.js";
import { addAlphabetSeed } from "./lib/alphabetSeed.js";
import { checkWordModel, predictWord, rawMotion } from "./lib/wordModel.js";

// Tuning knobs (static):
const CONFIDENCE_GATE = 0.55;  // ignore guesses the bouncer isn't sure about
const STABLE_FRAMES = 12;      // ~0.4s of a steady sign before we "type" it

// Tuning knobs (motion segmentation) — these are the ones to fiddle with if
// motion recognition feels too eager or too sleepy:
const MOTION_START = 0.015;    // frame-to-frame movement that starts a gesture
const QUIET_FRAMES = 7;        // this many still frames in a row = gesture over
const MIN_GESTURE_FRAMES = 6;  // ignore twitches shorter than this
const MAX_GESTURE_FRAMES = 90; // safety cap (~3s) so a gesture can't run forever
const MOTION_CONFIDENCE = 0.5; // how sure DTW must be to "type" a motion word
const MOTION_COOLDOWN_MS = 700;// after a motion fires, ignore static briefly

// Tuning knobs (trained WORD model, ml/scripts/api.py). Segmentation here uses
// RAW hand movement (screen units), so a hand travelling across the frame
// counts as motion even when its shape stays the same.
const WORD_START = 0.01;       // mean dot movement per frame that starts a word (calibrated on WLASL clips)
const WORD_QUIET_FRAMES = 8;   // still frames in a row that end it
const WORD_MIN_FRAMES = 10;    // shorter = a twitch, not a sign
const WORD_MAX_FRAMES = 120;   // safety cap (~4s)
const WORD_AUTO_COMMIT = 0.5;  // top guess this sure -> typed automatically

// Recognition modes keep the three brains from fighting each other:
//   letters  -> only single-letter fingerspelling (static KNN)
//   words    -> only the trained word model
//   mysigns  -> only the custom signs you taught (static + motion DTW)
const isLetter = (l) => l.length === 1;
const isCustomStatic = (l) => l.length > 1;

export default function App() {
  const classifierRef = useRef(new KNNClassifier(5));
  const motionClassifierRef = useRef(new MotionClassifier());
  const latestVecRef = useRef(null);  // freshest hand fingerprint (for training)
  const stabilityRef = useRef({ label: null, count: 0, committed: null });

  // Motion segmentation state (lives in refs so it doesn't trigger re-renders).
  const prevVecRef = useRef(null);
  const gestureRef = useRef({ active: false, frames: [], quiet: 0 });
  const cooldownUntilRef = useRef(0);

  // Trained word model state.
  const prevRawRef = useRef(null);
  const wordSegRef = useRef({ active: false, frames: [], quiet: 0 });
  const lastMotionCommitRef = useRef(0);   // when a taught (DTW) motion sign last fired
  const lastWordRef = useRef(null);        // last auto-typed word (de-dupe repeats)
  const wordSlotsRef = useRef([]);         // top-k candidates per typed word (for AI clean-up)

  const [knownLabels, setKnownLabels] = useState([]);
  const [motionLabels, setMotionLabels] = useState([]);
  const [current, setCurrent] = useState({ label: null, confidence: 0 });
  const [transcript, setTranscript] = useState("");
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [showTrainer, setShowTrainer] = useState(false);
  const [showVideoTrainer, setShowVideoTrainer] = useState(false);
  const [showMotionTrainer, setShowMotionTrainer] = useState(false);
  const [aiBusy, setAiBusy] = useState(false);
  const [wordModel, setWordModel] = useState(null);   // { words, labels } or null = offline
  const [wordGuesses, setWordGuesses] = useState([]); // [{ word, prob }]
  const wordModelRef = useRef(null);
  wordModelRef.current = wordModel;

  // Which recognizer is active. Default to words (the trained model) so letters
  // stop interfering while signing words.
  const [mode, setMode] = useState("words");
  const modeRef = useRef(mode);
  modeRef.current = mode;

  // Learn mode: the sign the learner should make, and the last recognized attempt.
  const learnTargetRef = useRef(null);                 // { label, kind } or null
  const [learnAttempt, setLearnAttempt] = useState(null); // { id, label, guesses }
  const attemptIdRef = useRef(0);

  // Which recognizer runs right now. In Learn mode it follows the target's kind
  // (letters -> KNN letters, words -> trained model, mysigns -> taught signs).
  function activeKind() {
    return modeRef.current === "learn" ? learnTargetRef.current?.kind || null : modeRef.current;
  }

  function resetRecognizers() {
    gestureRef.current = { active: false, frames: [], quiet: 0 };
    wordSegRef.current = { active: false, frames: [], quiet: 0 };
    stabilityRef.current = { label: null, count: 0, committed: null };
    prevVecRef.current = null;
    prevRawRef.current = null;
    lastWordRef.current = null;
  }

  // Recognized sign -> typed into the transcript, or judged in Learn mode.
  function deliver(label, guesses = null) {
    if (modeRef.current === "learn") {
      attemptIdRef.current += 1;
      setLearnAttempt({ id: attemptIdRef.current, label, guesses });
      return;
    }
    commit(label);
  }

  function handleLearnTarget(target) {
    learnTargetRef.current = target;
    resetRecognizers();
    setCurrent({ label: null, confidence: 0 });
    setWordGuesses([]);
  }

  // Switching mode clears any half-finished gesture/guess so nothing stale fires.
  useEffect(() => {
    gestureRef.current = { active: false, frames: [], quiet: 0 };
    wordSegRef.current = { active: false, frames: [], quiet: 0 };
    stabilityRef.current = { label: null, count: 0, committed: null };
    prevVecRef.current = null;
    prevRawRef.current = null;
    lastWordRef.current = null;
    wordSlotsRef.current = [];
    setCurrent({ label: null, confidence: 0 });
    setWordGuesses([]);
  }, [mode]);

  const autoSpeakRef = useRef(autoSpeak);
  autoSpeakRef.current = autoSpeak;

  // Load every previously-taught sign (static + motion) on startup.
  useEffect(() => {
    (async () => {
      const signs = await loadSigns();
      for (const s of signs) classifierRef.current.addMany(s.label, s.samples);
      // Built-in A-Z, merged into any taught letter of the same name.
      await addAlphabetSeed(classifierRef.current, signs.map((s) => s.label));
      setKnownLabels(classifierRef.current.labels());

      const motion = await loadMotionSigns();
      for (const s of motion) motionClassifierRef.current.addMany(s.label, s.sequences);
      setMotionLabels(motionClassifierRef.current.labels());
    })();
  }, []);

  // Find the word-model server (and keep checking, so starting it later works).
  useEffect(() => {
    let stop = false;
    async function poll() {
      const info = await checkWordModel();
      if (!stop) setWordModel(info);
    }
    poll();
    const id = setInterval(poll, 10000);
    return () => {
      stop = true;
      clearInterval(id);
    };
  }, []);

  // Append a committed token to the sentence.
  function commit(label) {
    setTranscript((prev) => {
      // Single characters join tight ("H","I" -> "HI"); words get spaced.
      const isWord = label.length > 1;
      const next = isWord
        ? (prev ? prev.trimEnd() + " " + label + " " : label + " ")
        : prev + label;
      return next;
    });
    if (autoSpeakRef.current) speak(label);
  }

  // A buffered gesture just finished: ask the motion bouncer what it was.
  function endGesture() {
    const g = gestureRef.current;
    const frames = g.frames;
    g.active = false;
    g.frames = [];
    g.quiet = 0;
    if (frames.length < MIN_GESTURE_FRAMES) return;

    const { label, confidence } = motionClassifierRef.current.predict(frames);
    if (label && confidence >= MOTION_CONFIDENCE) {
      deliver(label);
      lastMotionCommitRef.current = Date.now();
      cooldownUntilRef.current = Date.now() + MOTION_COOLDOWN_MS; // hush static
    }
  }

  // A word-sized movement just finished: ask the trained model what it was.
  async function endWord() {
    const w = wordSegRef.current;
    const frames = w.frames;
    w.active = false;
    w.frames = [];
    w.quiet = 0;
    // Short movements (e.g. moving between fingerspelled letters) are ignored
    // and don't pause letter typing.
    if (frames.length < WORD_MIN_FRAMES || !wordModelRef.current) return;
    cooldownUntilRef.current = Date.now() + MOTION_COOLDOWN_MS;

    const guesses = await predictWord(frames, 5);
    if (!guesses) {
      setWordModel(null); // server went away
      return;
    }
    if (!guesses.length) return;
    setWordGuesses(guesses);

    const top = guesses[0];
    if (modeRef.current === "learn") {   // every attempt counts in Learn mode
      deliver(top.word, guesses);
      return;
    }
    // Don't type the same word twice in a row (kills "apple apple apple...").
    if (top.word === lastWordRef.current) return;
    lastWordRef.current = top.word;
    // Remember this sign's candidate words so the AI clean-up can choose better.
    wordSlotsRef.current.push(guesses.map((g) => g.word));
    commit(top.word);
  }

  // Called every frame by CameraPanel (before handleVector) with raw hands.
  function handleFrame(frame) {
    if (activeKind() !== "words") return;   // word model only runs for word signs
    const w = wordSegRef.current;
    const prev = prevRawRef.current;
    prevRawRef.current = frame.hands.length ? frame : null;

    if (!frame.hands.length) {
      if (w.active) endWord();
      lastWordRef.current = null;   // a pause lets you sign the same word again
      return;
    }
    if (!wordModelRef.current) return;

    const move = rawMotion(frame, prev);
    if (move > WORD_START) {
      if (!w.active) {
        w.active = true;
        w.frames = prev ? [prev] : [];
      }
      w.frames.push(frame);
      w.quiet = 0;
      if (w.frames.length >= WORD_MAX_FRAMES) endWord();
    } else if (w.active) {
      w.frames.push(frame);
      w.quiet++;
      if (w.quiet >= WORD_QUIET_FRAMES) endWord();
    }
  }

  // Called ~30x/second by CameraPanel with the latest hand fingerprint.
  function handleVector(vec) {
    const mode = activeKind();
    latestVecRef.current = vec;
    if (!mode) return;   // Learn mode with no target yet: just watch
    const g = gestureRef.current;

    if (!vec) {
      // Hand left the frame: finish any in-progress gesture, then reset all.
      if (mode === "mysigns" && g.active) endGesture();
      setCurrent({ label: null, confidence: 0 });
      stabilityRef.current = { label: null, count: 0, committed: null };
      prevVecRef.current = null;
      return;
    }

    // ----- MOTION PATH (My signs only): carve DTW gestures out of the stream --
    if (mode === "mysigns") {
      const prev = prevVecRef.current;
      const move = prev ? movementEnergy(vec, prev) : 0;
      prevVecRef.current = vec;
      if (move > MOTION_START) {
        if (!g.active) {
          g.active = true;
          g.frames = prev ? [prev] : [];
        }
        g.frames.push(vec);
        g.quiet = 0;
        if (g.frames.length >= MAX_GESTURE_FRAMES) endGesture();
      } else if (g.active) {
        g.frames.push(vec);
        g.quiet++;
        if (g.quiet >= QUIET_FRAMES) endGesture();
      }
    } else {
      prevVecRef.current = vec;
    }

    // ----- WORDS mode: the trained model runs in handleFrame, nothing here ----
    if (mode === "words") return;

    // ----- STATIC PATH: Letters mode -> letters only; My signs -> custom only -
    const allow = mode === "letters" ? isLetter : isCustomStatic;
    const { label, confidence } = classifierRef.current.predict(vec, allow);
    if (!g.active) setCurrent({ label, confidence });

    if (g.active || Date.now() < cooldownUntilRef.current) return;

    const st = stabilityRef.current;
    if (!label || confidence < CONFIDENCE_GATE) {
      st.count = 0;
      st.label = null;
      return;
    }
    if (label === st.label) st.count++;
    else {
      st.label = label;
      st.count = 1;
    }
    if (st.count >= STABLE_FRAMES && label !== st.committed) {
      deliver(label);
      st.committed = label;
    }
  }

  async function handleSaveSign(label, samples) {
    classifierRef.current.addMany(label, samples);
    setKnownLabels(classifierRef.current.labels());
    await addSign(label, samples);
  }

  // Edit an existing sign: rename it and/or replace its hand-shape samples.
  async function handleUpdateSign(oldLabel, { newLabel, samples }) {
    const c = classifierRef.current;
    const finalLabel = newLabel || oldLabel;
    if (Array.isArray(samples) && samples.length) {
      c.removeLabel(oldLabel);
      c.addMany(finalLabel, samples);
    } else if (newLabel && newLabel !== oldLabel) {
      c.renameLabel(oldLabel, newLabel);
    }
    setKnownLabels(c.labels());
    await updateSign(oldLabel, { newLabel, samples });
  }

  async function handleDeleteSign(label) {
    classifierRef.current.removeLabel(label);
    setKnownLabels(classifierRef.current.labels());
    await deleteSign(label);
  }

  // --- motion sign handlers ---
  async function handleSaveMotion(label, sequences) {
    motionClassifierRef.current.addMany(label, sequences);
    setMotionLabels(motionClassifierRef.current.labels());
    await addMotionSign(label, sequences);
  }

  async function handleDeleteMotion(label) {
    motionClassifierRef.current.removeLabel(label);
    setMotionLabels(motionClassifierRef.current.labels());
    await deleteMotionSign(label);
  }

  // Ask Claude to turn the recognized signs (+ each sign's candidate words)
  // into a natural English sentence, fixing wrong picks using context.
  async function handleAiCleanup() {
    const slots = wordSlotsRef.current;
    if (!transcript.trim() && slots.length === 0) return;
    setAiBusy(true);
    try {
      const cleaned = await completeTranscript(transcript, slots);
      if (cleaned) setTranscript(cleaned + " ");
      if (autoSpeakRef.current && cleaned) speak(cleaned);
    } catch (e) {
      alert("AI clean-up: " + e.message);
    } finally {
      setAiBusy(false);
    }
  }

  return (
    <div className="app">
      <header>
        <h1>🤟 ASL Interpreter</h1>
        <div className="header-actions">
          <button onClick={() => setShowMotionTrainer(true)}>🌀 Motion sign</button>
          <button onClick={() => setShowVideoTrainer(true)}>🎞 From video</button>
          <button className="primary" onClick={() => setShowTrainer(true)}>
            ＋ Add sign / name
          </button>
        </div>
      </header>

      <div className="mode-toggle" role="group" aria-label="Recognition mode">
        <button
          className={`mode ${mode === "letters" ? "active" : ""}`}
          onClick={() => setMode("letters")}
          title="Fingerspelling: recognize A–Z letters"
        >
          Letters
        </button>
        <button
          className={`mode ${mode === "words" ? "active" : ""}`}
          onClick={() => setMode("words")}
          title="Trained model: recognize common ASL words"
        >
          Words
        </button>
        <button
          className={`mode ${mode === "mysigns" ? "active" : ""}`}
          onClick={() => setMode("mysigns")}
          title="Only the custom signs you've taught (static + motion)"
        >
          My signs
        </button>
        <button
          className={`mode ${mode === "learn" ? "active" : ""}`}
          onClick={() => setMode("learn")}
          title="Practice signs and get feedback"
        >
          🎓 Learn
        </button>
      </div>

      <main className="panels">
        <CameraPanel onVector={handleVector} onFrame={handleFrame} />
        {mode === "learn" ? (
          <LearnPanel
            attempt={learnAttempt}
            onTargetChange={handleLearnTarget}
            wordModel={wordModel}
            mySigns={[...knownLabels.filter(isCustomStatic), ...motionLabels]}
          />
        ) : (
          <TranslationPanel
            current={current}
            transcript={transcript}
            autoSpeak={autoSpeak}
            setAutoSpeak={setAutoSpeak}
            knownLabels={[...knownLabels, ...motionLabels]}
            wordModel={wordModel}
            wordGuesses={wordGuesses}
            onPickWord={(word) => {
              commit(word);
              setWordGuesses([]);
            }}
            onAiCleanup={handleAiCleanup}
            aiBusy={aiBusy}
            onSpace={() => setTranscript((p) => p + " ")}
            onClear={() => {
              setTranscript("");
              wordSlotsRef.current = [];
              lastWordRef.current = null;
            }}
            onBackspace={() => setTranscript((p) => p.slice(0, -1))}
          />
        )}
      </main>

      {showTrainer && (
        <TrainModal
          latestVecRef={latestVecRef}
          knownLabels={knownLabels}
          onSave={handleSaveSign}
          onUpdate={handleUpdateSign}
          onDelete={handleDeleteSign}
          onClose={() => setShowTrainer(false)}
        />
      )}

      {showVideoTrainer && (
        <VideoTrainModal
          knownLabels={knownLabels}
          onSave={handleSaveSign}
          onClose={() => setShowVideoTrainer(false)}
        />
      )}

      {showMotionTrainer && (
        <MotionTrainModal
          latestVecRef={latestVecRef}
          knownLabels={motionLabels}
          onSave={handleSaveMotion}
          onDelete={handleDeleteMotion}
          onClose={() => setShowMotionTrainer(false)}
        />
      )}

      <footer>
        <p>
          Reads static hand <em>shapes</em> (alphabet + custom names) <strong>and</strong>{" "}
          <em>motion</em> signs you teach it (hello, thank you…) via DTW sequence
          matching, plus a trained model of common ASL words (when its server
          is running). Hold still to type a letter; move to type a word.
        </p>
      </footer>
    </div>
  );
}

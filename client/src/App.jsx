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
import TrainModal from "./components/TrainModal.jsx";
import VideoTrainModal from "./components/VideoTrainModal.jsx";
import { KNNClassifier } from "./lib/classifier.js";
import { loadSigns, addSign, updateSign, deleteSign } from "./lib/api.js";
import { speak } from "./lib/speech.js";

// Tuning knobs:
const CONFIDENCE_GATE = 0.55;  // ignore guesses the bouncer isn't sure about
const STABLE_FRAMES = 12;      // ~0.4s of a steady sign before we "type" it

export default function App() {
  const classifierRef = useRef(new KNNClassifier(5));
  const latestVecRef = useRef(null);  // freshest hand fingerprint (for training)
  const stabilityRef = useRef({ label: null, count: 0, committed: null });

  const [knownLabels, setKnownLabels] = useState([]);
  const [current, setCurrent] = useState({ label: null, confidence: 0 });
  const [transcript, setTranscript] = useState("");
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [showTrainer, setShowTrainer] = useState(false);
  const [showVideoTrainer, setShowVideoTrainer] = useState(false);

  const autoSpeakRef = useRef(autoSpeak);
  autoSpeakRef.current = autoSpeak;

  // Load every previously-taught sign on startup.
  useEffect(() => {
    (async () => {
      const signs = await loadSigns();
      for (const s of signs) classifierRef.current.addMany(s.label, s.samples);
      setKnownLabels(classifierRef.current.labels());
    })();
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

  // Called ~30x/second by CameraPanel with the latest hand fingerprint.
  function handleVector(vec) {
    latestVecRef.current = vec;

    if (!vec) {
      // Hand left the frame: reset so the same sign can be typed again later.
      setCurrent({ label: null, confidence: 0 });
      stabilityRef.current = { label: null, count: 0, committed: null };
      return;
    }

    const { label, confidence } = classifierRef.current.predict(vec);
    setCurrent({ label, confidence });

    const st = stabilityRef.current;

    if (!label || confidence < CONFIDENCE_GATE) {
      st.count = 0;
      st.label = null;
      // Note: we keep `committed` so we don't re-fire the same held sign.
      return;
    }

    if (label === st.label) st.count++;
    else {
      st.label = label;
      st.count = 1;
    }

    // Held long enough AND it's not the sign we just committed -> type it.
    if (st.count >= STABLE_FRAMES && label !== st.committed) {
      commit(label);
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

  return (
    <div className="app">
      <header>
        <h1>🤟 ASL Interpreter</h1>
        <div className="header-actions">
          <button onClick={() => setShowVideoTrainer(true)}>🎞 From video</button>
          <button className="primary" onClick={() => setShowTrainer(true)}>
            ＋ Add sign / name
          </button>
        </div>
      </header>

      <main className="panels">
        <CameraPanel onVector={handleVector} />
        <TranslationPanel
          current={current}
          transcript={transcript}
          autoSpeak={autoSpeak}
          setAutoSpeak={setAutoSpeak}
          knownLabels={knownLabels}
          onSpace={() => setTranscript((p) => p + " ")}
          onClear={() => setTranscript("")}
          onBackspace={() => setTranscript((p) => p.slice(0, -1))}
        />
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

      <footer>
        <p>
          Recognises hand <em>shapes</em> (great for the ASL alphabet + custom
          name-signs). Full motion-based ASL is a future upgrade.
        </p>
      </footer>
    </div>
  );
}

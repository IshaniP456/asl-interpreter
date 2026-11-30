// ---------------------------------------------------------------------------
// The RIGHT panel in Learn mode: practice signs and get feedback.
//
//   1. Pick a deck (Letters / Words / My signs).
//   2. The panel shows a target ("Sign: help") with a hint.
//   3. App runs the matching recognizer and sends each recognized attempt here
//      (the `attempt` prop). We judge it: ✅ perfect, 👍 close (in the top 3),
//      or ❌ try again. Three misses unlock "Skip".
//   4. After 10 signs: a summary with score, first-try count, best streak,
//      and the signs worth practising again.
// ---------------------------------------------------------------------------

import { useEffect, useRef, useState } from "react";
import {
  buildSession, judgeAttempt, loadBest, saveBest, SESSION_LENGTH,
} from "../lib/learnDeck.js";

const DECKS = [
  { id: "letters", name: "Letters", blurb: "Fingerspell A-Z (hold each shape still)" },
  { id: "words", name: "Words", blurb: "Common ASL words (trained model)" },
  { id: "mysigns", name: "My signs", blurb: "Signs you taught the app" },
];
const ADVANCE_MS = 1200;   // how long the ✅ shows before the next sign
const MISSES_TO_SKIP = 3;

export default function LearnPanel({ attempt, onTargetChange, wordModel, mySigns }) {
  const [deck, setDeck] = useState(null);
  const [session, setSession] = useState([]);
  const [index, setIndex] = useState(0);
  const [misses, setMisses] = useState(0);
  const [feedback, setFeedback] = useState(null);   // { type, text }
  const [results, setResults] = useState([]);       // per target
  const [streak, setStreak] = useState(0);
  const [bestStreak, setBestStreak] = useState(0);
  const advancingRef = useRef(false);

  const target = session[index] || null;
  const done = deck && index >= session.length && session.length > 0;

  // Tell App which sign we're waiting for (it picks the recognizer from `kind`).
  useEffect(() => {
    onTargetChange(done ? null : target);
  }, [target, done]); // eslint-disable-line react-hooks/exhaustive-deps

  // Leaving Learn mode: stop listening.
  useEffect(() => () => onTargetChange(null), []); // eslint-disable-line react-hooks/exhaustive-deps

  function start(deckId) {
    const s = buildSession(deckId, { modelLabels: wordModel?.labels || [], mySigns });
    setDeck(deckId);
    setSession(s);
    setIndex(0);
    setMisses(0);
    setFeedback(null);
    setResults([]);
    setStreak(0);
    setBestStreak(0);
    advancingRef.current = false;
  }

  function finishTarget(outcome) {
    const record = { label: target.label, misses, outcome };
    setResults((r) => [...r, record]);
    advancingRef.current = true;
    setTimeout(() => {
      advancingRef.current = false;
      setFeedback(null);
      setMisses(0);
      setIndex((i) => i + 1);
    }, outcome === "skipped" ? 0 : ADVANCE_MS);
  }

  // Judge each attempt App sends us.
  useEffect(() => {
    if (!attempt || !target || advancingRef.current) return;
    const verdict = judgeAttempt(target, attempt.label, attempt.guesses);
    if (verdict === "perfect" || verdict === "close") {
      setFeedback({
        type: verdict,
        text: verdict === "perfect" ? "✅ Perfect!" : `👍 Close! "${target.label}" was in the top 3`,
      });
      const s = streak + 1;
      setStreak(s);
      setBestStreak((b) => Math.max(b, s));
      finishTarget(misses === 0 ? "first-try" : "passed");
    } else {
      setMisses((m) => m + 1);
      setStreak(0);
      setFeedback({ type: "wrong", text: `❌ That looked like "${attempt.label}". Try again!` });
    }
  }, [attempt?.id]); // eslint-disable-line react-hooks/exhaustive-deps

  // Save the best score once a session ends.
  const passed = results.filter((r) => r.outcome !== "skipped").length;
  const firstTry = results.filter((r) => r.outcome === "first-try").length;
  const score = session.length ? Math.round((passed / session.length) * 100) : 0;
  useEffect(() => {
    if (done) saveBest(deck, score);
  }, [done]); // eslint-disable-line react-hooks/exhaustive-deps

  // ---- deck picker ---------------------------------------------------------
  if (!deck) {
    return (
      <div className="panel learn-panel">
        <h2>🎓 Learn</h2>
        <p className="learn-intro">
          Practice signs and get instant feedback. Each session is {SESSION_LENGTH} signs.
        </p>
        <div className="deck-list">
          {DECKS.map((d) => {
            const disabled =
              (d.id === "words" && !wordModel) || (d.id === "mysigns" && mySigns.length === 0);
            const best = loadBest(d.id);
            return (
              <button key={d.id} className="deck" disabled={disabled} onClick={() => start(d.id)}>
                <strong>{d.name}</strong>
                <span>{d.blurb}</span>
                {disabled && (
                  <em>{d.id === "words" ? "Start the word model first" : "Teach a sign first"}</em>
                )}
                {!disabled && best > 0 && <em>Best: {best}%</em>}
              </button>
            );
          })}
        </div>
      </div>
    );
  }

  // ---- summary -------------------------------------------------------------
  if (done) {
    const practice = [...new Set(results.filter((r) => r.outcome === "skipped" || r.misses > 0)
      .map((r) => r.label))];
    return (
      <div className="panel learn-panel">
        <h2>🎓 Session complete</h2>
        <div className="learn-score">{score}%</div>
        <ul className="learn-stats">
          <li><strong>{passed}</strong> of {session.length} signed correctly</li>
          <li><strong>{firstTry}</strong> on the first try</li>
          <li>Best streak: <strong>{bestStreak}</strong></li>
          <li>Personal best: <strong>{Math.max(loadBest(deck), score)}%</strong></li>
        </ul>
        {practice.length > 0 ? (
          <>
            <h3>Practice these again</h3>
            <div className="vocab-chips">
              {practice.map((l) => <span key={l} className="chip">{l}</span>)}
            </div>
          </>
        ) : (
          <p className="learn-intro">Flawless. Nothing to practice! 🎉</p>
        )}
        <div className="controls">
          <button className="primary" onClick={() => start(deck)}>↻ Again</button>
          <button onClick={() => setDeck(null)}>Choose another deck</button>
        </div>
      </div>
    );
  }

  // ---- empty deck (e.g. a model that knows none of the practice words) ------
  if (!target) {
    return (
      <div className="panel learn-panel">
        <h2>🎓 Learn</h2>
        <p className="learn-intro">There are no signs to practice in this deck yet.</p>
        <div className="controls">
          <button onClick={() => setDeck(null)}>Choose another deck</button>
        </div>
      </div>
    );
  }

  // ---- practising ----------------------------------------------------------
  return (
    <div className="panel learn-panel">
      <div className="learn-head">
        <h2>🎓 Learn: {DECKS.find((d) => d.id === deck)?.name}</h2>
        <span className="learn-progress">{index + 1} / {session.length}</span>
      </div>
      <div className="learn-bar"><div style={{ width: `${(index / session.length) * 100}%` }} /></div>

      <div className="learn-target">
        <span className="learn-label">Sign:</span>
        <span className="learn-word">{target.label}</span>
      </div>
      {target.hint && <p className="learn-hint">{target.hint}</p>}
      {target.videoUrl && (
        <a className="learn-link" href={target.videoUrl} target="_blank" rel="noreferrer">
          ▶ Watch how to sign "{target.label}"
        </a>
      )}

      <div className={`learn-feedback ${feedback?.type || ""}`}>
        {feedback?.text || "Watching…"}
      </div>

      <div className="controls">
        <button
          className={misses >= MISSES_TO_SKIP ? "primary" : ""}
          onClick={() => finishTarget("skipped")}
        >
          Skip ⏭
        </button>
        <button onClick={() => setDeck(null)}>End session</button>
        <span className="learn-streak">🔥 Streak {streak}</span>
      </div>
    </div>
  );
}

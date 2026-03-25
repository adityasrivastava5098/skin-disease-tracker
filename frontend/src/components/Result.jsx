/**
 * Result Component
 * ─────────────────
 * Displays the predicted disease name, confidence bar, and percentage.
 * Colour coding:  >80% → cyan  |  50-80% → orange  |  <50% → pink
 */
export default function Result({ prediction, confidence }) {
  const pct = (confidence * 100).toFixed(1);

  // Determine colour tier
  let tier = "low";
  if (confidence > 0.8) tier = "high";
  else if (confidence > 0.5) tier = "medium";

  return (
    <div className={`card result confidence--${tier}`} id="result-card">
      {/* Label */}
      <p className="result__label">Diagnosis Result</p>

      {/* Disease name */}
      <h2 className="result__disease">{prediction}</h2>

      {/* Confidence bar */}
      <div className="result__confidence-bar-wrapper">
        <div
          className="result__confidence-bar"
          style={{ width: `${pct}%` }}
        />
      </div>

      {/* Confidence value */}
      <p className="result__confidence-value">{pct}%</p>
      <p className="result__confidence-label">Confidence Score</p>
    </div>
  );
}

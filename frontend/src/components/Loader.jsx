/**
 * Loader Component
 * ─────────────────
 * Animated spinner + pulsing "Analyzing" text shown during prediction.
 */
export default function Loader() {
  return (
    <div className="loader-container" id="loader">
      <div className="loader-spinner" />
      <p className="loader-text">Analyzing</p>
    </div>
  );
}

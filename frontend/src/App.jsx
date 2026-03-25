import { useState } from "react";
import Upload from "./components/Upload";
import Loader from "./components/Loader";
import Result from "./components/Result";

/**
 * App — Root Component
 * ─────────────────────
 * Orchestrates upload → analyze → result flow.
 */

// Backend URL (FastAPI default)
const API_URL = "http://127.0.0.1:8000/predict";

export default function App() {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  // Called when a file is selected or removed
  const handleFileSelect = (selectedFile) => {
    setFile(selectedFile);
    setResult(null);
    setError("");
  };

  // Send image to backend for prediction
  const handleAnalyze = async () => {
    if (!file) return;

    setLoading(true);
    setResult(null);
    setError("");

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(API_URL, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error (${response.status})`);
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message || "Something went wrong. Is the backend running?");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="app-container">
      {/* ── Header ── */}
      <header className="header">
        <h1 className="header__title">Skin Disease Detection</h1>
        <p className="header__subtitle">AI-powered diagnosis system</p>
        <span className="header__badge">CNN + Transfer Learning</span>
      </header>

      {/* ── Upload Card ── */}
      <Upload onFileSelect={handleFileSelect} disabled={loading} />

      {/* ── Analyze Button ── */}
      <button
        className="btn-analyze"
        onClick={handleAnalyze}
        disabled={!file || loading}
        id="analyze-btn"
      >
        {loading ? "Analyzing…" : "🔬  Analyze Image"}
      </button>

      {/* ── Loader ── */}
      {loading && <Loader />}

      {/* ── Error ── */}
      {error && <p className="error-message">⚠ {error}</p>}

      {/* ── Result ── */}
      {result && (
        <Result
          prediction={result.prediction}
          confidence={result.confidence}
        />
      )}

      {/* ── Footer ── */}
      <footer className="footer">
        Built with <span>MobileNetV2</span> · FastAPI · React
      </footer>
    </div>
  );
}

import { useRef, useState } from "react";

/**
 * Upload Component
 * ─────────────────
 * Drag-and-drop (or click) image upload with live preview.
 * Calls `onFileSelect(file)` when a valid image is chosen.
 */
export default function Upload({ onFileSelect, disabled }) {
  const inputRef = useRef(null);
  const [preview, setPreview] = useState(null);
  const [fileName, setFileName] = useState("");
  const [isDragging, setIsDragging] = useState(false);

  // Process selected / dropped file
  const handleFile = (file) => {
    if (!file) return;
    setFileName(file.name);
    setPreview(URL.createObjectURL(file));
    onFileSelect(file);
  };

  // Click to open file picker
  const handleClick = () => {
    if (!disabled) inputRef.current?.click();
  };

  // Input change
  const handleChange = (e) => {
    handleFile(e.target.files[0]);
  };

  // Drag events
  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => setIsDragging(false);

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files[0];
    if (file) {
      // Reset input so the same file can be re-selected
      inputRef.current.value = "";
      handleFile(file);
    }
  };

  // Remove selected image
  const handleRemove = (e) => {
    e.stopPropagation();
    setPreview(null);
    setFileName("");
    onFileSelect(null);
    inputRef.current.value = "";
  };

  return (
    <div className="card">
      {/* Drop zone */}
      <div
        className={`upload-zone ${isDragging ? "upload-zone--active" : ""}`}
        onClick={handleClick}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        role="button"
        tabIndex={0}
        id="upload-dropzone"
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/bmp,image/webp"
          onChange={handleChange}
          disabled={disabled}
        />

        {!preview ? (
          <>
            <div className="upload-zone__icon">📷</div>
            <p className="upload-zone__text">
              Drag & drop an image here, or <span>browse</span>
            </p>
            <p className="upload-zone__hint">
              Supports JPG, PNG, BMP, WebP
            </p>
          </>
        ) : (
          <div className="preview">
            <div className="preview__image-wrapper">
              <img
                src={preview}
                alt="Uploaded skin image"
                className="preview__image"
              />
            </div>
            <p className="preview__filename">{fileName}</p>
            <button
              className="preview__remove"
              onClick={handleRemove}
              type="button"
            >
              ✕ Remove
            </button>
          </div>
        )}
      </div>
    </div>
  );
}

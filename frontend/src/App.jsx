import { useEffect, useRef, useState } from "react";
import Waveform from "./components/Waveform.jsx";

const API_URL = "http://127.0.0.1:8000";

const PIPELINE_STEPS = [
  { id: "audio_extraction", label: "Audio Extraction" },
  { id: "transcription", label: "Whisper Transcription" },
  { id: "diarization", label: "Speaker Diarization" },
  { id: "llm_generation", label: "Minutes & Actions" },
  { id: "complete", label: "Complete" },
];

const SPEAKER_COLORS = ["#e8a33d", "#5fbfb3", "#8fa8ff", "#c58ff0", "#e8735d", "#9ad06a"];

const SUGGESTED_QUESTIONS = [
  "What were the key decisions?",
  "Who is responsible for what?",
  "Were there any disagreements?",
];

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const h = Math.floor(total / 3600);
  const m = Math.floor((total % 3600) / 60);
  const s = total % 60;
  const mm = String(m).padStart(2, "0");
  const ss = String(s).padStart(2, "0");
  return h ? `${h}:${mm}:${ss}` : `${mm}:${ss}`;
}

function formatBytes(bytes) {
  if (!bytes) return "";
  const units = ["B", "KB", "MB", "GB"];
  let i = 0;
  let n = bytes;
  while (n >= 1024 && i < units.length - 1) {
    n /= 1024;
    i += 1;
  }
  return `${n.toFixed(n >= 10 || i === 0 ? 0 : 1)} ${units[i]}`;
}

function getStepStatus(stepIndex, currentStage, hasError, isComplete) {
  const stageOrder = ["audio_extraction", "transcription", "diarization", "llm_generation", "complete"];
  const currentIdx = stageOrder.indexOf(currentStage);
  const activeIdx = currentIdx >= 0 ? currentIdx : 0;

  if (isComplete) return "done";
  if (hasError && stepIndex === activeIdx) return "error";
  if (stepIndex < activeIdx) return "done";
  if (stepIndex === activeIdx) return "active";
  return "pending";
}

export default function App() {
  const [file, setFile] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [health, setHealth] = useState(null);
  const [transcriptOpen, setTranscriptOpen] = useState(false);
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [qaList, setQaList] = useState([]);
  const [qaError, setQaError] = useState("");
  const [copiedEmail, setCopiedEmail] = useState(false);

  // Real-time progress and diagnostics console state
  const [progress, setProgress] = useState(0);
  const [stage, setStage] = useState("idle");
  const [stageLabel, setStageLabel] = useState("");
  const [statusMessage, setStatusMessage] = useState("");
  const [logs, setLogs] = useState([]);
  const [errorInfo, setErrorInfo] = useState(null);
  const [autoScrollLogs, setAutoScrollLogs] = useState(true);
  const [copiedError, setCopiedError] = useState(false);
  const [copiedLogs, setCopiedLogs] = useState(false);

  const eventSourceRef = useRef(null);
  const pollTimerRef = useRef(null);
  const consoleBottomRef = useRef(null);
  const uploadRef = useRef(null);

  useEffect(() => {
    fetch(`${API_URL}/api/health`)
      .then((r) => r.json())
      .then(setHealth)
      .catch(() => setHealth({ ready: false, ffmpeg: false, ollama: false }));
  }, []);

  useEffect(() => {
    return () => cleanupJob();
  }, []);

  useEffect(() => {
    if (autoScrollLogs && consoleBottomRef.current) {
      consoleBottomRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [logs, errorInfo, autoScrollLogs]);

  function cleanupJob() {
    if (eventSourceRef.current) {
      eventSourceRef.current.close();
      eventSourceRef.current = null;
    }
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }

  function pickFile(f) {
    if (!f) return;
    cleanupJob();
    setFile(f);
    setResult(null);
    setError("");
    setErrorInfo(null);
    setQaList([]);
    setQaError("");
    setProgress(0);
    setStage("idle");
    setStageLabel("");
    setStatusMessage("");
    setLogs([]);
  }

  function onDrop(e) {
    e.preventDefault();
    setDragOver(false);
    pickFile(e.dataTransfer.files?.[0]);
  }

  function handleJobEvent(payload) {
    if (payload.type === "init") {
      setProgress(payload.progress || 0);
      if (payload.stage) setStage(payload.stage);
      if (payload.stage_label) setStageLabel(payload.stage_label);
      if (payload.message) setStatusMessage(payload.message);
      if (payload.logs?.length) setLogs(payload.logs);

      if (payload.error) {
        setErrorInfo(payload.error);
        setError(payload.error.message || "Pipeline failed");
        setLoading(false);
        cleanupJob();
      } else if (payload.status === "completed" && payload.result) {
        setResult(payload.result);
        setLoading(false);
        cleanupJob();
      }
    } else if (payload.type === "progress") {
      setProgress(payload.progress);
      setStage(payload.stage);
      setStageLabel(payload.stage_label || payload.stage);
      setStatusMessage(payload.message);
    } else if (payload.type === "log") {
      setLogs((prev) => [...prev, payload]);
    } else if (payload.type === "complete") {
      setProgress(100);
      setStage("complete");
      setStageLabel("Analysis complete");
      setStatusMessage("All insights generated successfully!");
      setResult(payload.result);
      setLoading(false);
      cleanupJob();
    } else if (payload.type === "error") {
      setErrorInfo(payload.error);
      setError(payload.error?.message || "An error occurred during processing.");
      setLoading(false);
      cleanupJob();
    }
  }

  async function checkJobStatus(jobId) {
    try {
      const res = await fetch(`${API_URL}/api/jobs/${jobId}/status`);
      if (!res.ok) return;
      const data = await res.json();
      setProgress(data.progress);
      if (data.stage) setStage(data.stage);
      if (data.stage_label) setStageLabel(data.stage_label);
      if (data.message) setStatusMessage(data.message);
      if (data.logs?.length) setLogs(data.logs);

      if (data.status === "completed" && data.result) {
        setResult(data.result);
        setLoading(false);
        cleanupJob();
      } else if (data.status === "failed") {
        setErrorInfo(data.error);
        setError(data.error?.message || "Job processing failed.");
        setLoading(false);
        cleanupJob();
      }
    } catch {
      // transient network poll glitch
    }
  }

  async function analyzeMeeting() {
    if (!file) return setError("Choose a video or audio file first.");
    cleanupJob();
    setLoading(true);
    setError("");
    setErrorInfo(null);
    setResult(null);
    setQaList([]);
    setQaError("");
    setProgress(5);
    setStage("audio_extraction");
    setStageLabel("Uploading & extracting audio");
    setStatusMessage(`Uploading '${file.name}' (${formatBytes(file.size)})...`);

    const initTime = new Date().toLocaleTimeString();
    setLogs([
      { time: initTime, level: "info", message: `Starting upload for '${file.name}' (${formatBytes(file.size)})` }
    ]);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/api/analyze`, { method: "POST", body: formData });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Upload failed.");

      const jobId = data.job_id;
      setLogs((prev) => [
        ...prev,
        { time: new Date().toLocaleTimeString(), level: "info", message: `File uploaded successfully. Job ID: ${jobId}` }
      ]);

      // Connect to Server-Sent Events stream
      const es = new EventSource(`${API_URL}/api/jobs/${jobId}/stream`);
      eventSourceRef.current = es;

      es.onmessage = (e) => {
        try {
          const payload = JSON.parse(e.data);
          handleJobEvent(payload);
        } catch (err) {
          console.error("Failed to parse SSE event", err);
        }
      };

      es.onerror = () => {
        // SSE disconnected: start fallback polling
        if (!pollTimerRef.current && loading) {
          pollTimerRef.current = setInterval(() => checkJobStatus(jobId), 1500);
        }
      };
    } catch (err) {
      setLoading(false);
      setError(err.message);
      setErrorInfo({
        stage: "upload",
        message: err.message,
        hint: "Ensure the backend server is running on http://127.0.0.1:8000 and reachable.",
      });
      setLogs((prev) => [
        ...prev,
        { time: new Date().toLocaleTimeString(), level: "error", message: `Upload error: ${err.message}` }
      ]);
    }
  }

  function copyLogsToClipboard() {
    const text = logs.map((l) => `[${l.time}] [${l.level.toUpperCase()}] ${l.message}`).join("\n");
    navigator.clipboard.writeText(text);
    setCopiedLogs(true);
    setTimeout(() => setCopiedLogs(false), 2000);
  }

  function copyErrorDetails() {
    if (!errorInfo) return;
    const text = [
      `=== MEETINGMIND ERROR REPORT ===`,
      `Failed Stage: ${errorInfo.stage}`,
      `Error Type: ${errorInfo.exception_type || "RuntimeError"}`,
      `Message: ${errorInfo.message}`,
      errorInfo.hint ? `Suggested Solution: ${errorInfo.hint}` : null,
      errorInfo.traceback ? `\nTraceback:\n${errorInfo.traceback}` : null,
      `===============================`
    ].filter(Boolean).join("\n");
    navigator.clipboard.writeText(text);
    setCopiedError(true);
    setTimeout(() => setCopiedError(false), 2000);
  }

  async function askQuestion(text) {
    const q = (text ?? question).trim();
    if (!q || !result?.job_id || asking) return;
    setAsking(true);
    setQaError("");
    try {
      const response = await fetch(`${API_URL}/api/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_id: result.job_id, question: q }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Couldn't get an answer.");
      setQaList((list) => [{ question: q, answer: data.answer, sources: data.sources || [] }, ...list]);
      setQuestion("");
    } catch (err) {
      setQaError(err.message);
    } finally {
      setAsking(false);
    }
  }

  const showHealthWarning = health && !health.ready;

  // Derived data for the new agent panels
  const speakerNames = (result?.speakers || []).map((s) => s.name);
  const speakerColor = (name) =>
    SPEAKER_COLORS[Math.max(0, speakerNames.indexOf(name)) % SPEAKER_COLORS.length];
  const hasSpeakers = speakerNames.length > 0;

  return (
    <div className="page">
      <div className="noise" aria-hidden="true" />

      <header className="topbar">
        <div className="wordmark">
          <span className="wordmark-dot" />
          MeetingMind
        </div>
        {health && (
          <div className={`health-pill ${health.ready ? "health-ok" : "health-warn"}`}>
            <span className="health-dot" />
            {health.ready ? "Engine ready" : "Setup needed"}
          </div>
        )}
      </header>

      <section className="hero">
        <div className="hero-copy">
          <h1>
            Turn recordings into
            <br />
            notes worth reading.
          </h1>
          <p className="hero-sub">
            Drop in a meeting video or audio file. MeetingMind transcribes it, then
            distills the key points, decisions, and open items — so you can read the
            meeting instead of re-watching it.
          </p>
          <button className="btn-primary" onClick={() => uploadRef.current?.scrollIntoView({ behavior: "smooth" })}>
            Upload a recording
          </button>
        </div>
        <div className="hero-visual">
          <Waveform active={loading} />
        </div>
      </section>

      {showHealthWarning && (
        <div className="banner">
          <strong>Before you upload:</strong>{" "}
          {!health.ffmpeg && <span>FFmpeg isn't installed or isn't on your PATH. </span>}
          {health.provider === "groq" && !health.groq && (
            <span>{health.groq_hint || "GROQ_API_KEY is missing in backend/.env."} </span>
          )}
          {health.transcription_provider === "deepgram" && !health.deepgram && (
            <span>{health.deepgram_hint || "DEEPGRAM_API_KEY is missing in backend/.env."} </span>
          )}
          {health.transcription_provider === "groq" && !health.groq_transcription && (
            <span>{health.groq_transcription_hint || "GROQ_API_KEY is missing for Groq transcription."} </span>
          )}
          {health.provider === "ollama" && !health.ollama && (
            <span>{health.ollama_hint || "The configured LLM isn't reachable."} </span>
          )}
          Analysis will still run, but features depend on these being configured.
        </div>
      )}

      <main className="container" ref={uploadRef}>
        <section className="panel upload-panel">
          <h2>Upload meeting</h2>
          <p className="muted">Video: MP4, MOV, MKV, AVI, WEBM &nbsp;·&nbsp; Audio: MP3, WAV, M4A, OGG, FLAC</p>

          <label
            className={`dropzone ${dragOver ? "dropzone-active" : ""} ${file ? "dropzone-filled" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setDragOver(true);
            }}
            onDragLeave={() => setDragOver(false)}
            onDrop={onDrop}
          >
            <input
              type="file"
              accept="video/*,audio/*"
              onChange={(e) => pickFile(e.target.files?.[0])}
            />
            {file ? (
              <>
                <div className="file-chip">
                  <span className="file-name">{file.name}</span>
                  <span className="file-size">{formatBytes(file.size)}</span>
                </div>
                <span className="muted">Click or drop to replace</span>
              </>
            ) : (
              <>
                <strong>Drop a file here, or click to browse</strong>
                <span className="muted">We'll extract the audio and transcribe it locally</span>
              </>
            )}
          </label>

          <button className="btn-primary btn-wide" onClick={analyzeMeeting} disabled={!file || loading}>
            {loading ? "Analyzing…" : "Analyze meeting"}
          </button>

          {(loading || errorInfo || progress > 0) && (
            <div className="progress-card">
              <div className="progress-header">
                <div className="progress-title-wrap">
                  {loading && <div className="progress-spinner" />}
                  <strong>{stageLabel || "Processing meeting..."}</strong>
                </div>
                <div className="progress-percentage">
                  {errorInfo ? <span style={{ color: "var(--red)" }}>Failed</span> : `${progress}%`}
                </div>
              </div>

              <div className="progress-bar-track">
                <div
                  className={`progress-bar-fill ${errorInfo ? "fill-error" : result ? "fill-success" : ""}`}
                  style={{ width: `${progress}%` }}
                />
              </div>

              <div className="progress-status-msg">
                <span>{statusMessage || (loading ? "Working..." : "")}</span>
                {file && <span className="muted small">{file.name}</span>}
              </div>

              <div className="progress-steps-row">
                {PIPELINE_STEPS.map((step, idx) => {
                  const status = getStepStatus(idx, stage, !!errorInfo, !!result);
                  return (
                    <div className="progress-step-item" key={step.id}>
                      <span
                        className={`step-dot ${
                          status === "done"
                            ? "step-dot-done"
                            : status === "active"
                            ? "step-dot-active"
                            : status === "error"
                            ? "step-dot-error"
                            : ""
                        }`}
                      />
                      <span style={{ color: status === "active" ? "var(--text)" : undefined }}>
                        {step.label}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {(logs.length > 0 || errorInfo) && (
            <div className="console-card">
              <div className="console-header">
                <div className="console-title-group">
                  <span className={`console-dot ${errorInfo ? "error" : loading ? "running" : result ? "success" : "idle"}`} />
                  <span>Live Activity & Diagnostics Console</span>
                  <span className="muted small">({logs.length} events)</span>
                </div>
                <div className="console-controls">
                  <label style={{ display: "flex", alignItems: "center", gap: 5, fontSize: "11.5px", color: "var(--text-muted)", cursor: "pointer" }}>
                    <input
                      type="checkbox"
                      checked={autoScrollLogs}
                      onChange={(e) => setAutoScrollLogs(e.target.checked)}
                    />
                    Auto-scroll
                  </label>
                  <button className="btn-console" onClick={copyLogsToClipboard} title="Copy all logs to clipboard">
                    {copiedLogs ? "✓ Copied" : "Copy Logs"}
                  </button>
                  {errorInfo && (
                    <button className="btn-console btn-console-danger" onClick={copyErrorDetails} title="Copy full error diagnostics to clipboard">
                      {copiedError ? "✓ Copied Report" : "Copy Error Details"}
                    </button>
                  )}
                </div>
              </div>

              <div className="console-body">
                {errorInfo && (
                  <div className="diagnostic-error-banner">
                    <div className="diagnostic-error-header">
                      <span>❌ Processing Error</span>
                      <span className="diagnostic-stage-pill">{errorInfo.stage}</span>
                    </div>
                    <div className="diagnostic-error-msg">
                      <strong>Reason:</strong> {errorInfo.message}
                    </div>
                    {errorInfo.hint && (
                      <div className="diagnostic-hint">
                        <span>💡</span>
                        <div><strong>Recommended Fix:</strong> {errorInfo.hint}</div>
                      </div>
                    )}
                    {errorInfo.traceback && (
                      <details className="diagnostic-traceback-details">
                        <summary>View Technical Traceback (Dev Team)</summary>
                        <pre className="diagnostic-traceback-pre">{errorInfo.traceback}</pre>
                      </details>
                    )}
                  </div>
                )}

                {logs.map((item, idx) => (
                  <div className="console-log-row" key={idx}>
                    <span className="console-time">[{item.time}]</span>
                    <span className={`console-tag console-tag-${item.level}`}>{item.level}</span>
                    <span className={`console-msg ${item.level === "error" ? "console-msg-error" : item.level === "warn" ? "console-msg-warn" : ""}`}>
                      {item.message}
                    </span>
                  </div>
                ))}

                <div ref={consoleBottomRef} />
              </div>
            </div>
          )}

          {error && !errorInfo && <div className="error-box">{error}</div>}
        </section>

        {result && (
          <>
            <div className="results-divider">
              <span>Results for {result.filename}</span>
            </div>

            {result.analysis.degraded && (
              <div className="banner banner-degraded">{result.analysis.summary}</div>
            )}

            {result.notes?.length > 0 && (
              <div className="banner banner-degraded">
                {result.notes.map((note, i) => (
                  <div key={i}>{note}</div>
                ))}
              </div>
            )}

            <div className="results-grid">
              <div className="results-main">
                <section className="panel note-panel">
                  <h2>Summary</h2>
                  <p className="summary-text">{result.analysis.summary}</p>
                  {result.analysis.detailed_summary && (
                    <p className="detail-text">{result.analysis.detailed_summary}</p>
                  )}
                </section>

                <section className="panel">
                  <h2>Key points</h2>
                  {result.analysis.key_points?.length ? (
                    <ul className="key-points">
                      {result.analysis.key_points.map((point, i) => (
                        <li key={i}>
                          <span className="check">✓</span>
                          {point}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="muted">No distinct key points were found.</p>
                  )}
                </section>

                {result.analysis.speaker_contributions?.length > 0 && (
                  <section className="panel">
                    <div className="section-head-row">
                      <h2>Participant Contributions &amp; Discussion Points</h2>
                      <span className="badge-pill">GD &amp; Sprint Breakdown</span>
                    </div>
                    <p className="muted small" style={{ marginBottom: "0.75rem" }}>
                      Key perspectives, arguments, updates pitched, and commitments made by each speaker.
                    </p>
                    <div className="contributions-grid">
                      {result.analysis.speaker_contributions.map((sc, idx) => (
                        <div className="contribution-card" key={idx}>
                          <div className="contrib-header">
                            <span className="contrib-speaker-name" style={{ color: speakerColor(sc.speaker) }}>
                              {sc.speaker}
                            </span>
                            {sc.role_or_perspective && (
                              <span className="contrib-role-tag">{sc.role_or_perspective}</span>
                            )}
                          </div>
                          {sc.key_points?.length > 0 && (
                            <div className="contrib-points">
                              <span className="contrib-label">Points &amp; Contributions</span>
                              <ul>
                                {sc.key_points.map((pt, pIdx) => (
                                  <li key={pIdx}>{pt}</li>
                                ))}
                              </ul>
                            </div>
                          )}
                          {sc.commitments?.length > 0 && (
                            <div className="contrib-commitments">
                              <span className="contrib-label">Agreed Commitments</span>
                              <ul>
                                {sc.commitments.map((com, cIdx) => (
                                  <li key={cIdx}>
                                    <span className="commit-dot">⚡</span> {com}
                                  </li>
                                ))}
                              </ul>
                            </div>
                          )}
                        </div>
                      ))}
                    </div>
                  </section>
                )}

                <section className="panel">
                  <h2>Action items</h2>
                  {result.analysis.action_items?.length ? (
                    <div className="action-table">
                      <div className="action-row action-head">
                        <span>Task</span>
                        <span>Owner</span>
                        <span>Deadline</span>
                        <span>Priority</span>
                      </div>
                      {result.analysis.action_items.map((item, i) => (
                        <div className="action-row" key={i}>
                          <span>
                            {item.task}
                            {item.evidence && <em className="evidence">“{item.evidence}”</em>}
                          </span>
                          <span className="muted">{item.owner}</span>
                          <span className="muted">{item.deadline}</span>
                          <span className={`priority priority-${item.priority || "medium"}`}>
                            {item.priority || "medium"}
                          </span>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <p className="muted">No concrete action items were mentioned.</p>
                  )}
                </section>

                <section className="panel ask-panel">
                  <h2>Ask this meeting</h2>
                  {result.qa_ready ? (
                    <>
                      <p className="muted">Answers come only from what was actually said.</p>
                      <div className="ask-row">
                        <input
                          className="ask-input"
                          type="text"
                          placeholder="e.g. What did we decide about the launch?"
                          value={question}
                          maxLength={500}
                          onChange={(e) => setQuestion(e.target.value)}
                          onKeyDown={(e) => e.key === "Enter" && askQuestion()}
                          disabled={asking}
                        />
                        <button className="btn-primary" onClick={() => askQuestion()} disabled={asking || !question.trim()}>
                          {asking ? "Thinking…" : "Ask"}
                        </button>
                      </div>
                      <div className="ask-suggestions">
                        {SUGGESTED_QUESTIONS.map((q) => (
                          <button key={q} className="btn-ghost chip" onClick={() => askQuestion(q)} disabled={asking}>
                            {q}
                          </button>
                        ))}
                      </div>
                      {result.search_mode === "keyword" && (
                        <p className="muted small">
                          Using keyword search. For smarter search run <code>ollama pull nomic-embed-text</code> and re-analyze.
                        </p>
                      )}
                      {qaError && <div className="error-box">{qaError}</div>}
                      {qaList.map((qa, i) => (
                        <div className="qa-item" key={i}>
                          <div className="qa-question">{qa.question}</div>
                          <p className="qa-answer">{qa.answer}</p>
                          {qa.sources.length > 0 && (
                            <div className="qa-sources">
                              <span className="muted small">Related moments</span>
                              {qa.sources.map((src, j) => (
                                <div className="qa-source" key={j}>
                                  <span className="t-time">{src.time}</span>
                                  <span>{src.text}</span>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>
                      ))}
                    </>
                  ) : (
                    <p className="muted">Q&amp;A isn't available for this meeting (no transcript could be indexed).</p>
                  )}
                </section>
              </div>

              <aside className="results-side">
                {hasSpeakers && (
                  <section className="panel">
                    <h2>Speakers</h2>
                    <ul className="speaker-list">
                      {result.speakers.map((sp) => (
                        <li key={sp.name}>
                          <div className="speaker-row">
                            <span className="speaker-name" style={{ color: speakerColor(sp.name) }}>{sp.name}</span>
                            <span className="muted">{Math.round(sp.share * 100)}% · {formatTime(sp.talk_time)}</span>
                          </div>
                          <div className="share-track">
                            <div
                              className="share-fill"
                              style={{ width: `${Math.round(sp.share * 100)}%`, background: speakerColor(sp.name) }}
                            />
                          </div>
                        </li>
                      ))}
                    </ul>
                  </section>
                )}

                <section className="panel">
                  <h2>Transcript</h2>
                  <button className="btn-ghost" onClick={() => setTranscriptOpen((o) => !o)}>
                    {transcriptOpen ? "Hide full transcript" : "Show full transcript"}
                  </button>
                  {transcriptOpen &&
                    (hasSpeakers ? (
                      <div className="transcript transcript-rich">
                        {result.segments.map((seg, i) => (
                          <div className="t-line" key={i}>
                            <div className="t-head">
                              <span className="t-time">{formatTime(seg.start)}</span>
                              {seg.speaker && (
                                <span className="t-speaker" style={{ color: speakerColor(seg.speaker) }}>
                                  {seg.speaker}
                                </span>
                              )}
                            </div>
                            <div>{seg.text}</div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <pre className="transcript">{result.transcript || "No transcript generated."}</pre>
                    ))}
                </section>

                {result.analysis?.calendar_events?.length > 0 && (
                  <section className="panel">
                    <div className="calendar-panel-head">
                      <h2>📅 Calendar Holds</h2>
                      <a
                        href={`${API_URL}/api/calendar/ics/${result.job_id}`}
                        download={`meeting_${result.job_id.slice(0, 8)}.ics`}
                        className="btn-ghost btn-sm"
                      >
                        Download .ics
                      </a>
                    </div>
                    <p className="muted small">Turn meeting action items into scheduled calendar holds.</p>
                    <div className="calendar-events-list">
                      {result.analysis.calendar_events.map((evt) => (
                        <div className="calendar-event-card" key={evt.id}>
                          <div className="calendar-event-info">
                            <strong>{evt.task}</strong>
                            <div className="muted small">
                              {evt.owner !== "Not specified" ? `Owner: ${evt.owner} · ` : ""}Due: {evt.deadline}
                            </div>
                          </div>
                          <a
                            href={evt.google_calendar_url}
                            target="_blank"
                            rel="noreferrer"
                            className="btn-ghost btn-sm btn-cal"
                            title="Add directly to Google Calendar"
                          >
                            + Google Cal
                          </a>
                        </div>
                      ))}
                    </div>
                  </section>
                )}

                {result.analysis?.email_draft?.body_text && (
                  <section className="panel">
                    <h2>✉️ Follow-up Email Draft</h2>
                    <p className="muted small">Ready to send to participants with meeting minutes and action items.</p>
                    <div className="email-preview">
                      <div className="email-meta">
                        <strong>Subject:</strong> {result.analysis.email_draft.subject}
                      </div>
                      <div className="email-actions">
                        {result.analysis.email_draft.mailto_url && (
                          <a
                            href={result.analysis.email_draft.mailto_url}
                            className="btn-primary btn-sm"
                            target="_blank"
                            rel="noreferrer"
                          >
                            Open in Email App
                          </a>
                        )}
                        <button
                          className="btn-ghost btn-sm"
                          onClick={() => {
                            navigator.clipboard.writeText(result.analysis.email_draft.body_text);
                            setCopiedEmail(true);
                            setTimeout(() => setCopiedEmail(false), 2000);
                          }}
                        >
                          {copiedEmail ? "✓ Copied!" : "Copy Email Text"}
                        </button>
                      </div>
                    </div>
                  </section>
                )}
              </aside>
            </div>
          </>
        )}
      </main>
    </div>
  );
}

import { useEffect, useMemo, useState, type FormEvent } from "react";
import { Link } from "react-router-dom";
import ReactMarkdown from "react-markdown";
import rehypeKatex from "rehype-katex";
import remarkMath from "remark-math";

type ModelResult = {
  provider?: string;
  model?: string;
  text?: string | null;
  answer?: string | null;
  latency_seconds?: number | null;
  path_seconds?: number | null;
  input_tokens?: number | null;
  output_tokens?: number | null;
  reasoning_tokens?: number | null;
  estimated_cost_usd?: number | null;
  cost_estimate_usd?: number | null;
  cost_scope?: string;
  error?: string;
};

type StructuredPipelineResult = ModelResult & {
  provider_result?: ModelResult;
  local_processing_seconds?: number;
  ocr_seconds?: number;
  detection_seconds?: number;
  representation?: {
    ocr_regions?: Array<{ text: string; confidence?: number | null }>;
    detections?: Array<{ label: string; confidence: number; bbox_xyxy: number[] }>;
    relationships?: Array<{ subject_label: string; relation: string; object_label: string }>;
  };
};

type PreferredPath = "direct_vlm" | "structured_pipeline" | "tie";
type Provider = "gemini" | "groq" | "bedrock";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

function formatSeconds(value?: number | null): string {
  return value == null ? "Not reported" : value.toFixed(2) + " s";
}

function formatCost(value?: number | null): string {
  return value == null ? "Unavailable" : "$" + value.toFixed(6);
}

function formatTokens(value?: number | null): string {
  return value == null ? "Not reported" : value.toLocaleString();
}

function Metric({ label, value }: { label: string; value: string }) {
  return (
    <div className="metric">
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function ResultCard({
  title,
  subtitle,
  answer,
  provider,
  model,
  loading,
  result,
}: {
  title: string;
  subtitle: string;
  answer?: string | null;
  provider?: string;
  model?: string;
  loading: boolean;
  result: ModelResult | null;
}) {
  return (
    <article className="result-card">
      <div className="result-heading">
        <div>
          <p className="eyebrow">{subtitle}</p>
          <h2>{title}</h2>
        </div>
        <span className="model-chip">{provider || "Provider"} · {model || "Model"}</span>
      </div>
      {loading ? (
        <div className="answer answer-pending">
          <span className="spinner dark-spinner" />
          <span>Waiting for this path to finish…</span>
        </div>
      ) : result?.error ? (
        <div className="error-panel">
          <strong>This path failed</strong>
          <p>{result.error}</p>
        </div>
      ) : (
        <div className="answer markdown-body">
          <ReactMarkdown remarkPlugins={[remarkMath]} rehypePlugins={[rehypeKatex]}>
            {normalizeLatexDelimiters(answer || "The provider returned an empty response.")}
          </ReactMarkdown>
        </div>
      )}
      <div className="metrics-grid">
        <Metric label="Path latency" value={formatSeconds(result?.path_seconds)} />
        <Metric label="Estimated API cost" value={formatCost(result?.estimated_cost_usd ?? result?.cost_estimate_usd)} />
        <Metric label="Input tokens" value={formatTokens(result?.input_tokens)} />
        <Metric label="Output tokens" value={formatTokens(result?.output_tokens)} />
        {result?.reasoning_tokens != null && <Metric label="Reasoning tokens" value={formatTokens(result.reasoning_tokens)} />}
      </div>
      {result?.cost_scope && <p className="metric-note">{result.cost_scope}</p>}
    </article>
  );
}

/** Split a raw SSE byte chunk stream into "event: ...\ndata: ...\n\n" frames. */
function parseSseFrame(frame: string): { event: string; data: string } | null {
  const eventMatch = frame.match(/^event: (.+)$/m);
  const dataMatch = frame.match(/^data: (.*)$/m);
  if (!dataMatch) return null;
  return { event: eventMatch?.[1] ?? "message", data: dataMatch[1] };
}

/**
 * remark-math only recognizes `$...$`/`$$...$$`; several providers emit the
 * LaTeX-native `\(...\)`/`\[...\]` delimiters instead, so normalize those to
 * dollar-sign form before Markdown parsing.
 */
function normalizeLatexDelimiters(text: string): string {
  return text
    // Block math needs the `$$` fences on their own lines, surrounded by
    // blank lines, or remark-math parses it as inline math instead.
    .replace(/\\\[([\s\S]*?)\\\]/g, (_match, expression: string) => `\n\n$$\n${expression.trim()}\n$$\n\n`)
    .replace(/\\\(([\s\S]*?)\\\)/g, (_match, expression: string) => `$${expression.trim()}$`);
}

export default function App() {
  const [file, setFile] = useState<File | null>(null);
  const [prompt, setPrompt] = useState("Summarize this image and identify its key information.");
  const [vlmProvider, setVlmProvider] = useState<Provider>("groq");
  const [llmProvider, setLlmProvider] = useState<Provider>("groq");
  const [runId, setRunId] = useState("");
  const [directVlm, setDirectVlm] = useState<ModelResult | null>(null);
  const [structuredPipeline, setStructuredPipeline] = useState<StructuredPipelineResult | null>(null);
  const [busy, setBusy] = useState(false);
  const [feedbackBusy, setFeedbackBusy] = useState(false);
  const [error, setError] = useState("");
  const [feedbackMessage, setFeedbackMessage] = useState("");
  const [preferred, setPreferred] = useState<PreferredPath>("tie");
  const [directRating, setDirectRating] = useState(0);
  const [structuredRating, setStructuredRating] = useState(0);
  const [comment, setComment] = useState("");

  const previewUrl = useMemo(() => (file ? URL.createObjectURL(file) : ""), [file]);
  useEffect(() => () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
  }, [previewUrl]);

  const hasStarted = busy || directVlm !== null || structuredPipeline !== null;

  async function runComparison(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!file || !prompt.trim()) {
      setError("Choose an image and enter a prompt to continue.");
      return;
    }

    setBusy(true);
    setError("");
    setFeedbackMessage("");
    setRunId("");
    setDirectVlm(null);
    setStructuredPipeline(null);
    setPreferred("tie");
    setDirectRating(0);
    setStructuredRating(0);
    setComment("");

    try {
      const body = new FormData();
      body.append("file", file);
      body.append("prompt", prompt);
      body.append("vlm_provider", vlmProvider);
      body.append("llm_provider", llmProvider);

      const response = await fetch(API_BASE + "/api/v1/compare/stream", {
        method: "POST",
        body,
      });

      if (!response.ok || !response.body) {
        let detail = "The comparison request failed.";
        try {
          const data = await response.json();
          detail = data.detail || detail;
        } catch {
          // Non-JSON error body; keep the default message.
        }
        throw new Error(detail);
      }

      // The backend streams Server-Sent Events: each path's own event arrives
      // the moment that path finishes, so cards render independently instead
      // of waiting for the slower path.
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let streamError = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        let separatorIndex = buffer.indexOf("\n\n");
        while (separatorIndex !== -1) {
          const frame = parseSseFrame(buffer.slice(0, separatorIndex));
          buffer = buffer.slice(separatorIndex + 2);
          separatorIndex = buffer.indexOf("\n\n");
          if (!frame || !frame.data) continue;

          const payload = JSON.parse(frame.data);
          if (frame.event === "direct_vlm") {
            setRunId(payload.run_id);
            setDirectVlm(payload);
          } else if (frame.event === "structured_pipeline") {
            setRunId(payload.run_id);
            setStructuredPipeline(payload);
          } else if (frame.event === "comparison") {
            setBusy(false);
          } else if (frame.event === "error") {
            streamError = payload.error || "The comparison request failed.";
            setBusy(false);
          }
        }
      }

      if (streamError) setError(streamError);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unable to reach the API.");
    } finally {
      setBusy(false);
    }
  }

  async function submitFeedback() {
    if (!runId) return;
    setFeedbackBusy(true);
    setFeedbackMessage("");
    setError("");
    try {
      const response = await fetch(API_BASE + "/api/v1/feedback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          run_id: runId,
          preferred_path: preferred,
          direct_vlm_rating: directRating || null,
          structured_pipeline_rating: structuredRating || null,
          comment: comment.trim() || null,
        }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "Feedback could not be saved.");
      setFeedbackMessage("Thanks — your feedback was saved for this experiment.");
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Unable to save feedback.");
    } finally {
      setFeedbackBusy(false);
    }
  }

  const structuredMetrics: ModelResult | null = structuredPipeline
    ? {
        ...(structuredPipeline.provider_result || {}),
        path_seconds: structuredPipeline.path_seconds,
        cost_estimate_usd: structuredPipeline.cost_estimate_usd,
        cost_scope: structuredPipeline.cost_scope,
        error: structuredPipeline.error || structuredPipeline.provider_result?.error,
      }
    : null;

  return (
    <main className="page-shell">
      <header className="topbar">
        <a className="brand" href="/">
          <span className="brand-mark">V</span>
          <span>Vision Cost Lab</span>
        </a>
        <nav className="topbar-actions">
          <Link className="nav-button" to="/history">History</Link>
          <span className="status-pill"><span className="status-dot" /> Experiment workspace</span>
        </nav>
      </header>

      <section className="hero">
        <p className="eyebrow">IMAGE UNDERSTANDING · COST / QUALITY STUDY</p>
        <h1>Can structured vision deliver<br className="desktop-break" /> the same insight for less?</h1>
        <p className="hero-copy">
          Compare a direct vision-language model against a pipeline that extracts text and objects locally,
          then sends structured evidence to a text model.
        </p>
      </section>

      <section className="input-panel">
        <div className="section-title">
          <div>
            <p className="eyebrow">01 / INPUT</p>
            <h2>Set up your experiment</h2>
          </div>
          <span className="small-note">Same user prompt for both paths</span>
        </div>
        <form onSubmit={runComparison}>
          <div className="upload-layout">
            <label className={"upload-zone " + (file ? "has-file" : "")}>
              {previewUrl ? (
                <img className="image-preview" src={previewUrl} alt="Selected upload preview" />
              ) : (
                <span className="upload-icon">↑</span>
              )}
              <strong>{file ? file.name : "Choose an image"}</strong>
              <span>{file ? (file.size / 1024 / 1024).toFixed(2) + " MB · Click to replace" : "PNG, JPG, WEBP or another supported image"}</span>
              <input
                type="file"
                accept="image/*"
                onChange={(event) => {
                  setFile(event.target.files?.[0] || null);
                  setError("");
                }}
              />
            </label>
            <div className="prompt-field">
              <div className="provider-select-grid">
                <div className="select-field">
                  <label htmlFor="vlm-provider">Direct VLM provider</label>
                  <select id="vlm-provider" value={vlmProvider} onChange={(event) => setVlmProvider(event.target.value as Provider)}>
                    <option value="gemini">Gemini</option>
                    <option value="groq">Groq (vision model required)</option>
                    <option value="bedrock">AWS Bedrock</option>
                  </select>
                </div>
                <div className="select-field">
                  <label htmlFor="llm-provider">Structured text LLM</label>
                  <select id="llm-provider" value={llmProvider} onChange={(event) => setLlmProvider(event.target.value as Provider)}>
                    <option value="gemini">Gemini</option>
                    <option value="groq">Groq</option>
                    <option value="bedrock">AWS Bedrock</option>
                  </select>
                </div>
              </div>
              <p className="provider-note">Model IDs and credentials are configured in the backend .env file.</p>
              <label htmlFor="prompt">Your prompt</label>
              <textarea
                id="prompt"
                value={prompt}
                maxLength={8000}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder="What should the models tell you about this image?"
                rows={6}
              />
              <div className="field-footer">
                <span>This exact prompt is sent to both paths.</span>
                <span>{prompt.length}/8000</span>
              </div>
              <button className="primary-button" type="submit" disabled={busy || !file || !prompt.trim()}>
                {busy ? <><span className="spinner" /> Running comparison…</> : "Run comparison"}
              </button>
            </div>
          </div>
        </form>
        {error && <div className="alert error-alert" role="alert">{error}</div>}
      </section>

      {busy && !directVlm && !structuredPipeline && (
        <section className="loading-panel">
          <span className="spinner dark-spinner" />
          <div><strong>Running both approaches</strong><p>Each card below will render as soon as its own path finishes — local OCR and detection may take longer on the first run while models load.</p></div>
        </section>
      )}

      {hasStarted && (
        <>
          <section className="results-section">
            <div className="section-title">
              <div>
                <p className="eyebrow">02 / RESULTS</p>
                <h2>Compare the outputs</h2>
              </div>
              {runId && <span className="run-id">Run {runId.slice(0, 8)}</span>}
            </div>
            <div className="results-grid">
              <ResultCard
                title="Direct VLM"
                subtitle="BASELINE · IMAGE → VISION MODEL"
                answer={directVlm?.text}
                provider={directVlm?.provider}
                model={directVlm?.model}
                loading={directVlm === null}
                result={directVlm}
              />
              <ResultCard
                title="Structured pipeline"
                subtitle="OCR + YOLO26 / OPENVINO → TEXT MODEL"
                answer={structuredPipeline?.answer}
                provider={structuredPipeline?.provider}
                model={structuredPipeline?.model}
                loading={structuredPipeline === null}
                result={structuredMetrics}
              />
            </div>
            <p className="footnote">
              Costs are estimates only and appear when provider token usage and a verified model-pricing entry are available.
              Local OCR/detection compute cost is not included.
            </p>
          </section>

          {structuredPipeline?.representation && (
            <details className="evidence-panel">
              <summary>
                <span><strong>Inspect structured image evidence</strong><small>OCR text and object detections sent to the text model</small></span>
                <span className="summary-count">
                  {(structuredPipeline.representation.ocr_regions?.length || 0) + " text regions · " + (structuredPipeline.representation.detections?.length || 0) + " objects"}
                </span>
              </summary>
              <div className="evidence-content">
                <h3>Recognized text</h3>
                {(structuredPipeline.representation.ocr_regions || []).length ? (
                  <ul>{structuredPipeline.representation.ocr_regions?.map((item, index) => (
                    <li key={index + "-" + item.text}><span>{item.text}</span><small>{item.confidence == null ? "Confidence unavailable" : "Confidence " + (item.confidence * 100).toFixed(0) + "%"}</small></li>
                  ))}</ul>
                ) : <p>No text regions were detected.</p>}
                <h3>Detected objects</h3>
                {(structuredPipeline.representation.detections || []).length ? (
                  <ul>{structuredPipeline.representation.detections?.map((item, index) => (
                    <li key={index + "-" + item.label}><span>{item.label}</span><small>{(item.confidence * 100).toFixed(0) + "% confidence"}</small></li>
                  ))}</ul>
                ) : <p>No objects were detected.</p>}
                <h3>Spatial relationships</h3>
                {(structuredPipeline.representation.relationships || []).length ? (
                  <ul>{structuredPipeline.representation.relationships?.map((item, index) => (
                    <li key={index + "-" + item.subject_label + "-" + item.object_label}>
                      <span>{item.subject_label + " " + item.relation.replaceAll("_", " ") + " " + item.object_label}</span>
                    </li>
                  ))}</ul>
                ) : <p>No spatial relationships were derived.</p>}
              </div>
            </details>
          )}

          {directVlm && structuredPipeline && (
            <section className="feedback-panel">
              <div className="section-title">
                <div>
                  <p className="eyebrow">03 / HUMAN EVALUATION</p>
                  <h2>Which result worked better?</h2>
                </div>
              </div>
              <div className="preference-options">
                {([
                  ["direct_vlm", "Direct VLM", "The original image produced a better answer."],
                  ["structured_pipeline", "Structured pipeline", "OCR and object evidence were enough."],
                  ["tie", "About the same", "Neither answer was clearly better."],
                ] as const).map(([value, label, description]) => (
                  <button
                    type="button"
                    key={value}
                    className={"preference-option " + (preferred === value ? "selected" : "")}
                    onClick={() => setPreferred(value)}
                    aria-pressed={preferred === value}
                  >
                    <span className="radio-indicator" />
                    <span><strong>{label}</strong><small>{description}</small></span>
                  </button>
                ))}
              </div>
              <div className="rating-grid">
                <div className="rating-block">
                  <label>Direct VLM rating</label>
                  <div className="rating-buttons" role="group" aria-label="Direct VLM rating from 1 to 5">
                    {[1, 2, 3, 4, 5].map((rating) => (
                      <button key={rating} type="button" className={directRating === rating ? "active" : ""} onClick={() => setDirectRating(rating)}>{rating}</button>
                    ))}
                  </div>
                  <small>1 = poor · 5 = excellent</small>
                </div>
                <div className="rating-block">
                  <label>Structured pipeline rating</label>
                  <div className="rating-buttons" role="group" aria-label="Structured pipeline rating from 1 to 5">
                    {[1, 2, 3, 4, 5].map((rating) => (
                      <button key={rating} type="button" className={structuredRating === rating ? "active" : ""} onClick={() => setStructuredRating(rating)}>{rating}</button>
                    ))}
                  </div>
                  <small>1 = poor · 5 = excellent</small>
                </div>
              </div>
              <label className="comment-label" htmlFor="comment">Optional notes</label>
              <textarea id="comment" rows={3} maxLength={2000} value={comment} onChange={(event) => setComment(event.target.value)} placeholder="What was missing, incorrect, or especially useful?" />
              <div className="feedback-footer">
                <span>Feedback is linked to this experiment run.</span>
                <button className="primary-button" type="button" onClick={submitFeedback} disabled={feedbackBusy}>
                  {feedbackBusy ? "Saving…" : "Save evaluation"}
                </button>
              </div>
              {feedbackMessage && <div className="alert success-alert" role="status">{feedbackMessage}</div>}
            </section>
          )}
        </>
      )}

      <footer className="footer">
        <span>Vision Cost Lab · Research prototype</span>
        <span>API usage and cost depend on configured providers and model pricing.</span>
      </footer>
    </main>
  );
}

import React, { useState, useEffect, useRef } from "react";

const API_URL = "http://localhost:8000/research";

const styles = {
  container: {
    maxWidth: 800,
    margin: "40px auto",
    padding: "0 20px",
    fontFamily: "-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
    color: "#1a1a2e",
  },
  title: {
    fontSize: 28,
    fontWeight: 700,
    marginBottom: 8,
  },
  subtitle: {
    fontSize: 14,
    color: "#666",
    marginBottom: 24,
  },
  form: {
    display: "flex",
    gap: 8,
    marginBottom: 24,
  },
  input: {
    flex: 1,
    padding: "10px 14px",
    fontSize: 15,
    border: "1px solid #d0d0d0",
    borderRadius: 6,
    outline: "none",
  },
  button: {
    padding: "10px 20px",
    fontSize: 15,
    fontWeight: 600,
    color: "#fff",
    backgroundColor: "#4361ee",
    border: "none",
    borderRadius: 6,
    cursor: "pointer",
  },
  buttonDisabled: {
    padding: "10px 20px",
    fontSize: 15,
    fontWeight: 600,
    color: "#fff",
    backgroundColor: "#a0a0c0",
    border: "none",
    borderRadius: 6,
    cursor: "not-allowed",
  },
  progressContainer: {
    marginBottom: 20,
    padding: 16,
    backgroundColor: "#f0f4ff",
    borderRadius: 8,
  },
  stageLabel: {
    fontSize: 14,
    fontWeight: 600,
    marginBottom: 8,
    color: "#4361ee",
  },
  progressBar: {
    height: 6,
    backgroundColor: "#e0e0e0",
    borderRadius: 3,
    overflow: "hidden",
  },
  progressFill: {
    height: "100%",
    backgroundColor: "#4361ee",
    borderRadius: 3,
    transition: "width 0.3s ease",
  },
  subQueries: {
    marginTop: 8,
    paddingLeft: 20,
    fontSize: 13,
    color: "#444",
  },
  error: {
    padding: 16,
    backgroundColor: "#fff0f0",
    border: "1px solid #ffcccc",
    borderRadius: 8,
    color: "#cc0000",
    fontSize: 14,
    marginBottom: 20,
  },
  report: {
    marginTop: 24,
  },
  reportTitle: {
    fontSize: 22,
    fontWeight: 700,
    marginBottom: 12,
  },
  summary: {
    fontSize: 15,
    lineHeight: 1.6,
    color: "#333",
    marginBottom: 20,
    padding: 16,
    backgroundColor: "#f8f9fa",
    borderRadius: 8,
    borderLeft: "4px solid #4361ee",
  },
  confidence: {
    fontSize: 13,
    color: "#666",
    marginBottom: 20,
  },
  sectionHeading: {
    fontSize: 17,
    fontWeight: 600,
    marginTop: 20,
    marginBottom: 8,
  },
  sectionContent: {
    fontSize: 14,
    lineHeight: 1.7,
    color: "#333",
    marginBottom: 16,
  },
  sourcesTitle: {
    fontSize: 16,
    fontWeight: 600,
    marginTop: 24,
    marginBottom: 12,
    paddingTop: 16,
    borderTop: "1px solid #e0e0e0",
  },
  sourceItem: {
    fontSize: 13,
    marginBottom: 6,
  },
  sourceLink: {
    color: "#4361ee",
    textDecoration: "none",
  },
};

const STAGE_LABELS = {
  decomposed: "Decomposing query...",
  searching: "Searching the web...",
  extracting: "Extracting content...",
  ranking: "Ranking sources...",
  complete: "Complete",
  error: "Error",
};

const STAGE_PROGRESS = {
  decomposed: 0.15,
  searching: 0.3,
  extracting: 0.5,
  ranking: 0.7,
  complete: 1.0,
};

export default function App() {
  const [query, setQuery] = useState("");
  const [loading, setLoading] = useState(false);
  const [stage, setStage] = useState(null);
  const [progress, setProgress] = useState(0);
  const [subQueries, setSubQueries] = useState([]);
  const [sourceCount, setSourceCount] = useState(null);
  const [report, setReport] = useState(null);
  const [error, setError] = useState(null);
  const eventSourceRef = useRef(null);

  useEffect(() => {
    return () => {
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, []);

  function handleSubmit(e) {
    e.preventDefault();
    if (!query.trim() || loading) return;

    // Reset state
    setLoading(true);
    setStage(null);
    setProgress(0);
    setSubQueries([]);
    setSourceCount(null);
    setReport(null);
    setError(null);

    if (eventSourceRef.current) {
      eventSourceRef.current.close();
    }

    // EventSource only supports GET, so we use fetch for POST + manual SSE parsing
    // The spec says "Use EventSource API" but EventSource cannot do POST requests.
    // We use fetch with ReadableStream to parse SSE from a POST endpoint.
    fetch(API_URL, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query: query.trim() }),
    })
      .then((response) => {
        if (!response.ok) {
          throw new Error(`Server error: ${response.status}`);
        }
        const reader = response.body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        function read() {
          return reader.read().then(({ done, value }) => {
            if (done) {
              setLoading(false);
              return;
            }
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n\n");
            buffer = lines.pop();

            for (const line of lines) {
              const trimmed = line.trim();
              if (!trimmed.startsWith("data: ")) continue;
              try {
                const payload = JSON.parse(trimmed.slice(6));
                handleEvent(payload);
              } catch (err) {
                // skip malformed events
              }
            }
            return read();
          });
        }
        return read();
      })
      .catch((err) => {
        setError("Connection lost, please retry");
        setLoading(false);
      });
  }

  function handleEvent(payload) {
    const s = payload.stage;
    setStage(s);

    if (s === "decomposed") {
      setProgress(STAGE_PROGRESS.decomposed);
      setSubQueries(payload.sub_queries || []);
    } else if (s === "searching") {
      setProgress(STAGE_PROGRESS.searching);
    } else if (s === "extracting") {
      setProgress(STAGE_PROGRESS.extracting);
    } else if (s === "ranking") {
      setProgress(STAGE_PROGRESS.ranking);
      setSourceCount(payload.source_count);
    } else if (s === "complete") {
      setProgress(1.0);
      setReport(payload.report);
      setLoading(false);
    } else if (s === "error") {
      setError(payload.message);
      setLoading(false);
    }
  }

  return (
    <div style={styles.container}>
      <div style={styles.title}>Argus Research Pipeline</div>
      <div style={styles.subtitle}>
        Enter a research query and get an AI-synthesized report with cited
        sources
      </div>

      <form style={styles.form} onSubmit={handleSubmit}>
        <input
          style={styles.input}
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="e.g. compare Python vs JavaScript for web development"
          disabled={loading}
        />
        <button
          type="submit"
          style={loading ? styles.buttonDisabled : styles.button}
          disabled={loading}
        >
          {loading ? "Researching..." : "Research"}
        </button>
      </form>

      {/* Progress indicator */}
      {stage && stage !== "complete" && stage !== "error" && (
        <div style={styles.progressContainer}>
          <div style={styles.stageLabel}>
            {STAGE_LABELS[stage] || stage}
          </div>
          <div style={styles.progressBar}>
            <div
              style={{
                ...styles.progressFill,
                width: `${progress * 100}%`,
              }}
            />
          </div>
          {subQueries.length > 0 && (
            <ul style={styles.subQueries}>
              {subQueries.map((sq, i) => (
                <li key={i}>{sq}</li>
              ))}
            </ul>
          )}
          {sourceCount !== null && (
            <div style={{ fontSize: 13, color: "#666", marginTop: 6 }}>
              {sourceCount} sources ranked
            </div>
          )}
        </div>
      )}

      {/* Error */}
      {error && <div style={styles.error}>{error}</div>}

      {/* Report */}
      {report && (
        <div style={styles.report}>
          <div style={styles.reportTitle}>{report.title}</div>
          <div style={styles.summary}>{report.summary}</div>
          <div style={styles.confidence}>
            Confidence: {(report.confidence * 100).toFixed(0)}%
          </div>

          {(report.sections || []).map((section, i) => (
            <div key={i}>
              <div style={styles.sectionHeading}>{section.heading}</div>
              <div style={styles.sectionContent}>{section.content}</div>
            </div>
          ))}

          {(report.sources || []).length > 0 && (
            <>
              <div style={styles.sourcesTitle}>Sources</div>
              {report.sources.map((src, i) => (
                <div key={i} style={styles.sourceItem}>
                  [{src.index}]{" "}
                  <a
                    href={src.url}
                    target="_blank"
                    rel="noopener noreferrer"
                    style={styles.sourceLink}
                  >
                    {src.title}
                  </a>
                </div>
              ))}
            </>
          )}
        </div>
      )}
    </div>
  );
}

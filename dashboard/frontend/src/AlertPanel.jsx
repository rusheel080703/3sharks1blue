import React, { useEffect, useState, useRef } from "react";
import { api } from "./api";

const POLL_MS = 30_000;

const SEV_STYLE = {
  HIGH:   { bg: "rgba(220,38,38,0.15)",  border: "#f87171", dot: "#ef4444" },
  MEDIUM: { bg: "rgba(234,179,8,0.12)",  border: "#fbbf24", dot: "#f59e0b" },
  LOW:    { bg: "rgba(34,197,94,0.10)",  border: "#4ade80", dot: "#22c55e" },
  clear:  { bg: "rgba(30,58,100,0.15)",  border: "#3b82f6", dot: "#60a5fa" },
};

export default function AlertPanel({ onAlertChange }) {
  const [alert, setAlert] = useState(null);
  const [loading, setLoading] = useState(true);
  const [expanded, setExpanded] = useState(false);
  const timerRef = useRef(null);

  const fetchAlert = async () => {
    try {
      const data = await api.getLatestAlert();
      setAlert(data);
      onAlertChange?.(data);
    } catch (e) {
      console.error("Alert fetch failed:", e);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchAlert();
    timerRef.current = setInterval(fetchAlert, POLL_MS);
    return () => clearInterval(timerRef.current);
  }, []);

  const isAlert = alert && alert.type === "HYPOXIA";
  const sev = isAlert ? (alert.severity || "MEDIUM") : "clear";
  const style = SEV_STYLE[sev] || SEV_STYLE.clear;

  return (
    <div
      style={{
        background: style.bg,
        border: `1px solid ${style.border}`,
        borderRadius: 12,
        padding: "14px 16px",
        marginBottom: 16,
        cursor: isAlert ? "pointer" : "default",
        transition: "all 0.3s ease",
        animation: isAlert ? "pulse-border 2s infinite" : "none",
      }}
      onClick={() => isAlert && setExpanded((e) => !e)}
    >
      {/* Header row */}
      <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
        <div
          style={{
            width: 10, height: 10, borderRadius: "50%",
            background: style.dot,
            boxShadow: isAlert ? `0 0 8px ${style.dot}` : "none",
            flexShrink: 0,
          }}
        />
        <span style={{ fontWeight: 600, fontSize: 14, flex: 1 }}>
          {loading
            ? "Checking alerts…"
            : isAlert
            ? `HYPOXIA ALERT — ${sev} SEVERITY`
            : "All Clear — No Active Alerts"}
        </span>
        {isAlert && (
          <span style={{ fontSize: 11, color: "#94a3b8" }}>
            {expanded ? "▲ collapse" : "▼ details"}
          </span>
        )}
      </div>

      {/* Quick stats */}
      {isAlert && (
        <div style={{ marginTop: 10, display: "flex", gap: 16, flexWrap: "wrap" }}>
          <Stat label="Min DO" value={`${alert.predicted_min_do_mgl} mg/L`} warn />
          <Stat label="Zones" value={`${alert.hypoxia_node_count}/${alert.total_node_count}`} warn />
          <Stat
            label="Location"
            value={`${alert.worst_zone?.lat?.toFixed(2)}°N, ${Math.abs(alert.worst_zone?.lon?.toFixed(2))}°W`}
          />
          <Stat label="Model" value={alert.model_version || "—"} />
        </div>
      )}

      {/* Gemini NLG report */}
      {isAlert && expanded && alert.nlg_report && (
        <div
          style={{
            marginTop: 14,
            paddingTop: 14,
            borderTop: `1px solid ${style.border}40`,
            fontSize: 13,
            lineHeight: 1.75,
            color: "#cbd5e1",
            whiteSpace: "pre-wrap",
          }}
        >
          <div style={{ fontSize: 11, color: "#64748b", marginBottom: 6, fontFamily: "JetBrains Mono, monospace" }}>
            ✦ GEMINI NLG HAZARD REPORT
          </div>
          {alert.nlg_report}
        </div>
      )}

      {/* Zone info */}
      {isAlert && expanded && (
        <div style={{ marginTop: 12, fontSize: 12, color: "#94a3b8" }}>
          Triggered: {alert.trigger_date} · Source: {alert.trigger_source} · ID: {alert.alert_id}
        </div>
      )}
    </div>
  );
}

function Stat({ label, value, warn }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
      <span style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: "0.05em" }}>
        {label}
      </span>
      <span style={{ fontSize: 13, fontWeight: 600, color: warn ? "#fca5a5" : "#e2e8f0", fontFamily: "JetBrains Mono, monospace" }}>
        {value}
      </span>
    </div>
  );
}

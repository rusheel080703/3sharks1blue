import React, { useState, useEffect, useCallback } from "react";
import OceanMap from "./Map";
import AlertPanel from "./AlertPanel";
import LineagePanel from "./LineagePanel";
import { api } from "./api";

const NAV = ["Map", "Lineage", "Simulate"];

const css = {
  app: {
    width: "100vw", height: "100vh",
    display: "flex", flexDirection: "column",
    background: "#0a1628", color: "#e2e8f0",
    fontFamily: "'Inter', sans-serif",
    overflow: "hidden",
  },
  header: {
    height: 52, display: "flex", alignItems: "center",
    padding: "0 20px", gap: 20,
    background: "rgba(10,22,40,0.9)",
    borderBottom: "1px solid rgba(99,179,237,0.12)",
    backdropFilter: "blur(12px)",
    zIndex: 100, flexShrink: 0,
  },
  logo: { fontSize: 15, fontWeight: 700, letterSpacing: "0.02em", color: "#60a5fa" },
  badge: { fontSize: 10, padding: "2px 8px", borderRadius: 12, background: "rgba(59,130,246,0.15)", color: "#93c5fd", border: "1px solid rgba(59,130,246,0.2)" },
  nav: { display: "flex", gap: 4, marginLeft: "auto" },
  navBtn: (active) => ({
    padding: "5px 14px", borderRadius: 6, border: "none", cursor: "pointer",
    fontSize: 12, fontWeight: 500,
    background: active ? "rgba(59,130,246,0.2)" : "transparent",
    color: active ? "#93c5fd" : "#64748b",
    transition: "all 0.15s",
  }),
  body: { flex: 1, display: "flex", overflow: "hidden", position: "relative" },
  sidebar: {
    width: 340, flexShrink: 0,
    background: "rgba(10,22,40,0.85)", backdropFilter: "blur(12px)",
    borderRight: "1px solid rgba(99,179,237,0.1)",
    display: "flex", flexDirection: "column",
    padding: 16, gap: 12, overflowY: "auto", zIndex: 10,
  },
  mapArea: { flex: 1, position: "relative" },
  sectionTitle: { fontSize: 10, color: "#475569", textTransform: "uppercase", letterSpacing: "0.08em", marginBottom: 8, marginTop: 4 },
  toggle: (on) => ({
    display: "flex", alignItems: "center", justifyContent: "space-between",
    padding: "6px 10px", borderRadius: 6, cursor: "pointer",
    background: on ? "rgba(59,130,246,0.1)" : "rgba(255,255,255,0.03)",
    border: `1px solid ${on ? "rgba(59,130,246,0.25)" : "rgba(255,255,255,0.06)"}`,
    fontSize: 12, color: on ? "#93c5fd" : "#64748b",
    transition: "all 0.15s", userSelect: "none",
  }),
  pill: (on) => ({
    width: 28, height: 16, borderRadius: 8,
    background: on ? "#3b82f6" : "#334155",
    position: "relative", transition: "background 0.2s", flexShrink: 0,
  }),
  dot: (on) => ({
    position: "absolute", width: 12, height: 12, borderRadius: "50%",
    background: "white", top: 2,
    left: on ? 14 : 2, transition: "left 0.2s",
  }),
  dateBar: {
    display: "flex", alignItems: "center", gap: 8,
    padding: "6px 10px", borderRadius: 6,
    background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.06)",
    fontSize: 12,
  },
  input: {
    background: "transparent", border: "none", outline: "none",
    color: "#e2e8f0", fontSize: 12, fontFamily: "JetBrains Mono, monospace",
    flex: 1,
  },
  btn: (variant = "primary") => ({
    padding: "7px 16px", borderRadius: 7, border: "none", cursor: "pointer",
    fontSize: 12, fontWeight: 600,
    background: variant === "danger"
      ? "rgba(220,38,38,0.9)"
      : variant === "secondary"
      ? "rgba(255,255,255,0.06)"
      : "rgba(59,130,246,0.9)",
    color: "#fff", transition: "opacity 0.15s",
  }),
  statsGrid: { display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 },
  statCard: { padding: "10px 12px", borderRadius: 8, background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)" },
  simulateForm: { display: "flex", flexDirection: "column", gap: 10 },
  formRow: { display: "flex", flexDirection: "column", gap: 4 },
  label: { fontSize: 11, color: "#64748b" },
  formInput: {
    padding: "7px 10px", borderRadius: 6, fontSize: 12,
    background: "rgba(255,255,255,0.05)", border: "1px solid rgba(255,255,255,0.1)",
    color: "#e2e8f0", outline: "none", fontFamily: "JetBrains Mono, monospace",
  },
};

export default function App() {
  const [tab, setTab] = useState("Map");
  const [predictions, setPredictions] = useState(null);
  const [sshData, setSshData] = useState(null);
  const [activeAlert, setActiveAlert] = useState(null);
  const [selectedNode, setSelectedNode] = useState(null);
  const [nlgSummary, setNlgSummary] = useState(null);
  const [simResult, setSimResult] = useState(null);
  const [simLoading, setSimLoading] = useState(false);
  const [mapDate, setMapDate] = useState("");
  const [loadingPred, setLoadingPred] = useState(false);

  // Layer toggles
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showCurrents, setShowCurrents] = useState(true);
  const [showNodes, setShowNodes] = useState(true);

  // Simulate form state
  const [simForm, setSimForm] = useState({
    temperature_c: 15.0, salinity_psu: 33.5,
    dissolved_oxygen_umol_kg: 50.0,
    pressure_dbar: 10.0, chlorophyll_ug_l: 1.5,
    ph: 7.9, lat: 33.5, lon: -118.2,
  });

  // Load predictions on mount and on date change
  const loadPredictions = useCallback(async (d) => {
    setLoadingPred(true);
    try {
      const data = await api.getPredictions(d || undefined);
      setPredictions(data);
      setNlgSummary(data.nlg_summary || null);
    } catch (e) {
      console.error("Predictions load failed:", e);
    } finally {
      setLoadingPred(false);
    }
  }, []);

  const loadSSH = useCallback(async (d) => {
    try {
      const data = await api.getSSH(d || undefined);
      setSshData(data);
    } catch (e) {
      // SSH data optional — don't error
    }
  }, []);

  useEffect(() => {
    loadPredictions(null);
    loadSSH(null);
  }, []);

  const handleDateSearch = () => {
    if (mapDate) {
      loadPredictions(mapDate);
      loadSSH(mapDate);
    }
  };

  const handleSimulate = async () => {
    setSimLoading(true);
    try {
      const result = await api.simulate(simForm);
      setSimResult(result);
    } catch (e) {
      setSimResult({ error: e.message });
    } finally {
      setSimLoading(false);
    }
  };

  const stats = predictions ? {
    nodes: predictions.metadata?.node_count ?? 0,
    hypoxic: predictions.metadata?.hypoxic_count ?? 0,
    date: predictions.metadata?.date ?? "—",
  } : null;

  return (
    <div style={css.app}>
      {/* ── Header ──────────────────────────────────────────────────��──────── */}
      <header style={css.header}>
        <span style={css.logo}>3sharks1blue</span>
        <span style={css.badge}>Ocean Dead Zone Prediction</span>
        {activeAlert?.type === "HYPOXIA" && (
          <span style={{ ...css.badge, background: "rgba(220,38,38,0.2)", color: "#fca5a5", border: "1px solid rgba(220,38,38,0.3)", animation: "pulse 2s infinite" }}>
            ⚠ HYPOXIA ALERT
          </span>
        )}
        <nav style={css.nav}>
          {NAV.map((n) => (
            <button key={n} style={css.navBtn(tab === n)} onClick={() => setTab(n)}>{n}</button>
          ))}
        </nav>
      </header>

      <div style={css.body}>
        {/* ── Sidebar ──────────────────────────────────────────────────────── */}
        <aside style={css.sidebar}>

          {/* Alert panel — always visible */}
          <div style={css.sectionTitle}>Live Status</div>
          <AlertPanel onAlertChange={setActiveAlert} />

          {tab === "Map" && (
            <>
              {/* Date picker */}
              <div style={css.sectionTitle}>Date</div>
              <div style={css.dateBar}>
                <span style={{ color: "#475569", fontSize: 11 }}>📅</span>
                <input
                  type="date" style={css.input}
                  value={mapDate}
                  onChange={(e) => setMapDate(e.target.value)}
                />
                <button style={css.btn("secondary")} onClick={handleDateSearch}>Go</button>
              </div>

              {/* Stats */}
              {stats && (
                <>
                  <div style={css.sectionTitle}>Current Snapshot — {stats.date}</div>
                  <div style={css.statsGrid}>
                    <StatCard title="Sensor Nodes" value={stats.nodes} />
                    <StatCard title="Hypoxic Zones" value={stats.hypoxic} warn={stats.hypoxic > 0} />
                    <StatCard title="Model" value={predictions?.metadata?.model_version?.slice(0, 12) || "—"} mono />
                    <StatCard title="Loading" value={loadingPred ? "…" : "Ready"} />
                  </div>
                </>
              )}

              {/* Layer toggles */}
              <div style={css.sectionTitle}>Map Layers</div>
              <Toggle label="Risk Heatmap" value={showHeatmap} onChange={setShowHeatmap} />
              <Toggle label="Current Vectors" value={showCurrents} onChange={setShowCurrents} />
              <Toggle label="Sensor Nodes" value={showNodes} onChange={setShowNodes} />

              {/* Selected node detail */}
              {selectedNode && (
                <>
                  <div style={css.sectionTitle}>Selected Node</div>
                  <div style={{ padding: "10px 12px", borderRadius: 8, background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)", fontSize: 12 }}>
                    <div style={{ fontWeight: 600, marginBottom: 6 }}>{selectedNode.source?.toUpperCase()} #{selectedNode.node_id}</div>
                    {[
                      ["DO (predicted)", `${selectedNode.predicted_do_mgl ?? "N/A"} mg/L`],
                      ["Temperature", `${selectedNode.temperature_c?.toFixed(1) ?? "N/A"}°C`],
                      ["Salinity", `${selectedNode.salinity_psu?.toFixed(1) ?? "N/A"} PSU`],
                      ["Chlorophyll", `${selectedNode.chlorophyll_ug_l?.toFixed(2) ?? "N/A"} μg/L`],
                      ["pH", selectedNode.ph?.toFixed(2) ?? "N/A"],
                      ["Risk", selectedNode.risk_level],
                    ].map(([k, v]) => (
                      <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "3px 0", borderBottom: "1px solid rgba(255,255,255,0.04)", color: "#94a3b8" }}>
                        <span>{k}</span>
                        <span style={{ color: k === "Risk" ? (selectedNode.risk_level === "HIGH" ? "#f87171" : selectedNode.risk_level === "MEDIUM" ? "#fbbf24" : "#4ade80") : "#e2e8f0", fontFamily: "JetBrains Mono, monospace" }}>{v}</span>
                      </div>
                    ))}
                  </div>
                </>
              )}

              {/* NLG summary */}
              {nlgSummary && (
                <>
                  <div style={css.sectionTitle}>AI Ocean Status</div>
                  <div style={{ fontSize: 12, color: "#94a3b8", lineHeight: 1.7, padding: "10px 12px", borderRadius: 8, background: "rgba(255,255,255,0.02)", border: "1px solid rgba(255,255,255,0.06)" }}>
                    {nlgSummary}
                  </div>
                </>
              )}
            </>
          )}

          {tab === "Lineage" && (
            <>
              <div style={css.sectionTitle}>Impulse MLE Model Lineage</div>
              <LineagePanel />
            </>
          )}

          {tab === "Simulate" && (
            <>
              <div style={css.sectionTitle}>Live Trigger Simulation</div>
              <p style={{ fontSize: 12, color: "#64748b", lineHeight: 1.6, marginBottom: 4 }}>
                Simulate a mooring sensor reading below the hypoxia threshold to trigger the full inference pipeline and generate a Gemini hazard report.
              </p>
              <div style={css.simulateForm}>
                {[
                  ["DO (μmol/kg)", "dissolved_oxygen_umol_kg", "50.0 = below threshold"],
                  ["Temperature (°C)", "temperature_c"],
                  ["Salinity (PSU)", "salinity_psu"],
                  ["Pressure (dbar)", "pressure_dbar"],
                  ["Chlorophyll (μg/L)", "chlorophyll_ug_l"],
                  ["pH", "ph"],
                  ["Latitude", "lat"],
                  ["Longitude", "lon"],
                ].map(([label, key, hint]) => (
                  <div key={key} style={css.formRow}>
                    <label style={css.label}>{label}{hint && <span style={{ color: "#475569", marginLeft: 6 }}>— {hint}</span>}</label>
                    <input
                      type="number" step="any"
                      style={css.formInput}
                      value={simForm[key]}
                      onChange={(e) => setSimForm((f) => ({ ...f, [key]: parseFloat(e.target.value) }))}
                    />
                  </div>
                ))}
                <button
                  style={css.btn(simForm.dissolved_oxygen_umol_kg < 62.5 ? "danger" : "primary")}
                  onClick={handleSimulate}
                  disabled={simLoading}
                >
                  {simLoading ? "Running inference…" : "▶  Trigger Inference"}
                </button>
              </div>

              {simResult && (
                <div style={{ marginTop: 12 }}>
                  <div style={css.sectionTitle}>Inference Result</div>
                  {simResult.error ? (
                    <div style={{ color: "#f87171", fontSize: 12 }}>{simResult.error}</div>
                  ) : (
                    <>
                      <div style={{ ...css.statsGrid, marginBottom: 8 }}>
                        <StatCard title="Hypoxia" value={simResult.hypoxia_detected ? "YES" : "NO"} warn={simResult.hypoxia_detected} />
                        <StatCard title="Min DO" value={`${simResult.prediction?.predictions?.[0]?.toFixed(1) ?? "—"} μmol`} warn={simResult.hypoxia_detected} />
                      </div>
                      {simResult.nlg_report && (
                        <div style={{ fontSize: 12, color: "#cbd5e1", lineHeight: 1.75, padding: "12px", borderRadius: 8, background: "rgba(220,38,38,0.06)", border: "1px solid rgba(220,38,38,0.2)", whiteSpace: "pre-wrap", marginTop: 8 }}>
                          <div style={{ fontSize: 10, color: "#ef4444", marginBottom: 6, fontFamily: "JetBrains Mono, monospace" }}>✦ GEMINI HAZARD REPORT</div>
                          {simResult.nlg_report}
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </>
          )}
        </aside>

        {/* ── Map ────────────────────────────────────────────────────────────── */}
        <div style={css.mapArea}>
          <OceanMap
            predictions={predictions}
            sshData={sshData}
            showHeatmap={showHeatmap}
            showCurrents={showCurrents}
            showNodes={showNodes}
            onNodeClick={setSelectedNode}
          />
          {loadingPred && (
            <div style={{ position: "absolute", bottom: 20, left: "50%", transform: "translateX(-50%)", background: "rgba(10,22,40,0.85)", padding: "8px 16px", borderRadius: 8, fontSize: 12, color: "#60a5fa", backdropFilter: "blur(8px)" }}>
              Loading predictions…
            </div>
          )}
        </div>
      </div>

      <style>{`
        @keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.6} }
        @keyframes pulse-border { 0%,100%{box-shadow:none} 50%{box-shadow:0 0 12px rgba(220,38,38,0.4)} }
        ::-webkit-scrollbar{width:4px} ::-webkit-scrollbar-track{background:transparent} ::-webkit-scrollbar-thumb{background:rgba(255,255,255,0.1);border-radius:2px}
      `}</style>
    </div>
  );
}

function StatCard({ title, value, warn, mono }) {
  return (
    <div style={css.statCard}>
      <div style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: "0.05em", marginBottom: 4 }}>{title}</div>
      <div style={{ fontSize: 16, fontWeight: 700, color: warn ? "#f87171" : "#e2e8f0", fontFamily: mono ? "JetBrains Mono, monospace" : "Inter, sans-serif" }}>{value}</div>
    </div>
  );
}

function Toggle({ label, value, onChange }) {
  return (
    <div style={css.toggle(value)} onClick={() => onChange(!value)}>
      <span>{label}</span>
      <div style={css.pill(value)}>
        <div style={css.dot(value)} />
      </div>
    </div>
  );
}

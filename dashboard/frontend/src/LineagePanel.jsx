import React, { useEffect, useState } from "react";
import { api } from "./api";

export default function LineagePanel() {
  const [lineage, setLineage] = useState(null);
  const [loading, setLoading] = useState(true);
  const [expanded, setExpanded] = useState(null);  // expanded iteration index

  useEffect(() => {
    api.getLineage().then(setLineage).catch(console.error).finally(() => setLoading(false));
  }, []);

  if (loading) return <PanelShell>Loading lineage…</PanelShell>;
  if (!lineage || !lineage.iterations?.length)
    return <PanelShell>No model lineage data yet. Run Phase 5 (Impulse MLE).</PanelShell>;

  const { summary, iterations, feature_importance } = lineage;
  const bestId = summary?.best_entry_id;

  return (
    <PanelShell>
      {/* Summary row */}
      {summary && (
        <div style={{ marginBottom: 14, padding: "10px 12px", background: "rgba(59,130,246,0.08)", borderRadius: 8, border: "1px solid rgba(59,130,246,0.2)" }}>
          <div style={{ fontSize: 11, color: "#64748b", marginBottom: 4, textTransform: "uppercase", letterSpacing: "0.05em" }}>
            Best Model — {summary.best_entry_id}
          </div>
          <div style={{ display: "flex", gap: 20, flexWrap: "wrap" }}>
            <Kv k="val R²" v={(summary.best_metrics?.val_r2 ?? "—").toString()} accent />
            <Kv k="val Loss" v={(summary.best_metrics?.val_loss ?? "—").toString()} />
            <Kv k="Epoch" v={(summary.best_metrics?.best_epoch ?? "—").toString()} />
            <Kv k="Features" v={`${summary.best_features?.length ?? 6}/6`} />
          </div>
        </div>
      )}

      {/* Feature importance bar chart */}
      {feature_importance?.length > 0 && (
        <div style={{ marginBottom: 14 }}>
          <div style={{ fontSize: 11, color: "#64748b", marginBottom: 8, textTransform: "uppercase", letterSpacing: "0.05em" }}>
            Feature Importance (permutation Δ R²)
          </div>
          {feature_importance.map((f) => {
            const pct = Math.max(0, Math.min(100, (f.importance || 0) * 200));
            return (
              <div key={f.feature} style={{ marginBottom: 5 }}>
                <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 2 }}>
                  <span style={{ color: "#cbd5e1", fontFamily: "JetBrains Mono, monospace" }}>
                    {String(f.rank).padStart(2, "0")} {f.feature}
                  </span>
                  <span style={{ color: (f.importance || 0) > 0.01 ? "#4ade80" : "#64748b" }}>
                    {f.importance != null ? (f.importance > 0 ? "+" : "") + f.importance.toFixed(4) : "—"}
                  </span>
                </div>
                <div style={{ height: 4, background: "rgba(255,255,255,0.06)", borderRadius: 2 }}>
                  <div style={{ height: "100%", width: `${pct}%`, background: (f.importance || 0) > 0.01 ? "#3b82f6" : "#334155", borderRadius: 2, transition: "width 0.5s ease" }} />
                </div>
              </div>
            );
          })}
        </div>
      )}

      {/* Iterations table */}
      <div style={{ fontSize: 11, color: "#64748b", marginBottom: 8, textTransform: "uppercase", letterSpacing: "0.05em" }}>
        Search Iterations ({iterations.length})
      </div>
      <div style={{ maxHeight: 260, overflowY: "auto", paddingRight: 4 }}>
        {[...iterations].reverse().map((it, i) => {
          const isBest = it.entry_id === bestId;
          const isExpanded = expanded === it.entry_id;
          return (
            <div
              key={it.entry_id}
              style={{
                marginBottom: 4,
                borderRadius: 6,
                border: isBest ? "1px solid rgba(74,222,128,0.4)" : "1px solid rgba(255,255,255,0.06)",
                background: isBest ? "rgba(74,222,128,0.06)" : "rgba(255,255,255,0.02)",
                cursor: "pointer",
              }}
              onClick={() => setExpanded(isExpanded ? null : it.entry_id)}
            >
              <div style={{ padding: "8px 10px", display: "flex", alignItems: "center", gap: 10 }}>
                {isBest && <span style={{ fontSize: 10, color: "#4ade80", fontWeight: 700 }}>★</span>}
                <span style={{ fontFamily: "JetBrains Mono, monospace", fontSize: 11, color: "#64748b", minWidth: 28 }}>
                  {String(it.iteration).padStart(3, "0")}
                </span>
                <span style={{ flex: 1, fontSize: 12, color: "#e2e8f0" }}>
                  R²={it.metrics?.val_r2 != null ? it.metrics.val_r2.toFixed(4) : "—"}
                  <span style={{ color: "#64748b", marginLeft: 8, fontSize: 11 }}>
                    loss={it.metrics?.val_loss?.toFixed(4) ?? "—"}
                  </span>
                </span>
                <span style={{
                  fontSize: 10, padding: "2px 6px", borderRadius: 4,
                  background: it.status === "completed" ? "rgba(34,197,94,0.12)" : "rgba(239,68,68,0.12)",
                  color: it.status === "completed" ? "#4ade80" : "#f87171",
                }}>
                  {it.status}
                </span>
              </div>
              {isExpanded && (
                <div style={{ padding: "0 10px 10px", fontSize: 11, color: "#94a3b8", borderTop: "1px solid rgba(255,255,255,0.05)" }}>
                  <div style={{ marginTop: 8, display: "flex", flexWrap: "wrap", gap: 12 }}>
                    {Object.entries(it.config || {}).map(([k, v]) => (
                      <span key={k}><span style={{ color: "#64748b" }}>{k}=</span>{String(v)}</span>
                    ))}
                  </div>
                  {it.features_used?.length > 0 && (
                    <div style={{ marginTop: 6 }}>
                      Features: {it.features_used.join(", ")}
                      {it.features_dropped?.length > 0 && (
                        <span style={{ color: "#ef4444", marginLeft: 6 }}>
                          (dropped: {it.features_dropped.join(", ")})
                        </span>
                      )}
                    </div>
                  )}
                  {it.impulse_trial_id && (
                    <div style={{ marginTop: 4, color: "#475569" }}>
                      Impulse trial: {it.impulse_trial_id}
                    </div>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </PanelShell>
  );
}

function PanelShell({ children }) {
  return <div style={{ fontSize: 13, color: "#94a3b8" }}>{children}</div>;
}

function Kv({ k, v, accent }) {
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
      <span style={{ fontSize: 10, color: "#64748b", textTransform: "uppercase", letterSpacing: "0.05em" }}>{k}</span>
      <span style={{ fontSize: 13, fontWeight: 600, fontFamily: "JetBrains Mono, monospace", color: accent ? "#4ade80" : "#e2e8f0" }}>{v}</span>
    </div>
  );
}

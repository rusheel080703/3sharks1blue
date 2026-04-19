import React, { useRef, useEffect, useState, useCallback, useMemo } from "react";
import ReactGlobe from "react-globe.gl";

// Temperature → hex colour  (cold=blue → teal → yellow → red=hot)
function tempHex(temp_c) {
  const t = Math.max(0, Math.min(1, ((temp_c ?? 15) - 2) / 26));
  // Blue(0°) → Cyan(180°) → Yellow(60°) → Red(0°)  via HSL
  const hue = (1 - t) * 220; // 220 = blue, 0 = red
  const sat = 90;
  const lit = 55 + t * 10;   // slightly brighter when warmer
  return hslToHex(hue, sat, lit);
}
function hslToHex(h, s, l) {
  s /= 100; l /= 100;
  const a = s * Math.min(l, 1 - l);
  const f = (n) => {
    const k = (n + h / 30) % 12;
    const c = l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1));
    return Math.round(255 * c).toString(16).padStart(2, "0");
  };
  return `#${f(0)}${f(8)}${f(4)}`;
}

// CSS colour helpers for UI
function tempCSS(temp, alpha = 1) {
  const t = Math.max(0, Math.min(1, ((temp ?? 15) - 2) / 26));
  return `rgba(${Math.round(30+t*190)},${Math.round(40+(1-Math.abs(t-0.5)*2)*130)},${Math.round(220-t*190)},${alpha})`;
}
function deltaCSS(delta, alpha = 0.28) {
  if (delta > 0) return `rgba(${Math.round(220+Math.min(1,delta/4)*35)},${Math.round(120-Math.min(1,delta/4)*90)},30,${alpha})`;
  return `rgba(30,${Math.round(180+Math.min(1,-delta/4)*60)},${Math.round(200+Math.min(1,-delta/4)*55)},${alpha})`;
}

const REGIONS = [
  { label: "Overview",       lat: 28, lng: -100, alt: 1.8 },
  { label: "Pacific",        lat: 30, lng: -125, alt: 0.9 },
  { label: "Gulf of Mexico", lat: 24, lng:  -90, alt: 0.6 },
  { label: "Atlantic Coast", lat: 33, lng:  -78, alt: 0.8 },
];

export default function OceanGlobe({ predictions, onNodeClick }) {
  const globeRef      = useRef();
  const containerRef  = useRef();
  const tooltipRef    = useRef();
  const altRef        = useRef(1.8);
  const debounceTimer = useRef(null);

  const [points,       setPoints]       = useState([]);
  const [tooltip,      setTooltip]      = useState(null);
  const [size,         setSize]         = useState({ w: 800, h: 600 });
  const [activeRegion, setActiveRegion] = useState("Overview");
  const [pointRadius,  setPointRadius]  = useState(0.32);

  // Responsive canvas
  useEffect(() => {
    if (!containerRef.current) return;
    const ro = new ResizeObserver(([e]) => {
      const { width, height } = e.contentRect;
      setSize({ w: Math.floor(width), h: Math.floor(height) });
    });
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  // Parse predictions — precompute colours once so dot and ring always match
  useEffect(() => {
    if (!predictions?.features) return;
    setPoints(
      predictions.features.map((f) => {
        const p   = f.properties;
        const cur = p.temperature_c;            // keep null as null
        const prd = p.predicted_do_umol;        // 7-day temperature forecast
        // delta only meaningful when both values exist
        const delta = (cur != null && prd != null) ? prd - cur : null;
        const hex = tempHex(cur);
        const rgb = `rgba(${parseInt(hex.slice(1,3),16)},${parseInt(hex.slice(3,5),16)},${parseInt(hex.slice(5,7),16)},0.5)`;
        return { ...p, lat: f.geometry.coordinates[1], lng: f.geometry.coordinates[0], delta, dotColor: hex, ringColor: rgb };
      })
    );
  }, [predictions]);

  const stats = useMemo(() => {
    if (!points.length) return null;
    // Only include sensors that actually have a temperature reading
    const temps = points.map((d) => d.temperature_c).filter((t) => t != null);
    if (!temps.length) return null;
    // Only count warming/cooling for sensors that have both current + forecast data
    const withDelta = points.filter((d) => d.delta != null);
    return {
      total:   points.length,
      min:     Math.min(...temps).toFixed(1),
      max:     Math.max(...temps).toFixed(1),
      mean:   (temps.reduce((a, b) => a + b, 0) / temps.length).toFixed(1),
      warming: withDelta.filter((d) => d.delta >  0.8).length,
      cooling: withDelta.filter((d) => d.delta < -0.8).length,
    };
  }, [points]);

  // Camera init — radius updates debounced so no re-renders during active scroll
  useEffect(() => {
    if (!globeRef.current) return;
    globeRef.current.renderer().setPixelRatio(window.devicePixelRatio);

    const ctrl = globeRef.current.controls();
    ctrl.autoRotate    = false;
    ctrl.enableDamping = true;
    ctrl.dampingFactor = 0.1;
    ctrl.minDistance   = 120;
    ctrl.maxDistance   = 900;
    globeRef.current.pointOfView({ lat: 28, lng: -100, altitude: 1.8 }, 1000);

    const onCam = () => {
      const pov = globeRef.current?.pointOfView();
      if (!pov) return;
      altRef.current = pov.altitude;
      // Debounce — fire React update 250 ms after user stops scrolling
      clearTimeout(debounceTimer.current);
      debounceTimer.current = setTimeout(() => {
        // zoomed out → larger radius   |   zoomed in → smaller, precise dot
        const r = Math.max(0.06, Math.min(0.38, pov.altitude * 0.20));
        setPointRadius(r);
      }, 250);
    };
    ctrl.addEventListener("change", onCam);
    return () => { ctrl.removeEventListener("change", onCam); clearTimeout(debounceTimer.current); };
  }, []);

  const flyTo = useCallback((r) => {
    globeRef.current?.pointOfView({ lat: r.lat, lng: r.lng, altitude: r.alt }, 900);
    setActiveRegion(r.label);
  }, []);

  // Tooltip — React state only tracks which point is hovered (show/hide + content).
  // Position is updated via direct DOM write on mousemove — zero React re-renders.
  const onPointHover = useCallback((pt) => {
    setTooltip(pt ? { pt } : null);
  }, []);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const onMove = (e) => {
      if (!tooltipRef.current) return;
      const x = e.clientX + 16;
      const y = e.clientY - 12;
      // Keep tooltip inside viewport
      const tw = tooltipRef.current.offsetWidth;
      const th = tooltipRef.current.offsetHeight;
      tooltipRef.current.style.left = `${Math.min(x, window.innerWidth  - tw - 8)}px`;
      tooltipRef.current.style.top  = `${Math.min(y, window.innerHeight - th - 8)}px`;
    };
    el.addEventListener("mousemove", onMove);
    return () => el.removeEventListener("mousemove", onMove);
  }, []);

  const onPointClick = useCallback((pt) => {
    if (!pt) return;
    onNodeClick?.(pt);
    globeRef.current?.pointOfView({ lat: pt.lat, lng: pt.lng, altitude: 0.45 }, 700);
    setActiveRegion("");
  }, [onNodeClick]);

  return (
    <div
      ref={containerRef}
      style={{ position: "relative", width: "100%", height: "100%", background: "#020b18", overflow: "hidden" }}
    >
      <ReactGlobe
        ref={globeRef}
        width={size.w}
        height={size.h}

        globeImageUrl="//unpkg.com/three-globe/example/img/earth-night.jpg"
        backgroundImageUrl="//unpkg.com/three-globe/example/img/night-sky.png"
        atmosphereColor="rgba(40,130,255,1)"
        atmosphereAltitude={0.12}

        // ── Sensor dots: one layer, native globe rendering ────────────────
        pointsData={points}
        pointLat="lat"
        pointLng="lng"
        pointAltitude={0}
        pointRadius={pointRadius}
        pointColor={(d) => d.dotColor}
        pointLabel={() => ""}
        onPointHover={onPointHover}
        onPointClick={onPointClick}

        // ── Rings on every point — uniform pulse, colour matches dot ─────
        ringsData={points}
        ringLat="lat"
        ringLng="lng"
        ringColor={(d) => d.ringColor}
        ringMaxRadius={1.0}
        ringPropagationSpeed={0.25}
        ringRepeatPeriod={4000}

        onGlobeClick={() => flyTo(REGIONS[0])}
        rendererConfig={{ antialias: true, alpha: true }}
      />

      {/* Region nav */}
      <div style={{ position: "absolute", top: 16, left: "50%", transform: "translateX(-50%)", display: "flex", gap: 6, zIndex: 10 }}>
        {REGIONS.map((r) => (
          <button key={r.label} onClick={() => flyTo(r)} style={{
            padding: "5px 14px", borderRadius: 20,
            border:     `1px solid ${activeRegion === r.label ? "rgba(99,179,237,0.5)" : "rgba(99,179,237,0.13)"}`,
            background: activeRegion === r.label ? "rgba(59,130,246,0.2)" : "rgba(6,18,38,0.78)",
            color:      activeRegion === r.label ? "#93c5fd" : "#64748b",
            fontSize: 11, fontWeight: 600, cursor: "pointer",
            backdropFilter: "blur(8px)", transition: "all 0.18s",
          }}>{r.label}</button>
        ))}
      </div>

      {/* Stats ribbon */}
      {stats && (
        <div style={{
          position: "absolute", bottom: 20, left: "50%", transform: "translateX(-50%)",
          display: "flex", borderRadius: 12, overflow: "hidden",
          border: "1px solid rgba(99,179,237,0.12)", backdropFilter: "blur(14px)", zIndex: 10,
        }}>
          {[
            { label: "Sensors",   value: stats.total,       color: "#93c5fd" },
            { label: "Min Temp",  value: `${stats.min}°C`,  color: "#60a5fa" },
            { label: "Avg Temp",  value: `${stats.mean}°C`, color: "#a78bfa" },
            { label: "Max Temp",  value: `${stats.max}°C`,  color: "#f87171" },
            { label: "↑ Warming", value: stats.warming,     color: "#fb923c" },
            { label: "↓ Cooling", value: stats.cooling,     color: "#22d3ee" },
          ].map(({ label, value, color }, i, arr) => (
            <div key={label} style={{
              padding: "8px 16px", textAlign: "center",
              background: i % 2 === 0 ? "rgba(6,18,38,0.92)" : "rgba(10,24,50,0.92)",
              borderRight: i < arr.length - 1 ? "1px solid rgba(99,179,237,0.09)" : "none",
            }}>
              <div style={{ fontSize: 9, textTransform: "uppercase", letterSpacing: "0.08em", color: "#475569", marginBottom: 2 }}>{label}</div>
              <div style={{ fontSize: 15, fontWeight: 700, color, fontFamily: "monospace" }}>{value}</div>
            </div>
          ))}
        </div>
      )}

      {/* Tooltip — position driven by mousemove ref, not React state */}
      {tooltip && (
        <div ref={tooltipRef} style={{
          position: "fixed", left: 0, top: 0,
          background: "rgba(6,18,38,0.97)", border: "1px solid rgba(99,179,237,0.22)",
          borderRadius: 12, padding: "12px 16px", pointerEvents: "none", zIndex: 9999,
          width: 224, fontSize: 12, lineHeight: 1.8, color: "#e2e8f0",
          backdropFilter: "blur(18px)", boxShadow: "0 8px 40px rgba(0,0,0,0.6)",
        }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
            <span style={{ fontFamily: "monospace", fontSize: 10, color: "#93c5fd", fontWeight: 700, letterSpacing: "0.05em" }}>
              {tooltip.pt.source?.toUpperCase()} · {tooltip.pt.node_id}
            </span>
            <span style={{
              fontSize: 10, padding: "2px 7px", borderRadius: 10, fontWeight: 700,
              background: tooltip.pt.delta >  0.8 ? "rgba(251,146,60,0.15)"  : tooltip.pt.delta < -0.8 ? "rgba(34,211,238,0.15)" : "rgba(100,116,139,0.12)",
              color:      tooltip.pt.delta >  0.8 ? "#fb923c"                 : tooltip.pt.delta < -0.8 ? "#22d3ee"               : "#64748b",
            }}>
              {tooltip.pt.delta == null ? "NO FORECAST" : tooltip.pt.delta > 0.8 ? "↑ WARMING" : tooltip.pt.delta < -0.8 ? "↓ COOLING" : "STABLE"}
            </span>
          </div>

          <div style={{ marginBottom: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 3 }}>
              <span style={{ color: "#64748b" }}>Temp now</span>
              <span style={{ fontFamily: "monospace", color: tempCSS(tooltip.pt.temperature_c) }}>
                {tooltip.pt.temperature_c?.toFixed(1) ?? "—"}°C
              </span>
            </div>
            <div style={{ height: 3, borderRadius: 2, background: "rgba(255,255,255,0.06)" }}>
              <div style={{
                height: "100%", borderRadius: 2,
                width: `${Math.max(4, ((tooltip.pt.temperature_c ?? 2) - 2) / 26 * 100)}%`,
                background: `linear-gradient(to right,#1e40af,${tempCSS(tooltip.pt.temperature_c)})`,
              }} />
            </div>
          </div>

          <div style={{ padding: "6px 10px", borderRadius: 8, marginBottom: 8, background: "rgba(255,255,255,0.03)", border: "1px solid rgba(255,255,255,0.07)" }}>
            <div style={{ fontSize: 10, color: "#475569", marginBottom: 2 }}>7-day forecast</div>
            <div style={{ display: "flex", justifyContent: "space-between" }}>
              <span style={{ fontFamily: "monospace", fontSize: 13 }}>{tooltip.pt.predicted_do_umol?.toFixed(1) ?? "—"}°C</span>
              <span style={{ fontFamily: "monospace", fontWeight: 700, fontSize: 13, color: tooltip.pt.delta > 0 ? "#fb923c" : "#22d3ee" }}>
                {tooltip.pt.delta > 0 ? "+" : ""}{tooltip.pt.delta?.toFixed(2)}°C
              </span>
            </div>
          </div>

          {[
            ["Salinity", `${tooltip.pt.salinity_psu?.toFixed(1) ?? "—"} PSU`],
            ["Pressure", `${tooltip.pt.pressure_dbar?.toFixed(0) ?? "—"} dbar`],
            ["Position", `${tooltip.pt.lat?.toFixed(3)}°N  ${tooltip.pt.lng?.toFixed(3)}°`],
          ].map(([k, v]) => (
            <div key={k} style={{ display: "flex", justifyContent: "space-between", borderTop: "1px solid rgba(255,255,255,0.05)", paddingTop: 3, gap: 8 }}>
              <span style={{ color: "#475569" }}>{k}</span>
              <span style={{ fontFamily: "monospace", fontSize: 11 }}>{v}</span>
            </div>
          ))}
        </div>
      )}

      {/* Legend */}
      <div style={{
        position: "absolute", top: 60, right: 16,
        background: "rgba(6,18,38,0.88)", border: "1px solid rgba(99,179,237,0.12)",
        borderRadius: 10, padding: "10px 14px", backdropFilter: "blur(10px)", zIndex: 10, minWidth: 140,
      }}>
        <div style={{ fontSize: 10, textTransform: "uppercase", letterSpacing: "0.08em", color: "#475569", marginBottom: 5 }}>Temperature</div>
        <div style={{ height: 7, borderRadius: 4, marginBottom: 4, background: "linear-gradient(to right,#1e88e5,#00bcd4,#c6f000,#ff9800,#e53935)" }} />
        <div style={{ display: "flex", justifyContent: "space-between", fontSize: 9, color: "#475569", marginBottom: 10 }}>
          <span>2°C</span><span>28°C</span>
        </div>
        <div style={{ fontSize: 10, textTransform: "uppercase", letterSpacing: "0.08em", color: "#475569", marginBottom: 5 }}>Δ Rings</div>
        {[{ c: "#fb923c", l: "Warming" }, { c: "#22d3ee", l: "Cooling" }].map(({ c, l }) => (
          <div key={l} style={{ display: "flex", alignItems: "center", gap: 7, fontSize: 10, marginBottom: 3 }}>
            <div style={{ width: 8, height: 8, borderRadius: "50%", border: `2px solid ${c}88`, flexShrink: 0 }} />
            <span style={{ color: c }}>{l}</span>
          </div>
        ))}
      </div>
    </div>
  );
}

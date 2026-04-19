import React, { useState, useCallback } from "react";
import DeckGL from "@deck.gl/react";
import { ScatterplotLayer, PathLayer, TextLayer } from "@deck.gl/layers";
import { HeatmapLayer } from "@deck.gl/aggregation-layers";
import { Map as MapLibre } from "react-map-gl/maplibre";
import "maplibre-gl/dist/maplibre-gl.css";

// Free MapLibre style (no token needed)
const MAP_STYLE =
  "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json";

const INITIAL_VIEW = {
  longitude: -95,
  latitude: 25,
  zoom: 4.5,
  pitch: 30,
  bearing: 0,
};

// Risk level → colour (RGBA)
const RISK_COLOR = {
  HIGH:   [220, 38,  38,  220],   // red
  MEDIUM: [234, 179, 8,   200],   // amber
  LOW:    [34,  197, 94,  160],   // green
};

function nodeToColor(props) {
  return RISK_COLOR[props.risk_level] || RISK_COLOR.LOW;
}

export default function OceanMap({
  predictions,     // GeoJSON FeatureCollection from /predictions
  sshData,         // GeoJSON FeatureCollection from /ssh
  showHeatmap,
  showCurrents,
  showNodes,
  onNodeClick,
}) {
  const [tooltip, setTooltip] = useState(null);

  // ── Scatterplot: sensor nodes ─────────────────────────────────────────────
  const nodesLayer = showNodes && predictions?.features?.length > 0
    ? new ScatterplotLayer({
        id: "sensor-nodes",
        data: predictions.features,
        getPosition: (f) => f.geometry.coordinates,
        getRadius: (f) => f.properties.risk_level === "HIGH" ? 28000 : 18000,
        getFillColor: (f) => nodeToColor(f.properties),
        getLineColor: (f) =>
          f.properties.is_hypoxic ? [255, 255, 255, 200] : [0, 0, 0, 0],
        lineWidthMinPixels: 1.5,
        pickable: true,
        radiusMinPixels: 5,
        radiusMaxPixels: 24,
        onHover: ({ object, x, y }) => {
          if (object) {
            const p = object.properties;
            setTooltip({
              x, y,
              content: `
                <strong>${p.source?.toUpperCase()} Node ${p.node_id}</strong><br/>
                DO: ${p.predicted_do_mgl ?? "N/A"} mg/L
                    (${p.predicted_do_umol?.toFixed(1) ?? "N/A"} μmol/kg)<br/>
                Temp: ${p.temperature_c?.toFixed(1) ?? "N/A"}°C &nbsp;
                Sal: ${p.salinity_psu?.toFixed(1) ?? "N/A"} PSU<br/>
                Risk: <span style="color:${
                  p.risk_level === "HIGH" ? "#f87171" :
                  p.risk_level === "MEDIUM" ? "#fbbf24" : "#4ade80"
                }">${p.risk_level}</span>
              `,
            });
          } else {
            setTooltip(null);
          }
        },
        onClick: ({ object }) => object && onNodeClick?.(object.properties),
        updateTriggers: { getFillColor: predictions },
      })
    : null;

  // ── Heatmap: risk intensity overlay ──────────────────────────────────────
  const heatmapLayer = showHeatmap && predictions?.features?.length > 0
    ? new HeatmapLayer({
        id: "risk-heatmap",
        data: predictions.features.filter(
          (f) => f.properties.predicted_do_umol != null
        ),
        getPosition: (f) => f.geometry.coordinates,
        getWeight: (f) => {
          const do_val = f.properties.predicted_do_umol;
          // Invert so low DO = high weight (danger)
          return do_val < 62.5 ? (62.5 - do_val) / 62.5 : 0;
        },
        radiusPixels: 60,
        intensity: 1.2,
        threshold: 0.05,
        colorRange: [
          [0,   0,   128, 0],    // transparent (safe)
          [0,   128, 255, 80],
          [255, 165, 0,   140],
          [255, 69,  0,   180],
          [220, 38,  38,  220],  // deep red (critical)
        ],
        updateTriggers: { getWeight: predictions },
      })
    : null;

  // ── Path layer: geostrophic current arrows ────────────────────────────────
  const currentsLayer = showCurrents && sshData?.features?.length > 0
    ? new PathLayer({
        id: "current-arrows",
        data: (() => {
          // Sample every 10th point to avoid overdraw
          const pts = sshData.features.filter((_, i) => i % 10 === 0);
          return pts
            .filter((f) => f.properties.u_ms != null && f.properties.v_ms != null)
            .map((f) => {
              const [lon, lat] = f.geometry.coordinates;
              const { u_ms, v_ms } = f.properties;
              const scale = 0.15; // degrees per (m/s)
              return {
                path: [
                  [lon, lat],
                  [lon + u_ms * scale, lat + v_ms * scale],
                ],
                speed: Math.sqrt(u_ms ** 2 + v_ms ** 2),
              };
            });
        })(),
        getPath: (d) => d.path,
        getColor: (d) => {
          const s = Math.min(d.speed / 1.5, 1);
          return [
            Math.round(s * 100 + 100),
            Math.round((1 - s) * 180 + 60),
            220,
            160,
          ];
        },
        getWidth: 2,
        widthMinPixels: 1,
        widthMaxPixels: 3,
      })
    : null;

  const layers = [heatmapLayer, currentsLayer, nodesLayer].filter(Boolean);

  return (
    <div style={{ position: "relative", width: "100%", height: "100%" }}>
      <DeckGL
        initialViewState={INITIAL_VIEW}
        controller={{ dragRotate: true, touchRotate: true }}
        layers={layers}
        style={{ position: "absolute", inset: 0 }}
      >
        <MapLibre mapStyle={MAP_STYLE} />
      </DeckGL>

      {/* Hover tooltip */}
      {tooltip && (
        <div
          style={{
            position: "absolute",
            left: tooltip.x + 12,
            top: tooltip.y - 10,
            background: "rgba(10,22,40,0.92)",
            border: "1px solid rgba(99,179,237,0.4)",
            borderRadius: 8,
            padding: "10px 14px",
            pointerEvents: "none",
            fontSize: 13,
            lineHeight: 1.7,
            color: "#e2e8f0",
            maxWidth: 260,
            backdropFilter: "blur(8px)",
          }}
          dangerouslySetInnerHTML={{ __html: tooltip.content }}
        />
      )}
    </div>
  );
}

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

// Temperature → colour (RGBA): cold=blue, warm=red
function tempToColor(temp_c) {
  // Map 2°C (cold, blue) → 28°C (warm, red)
  const t = Math.max(0, Math.min(1, (temp_c - 2) / 26));
  return [
    Math.round(t * 220 + (1 - t) * 30),
    Math.round((1 - Math.abs(t - 0.5) * 2) * 120 + 40),
    Math.round((1 - t) * 220 + t * 30),
    200,
  ];
}

function nodeToColor(props) {
  const temp = props.temperature_c ?? props.predicted_do_umol ?? 15;
  return tempToColor(temp);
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
        getRadius: () => 18000,
        getFillColor: (f) => nodeToColor(f.properties),
        getLineColor: () => [0, 0, 0, 0],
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
                Temp (now): ${p.temperature_c?.toFixed(2) ?? "N/A"}°C<br/>
                Temp (pred +7d): ${p.predicted_do_umol?.toFixed(2) ?? "N/A"}°C<br/>
                Salinity: ${p.salinity_psu?.toFixed(1) ?? "N/A"} PSU<br/>
                Pressure: ${p.pressure_dbar?.toFixed(0) ?? "N/A"} dbar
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
          // Weight by predicted temperature — warmer = higher intensity
          const t = f.properties.predicted_do_umol ?? f.properties.temperature_c ?? 0;
          return Math.max(0, (t - 2) / 26);
        },
        radiusPixels: 60,
        intensity: 1.2,
        threshold: 0.05,
        colorRange: [
          [30,  60,  220, 0],    // transparent cold
          [30,  120, 220, 80],   // cool blue
          [60,  200, 180, 140],  // teal
          [220, 160, 30,  180],  // warm amber
          [220, 38,  38,  220],  // hot red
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

/**
 * API client for the 3sharks1blue FastAPI backend.
 * All calls go to /api/* which is proxied to localhost:8000 in dev,
 * and to the Lambda Function URL in production.
 */

const BASE = process.env.REACT_APP_API_URL || "";

async function get(path) {
  const res = await fetch(`${BASE}${path}`);
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} — ${path}`);
  return res.json();
}

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} — ${path}`);
  return res.json();
}

export const api = {
  health: () => get("/health"),

  getPredictions: (date) =>
    get(date ? `/predictions?date=${date}` : "/predictions"),

  getSSH: (date) =>
    get(date ? `/ssh?date=${date}` : "/ssh"),

  getLatestAlert: () => get("/alerts/latest"),

  getAlertHistory: (limit = 20) => get(`/alerts/history?limit=${limit}`),

  getLineage: (runId) =>
    get(runId ? `/lineage?run_id=${runId}` : "/lineage"),

  listLineageRuns: () => get("/lineage/runs"),

  simulate: (payload) => post("/simulate", payload),
};

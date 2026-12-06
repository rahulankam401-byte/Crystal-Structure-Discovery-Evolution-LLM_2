const API_BASE = import.meta.env.VITE_API_BASE || "/api";

async function request(path, options = {}) {
  const isFormData = options.body instanceof FormData;
  const headers = isFormData
    ? { ...(options.headers || {}) }
    : { "Content-Type": "application/json", ...(options.headers || {}) };

  const res = await fetch(`${API_BASE}${path}`, {
    headers,
    ...options,
  });

  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const errJson = await res.json();
      detail = errJson.detail || detail;
    } catch {
      // ignore non-json responses
    }
    throw new Error(detail);
  }

  return res.json();
}

export const api = {
  API_BASE,
  getHealth: () => request("/health"),
  getModelsStatus: () => request("/models/status"),
  getSettings: () => request("/settings"),
  getDatasets: () => request("/datasets"),
  getDatasetsSummary: (refresh = false) =>
    request(`/datasets-summary?refresh=${refresh}`),
  getDatasetEntries: (name, split = "train", limit = 30) =>
    request(`/datasets/${encodeURIComponent(name)}?split=${split}&limit=${limit}`),
  getReferences: (datasetName = "auto", elementsQuery = "", targetFormula = "", topK = 12) => {
    const params = new URLSearchParams({
      dataset_name: datasetName || "auto",
      elements_query: elementsQuery || "",
      target_formula: targetFormula || "",
      top_k: String(topK),
    });
    return request(`/references?${params.toString()}`);
  },
  listCrystals: (category = "all", search = "", limit = 120) => {
    const params = new URLSearchParams({
      category,
      search,
      limit: String(limit),
    });
    return request(`/crystals?${params.toString()}`);
  },
  getCrystalDetail: (crystalId) =>
    request(`/crystals/${encodeURIComponent(crystalId)}`),
  getCrystalStructure: (crystalId) =>
    request(`/crystals/${encodeURIComponent(crystalId)}/structure`),
  crystalPreviewUrl: (crystalId) =>
    `${API_BASE}/crystals/${encodeURIComponent(crystalId)}/preview`,
  crystalDownloadCifUrl: (crystalId) =>
    `${API_BASE}/crystals/${encodeURIComponent(crystalId)}/download/cif`,
  crystalDownloadPoscarUrl: (crystalId) =>
    `${API_BASE}/crystals/${encodeURIComponent(crystalId)}/download/poscar`,
  uploadStructure: (file) => {
    const fd = new FormData();
    fd.append("file", file);
    return request("/upload-structure", { method: "POST", body: fd });
  },
  validateInput: (payload) =>
    request("/validate-input", { method: "POST", body: JSON.stringify(payload) }),
  startDiscovery: (payload) =>
    request("/discover/start", { method: "POST", body: JSON.stringify(payload) }),
  getJobStatus: (jobId) => request(`/discover/status/${encodeURIComponent(jobId)}`),
  stopDiscovery: (jobId) =>
    request(`/discover/stop/${encodeURIComponent(jobId)}`, { method: "POST" }),
  runBenchmark: (payload) =>
    request("/benchmark", { method: "POST", body: JSON.stringify(payload) }),
  validateCif: (cif) =>
    request("/validate", { method: "POST", body: JSON.stringify({ cif }) }),
  screenCif: (cif, relax = false) =>
    request("/screen", { method: "POST", body: JSON.stringify({ cif, relax }) }),
  getResults: () => request("/results"),
  graphUrl: (filename) => `${API_BASE}/results/graphs/${encodeURIComponent(filename)}`,
};

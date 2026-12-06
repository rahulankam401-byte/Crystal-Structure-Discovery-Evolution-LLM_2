import React, { useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { Atom } from "lucide-react";
import { api } from "./services/api.js";
import HomePage from "./pages/HomePage.jsx";
import DiscoveryPage from "./pages/Discovery.jsx";
import DatasetExplorer from "./pages/DatasetExplorer.jsx";
import CrystalGallery from "./pages/CrystalGallery.jsx";
import EvolutionPage from "./pages/EvolutionPage.jsx";
import BenchmarkPage from "./pages/Benchmark.jsx";
import AnalysisPage from "./pages/AnalysisPage.jsx";
import DocumentationPage from "./pages/DocumentationPage.jsx";
import SettingsPage from "./pages/SettingsPage.jsx";
import CrystalDetailModal from "./components/CrystalDetailModal.jsx";

const NAV_ITEMS = [
  { id: "home", label: "Home" },
  { id: "discovery", label: "Discovery" },
  { id: "datasets", label: "Datasets" },
  { id: "gallery", label: "Crystal Gallery" },
  { id: "evolution", label: "Evolution" },
  { id: "benchmark", label: "Benchmark" },
  { id: "analysis", label: "Analysis" },
  { id: "documentation", label: "Documentation" },
  { id: "settings", label: "Settings" },
];

export default function App() {
  const [page, setPage] = useState("home");
  const [health, setHealth] = useState(null);
  const [modelsStatus, setModelsStatus] = useState(null);
  const [datasetsSummary, setDatasetsSummary] = useState(null);
  const [activeResult, setActiveResult] = useState(null);
  const [discoveryResult, setDiscoveryResult] = useState(null);
  const [selectedCandidate, setSelectedCandidate] = useState(null);
  const [heroFallbackCrystal, setHeroFallbackCrystal] = useState(null);
  const [recentRuns, setRecentRuns] = useState([]);
  const [autoSpinViewer, setAutoSpinViewer] = useState(false);

  // Global Crystal Detail Modal state (triggered by any View / View Details button)
  const [modalCrystalId, setModalCrystalId] = useState(null);
  const [modalFallback, setModalFallback] = useState(null);

  const openCrystalModal = (crystalId, fallback = null) => {
    setModalCrystalId(crystalId);
    setModalFallback(fallback);
  };

  const closeCrystalModal = () => {
    setModalCrystalId(null);
    setModalFallback(null);
  };

  const refreshSavedResults = () => {
    api
      .getResults()
      .then((res) => {
        const runs = res.recent_runs || [];
        setRecentRuns(runs);
        if (!activeResult && runs.length > 0 && runs[0].top_candidates?.length) {
          setActiveResult(runs[0]);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    api.getHealth().then(setHealth).catch(() => setHealth(null));
    api.getModelsStatus().then(setModelsStatus).catch(() => setModelsStatus(null));
    api.getDatasetsSummary(false).then(setDatasetsSummary).catch(() => {});
    api
      .listCrystals("perov_5", "", 1)
      .then((res) => {
        const first = res.crystals?.[0];
        if (first) {
          return api.getCrystalDetail(first.crystal_id);
        }
        return null;
      })
      .then((detail) => {
        if (detail) setHeroFallbackCrystal(detail);
      })
      .catch(() => {});
    refreshSavedResults();
  }, []);

  const handleResultReady = (res) => {
    setDiscoveryResult(res);
    setActiveResult(res);
    refreshSavedResults();
  };

  const handleLoadRun = (run) => {
    setActiveResult(run);
  };

  const heroCrystal = activeResult?.best_candidate || selectedCandidate || heroFallbackCrystal;

  return (
    <div className="min-h-screen flex flex-col text-slate-100">
      {/* Transparent Rounded Glass Header Navigation */}
      <header className="sticky top-0 z-30 pt-3 px-4 sm:px-6">
        <div className="max-w-[1480px] mx-auto rounded-2xl lg:rounded-full border border-purple-500/25 bg-black/60 backdrop-blur-xl px-4 py-2.5 flex flex-wrap items-center justify-between gap-3 shadow-lg shadow-purple-950/30">
          <button
            type="button"
            onClick={() => setPage("home")}
            className="flex items-center gap-2.5 text-left group"
          >
            <div className="p-2 rounded-full bg-gradient-to-br from-purple-600/40 to-fuchsia-600/30 border border-purple-400/40 shadow-glow">
              <Atom className="w-4 h-4 text-purple-200 group-hover:rotate-45 transition-transform duration-300" />
            </div>
            <div>
              <div className="text-sm sm:text-base font-extrabold tracking-tight text-white">
                CrystalEvolution <span className="text-purple-400">AI</span>
              </div>
            </div>
          </button>

          <nav className="flex flex-wrap items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const active = page === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setPage(item.id)}
                  className={`px-3 py-1.5 rounded-full text-xs font-semibold transition ${
                    active
                      ? "bg-purple-600/30 text-purple-100 border border-purple-400/50 shadow-glow"
                      : "text-slate-300 hover:text-white hover:bg-purple-950/50 border border-transparent"
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          <div
            className={`px-3 py-1 rounded-full text-[11px] font-semibold border ${
              health?.status === "ok"
                ? "bg-emerald-500/10 text-emerald-300 border-emerald-500/35"
                : "bg-rose-500/10 text-rose-300 border-rose-500/35"
            }`}
          >
            {health?.status === "ok"
              ? `API Online · CHGNet (${health.screening_backend}) · Adaptive Evolution`
              : "API Offline"}
          </div>
        </div>
      </header>

      {/* Main Page Content */}
      <main className="flex-1 max-w-[1480px] w-full mx-auto px-4 sm:px-6 py-6">
        <AnimatePresence mode="wait">
          <motion.div
            key={page}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -6 }}
            transition={{ duration: 0.18 }}
          >
            {page === "home" && (
              <HomePage
                heroStructure={heroCrystal}
                datasetsSummary={datasetsSummary}
                modelsStatus={modelsStatus}
                recentRuns={recentRuns}
                onNavigate={setPage}
                onOpenCrystal={openCrystalModal}
              />
            )}
            {page === "discovery" && (
              <DiscoveryPage
                discoveryResult={discoveryResult}
                onResultReady={handleResultReady}
                selectedCandidate={selectedCandidate}
                onSelectCandidate={setSelectedCandidate}
                onOpenCrystal={openCrystalModal}
                modelsStatus={modelsStatus}
                autoSpinViewer={autoSpinViewer}
              />
            )}
            {page === "datasets" && (
              <DatasetExplorer
                onSelectStructure={(s) => setSelectedCandidate(s)}
                onOpenCrystal={openCrystalModal}
              />
            )}
            {page === "gallery" && (
              <CrystalGallery onOpenCrystal={openCrystalModal} />
            )}
            {page === "evolution" && (
              <EvolutionPage
                result={activeResult}
                recentRuns={recentRuns}
                onLoadRun={handleLoadRun}
              />
            )}
            {page === "benchmark" && <BenchmarkPage />}
            {page === "analysis" && (
              <AnalysisPage
                result={activeResult}
                recentRuns={recentRuns}
                onLoadRun={handleLoadRun}
                modelsStatus={modelsStatus}
              />
            )}
            {page === "documentation" && <DocumentationPage />}
            {page === "settings" && (
              <SettingsPage
                autoSpinViewer={autoSpinViewer}
                onToggleAutoSpin={setAutoSpinViewer}
              />
            )}
          </motion.div>
        </AnimatePresence>
      </main>

      {/* Global Crystal Detail Modal */}
      <CrystalDetailModal
        crystalId={modalCrystalId}
        fallbackCandidate={modalFallback}
        onClose={closeCrystalModal}
      />
    </div>
  );
}

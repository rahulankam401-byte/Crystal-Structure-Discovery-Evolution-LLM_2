# PROJECT_INPUT_OUTPUT_REPORT.md

**Project Title:** CrystalForge AI — Crystal Structure Discovery with Evolution-Guided Large Language Models  
**Base Research Reference:** *MatLLMSearch: Crystal Structure Discovery with Evolution-Guided Large Language Models* (`arXiv:2502.20933v2`)  
**Primary Research Contribution:** Adaptive Diversity-Aware Mutation (dynamically adjusting mutation strength $\sigma_t$ from population validity rate $v_t$ and structural diversity $d_t$)

---

## Model Accuracy & Prediction Verification Summary

Before the complete Input/Process/Output breakdown, here is the observed accuracy verification across all three model components in the workspace:

1. **CHGNet (`chgnet 0.4.2`, official pretrained checkpoint `0.3.0`, `412,525` params, CPU)**:
   - **Equilibrium Forces**: On known ground-state crystals from `mp20` and `perov_5` (`BaTiO3`, `SrTiO3`, `CaTiO3`, `TiPbO3`, `Si`, `C`, `NaCl`, `MgO`), CHGNet `0.3.0` predicts `max_force = 0.0000 eV/Å`, confirming physically accurate equilibrium gradients.
   - **Polymorph Energy Ordering (`carbon_24`)**: Correctly ranks `c24_02` (Graphite, `-9.1640 eV/atom`, `max_F = 0.0000 eV/Å`) < `c24_01` (Diamond, `-9.0642 eV/atom`, `+0.0998 eV/atom`) < `c24_03` (Lonsdaleite, `-9.0130 eV/atom`, `max_F = 0.0782 eV/Å`) < `c24_04` (strained synthetic polytype, `-4.6278 eV/atom`, `max_F = 3.3478 eV/Å`).
   - **Note on Energy Scale**: Raw CHGNet `e` is total ML potential energy per atom (e.g., `-8.4196 eV/atom` for `SrTiO3`), **not** formation energy (`-3.48 eV/atom`) and **not** `E_above_hull`. Standalone `E_above_hull` is reported as `unavailable` when complete compatible competing-phase `PhaseDiagram` endpoints are absent.
2. **Pretrained LLM Proposal Engine (`gemini-3.5-flash-lite` at `temperature=0.95` as API substitute for Llama 3.1 70B)**:
   - **Live Single-Parent Check (`perov_5` `BaTiO3`)**: `1/1` (`100%`) JSON parsed, independently Pymatgen-validated (`P4mm`, `min_distance = 1.9344 Å`, `composition_match = True`).
   - **Live Integrated `SrTiO3` Run (`results/metrics/model_integration_report.json`)**: `7/7` (`100%`) JSON responses parsed from Gemini; Pymatgen caught and rejected `1` malformed POSCAR string (`setting an array element with a sequence...`) and fell back safely to a verified rule-based operator, yielding `10/10` (`100%`) valid evaluated candidates.
3. **Auxiliary Band-Gap Classifier (`models/auxiliary_models/bandgap_classifier.joblib`, `band_gap > 2.5 eV`)**:
   - Evaluated via **Stratified 5-Fold Cross-Validation (OOF)** on **44 deduplicated unique crystals** (`24` negative `<= 2.5 eV`, `20` positive `> 2.5 eV`) using leak-free structural/compositional features (`results/metrics/classifier_evaluation.json`):
     - `LogisticRegression` (selected): **Accuracy = `0.8182` (81.82%)**, **Precision = `0.8000`**, **Recall = `0.8000`**, **F1 = `0.8000`**, **ROC-AUC = `0.8312`**, Confusion Matrix `[[20, 4], [4, 16]]`.
     - `RandomForest`: Accuracy = `0.7955`, F1 = `0.7692`, **ROC-AUC = `0.8740`**.
     - `GradientBoosting`: Accuracy = `0.7045`, F1 = `0.6486`, ROC-AUC = `0.7969`.
   - **Limitation**: Sample size is small (`44` unique crystals from the sample datasets on disk), so classifier accuracy reflects performance on this curated benchmark rather than full Materials Project scale.

---

## A. Project Overview

**CrystalForge AI** is a full-stack inorganic crystal structure discovery platform combining:
- Local reference crystal datasets (`mp20`, `perov_5`, `carbon_24`, `matbench_mp_gap`) loaded and analyzed with `pymatgen` and `spglib`.
- Pretrained LLM crystal modification proposals (`gemini-3.5-flash-lite` via `google-genai`, configurable for `openai` / `llama_api`, with offline rule-based fallback), strictly gated by Pymatgen validation.
- Universal ML potential energy/force prediction and structural relaxation via official pretrained **CHGNet v0.3.0** (`chgnet 0.4.2`, `torch 2.15.0+cpu`, `ase 3.30.0`, with surrogate fallback if disabled/unavailable).
- An evolutionary optimization engine implementing **Adaptive Diversity-Aware Mutation**, paired Fixed-vs-Adaptive benchmarking, FastAPI background job execution, and a 7-page React + Vite + **3Dmol.js** dashboard.

---

## B. Exact User Inputs

### 1. Discovery Dashboard Inputs (`frontend/src/components/InputPanel.jsx` -> `backend/api/schemas.py` `DiscoveryRequest`)

| # | Input Name | Format / UI Control | Example Value | Why Required | Receiving Backend Module | Implemented? |
|---|---|---|---|---|---|---|
| 1 | **Chemical Elements / Composition** (`elements_query`) | String (`<input>`, required in UI) | `"Li Fe O"` | Constrains allowed periodic elements in generated & mutated crystals | `schemas.DiscoveryRequest` -> `evolution_engine.EvolutionEngine` -> `structure_generator.CrystalStructureGenerator` | **Yes** |
| 2 | **Optional Target Formula** (`target_formula`) | String (`<input>`, optional) | `"SrTiO3"` | Enforces exact reduced stoichiometry (`preserve_composition=True`) when specified; blank allows multi-stoichiometry search | `schemas.DiscoveryRequest` -> `evolution_engine.EvolutionEngine` -> `validation.CrystalValidator` | **Yes** |
| 3 | **Reference Crystal Structure** | Auto-selected from chosen dataset OR provided via CIF upload | `perov_01` (`BaTiO3`) | Provides parent crystal templates for substitution, prompting, and crossover | `data.reference_selector.ReferenceSelector` / `crystal.structure_generator` | **Yes** |
| 4 | **Uploaded CIF File** (`uploaded_cif`) | Multipart file (`.cif`, `.vasp`, `.poscar`, `.json`, `.txt`) | `SrTiO3.cif` | Seeds the initial population directly from a user-supplied crystal | `routes.upload_structure` (`/api/upload-structure`) -> `validation.CrystalValidator.load_structure` -> `EvolutionEngine` | **Yes** |
| 5 | **Dataset Selection** (`dataset_name`) | Dropdown (`perov_5`, `mp20`, `carbon_24`, `matbench_mp_gap`) | `"mp20"` | Selects the reference dataset split (`train.csv` / `mp_gap.json`) | `data.dataset_loader.DatasetLoader` | **Yes** |
| 6 | **Population Size** (`population_size`) | Integer (`min=3`, `max=60`) | `10` | Controls number of individuals maintained per generation | `evolution.evolution_engine.EvolutionEngine` | **Yes** |
| 7 | **Number of Generations** (`generations`) | Integer (`min=1`, `max=40`) | `3` | Sets maximum evolutionary iterations | `evolution.evolution_engine.EvolutionEngine` | **Yes** |
| 8 | **Initial Mutation Strength** (`initial_mutation_strength`) | Float (`UI min=0.25, max=2.0`; `API ge=0.1, le=3.0`) | `1.0` | Sets initial perturbation scale $\sigma_0$ for mutation operators | `evolution.adaptive_mutation.AdaptiveMutationController` | **Yes** *(see Section H on UI `min=0.25` vs `0.15`)* |
| 9 | **Adaptive Mutation ON/OFF** (`adaptive_mutation`) | Boolean checkbox | `true` | Toggles dynamic validity+diversity mutation strength control vs. fixed constant $\sigma_0$ | `evolution.adaptive_mutation.AdaptiveMutationController` | **Yes** |
| 10 | **Random Seed** (`seed`) | Integer | `42` | Ensures reproducible sampling, crossover, and benchmark initialization | `utils.helpers.set_global_seed`, `EvolutionEngine` | **Yes** |
| 11 | **Maximum Candidate Budget** (`max_candidates`) | Integer (`UI min=5, max=500`; `API ge=3, le=500`) | `60` | Caps total candidate evaluations to bound compute cost | `evolution.evolution_engine.EvolutionEngine` | **Yes** |

### 2. Additional Inputs Present in the Application
- **Preset Chemical System Selector** (`InputPanel.jsx`): Quick-fills `elements_query`, `target_formula`, and `dataset_name` (`SrTiO3`, `Li Fe O`, `BaZrO3`, `MgO`, `C`).
- **Proposal Engine (`llm_provider`)** (`InputPanel.jsx` / `DiscoveryRequest`): `"heuristic"` (Rule-Based Operators), `"gemini"`, or `"openai"` (API also accepts `"llama_api"`).
- **Screening Relaxation Toggle (`relax_candidates`)** (`InputPanel.jsx` / `DiscoveryRequest`): Boolean toggling CHGNet/surrogate geometry optimization during evaluation.
- **API-only / CLI-only Parameters**: `mutation_rate` (default `0.45`), `crossover_rate` (default `0.40`), `export_top_k` (default `5`), `preserve_composition` (auto-set in UI from `Boolean(targetFormula.trim())`).
- **Other Pages Inputs**:
  - *Dataset Explorer*: `dataset_name` and `split` (`train`, `val`, `test`, `all`).
  - *Crystal Viewer (3D)*: `1×1×1` vs `2×2×2` supercell toggle; on-demand Validate / Single-Point Screen / Relax & Screen buttons.
  - *Fixed vs Adaptive Benchmark*: `population_size`, `generations`, `initial_mutation_strength` (`BenchmarkRequest`).
  - *Research Metrics*: `Retrain & Replot` button (`POST /api/model-evaluation/train`).

---

## C. Internal Processing Step by Step

1. **Dataset Loading (`backend/data/dataset_loader.py` — `DatasetLoader`)**
   - *Input*: `dataset_name`, `split` (`train`/`val`/`test`/`all`), optional `limit`.
   - *Action*: Reads `datasets/<name>/<split>.csv` or `datasets/matbench_mp_gap/mp_gap.json`, auto-detects structure/formula/ID/property columns (`detect_columns`), parses CIF or JSON `Structure` objects via Pymatgen, tracks missing values, parsing errors, and duplicate fingerprints/formulas without fabricating or conflating energy fields.
   - *Output*: `List[DatasetEntry]` + statistics dict (and saves `data/processed/dataset_summary_report.json`).
   - *Status*: **Works fully.**

2. **Data Preprocessing (`backend/data/preprocessing.py` — `StructurePreprocessor`)**
   - *Input*: `DatasetEntry` list or `Structure`.
   - *Action*: Wraps fractional coordinates into `[0, 1)`, sorts sites (`normalize_structure`), extracts crystallographic/compositional features (`extract_features`), detects duplicate structures and compositions (`detect_duplicates`), and filters by elements/formula (`filter_entries`).
   - *Output*: Normalized `DatasetEntry` list with provenance metadata.
   - *Status*: **Works fully.**

3. **Reference Crystal Selection (`backend/data/reference_selector.py` — `ReferenceSelector`)**
   - *Input*: Dataset entries, `target_formula` / `elements_query`, `top_k`.
   - *Action*: Scores compatibility using element Jaccard overlap, stoichiometric ratio match, and dataset stability metadata (`e_above_hull` / `formation_energy_per_atom` when present).
   - *Output*: Top-`k` `DatasetEntry` templates (note: if the dataset has no exact element match, highest-compatibility structural templates such as `ABO3` perovskites are returned and element-substituted by `CrystalStructureGenerator`).
   - *Status*: **Works fully.**

4. **Initial Candidate Generation (`backend/crystal/structure_generator.py` — `CrystalStructureGenerator`)**
   - *Input*: `target_formula`, `elements_query`, selected `references`, `num_candidates`, optional `uploaded_structure`.
   - *Action*: Prioritizes compatible uploaded CIF, substitutes template species sorted by electronegativity with radius-scaled lattices, synthesizes multi-stoichiometry prototypes (`_build_stoichiometry_variants`) when no fixed formula is given, applies strain/displacement jitter, and validates every initial candidate with `CrystalValidator`.
   - *Output*: `List[Structure]` for Generation 0.
   - *Status*: **Works fully** *(note: binary templates like `MgO` mapped to `Li-Fe-O` drop the third element; see Section H)*.

5. **LLM Proposal Generation (`backend/llm/llm_config.py`, `llm_client.py`, `prompt_builder.py`, `modification_proposer.py`)**
   - *Input*: Parent `Structure` + POSCAR, `target_formula`, `allowed_elements`, `preserve_composition`, `generation`, `diversity_score`, `validity_rate`, `mutation_strength`.
   - *Action*: `PromptBuilder` embeds parent POSCARs and constraints; `LLMClient` calls configured pretrained provider (`gemini-3.5-flash-lite` at `temperature=0.95`, `openai`, `llama_api`, or `heuristic` fallback) and parses strict JSON (`formula`, `poscar`, `operation`, `parent_references`, `explanation`). `ModificationProposer.validate_matllm_response` parses POSCAR via Pymatgen, checks claimed vs. actual formula, checks operations/elements, and rejects malformed or invalid geometries before falling back to rule-based operators.
   - *Output*: Validated proposal dict + modified `Structure`.
   - *Status*: **Works fully** (verified live with `gemini-3.5-flash-lite` and offline fallback; Llama 3.1 70B is replaced by API substitute due to 6 GB VRAM hardware limit).

6. **Pymatgen Structure Modification (`backend/crystal/structure_modifier.py` — `CrystalStructureModifier`)**
   - *Input*: `Structure`, `proposal` dict, `allowed_elements`, `preserve_composition`.
   - *Action*: Executes `lattice_strain`, `symmetry_preserving_strain`, `atomic_displacement`, `volume_scale`, `shear_deformation`, `site_swap`, or constrained `element_substitution` (blocked if `preserve_composition=True`), reverting if composition/element constraints are violated.
   - *Output*: Modified `Structure`.
   - *Status*: **Works fully.**

7. **Crystal Structure Validation (`backend/crystal/validation.py` — `CrystalValidator`)**
   - *Input*: `Structure`, `allowed_elements`, `expected_formula`, `preserve_stoichiometry`.
   - *Action*: Checks non-empty ordered sites, allowed elements & stoichiometry, lattice bounds (`a,b,c ∈ [2, 40] Å`, angles `∈ [30, 150]°`, `|det| ≥ 1e-3`, `vol/atom ∈ [5, 120] Å³`), periodic minimum-image interatomic distance (`≥ 1.15 Å`), atomic radius ratio (`≥ 0.52`), and `spglib` spacegroup.
   - *Output*: `ValidationResult` (`is_valid`, `reasons`, geometric metrics, spacegroup). Invalid structures are rejected **before** screening.
   - *Status*: **Works fully.**

8. **CHGNet Energy Prediction (`backend/screening/chgnet_config.py`, `chgnet_model.py`, `chgnet_screening.py`)**
   - *Input*: Validated `Structure`.
   - *Action*: `CHGNetModelManager` checks `torch`/`cuda`/`ase`/`chgnet` and loads pretrained `CHGNet` (`0.3.0`, `412,525` params). `CHGNetScreener.predict` checks element compatibility (`1 ≤ Z ≤ 94`, ordered, `≤ 128` atoms), checks fingerprint cache (`_cache`), and computes total energy, energy/atom, atomic forces, and `max_force` (`is_dft=False`). Falls back to Morse/electronegativity surrogate only if CHGNet is absent or `backend="surrogate"`.
   - *Output*: `ScreeningResult`.
   - *Status*: **Works fully with official pretrained CHGNet `0.3.0` on CPU.**

9. **CHGNet Relaxation (`backend/screening/relaxation.py` — `StructureRelaxer`)**
   - *Input*: Compatible `Structure`, `max_steps` (`20` in evolution loop, `50` default), `fmax` (`0.05 eV/Å`), `relax_cell=True`.
   - *Action*: Runs `chgnet.model.StructOptimizer` (with fingerprint cache), records energy trajectory, convergence status (`converged`, `max_steps_reached`, `failed`, `incompatible`), and before/after deltas (`volume_change_pct`, `energy_delta_per_atom`, `force_reduction_pct`, `max_atomic_displacement_angstrom`).
   - *Output*: `RelaxationResult` (and optional relaxed `.cif`).
   - *Status*: **Works fully.**

10. **Stability Evaluation (`backend/screening/stability.py` — `StabilityAnalyzer`)**
    - *Input*: `Structure`, `predicted_energy_per_atom`, optional `competing_pd_entries`.
    - *Action*: Computes `e_above_hull` via Pymatgen `PhaseDiagram` **only** when `competing_pd_entries` covers all elemental endpoints on a compatible scale; otherwise returns `e_above_hull=None` and `e_hull_status="unavailable"` with explicit disclaimer.
    - *Output*: `StabilityAnalysis`.
    - *Status*: **Works honestly** (in `EvolutionEngine`, `StabilityAnalyzer()` is called without competing PD entries, so `e_above_hull` is accurately reported as `unavailable` rather than fabricated).

11. **Diversity Calculation (`backend/evolution/diversity.py` — `DiversityCalculator`)**
    - *Input*: `Sequence[CandidateIndividual]` and reference structures.
    - *Action*: Computes 16-D scale-invariant descriptor vectors (sorted lattice lengths/10, angles/180, vol/atom/30, density/10, 8-bin pairwise distance histogram) and evaluates `1 - exp(-||v_i - v_j||)` for population diversity and nearest-neighbor novelty in `[0, 1]`.
    - *Output*: Scalar `diversity_score` and per-candidate `novelty_score`.
    - *Status*: **Works fully.**

12. **Fitness Calculation (`backend/evolution/fitness.py` — `FitnessEvaluator`)**
    - *Input*: `CandidateIndividual`, `novelty_score`.
    - *Action*: Normalizes sub-metrics into `[0, 1]` (`energy_score = 1/(1+exp(0.45*(E+4.5)))`, `force_score = exp(-F_max)`, `novelty_score`, `symmetry_score = (sg-1)/229`) and combines them (`0.55*E + 0.20*F + 0.20*N + 0.05*S` when `E_hull` unavailable; reweighted with `0.20*hull_score` if `E_hull` computed). Invalid structures receive `-0.1 * len(reasons)`.
    - *Output*: Updated `CandidateIndividual` (`fitness`, `fitness_components`).
    - *Status*: **Works fully.**

13. **Parent Selection (`backend/evolution/selection.py` — `ParentSelector`)**
    - *Input*: Evaluated `Population`.
    - *Action*: `tournament_select` runs k-way (`k=3`) fitness tournaments; `select_survivors` retains `elite_count=2` top elites and fills remaining slots via `k=2` tournaments.
    - *Output*: Selected parents and next-generation survivors.
    - *Status*: **Works fully.**

14. **Adaptive Diversity-Aware Mutation (`backend/evolution/adaptive_mutation.py` — `AdaptiveMutationController`)**
    - *Input*: Generation `validity_rate` $v_t \in [0, 1]$ and `diversity_score` $d_t \in [0, 1]$.
    - *Action*:
      - Fixed mode (`enabled=False`): keeps `mutation_strength = initial_strength`, `mutation_rate = base_rate`, `regime = "fixed"`.
      - Adaptive mode (`enabled=True`):
        - $v_t < 0.65 \implies$ `low_validity_dampen`: $\sigma_{t+1} = \sigma_t (1 - 0.65(0.65 - v_t))$, rate $\times 0.92$.
        - $v_t \ge 0.85 \land d_t < 0.25 \implies$ `low_diversity_boost`: $\sigma_{t+1} = \sigma_t + 0.90(0.25 - d_t) + 0.10$, rate $+ 0.08$.
        - $v_t \ge 0.65 \land d_t \ge 0.40 \implies$ `good_exploit_refine`: $\sigma_{t+1} = 0.92\,\sigma_t$, rate $\times 0.96$.
        - Otherwise `steady`.
      - Single-step change bounded by $|\Delta \sigma| \le 0.25$ and clamped to $[0.25, 2.00]$.
    - *Output*: `AdaptiveMutationState`.
    - *Status*: **Works fully.**

15. **Crossover & Mutation (`backend/evolution/crossover.py`, `mutation.py`) & Next Generation (`evolution_engine.py`)**
    - *Input*: Tournament-selected parents, current `mutation_strength`, `diversity_score`, `validity_rate`.
    - *Action*: With probability `crossover_rate=0.40`, `CrystalCrossover.crossover` blends lattice parameters ($\alpha \in [0.3, 0.7]$) and applies z-cut splicing (if species match) or inherits motif + jitter, optionally followed by `CrystalMutator.mutate`; otherwise applies `CrystalMutator.mutate`. Deduplicates against `seen_fingerprints`, respects `max_candidates` budget and `stop_event`, evaluates offspring, merges + deduplicates + selects survivors, exports top-`k` `.cif`, `.vasp`, and `.json`.
    - *Output*: `EvolutionResult`.
    - *Status*: **Works fully** *(note: `CrystalMutator.mutate` passes 1 parent to `propose_and_apply`, even though `propose_from_parents` supports multi-parent prompts)*.

---

## D. Exact Outputs

| Output | Meaning | Unit | How Calculated | Where Displayed | Generated? |
|---|---|---|---|---|---|
| **Generated Crystal Structures** | Unique candidate cells discovered | — | Template substitution / prototypes + LLM/rule ops + relaxation | Candidate Results, Discovery, Viewer | **Yes** |
| **Chemical Formula & Elements** | Reduced composition & element list | — | `structure.composition.reduced_formula` & `.elements` | Candidate table, Viewer legend | **Yes** |
| **Number of Atoms** | Sites in unit cell | atoms | `len(structure)` | Candidate table, Viewer legend | **Yes** |
| **Lattice Parameters** | Cell lengths & angles | Å, degrees, Å³ | `structure.lattice.{a,b,c,alpha,beta,gamma,volume}` | Viewer legend, exported JSON | **Yes** |
| **Atomic Coordinates** | Fractional & Cartesian site coords | fractional / Å | `site.frac_coords`, `site.coords` | Crystal Viewer site table | **Yes** |
| **Generation Number** | Generation when created | integer | Loop counter `0..generations` | Candidate table, Evolution History | **Yes** |
| **Validity Status** | Geometric + composition pass/fail | boolean | `CrystalValidator.validate(...)` | Candidate table (`Valid`/`Invalid`) | **Yes** |
| **CHGNet Energy** | Predicted potential energy/atom | eV/atom | `CHGNetScreener.predict(...)` (`is_dft=False`) | Candidate table, Metrics tiles | **Yes** |
| **Relaxed Structure & Status** | Geometry-optimized cell & state | eV/Å, % | `StructureRelaxer.relax(...)` (`converged`/`max_steps_reached`) | Candidate table, Viewer, JSON | **Yes** |
| **Stability Values (`E_hull`)** | Energy above convex hull | eV/atom | `StabilityAnalyzer` (`PhaseDiagram` if complete PD exists) | Candidate table (`unavailable` in standalone discovery) | **Honest (`unavailable` unless PD provided)** |
| **Diversity & Novelty Score** | Population spread / nearest distance | `[0, 1]` | `DiversityCalculator` | Metrics tiles, Charts, Candidate table | **Yes** |
| **Fitness Score** | Normalized multi-objective score | `[0, 1]` (neg if invalid) | `FitnessEvaluator.evaluate(...)` | Candidate table, Metrics, Charts | **Yes** |
| **Mutation Strength ($\sigma_t$)** | Perturbation scale | dimensionless | `AdaptiveMutationController.update(...)` | Candidate table, Evolution History, Charts | **Yes** |
| **Modification Operation** | Operator applied (`init`, `crossover`, `atomic_displacement`, etc.) | string | `CandidateIndividual.operation` | Candidate table, Viewer | **Yes** |
| **Unique Candidate Count** | Distinct crystal fingerprints | count | `len(all_unique_candidates)` | Metrics tiles, Charts | **Yes** |
| **CIF Download** | Crystallographic Information File | `.cif` | `structure.to(fmt="cif")` | Viewer & Candidate Results + `results/cif_files/` | **Yes** |
| **POSCAR Download** | VASP POSCAR file | `.vasp` | `structure.to(fmt="poscar")` | Viewer & Candidate Results + `results/poscar_files/` | **Yes** |
| **3D Crystal Visualization** | Interactive 3D lattice + unit cell | — | `$3Dmol.createViewer` from candidate `.cif` (`1×1×1` & `2×2×2`) | Discovery, Dataset Explorer, Crystal Viewer, Candidate Results | **Yes** |
| **Evolution History** | Per-generation telemetry | JSON / table | `EvolutionResult.history` | Evolution History page & Discovery charts | **Yes** |
| **Benchmark Comparison** | Paired Fixed vs Adaptive A/B metrics | JSON / CSV | `BenchmarkRunner.run_benchmark(...)` | Fixed vs Adaptive page + `results/benchmark/` | **Yes** |
| **Graphs and Reports** | 6 benchmark PNGs + 4 classifier PNGs + JSON/CSV reports | `.png`, `.json`, `.csv` | Matplotlib + `safe_json_dump` + Pandas | Benchmark & Research Metrics pages + `results/{graphs,metrics,benchmark}/` | **Yes** |

---

## E. Input-Process-Output Table

| Stage | Input | Process / File | Output |
|---|---|---|---|
| **1. Ingestion** | `dataset_name`, `split` | `DatasetLoader.load_dataset_with_stats` (`dataset_loader.py`) | `DatasetEntry` list, schema/duplicate stats |
| **2. Seeding** | `elements_query`, optional `target_formula`, `uploaded_cif`, `references` | `ReferenceSelector` + `CrystalStructureGenerator` (`reference_selector.py`, `structure_generator.py`) | Validated Gen-0 `Structure` population |
| **3. Screening & Relaxation** | Valid `Structure` | `CrystalValidator` -> `CHGNetScreener` -> `StructureRelaxer` -> `StabilityAnalyzer` (`validation.py`, `chgnet_screening.py`, `relaxation.py`, `stability.py`) | `energy_per_atom`, `max_force`, `relaxation_status`, `e_hull_status`, relaxed `Structure` |
| **4. Scoring & Control** | Evaluated population | `DiversityCalculator` + `FitnessEvaluator` + `AdaptiveMutationController` (`diversity.py`, `fitness.py`, `adaptive_mutation.py`) | Normalized `fitness`, `diversity_score`, `valid_rate`, updated $\sigma_{t+1}$ |
| **5. Variation & Next Gen** | Selected parents, $\sigma_{t+1}$, `target_formula` | `ParentSelector` -> `CrystalCrossover` / `CrystalMutator` -> `ModificationProposer` (`LLMClient` + `CrystalStructureModifier`) | Deduplicated offspring -> Gen `t+1` survivors -> exported `.cif`/`.vasp`/`.json` |

---

## F. Complete Workflow Diagram (Matching Actual Code)

```text
USER INPUT (Frontend InputPanel / FastAPI DiscoveryRequest / CLI run_discovery.py)
    │  [elements_query, target_formula, uploaded_cif, dataset_name,
    │   population_size, generations, initial_mutation_strength,
    │   adaptive_mutation, max_candidates, llm_provider, seed]
    ▼
DATASET LOADING & REFERENCE SELECTION (DatasetLoader + ReferenceSelector)
    │
    ▼
INITIAL GENERATION & PYMATGEN PRE-VALIDATION (CrystalStructureGenerator + CrystalValidator)
    │
    ▼
CHGNET / SURROGATE ENERGY SCREENING & RELAXATION (CHGNetScreener [cached] -> StructureRelaxer [cached])
    │  [Honest StabilityAnalyzer: e_above_hull = "unavailable" unless full PD provided]
    ▼
FITNESS & DIVERSITY EVALUATION (DiversityCalculator + normalized FitnessEvaluator)
    │
    ▼
ADAPTIVE DIVERSITY-AWARE MUTATION UPDATE (AdaptiveMutationController: v_t, d_t -> sigma_{t+1})
    │
    ├──► [If gen < generations AND evaluated < max_candidates AND NOT stop_event]:
    │        │
    │        ▼
    │    PARENT SELECTION (ParentSelector: k=3 tournament)
    │        │
    │        ▼
    │    CROSSOVER & MUTATION (CrystalCrossover + CrystalMutator)
    │        │  └─► ModificationProposer (Gemini/OpenAI/Llama API @ T=0.95 -> JSON+Pymatgen check -> rule fallback)
    │        ▼
    │    DEDUPLICATION & BUDGET CHECK (seen_fingerprints, max_candidates)
    │        │
    │        ▼
    │    PYMATGEN VALIDATION (reject invalid before CHGNet) -> CHGNET SCREEN & RELAX -> ELITIST SURVIVOR SELECTION
    │        │
    │        └─► NEXT GENERATION (loop)
    │
    ▼ [On completion / budget / stop]
EXPORT & DASHBOARD OUTPUT (StructureExporter -> .cif/.vasp/.json + FastAPI + CrystalForge AI 3Dmol.js)
```

---

## G. Implemented vs. Partially Implemented vs. Planned Features

| Category | Features |
|---|---|
| **Fully Implemented** | • All 4 datasets (`mp20`, `perov_5`, `carbon_24`, `matbench_mp_gap`) with schema auto-detection & `dataset_summary_report.json`.<br>• Periodic-boundary Pymatgen validation (`CrystalValidator`) & composition-preserving modifiers (`CrystalStructureModifier`).<br>• Pretrained `CHGNet v0.3.0` (`chgnet 0.4.2`, `torch 2.15.0+cpu`, `ase 3.30.0`) energy/force prediction, caching, relaxation, and honest `E_hull` unavailability.<br>• Pretrained LLM client (`gemini-3.5-flash-lite` at `T=0.95` verified live) with strict JSON+POSCAR Pymatgen validation & rule-based fallback.<br>• Normalized `[0, 1]` fitness, diversity, elitist selection, crossover, and Adaptive Diversity-Aware Mutation.<br>• Paired Fixed-vs-Adaptive benchmark (`benchmark_report.json`, `benchmark_summary.csv`, 6 PNG charts) & auxiliary band-gap classifier (Confusion Matrix, F1, ROC).<br>• FastAPI async job execution (`start`/`status`/`stop`), CIF upload, CIF/POSCAR/graph downloads, and 7-page React + Vite + **3Dmol.js** dashboard (`CrystalForge AI`). |
| **Partially Implemented** | • **Multi-parent LLM proposals**: `ModificationProposer.propose_from_parents` supports multi-parent POSCAR prompting, but `CrystalMutator.mutate` in `evolution_engine.py` currently passes 1 parent at a time.<br>• **Dataset scale**: Local `datasets/` folders hold compact curated splits (`15–18` entries each) rather than full tens-of-thousands MP-20/MatBench downloads.<br>• **GPU acceleration**: Machine has an RTX 3050 6GB GPU, but `torch 2.15.0+cpu` is installed (`cuda_available=False`), so CHGNet runs on CPU.<br>• **E_above_hull calculation**: Implemented in `StabilityAnalyzer`, but `EvolutionEngine` initializes `StabilityAnalyzer()` with no competing-phase `PDEntry` database, so discovery runs report `e_hull_status = "unavailable"`. |
| **Planned / Not Implemented** | • Local Llama 3.1 70B inference (hardware-infeasible on 6 GB VRAM / 15.69 GB RAM; replaced by configurable API client).<br>• Competing-phase MP/CHGNet reference phase diagram database for automatic `E_above_hull` computation.<br>• Automated DFT (VASP/Quantum ESPRESSO) validation pipeline.<br>• Fine-tuning of CHGNet or an LLM (evaluated as unnecessary and unstarted per Phase 6 report). |

---

## H. Missing Functionality, Edge Cases, and Discrepancies Found

1. **Example Input Discrepancy (`Initial mutation strength = 0.15` on `Li Fe O`, `MP-20`)**:
   - **UI vs. Backend Bounds**: `DiscoveryRequest` (`backend/api/schemas.py`) allows `initial_mutation_strength >= 0.1`, but `frontend/src/components/InputPanel.jsx` sets HTML input `min={0.25}`, blocking `0.15` in the browser form, and `AdaptiveMutationController` clamps `initial_strength` up to `min_strength = 0.25`.
   - **`Li Fe O` in `mp20/train.csv`**: `mp20/train.csv` contains 12 compounds (`Si, C, NaCl, MgO, ZnO, GaN, GaAs, TiO2, SnO2, BaTiO3, SrTiO3, CaTiO3`) and **no** native Li-Fe-O entries. `ReferenceSelector` selects ternary perovskites (`BaTiO3`, `SrTiO3`, `CaTiO3`) plus binary `MgO`/`ZnO`. `CrystalStructureGenerator` maps ternary templates to `LiFeO3` (`Pm-3m`) and binary templates to `LiFe` (`Fm-3m`, `P6_3mc`), plus prototype `Li(FeO2)2`. Thus `Li-Fe-O` executes cleanly, **but** binary templates drop Oxygen because a 2-species template only has 2 element slots.
   - **Recommended Supported Example**: `elements_query = "Sr Ti O"`, `target_formula = "SrTiO3"`, `dataset_name = "perov_5"`, `population_size = 8`, `generations = 4`, `initial_mutation_strength = 1.0`, `adaptive_mutation = True`, `max_candidates = 60` (matches native `perov_5` structures directly and was verified live in `results/metrics/model_integration_report.json`).
2. **Gemini Model Deprecation**: `gemini-2.5-flash` returned `404 NOT_FOUND` for new users; updated default to `gemini-3.5-flash-lite` (verified live).
3. **LLM POSCAR Parsing Errors**: At `temperature=0.95`, Gemini occasionally emits malformed POSCAR lines (1 of 7 live calls failed NumPy array parsing in `pymatgen`). `ModificationProposer` caught this cleanly and fell back to validated rule-based operators.
4. **CPU PyTorch Wheel**: Current `torch 2.15.0+cpu` runs CHGNet on CPU (~`50.7s` for 10 relaxed `SrTiO3` evaluations). Installing a CUDA-enabled PyTorch wheel would unlock the RTX 3050 GPU.
5. **In-Memory Job Storage**: `DiscoveryJobManager` (`routes.py`) stores active/completed job status in memory; restarting the backend clears in-memory job IDs (though completed runs remain persisted in `results/metrics/*.json`).

---

## I. Exact Commands to Run the Project (Windows PowerShell)

```powershell
# 1. Install dependencies (already installed in current environment)
pip install -r requirements.txt

# 2. Run all unit & integration tests (20 tests)
python -m pytest -v

# 3. Run CLI discovery (SrTiO3 with Adaptive Mutation & CHGNet)
python run_discovery.py --elements "Sr Ti O" --target SrTiO3 --dataset perov_5 --population 8 --generations 4

# 4. Run CLI element-system search (Li Fe O)
python run_discovery.py --elements "Li Fe O" --dataset mp20 --population 10 --generations 3 --mutation-strength 0.25

# 5. Run paired Fixed vs. Adaptive benchmark (outputs CSV, JSON, and 6 PNG charts)
python run_discovery.py --benchmark --population 6 --generations 4

# 6. Train auxiliary band-gap classifier & generate Confusion Matrix / F1 / ROC plots
python -m backend.evaluation.model_trainer

# 7. Start FastAPI backend server (http://localhost:8000, Swagger at /docs)
python run_server.py

# 8. Start CrystalForge AI React frontend (in a second terminal, http://localhost:5173)
cd frontend
npm install
npm run dev
```

---

## J. Short Project Viva Explanation

> **CrystalForge AI** implements evolution-guided crystal structure discovery inspired by *MatLLMSearch* (`arXiv:2502.20933v2`), pairing a pretrained LLM (`gemini-3.5-flash-lite` at `temperature=0.95` as an API substitute for Llama 3.1 70B, with rule-based fallback) and pretrained **CHGNet v0.3.0** (412,525 parameters) for energy/force screening and geometry relaxation. Every LLM-generated POSCAR is never trusted directly—it is parsed and validated by Pymatgen for periodic interatomic collisions, lattice bounds, and composition constraints before screening. Our primary research contribution is **Adaptive Diversity-Aware Mutation**, which monitors each generation's validity rate and structural diversity to automatically dampen perturbations when invalid geometries rise and boost exploration when population diversity collapses, producing fair Fixed-vs-Adaptive comparisons, exported CIF/POSCAR files, and interactive 3D visualizations in **3Dmol.js**.

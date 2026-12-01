# Neuromorphic Engine

**Neuromorphic Engine** is a high-performance, biologically inspired neuromorphic simulation engine. It implements a hybrid architecture combining **Rust** for high-level orchestration and memory safety with **C++/CUDA** for massively parallel biological computations.

The project is designed for deployment on edge AI hardware like **NVIDIA Jetson** (Orin Nano), utilizing **Unified Memory** and fixed-size cache-aligned structs for efficient zero-copy sharing between CPU and GPU.

---

## Detailed Documentation

For a deep dive into the architecture, specs, and interactive visuals, visit [docs/](docs/) and [specs/](specs/):

- 🏗️ [Project Architecture](docs/01_project_architecture.md) — Hybrid Rust/CUDA stack and memory management.
- 🧬 [Solution Architecture](docs/02_solution_architecture.md) — Biological algorithms, chaos, and metabolism.
- ⚗️ [API & FFI Reference](docs/03_api_reference.md) — Bridges between Rust and C++.
- 📊 [Visualization & Metrics](docs/04_metrics_and_viz.md) — Guide to tests and result analysis.
- 📁 [Project Structure](docs/PROJECT_STRUCTURE.md) — Project structure context.
- 🗞️ [Research](docs/research/research.md) — Base research documentation.
- 🖼️ [Architecture Visuals](docs/visuals/index.html) — Interactive HTML schemas of neurons, connectomes, and cortical columns.
- 🗺️ [Implementation & Eval Roadmap](specs/17_implementation_and_eval_roadmap.md) — Phased roadmap toward ≥ 95% online MNIST & Tier 0–2 gates.

---

## 🛠 Features Breakdown

### Biological Mechanisms

- **Monolith Microchip Neuron (MMN v2.0):** Cache-aligned (`256 B`) multi-compartment neurons with **16 active dendritic branches** separating proximal feedforward NMDA inputs (`0..3`) from distal/apical predictive context (`4..15`).
- **4-Term Physical ATP Metabolism:** Models resting leak, incoming synaptic maintenance, spike generation, and postsynaptic transmission/L-LTP costs; enforces a $\text{K}_{\text{ATP}}$ hyperpolarizing brake, spike-frequency adaptation (SFA), EMA firing rate, and an AMPK/mTOR ATP gate on memory consolidation.
- **Three-Factor Metaboplastic STDP:** Combines `250 ms` synaptic eligibility traces, transient E-LTP synaptic caching (`w_trans -> w_pers`), Malkin energy-budget reliability & metaplasticity, branch-local GABA gating, and homeostatic inhibitory STDP (iSTDP).
- **Neurotransmitter Dynamics:** One-shot Glutamate/GABA synaptic delivery modulated by presynaptic release reliability and axonal delay, with decoupled Dopamine acting strictly as the plasticity third factor.

### Specialized Cell Types

- **Sensory & Effector Cells:** `Photoreceptor` (analog light-to-dark hyperpolarization), `Nociceptor` (pain sensitization), and `Bipolar` cells.
- **Axonal Conduction:** Myelinated fast-conduction axons (`is_myelinated` flag, 1-tick delay) alongside distance-scaled unmyelinated axonal delays.
- **Circuit Diversity:** `Pyramidal`, `Interneuron` (GABAergic), `Pacemaker`, and `Purkinje` cells with Gaussian parameter heterogeneity (`init_neuron`).

### Orchestration & Services

- **3D Diffusive Astrocyte Lattice & Glial Cleanup:** Spatial 4×4×4 `AstrocyteGrid` (`D_G`, `D_S`) diffusing capillary ATP across tissue tiles, paired with per-window counter resets and synaptic cleft neurotransmitter clearance.
- **Microglia & Neurogenesis:** Automated pruning of inactive/dead connections and activity-dependent structural plasticity following the $L^{-3/2}$ topological law.
- **Environment & Reward Critic:** Physical `[0.0, 1.0]` $\text{O}_2$/Glucose/Dopamine bounds driven by the closed-loop `EnvironmentRegulator` and TD(0) `RewardCritic`.
- **Cortical Columns & Surprise Bursting:** L1–L6 laminar column topology with minicolumnar predictive Winner-Take-All (WTA) inhibition and natural surprise bursting when unpredicted.
- **Strict Dale's Law:** Enforces non-negative synaptic weights (`weight >= 0.0`) with inhibitory polarity encoded in `flags` (`0x10`) and `< 0.0` reserved strictly for dead tombstones.
- **Real-Time 3D Visualization:** Live monitoring of network topology, spikes, MNIST retina/predictions, and cellular death via a WebGL/Three.js WebSocket stream.
- **Interactive Environment Control:** Modify global Dopamine and STDP learning rates on the fly through the visualizer UI.

---

## Architecture

- **Rust Subsystem:** Manages `NetworkGraph`, 3D `AstrocyteGrid` diffusion, FFI bindings, `--eval-tier` scoring, and native charting via `plotters`.
- **Parallel Processing:** Uses multi-stage GPU kernels on CUDA or Rayon parallel chunking on macOS CPU:
  - `tick_neurons_prep_and_vote_kernel`: Independent metabolism, dendritic evaluation, and minicolumn WTA voting.
  - `wta_apply_and_spike_kernel`: Predictive WTA lateral inhibition and action potential emission.
  - `tick_synapses_kernel`: Massive synapse-parallel axonal delivery, branch trace atomic accumulation, and 3-factor STDP.
- **FFI Layer:** Strict zero-copy C-ABI structs (`BaseNeuron` `256 B` / `alignas(64)`, `Compartment` `8 B`, `Synapse` `28 B`) verified across Rust and C++/CUDA.

---

## Performance & Benchmarking

The engine includes dedicated benchmark and evaluation harness modes for stress-testing physics and throughput.

**Observed Metrics (macOS Mock-CPU, Phase 2):**

- **Benchmark Network:** `1,000` Neurons / `25,000` Synapses (`5,000` ticks).
- **Ticks Per Second (TPS):** **`~1,920–1,933 TPS`** (`~0.52 ms` per tick).
- **Memory Footprint:** **`256 bytes/neuron`**, **`28 bytes/synapse`** (`933.65 KB` total for 1k/25k).

---

## How to Run

### 1. Requirements

- Rust (Cargo)
- C++ Compiler (Clang/GCC)
- *Optional:* CUDA Toolkit (for Jetson deployment)

### 2. Run Simulation (Visual Mode)

Generates activity charts of a test circuit in `graphs/phase8_sensors.png`.

```bash
cargo run --release
```

### 3. Run Benchmark (Performance Mode)

Executes a cortical column load test and generates `graphs/benchmark_load.png`:

```bash
cargo run --release -- --benchmark --neurons 1000 --synapses 25000 --ticks 5000 --fresh
```

### 4. Run Evaluation Harness (`--eval-tier`)

Scores biophysical fidelity, 100k-tick E/I criticality, anti-cheat compliance, and FFI layout parity (`32.0/100` at Gate 2 Tier 0B):

```bash
cargo run --release -- --eval-tier 0 --eval-out reports/eval_phase2_tier0b.json
```

### 5. Running the Automated Test Suite

The repository includes a multi-target integration and unit test suite (`147` tests across 25 test targets) validating physics, metaboplasticity, topology, MNIST loading, and the evaluation harness.

To run the full release suite:

```bash
cargo test --release --no-fail-fast
```

To run a specific test file (e.g. `unit_biology_tests` or `unit_phase2_metaboplasticity_tests`):

```bash
cargo test --release --test unit_biology_tests
```

*For a full breakdown of legacy test blocks, read [TESTS.md](TESTS.md).*

---

## Directory Structure

- `cuda/`: C++/CUDA kernels and core neuron biology.
  - `allocator.h` — Unified Memory management wrappers.
  - `base_neuron.h` — Shared C/Rust struct layouts (`BaseNeuron`, `Compartment`, `Synapse`) and physics constants.
  - `base_neuron.cu` — Core biological kernels (`tick_neurons_prep_and_vote_kernel`, `wta_apply_and_spike_kernel`, `tick_synapses_kernel`) and CPU fallback batch functions.
- `src/`: Rust orchestrator, graph owner, and evaluation harness.
  - `main.rs` — CLI parser and mode dispatcher (`--benchmark`, `--mnist`, `--eval-tier`, `--ui`).
  - `lib.rs` — Crate library exports.
  - `engine/` — FFI bindings (`ffi.rs`), synchronized physics constants (`constants.rs`), `EnvironmentRegulator` & `RewardCritic` (`environment.rs`), and binary snapshots (`snapshot.rs`).
  - `network/` — `NetworkGraph` & 3D diffusive `AstrocyteGrid` (`graph.rs`), and external stimulus generators (`stimulus.rs`).
  - `runner/` — Execution modes, cortical column setup, and MNIST loop (`modes.rs`).
  - `eval/` — 7-axis quantitative scorecard (`scorecard.rs`), anti-cheat auditor (`anti_cheat.rs`), and Tier 0–2 probes (`mod.rs`).
  - `mnist/` — MNIST IDX binary loader (`mod.rs`).
  - `monitor/` — WebSocket streamer (`streamer.rs`), Plotters exporters (`visualization.rs`), and profiler (`telemetry.rs`).
- `visualizer/`: Standalone Three.js + WebGL Real-Time 3D Frontend (`index.html`, `js/`).
- `tests/`: Automated unit and functional integration test suites (23 integration targets + `src/lib.rs` tests).
- `specs/`: Formal technical specifications (`01`–`17`), MMN v2.0 spec, and milestone roadmap.
- `docs/`: Architecture guides, [visuals/](docs/visuals/), and primary literature synthesis (`docs/research/`).
- `reports/`: Golden neuron snapshot (`neuron_golden_state.json`) and `--eval-tier` JSON scorecards.
- `graphs/`: Auto-generated 2D visualization results from benchmarks and scenarios.

---
*Created with ❤️ by the DL.*

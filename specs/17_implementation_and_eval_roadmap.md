# Specification 17: Phased Implementation & Evaluation Roadmap (≥ 95% MNIST Milestone)

> **Status:** Active Execution Tracker (v1.0)  
> **Primary Objective:** Evolve `neuromorphic-engine` from its current broken baseline into a genuine, stable, ATP-governed STDP/R-STDP spiking neural network achieving **≥ 95.0% unseen MNIST (`t10k`) test accuracy** with zero backpropagation, zero external classifiers, and zero anti-cheat shortcuts.  
> **Evaluation Standard:** [16_online_human_like_learning_eval_spec.md](16_online_human_like_learning_eval_spec.md)  
> **Technical Blueprint:** [stdp_atp_snn_implementation_research.md](../docs/research/stdp_atp_snn_implementation_research.md)

---

## 1. Locked Architectural Decisions

1. **Stage 3B Retinotopic Column Architecture — Option A (Weight-Sharing):**
   - Use **retinotopic weight-sharing across V1/V2 cortical columns** (Mozafari et al. 2019 S1/S2 paradigm, [arXiv:1804.00227v3](https://arxiv.org/pdf/1804.00227v3)) to achieve **≥ 95.0% unseen MNIST `t10k` accuracy** rapidly and cleanly, while preserving **100% biological neuron dynamics, multi-compartment dendrites, ATP gating, diffusive astrocytes, and STDP/R-STDP**.
   - Keep strictly unshared local receptive fields available as a toggleable benchmark configuration for ablation comparison.
2. **Primary Development & Polishing Target — MacBook Pro M5 (48 GB RAM, 1 TB NVMe):**
   - Develop, debug, run ablations, and polish Phases 0–4 on **macOS CPU (Rayon + C++ kernels)** first.
   - Maintain strict struct parity (`BaseNeuron` 256 B / `Compartment` 8 B / `Synapse` 28 B) and compilable CUDA parity throughout Phases 1–4 so Phase 5 Jetson Orin Nano deployment requires zero architectural rewrites.
3. **Scope Boundary (Embodied Robotics Deferred):**
   - Robotic-arm integration (dual-arm continual edge PoC) is **explicitly deferred** until the core neural network achieves **≥ 95.0% unseen MNIST `t10k` accuracy** and clears Gates 0–4 in [16_online_human_like_learning_eval_spec.md](16_online_human_like_learning_eval_spec.md).

---

## 2. Phase Progress Tracker

| Status | Phase | Primary Deliverables | Key Target Files | Hard Pass / Fail Gate |
|:---:|---|---|---|---|
| `[x]` | **Phase 0: Eval Harness & MNIST Setup** | Repair orphaned `[[bench]]` in `Cargo.toml`; verify MNIST `train` (60k) + `t10k` (10k) in `data/` + `MnistDataset` loader; build headless `--eval-tier` 7-axis scorecard & anti-cheat audit (`src/eval/`); capture full pre-fix `cargo test` & Tier 0 baseline. | `Cargo.toml`, `src/mnist/mod.rs`, `src/eval/`, `src/lib.rs`, `src/main.rs`, `tests/unit_eval_harness_tests.rs`, `tests/unit_mnist_tests.rs`, `reports/eval_phase0_baseline.json` | **Gate 0:** `cargo test --release` compiles & runs; all 4 MNIST IDX files verified (60k/10k); `reports/eval_phase0_baseline.json` generated flagging current bugs honestly (`2.0/100.0`, `BrokenPhysics`). |
| `[x]` | **Phase 1: Core Physics & Parity Repair** | Eliminate all 16 blockers (B1–B16): fix `-225 mV` proximal NMDA sign bug; add somatic leak & zero-mean thermal noise; enforce Dale's law (`weight >= 0`, sign via `flags & 0x10`) & protect tombstones from `apply_synaptic_scaling`; replace 25–125-tick neurotransmitter bleed with one-shot impulse; decay `local_trace` every tick & remove test hacks; decouple dopamine from transmission; fix 5× LTD bug; switch `dynamic_threshold` to additive; fix `oxygen/glucose = 1.0` in `main.rs`; fix inverted wear/vesicles `else`; remove double classifier WTA & column-0 collision; fix CUDA WTA & duplicate microglia kernel. | `cuda/base_neuron.h`, `cuda/base_neuron.cu`, `src/engine/ffi.rs`, `src/network/graph.rs`, `src/runner/modes.rs`, `src/main.rs`, `tests/unit_stdp_tests.rs`, `reports/eval_phase1_tier0.json` | **Gate 1 (Tier 0A Crucible):** Cleared on macOS: 100% pass across all 23 test targets (×2 consecutive) with **0** `local_trace = 255` hacks; `--eval-tier 0` passes Anti-Cheat (`0 violations`) & Axis 1 (`15.0/15.0`, `17.0/100.0` total); `--features cuda --tests` compiles with 0 warnings (live Jetson `nvcc` parity deferred to Phase 5). |
| `[ ]` | **Phase 2: MMN v2.0 ATP Metaboplasticity & Eligibility** | Zero-byte-growth struct mapping (`BaseNeuron` 256 B, `Compartment` 8 B, `Synapse` 28 B); 4-term physical ATP power budget (4% base + 36% weight maint + 16% spikes + 44% tx + L-LTP cost); $\text{K}_{\text{ATP}}$ brake + AMPK/mTOR LTP gate; 3D diffusive Astrocyte lattice ($D_G, D_S$); synaptic caching ($w_{\text{trans}} \to w_{\text{pers}}$); Malkin energy-budget reliability & metaplasticity; iSTDP + branch GABA gating; Three-Factor eligibility traces ($e_{ij}$, $\tau_e \approx 200\text{–}500\text{ ms}$) + TD RPE + Mozafari $(\phi_r, \phi_p)$. | `cuda/base_neuron.h`, `cuda/base_neuron.cu`, `src/engine/ffi.rs`, `src/engine/constants.rs`, `src/network/graph.rs`, `src/engine/environment.rs` | **Gate 2 (Tier 0B Criticality):** Inverted-U ATP sweep verified (hypo freezes LTP, normo learns sparsely at 5–15 Hz, hyper triggers runaway); 100k-tick recurrent E/I net initialized at $\lambda^0 \in \{0.5, 1.5\}$ converges to $\lambda \in [0.90, 1.10]$ while $D_G=0$ diverges; struct `size_of` asserts pass. |
| `[ ]` | **Phase 3: Online MNIST (Stage 3A ≥ 85% → Stage 3B ≥ 95%)** | Spiking ON/OFF DoG latency retina (`src/mnist/retina.rs`) with 20 ms inter-stimulus relaxation; **Stage 3A:** 2-layer diagnostic SNN (unsupervised STDP + iSTDP + $k$-WTA → R-STDP); **Stage 3B:** 3-layer retinotopic cortical columns (Option A weight-sharing L1/L2 STDP + L3 population R-STDP); full ablations (`STDP-OFF`, `ATP-OFF`, `iSTDP-OFF`) & 20%-data curve. | `src/mnist/retina.rs`, `src/runner/modes.rs`, `src/network/graph.rs`, `src/eval/` | **Gate 3 (Tier 1A 95% Milestone):** **≥ 95.0% unseen `t10k` MNIST accuracy** using spiking output neurons only; ≥ 85% of peak accuracy using first **20% of training data**; **0 anti-cheat violations**. |
| `[ ]` | **Phase 4: NREM Sleep, Split-MNIST & Live Perturbation** | 10–20% NREM sleep duty cycle (SFA jump, apical isolation, depression-biased intra- & inter-layer STDP, Massey power-law decay $\lambda=0.9997$, ATP microglia pruning); Split-MNIST sequential eval (0–4 → 5–9, zero raw replay); live mid-stream perturbation suite (contrast inversion, $45^\circ$ rotation, 10% neuron lesion). | `cuda/base_neuron.cu`, `src/network/graph.rs`, `src/eval/`, `src/runner/modes.rs` | **Gate 4 (Tier 1B & Tier 2):** Split-MNIST retention drop **≤ 15 pp**; post-sleep **≥ 15% ATP power & firing-rate reduction** maintaining **≥ 95% MNIST**; live perturbation recovers **≥ 80%** performance within $\le 10^5$ ticks with no reset. |
| `[ ]` | **Phase 5: Event-Driven CSC Kernel & Jetson CUDA Parity** | Postsynaptic-centric CSC active-spike queue (`e-prop+` Alg. 5); CUDA Warp-Level Aggregation (`__shfl_down_sync`); `cudaMallocManaged` Unified Memory buffers; Jetson Orin Nano validation. | `cuda/base_neuron.cu`, `cuda/allocator.h`, `src/engine/ffi.rs`, `src/network/graph.rs` | **Gate 5:** CPU↔CUDA drift ≤ `1e-4` over 1,000 ticks; **≥ 1,000 TPS** on 10k neurons / 1M synapses; Composite `specs/16` score **≥ 75 / 100**. |

---

## 3. Execution & Tracking Rules

1. Update the `[ ]` status in Section 2 to `[x]` only after **every assertion in that Phase's Gate passes** and the corresponding Tier output JSON is saved under `reports/`.
2. Do not tune Stage 3B MNIST hyperparameters until **Phase 1 (Gate 1)** and **Phase 2 (Gate 2)** pass cleanly—fixing downstream accuracy on top of broken physics is forbidden.
3. All benchmarks evaluated in Phases 3–5 must pass the **6 Anti-Cheat Rules** in [16_online_human_like_learning_eval_spec.md](16_online_human_like_learning_eval_spec.md#L127-L137).

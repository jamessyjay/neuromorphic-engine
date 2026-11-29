# Specification 16: Human-Like On-the-Fly Learning Evaluation & Architectural Audit

> **Status:** Active Audit & Benchmark Standard (v1.0)  
> **Scope:** Evaluates the current `neuromorphic-engine` interpretation (specs `01`–`15`, `cuda/base_neuron.*`, `src/`) against the biological objective of **"a neural network that learns on the fly like humans do"**—continuous, few-shot, energy-constrained, non-forgetting, closed-loop adaptation.  
> **Primary Evidence Base:** [stdp_atp_snn_implementation_research.md](../docs/research/stdp_atp_snn_implementation_research.md), `cuda/base_neuron.h`, `cuda/base_neuron.cu`, `src/network/graph.rs`, `src/runner/modes.rs`, `src/main.rs`, and cited primary arXiv papers.

---

## 1. Purpose & Definition of "Human-Like On-the-Fly Learning"

A neuromorphic network qualifies as **"learning on the fly like humans do"** only if it satisfies six operational criteria simultaneously—without offline epochs, global backpropagation through time (BPTT), or manual state resets:

1. **Continuous Streaming Operation:** Processes live, unbatched sensory/motor streams without resetting membrane potentials, traces, or weights between trials.
2. **Few-Shot & Rapid Online Adaptation:** Acquires new patterns and recovers from sudden physical perturbations (lighting shifts, payload changes, sensor/actuator damage) in seconds to minutes.
3. **Strict Spatial & Temporal Locality:** Synaptic updates depend solely on locally available pre/postsynaptic spikes, dendritic compartment state, local metabolic resources (ATP), and broadcast/diffusing neuromodulators (no non-local error backpropagation).
4. **Stability–Plasticity Retention:** Learns new tasks sequentially without exploding into seizures, collapsing into silence, or suffering catastrophic forgetting of prior skills.
5. **Closed-Loop Sensorimotor Self-Supervision:** Uses active movement, efference copies, and apical/distal dendritic prediction errors to learn from mismatch/surprise even when external reward labels are absent or delayed.
6. **Bioenergetic Self-Regulation:** Enforces ATP constraints as an active physical governor of excitability, sparse coding, synaptic reliability, and memory consolidation.

### Baseline Readiness Scorecard (Current State)

| Dimension | Score | Verdict |
|---|---:|---|
| **Conceptual Biological Vision** | **7.5 / 10** | Strong alignment with modern computational neuroscience (active dendrites, Thousand Brains predictive state, ATP metabolism, glial homeostasis, sleep consolidation, embodied edge PoC). |
| **Online Learning Algorithm Design** | **3.0 / 10** | Missing key bridges required for real-time human-like learning: eligibility traces for delayed credit assignment, fast/slow memory separation (synaptic caching), inhibitory STDP, diffusive glia, and sensorimotor efference-copy mismatch. |
| **Current Code Implementation** | **1.5 / 10** | Blocked by **16 verified mathematical, structural, and CPU/CUDA parity bugs** (B1–B16 in [stdp_atp_snn_implementation_research.md](../docs/research/stdp_atp_snn_implementation_research.md)) that prevent true STDP/ATP learning from operating. |

---

## 2. Keep Intact (What Is Done Great)

These architectural pillars are scientifically sound and differentiate `neuromorphic-engine` from standard rate/point-neuron SNNs. **Preserve them:**

1. **Multi-Compartment "Microcomputer" Neuron (`BaseNeuron`, `specs/14_spec_mmnv1.md`):**
   - 256-byte `alignas(64)` GPU-friendly layout with 16 `Compartment` branches (`cuda/base_neuron.h:201-256`) separating proximal feedforward inputs from distal/apical contextual prediction inputs.
   - Directly aligns with active dendritic computing (Hawkins & Ahmad 2016; Mikulasch et al. 2022, [arXiv:2205.05303v1](https://arxiv.org/pdf/2205.05303v1); Sacramento et al. 2018, [arXiv:1810.11393v1](https://arxiv.org/pdf/1810.11393v1)).
2. **ATP / $\text{O}_2$ / Glucose Metabolism & Glial Ecosystem (`specs/02`, `specs/15`):**
   - Making ATP availability govern spiking and linking hardware tick latency to simulated hypoxia via `EnvironmentRegulator` (`specs/15_environment_regulator.md`) is an authentic cyber-biological negative feedback loop.
   - Aligns with metaboplasticity (Öner & Denktaş 2025, [arXiv:2512.21659v1](https://arxiv.org/pdf/2512.21659v1)), energy-budget synaptic precision (Malkin et al. 2026, [arXiv:2602.15787v1](https://arxiv.org/pdf/2602.15787v1)), and biophysical ATP accounting (Tonielli et al. 2026, [arXiv:2601.17523v1](https://arxiv.org/pdf/2601.17523v1)).
3. **Sleep–Wake Consolidation & Cryptographic Snapshots (`specs/12_structural_plasticity.md`):**
   - Tracking metabolic fatigue to trigger offline consolidation, weak-synapse pruning, and SHA-256 topology integrity (`graph.rs:45-109`) directly anticipates recent recurrent SNN stabilization breakthroughs (Massey et al. 2026, [arXiv:2601.08447v1](https://arxiv.org/pdf/2601.08447v1); Tonielli et al. 2026).
4. **Cell-Type Heterogeneity & 3D Columnar/Laminar Topology (`specs/11`, `constants.rs:225-243`):**
   - Differentiating `Pyramidal`, `Interneuron`, `Pacemaker`, `Purkinje`, `Photoreceptor`, and `Nociceptor` cells with Gaussian parameter heterogeneity (`init_neuron`, `base_neuron.cu:1009-1095`) and 3D cortical columns/layers prevents pathological synchronization and supports modular specialization.
5. **Hybrid Rust + C++/CUDA Zero-Copy Edge Stack (`specs/01`, `specs/10`):**
   - Rust orchestration/telemetry paired with parallel C++/CUDA kernels (`base_neuron.cu`) targeting **NVIDIA Jetson Orin Nano** is well suited for low-latency embodied control.
6. **Continuous Embodied PoC Framing (`chats with AI/gemini-chat-1795960871164.md`):**
   - Evaluating continual edge adaptation against a frozen RL baseline under sudden physical perturbations (lighting change, extra payload, disabled joint) tests the exact capability where online SNNs can outperform offline-trained ANNs.

---

## 3. Remake / Throw Out (What Is Totally Wrong)

These design choices and implementation defects actively break biological realism, credit assignment, or numerical stability. **They must be replaced or removed:**

1. **Unconstrained "Isolate, Do Not Delete" Manifest Policy (`specs/01_project_manifest.md:12`):**
   - Accumulating biological organelles/variables without coupling each variable to a verified mathematical role in inference, plasticity, or stability creates dead weight (`leak_coeff`, `vesicles_pool`, `ref_coord_x/y`, `ticks_below_threshold`).
   - **Remake Rule:** Every biological state variable MUST participate in a mathematically verified causal equation and justify its existence via ablation.
2. **Dopamine Coupled to Fast Synaptic Transmission (`cuda/base_neuron.cu:497-503`, `modes.rs:1680-1692`):**
   - Multiplying `neurotransmitter_buffer * env.dopamine_multiplier` mixes neuromodulation with fast AMPA/GABA signaling. Under MNIST punishment (`dopamine_multiplier = -0.1`), **every excitatory synapse in the network turns strongly inhibitory (`-100 mV`)**; at `0.0`, the network goes deaf.
   - **Remake:** Completely decouple fast Glutamate/GABA transmission from dopamine. Dopamine modulates **plasticity (Third Factor)**, not synaptic current polarity.
3. **Analog Non-Spiking Photoreceptors Fed into Spike-Based STDP (`base_neuron.cu:317-326,387-433`, `graph.rs:462-495`):**
   - Photoreceptors operate purely in analog `[-65, -40] mV` with `activation_threshold ≈ 0.0`, so `last_spike_tick == 0` and `spike_trace == 0.0` permanently. Bit 6 (`is_photoreceptor`) is never set in `NetworkGraph::connect()`, and `apply_sdr_tuning()` targets `layer_id == 4` (the photoreceptors in MNIST), dragging their threshold down until black pixels fire uncontrollably.
   - **Remake:** Add a spiking **Retinal Ganglion Layer** using ON/OFF-center Difference-of-Gaussians (DoG) filtering + Intensity-to-Latency (or Poisson) spike encoding (Mozafari et al. 2019, [arXiv:1804.00227v3](https://arxiv.org/pdf/1804.00227v3)) so `Retina -> Cortex` transmits valid spikes and executes true STDP.
4. **Instantaneous Two-Factor STDP Without Eligibility Traces (`base_neuron.cu:407-455`):**
   - Multiplying instantaneous STDP directly by current `dopamine_multiplier` cannot assign credit across multi-hop latencies or delayed action outcomes, causes constant Hebbian drift at `dopamine = 1.0`, and suffers from a **5× repeated LTD firing bug** (`:433`).
   - **Remake:** Implement **Three-Factor STDP** with decaying synaptic eligibility traces $e_{ij}(t)$ ($\tau_e \sim 200\text{–}1000\text{ ms}$) in `Synapse` (`ticks_below_threshold` 4B slot) and one-shot pre-spike LTD delivery (Korcsak-Gorzo et al. 2025, [arXiv:2511.21674v1](https://arxiv.org/pdf/2511.21674v1)).
5. **Ad-Hoc Band-Aids & Broken Core Physics (Bugs B1–B5, B9–B15):**
   - **Throw out:** MNIST stochastic babbling voltage jolts (`modes.rs:1564-1610`), nursery ATP/LR overrides (`modes.rs:133-146`), magical Phoenix resurrection (`base_neuron.cu:118-126`), per-tick `±0.05/±0.01` homeostatic weight clobbering (`base_neuron.cu:458-462`), and post-STDP double classifier WTA (`graph.rs:405`, `modes.rs:1649`).
   - **Fix underlying physics:**
     - Proximal NMDA sign bug `(v - V_rest) * NMDA_SPIKE_GAIN` instead of negative `v * 5.0 = -225 mV` (`base_neuron.cu:234`).
     - Restore true somatic membrane leak (`VOLTAGE_DECAY_RATE`) and zero-mean thermal noise (`[-1, +1]`, removing `+0.25` upward bias at `:88`).
     - Enforce Dale's law strictly via `flags & 0x10` (`weight >= 0` for all live synapses; `< 0` reserved strictly for tombstones) and exclude tombstones from `apply_synaptic_scaling()` (`graph.rs:275`).
     - Replace the 25–125-tick neurotransmitter buffer bleed (`base_neuron.cu:398,503`) with one-shot impulse delivery.
     - Decay dendritic `local_trace` every tick (`:230,413`) and remove manual `local_trace = 255` hacks from unit tests.
     - Fix `global_oxygen_level = 100.0` in `src/main.rs:68-69` (normalize to `[0.0, 1.0]`) and recalibrate `ATP_RECOVERY_RATE` (`37.5/tick` currently prevents starvation).
     - Move `metabolic_wear` and `vesicles_pool` updates out of the non-spiking `else` branch (`base_neuron.cu:356-369`).
6. **Isolated Per-Neuron Astrocytes + Spike-Only ATP Accounting (`base_neuron.cu:744-756`):**
   - Independent per-neuron ATP top-ups cannot stabilize recurrent STDP dynamics (Virkar et al. 2016, [arXiv:1605.03090v1](https://arxiv.org/pdf/1605.03090v1): setting inter-glia diffusion $D_G = 0$ causes runaway instability $\lambda \to 2$), and charging ATP mainly on somatic spikes ignores the **80% synaptic metabolic cost** (36% static weight maintenance + 44% synaptic transmission; Tonielli et al. 2026).
   - **Remake:** Implement a **3D diffusive Astrocyte lattice** ($D_G, D_S$) + **4-term physical ATP power budget** + **AMPK/mTOR ATP-gating of late-phase LTP** (Öner & Denktaş 2025).
7. **Multiplicative Signed `dynamic_threshold` & Dead `internal_phase` (`base_neuron.cu:130,329,505`):**
   - Multiplying signed `activation_threshold` by `(1 - 0.5*(1 - energy_ratio))` **lowers** positive thresholds (e.g., `+20 mV -> +10 mV` on MNIST outputs at `modes.rs:1450`) during starvation; WTA votes on static thresholds instead of dynamic ones. Meanwhile `internal_phase` increments identically for all live neurons (`phase_diff == 0` forever).
   - **Remake:** Use strictly additive `V_th_dyn = V_th_base + dV_homeo + beta_ATP * (1 - ATP/ATP_max)` everywhere (including WTA voting), and replace `internal_phase` locking with either heterogeneous band frequencies or emergent PV-interneuron gamma balance.
8. **CPU/CUDA Split-Brain Parity & Raw Rust `Vec` GPU Pointers (`graph.rs:385`, `base_neuron.cu:533-695`):**
   - Fix CUDA `pack_wta` positive voltage shift, 10-bit vs. 20-bit tick mask mismatch, duplicate `launch_microglia_service`, and Unified Memory allocation (`cudaMallocManaged` backing buffer instead of standard Rust heap `Vec`). Enforce exact CPU↔CUDA parity.

---

## 4. Missing Pillars Required for Human-Like On-the-Fly Learning

To bridge the gap between a biological physics simulator and a human-like continual learner, add these eight missing mechanisms (all fitting inside the existing 256 B `BaseNeuron` / 28 B `Synapse` footprint per [stdp_atp_snn_implementation_research.md](../docs/research/stdp_atp_snn_implementation_research.md)):

| # | Missing Mechanism | Why Humans Need It | Concrete Implementation in `neuromorphic-engine` |
|---|---|---|---|
| **M1** | **Fast/Slow Memory Separation (Synaptic Caching)** | Rapid 1–5 shot adaptation without overwriting stable long-term skills or burning ATP on noisy random walks. | Split weight into $w = w_{\text{pers}} + w_{\text{trans}}$ (`synaptic_cache` in `Synapse`, van Rossum 2023, [arXiv:2304.02594v1](https://arxiv.org/pdf/2304.02594v1)). Fast STDP writes to $w_{\text{trans}}$; consolidate to $w_{\text{pers}}$ only when $\|w_{\text{trans}}\| \ge \theta_{\text{cons}}$ AND $\text{ATP}_j > \text{ATP}_{\text{AMPK}}$. |
| **M2** | **Inhibitory STDP (iSTDP) & Local Branch E/I Balance** | Prevents runaway seizures in recurrent E/I loops and computes dendritic prediction errors locally. | Add anti-Hebbian/homeostatic iSTDP on `is_inhib` synapses targeting `ema_firing_rate` $f^*$ (Massey 2026 Eq. 3) + branch-local GABA trace `local_inh_trace` gating excitatory LTP/LTD (Mikulasch 2022 Fig. 2). |
| **M3** | **Reward Prediction Error (TD Critic) & Surprise/Novelty Gate** | Humans learn from *unexpected* outcomes (RPE = $r - \hat{r}$) and open plasticity when surprised (ACh/NE), not at fixed constant rates. | Replace raw reward/punishment dopamine with TD prediction error $\delta_{\text{DA}} = r(t) + \gamma V(t) - V(t-1)$ + Mozafari adaptive scaling ($\phi_r = N_{\text{miss}}/N, \phi_p = N_{\text{hit}}/N$) + novelty/surprise gate from column burst rate. |
| **M4** | **Closed-Loop Sensorimotor Efference Copy** | Enables self-supervised learning on a robotic arm without external labels by predicting sensory consequences of motor commands. | Route motor/action efference copies onto distal basal (`4..11`) and apical (`12..15`) compartments; compute mismatch error at soma/basal balance during movement (Hawkins 2021; Mikulasch 2022). |
| **M5** | **Short-Term Synaptic Plasticity (STP: Tsodyks–Markram)** | Provides sub-second working memory ($100\text{ ms}–2\text{ s}$) for velocity, sequences, and temporal context. | Track fast presynaptic facilitation/depression state ($u, x$) per neuron/synapse so burst timing and dynamic motion trajectories are naturally encoded. |
| **M6** | **Multi-Layer Local Credit Assignment Without Backprop** | Deep sensory-to-motor hierarchies cannot learn effectively if intermediate layers stay blind to task diagnostics. | Pair unsupervised STDP + $k$-WTA in early sensory layers with R-STDP / event-driven `e-prop+` broadcast feedback ($B_{jk} E_k^t$, Korcsak-Gorzo 2025) or apical error microcircuits (Sacramento 2018) in higher layers, using two-timescale learning rates. |
| **M7** | **Energy-Budget Metaplasticity & Anti-Forgetting** | Protects consolidated memories during new learning by making high-importance synapses stiffer and more reliable. | Track synaptic energy budget $E_{ij}$ (Malkin 2026 Eqs. 20, 29): plasticity updates $E_{ij}^{5/2} \propto \|\Delta w\|^2/w_0$, raising release reliability $p(E_{ij})$ and scaling down plastic susceptibility $\eta_{ij} \propto 1/(1 + \alpha E_{ij})$. Pair with 10–20% NREM sleep consolidation (Massey 2026; Tonielli 2026). |
| **M8** | **Quantitative On-the-Fly Evaluation & Anti-Cheat Suite** | Prevents false positives from hidden shortcuts (manual traces, teacher current injection, external SVMs, or trial resets). | Enforced by Sections 5–6 of this specification. |

---

## 5. Seven-Axis Quantitative Evaluation Rubric (0–100 Score)

Every release candidate targeting human-like online learning MUST be scored against these seven quantitative axes:

| Axis | Weight | Core Benchmarks & Exact Formulas | Pass Threshold (Minimum Viable) |
|---|---:|---|---|
| **1. Biophysical & Metabolic Fidelity** | **15 pts** | Single-neuron F-I curve (logarithmic saturation); somatic leak returns `-60 mV -> -70 mV`; Inverted-U STDP sweep across hypo/normo/hyper-ATP; AMPK freeze on starvation. | All Tier-0 crucible assertions pass with **zero** manual state overrides in tests; inverted-U peak occurs in normometabolic band. |
| **2. Autonomous Stability & E/I Criticality** | **15 pts** | 100k-tick free-running recurrent E/I simulation initialized at $\lambda^0 \in \{0.5, 1.0, 1.5\}$; measure branching parameter $\lambda$ and population rate $\bar{\nu}$. | $\lambda \in [0.90, 1.10]$ without seizure or extinction; asynchronous firing $\bar{\nu} \in [3, 20]\text{ Hz}$; ablation $D_G = 0$ reproduces instability. |
| **3. Online Few-Shot Acquisition** | **20 pts** | Streaming MNIST (DoG latency spikes, **zero** external classifier, **zero** teacher current injection). Measure full-stream accuracy and **20%-data accuracy** (few-shot efficiency). | $\ge 85\%$ dense / $\ge 92\%$ columnar MNIST accuracy; achieves $\ge 85\%$ of final accuracy within first 20% of training samples. |
| **4. Continual Learning & Retention** | **15 pts** | **Split-MNIST** sequential tasks: train Task A (digits 0–4), then Task B (digits 5–9) continuously **without** replaying raw Task A images; measure Task A retention after Task B. | Task A accuracy drop $\le 15\text{ pp}$ (and $\ge 2\times$ better retention than no-sleep / no-metaplasticity ablation). |
| **5. On-the-Fly Perturbation Adaptation** | **15 pts** | Live mid-stream perturbation with **no network reset**: (a) invert image contrast or rotate $45^\circ$, (b) lesion 10% of hidden/sensor neurons, or (c) simulated robotic-arm payload +50% / joint offset. | Recovers $\ge 80\%$ of pre-perturbation task performance within $\le 2\text{ min}$ wall-clock ($\le 10^5$ ticks) via live R-STDP + ATP adaptation. |
| **6. Metabolic & Spike Efficiency** | **10 pts** | Compare awake post-sleep vs. pre-sleep 4-term ATP power (Tonielli Eq. 1) and active spike sparsity per tick. | $\ge 15\%$ post-sleep ATP power reduction and $\ge 15\%$ firing-rate reduction at equal or higher accuracy; active firing fraction $\le 10\%$ per tick. |
| **7. Edge Real-Time Execution & Parity** | **10 pts** | Throughput (TPS) on Jetson Orin Nano (10k neurons / 1M synapses) and CPU vs. CUDA golden-state equivalence over 1,000 ticks. | $\ge 1{,}000\text{ TPS}$ on Jetson Orin Nano; CPU vs. CUDA state max delta $\le 10^{-4}$; `size_of` struct layout tests pass (`256 B` / `28 B`). |

### Target Maturity Bands
- **0–39 pts:** Broken Physics / Offline Prototype (Current baseline: ~12/100)
- **40–64 pts:** Valid Biophysical STDP Simulator (Phase A + B complete)
- **65–84 pts:** True Online Continual Neuromorphic Learner (Phase C + D complete — ready for robotic PoC)
- **85–100 pts:** Human-Like Embodied Edge Learner (Phase E validated on Jetson Orin Nano)

---

## 6. Mandatory Anti-Cheat Rules & Verification Tiers

To guarantee that learning is genuine and emergent rather than engineered by test scaffolding, the following shortcuts are **strictly prohibited** across all benchmarks in Tiers 1–3:

1. **NO Manual Trace/State Injection:** Tests must never assign `local_trace = 255`, `spike_trace = 1.0`, or `energy_atp = 100.0` mid-run to force STDP (`tests/unit_stdp_tests.rs` hacks must be retired in Phase A).
2. **NO Stochastic Babbling Voltage Jolts:** Remove forced output-layer depolarization (`modes.rs:1564-1610`). Spontaneous exploration must emerge from zero-mean thermal noise, intrinsic pacemakers, and dynamic threshold lowering when silent.
3. **NO Teacher-Forcing Current on Output Neurons During Evaluation:** Classifiers must learn strictly from global/broadcast neuromodulatory third factors (DA/RPE), never direct per-label external current injection.
4. **NO External Classifiers (SVM / Logistic Regression / MLP Readout):** Decisions must be read directly from spiking/membrane activity of the network's own output neurons.
5. **NO Trial-Boundary State Resets in Continual/Perturbation Benchmarks:** Split-MNIST and live perturbation recovery must run as a single unbroken stream (only natural inter-stimulus silent/inhibitory gaps and autonomous sleep cycles are permitted).
6. **NO Non-Physical Environment Constants:** `global_oxygen_level` and `global_glucose_level` must remain strictly within `[0.0, 1.0]`.

### Promotion Gate Pipeline

```
[Tier 0: Crucible Unit & Parity]  ──(100% pass, zero hacks)──▶  [Tier 1: Online MNIST & Split-MNIST]
                                                                            │
                                                         (Acc >= 85%, Retention drop <= 15 pp)
                                                                            ▼
[Tier 3: Dual Robotic-Arm PoC]    ◀──(Recovery <= 2 min, >= 1k TPS)──  [Tier 2: Live Perturbation & Sleep]
```

- **Tier 0 (Crucible & Parity):** Single-neuron physics, ATP starvation/inverted-U, diffusive astrocyte criticality, dopamine STDP scaling, CPU↔CUDA parity.
- **Tier 1 (Online Acquisition & Retention):** Continuous streaming MNIST + Split-MNIST (tasks 0–4 $\to$ 5–9) with ablation proof against `STDP-OFF` and `Sleep-OFF`.
- **Tier 2 (Live Perturbation & Edge Scaling):** Mid-stream contrast inversion / 10% neuron ablation + 10k-neuron / 1M-synapse Jetson Orin Nano benchmark.
- **Tier 3 (Embodied Closed-Loop PoC):** Real-time dual robotic-arm grasp adaptation under lighting, weight, and joint-fault perturbations against a frozen RL baseline.

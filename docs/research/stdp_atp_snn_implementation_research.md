# Deep Research & Architectural Blueprint: Achieving True STDP/ATP Learning in `neuromorphic-engine`

> **Date:** 2026-11-29  
> **Scope:** Cross-synthesis of the author's design chats (`chats with AI/gemini-chat-*.md`), forensic audit of `neuromorphic-engine` (`cuda/`, `src/`, `specs/`, `tests/`), and primary scientific literature retrieved via `literature-search-arxiv` (8 full-text arXiv papers + supporting arXiv corpus).  
> **Ultimate Objective:** Implement genuine, stable, energy-governed **Spike-Timing-Dependent Plasticity (STDP / R-STDP) + ATP Metabolic Learning** on the author's Multi-Compartment Metabolic Neuron (**MMN**) architecture, scaling cleanly from macOS CPU tests to **NVIDIA Jetson Orin Nano** (CUDA) for continual edge learning (MNIST benchmark $\to$ dual robotic-arm Proof of Concept).

---

## 1. Executive Summary

Your chats and codebase converge on a compelling, scientifically differentiated thesis: **instead of simulating flat point-neurons trained by offline backpropagation, build a GPU-aligned "microcomputer neuron" (MMN) combining active multi-compartment dendrites (HTM / Thousand Brains), cellular ATP bioenergetics, glial homeostasis (astrocytes & microglia), sleep consolidation, and local dopamine-modulated STDP.**

Two key conclusions emerge from our forensic code audit and primary arXiv literature review:

1. **Why true STDP/ATP learning cannot emerge in the current codebase:** Sixteen verified implementation bugs—several silent because unit tests manually override state—currently break physics and learning simultaneously. Most critically:
   - Proximal NMDA spikes multiply **negative** branch voltage (`-45 mV * 5.0 = -225 mV`), violently hyperpolarizing the soma (`cuda/base_neuron.cu:234`).
   - All inhibitory synapses are created with negative weights (`modes.rs:1427`) and immediately **skipped as tombstoned/soft-deleted** (`base_neuron.cu:709,982,1002`), then resurrected as `+0.01` excitatory weights by `apply_synaptic_scaling` (`graph.rs:275`).
   - Photoreceptors never spike (`last_spike_tick == 0`) and never set bit 6 (`is_photoreceptor`), so **the entire Retina $\to$ Hidden layer has strictly zero STDP** (`base_neuron.cu:387,411,433`).
   - Dendritic `local_trace` starts at `0`, never decays, and is only set on NMDA spikes—making STDP strictly `0` without NMDA spikes (`base_neuron.cu:230,413`).
   - `dopamine_multiplier` multiplies **synaptic transmission** (`base_neuron.cu:497`); negative punishment (`-0.1`) turns every excitatory synapse strongly inhibitory.
   - ATP cannot deplete (`ATP_RECOVERY_RATE = 37.5` rebounds ATP to `98.4%` inside the 2-tick refractory period, and `main.rs:68-69` sets `oxygen = 100.0` instead of `1.0`), ATP is **uncoupled from STDP**, and the multiplicative hunger threshold formula has a **sign inversion** on positive thresholds (`modes.rs:1450`).
2. **Primary arXiv literature (2014–2026) strongly validates your core intuition—and supplies the exact missing equations:**
   - **ATP-Gated Metaboplasticity** (Öner & Denktaş, [arXiv:2512.21659v1](https://arxiv.org/pdf/2512.21659v1); Tonielli et al., [arXiv:2601.17523v1](https://arxiv.org/pdf/2601.17523v1); van Rossum, [arXiv:2304.02594v1](https://arxiv.org/pdf/2304.02594v1)): Bioenergetics forms an **inverted-U manifold**—hypometabolism freezes LTP (via K-ATP hyperpolarization + AMPK/mTOR inhibition of late-phase LTP), while unconstrained hypermetabolism triggers seizure-like hypersynchrony and weight saturation. Biophysical accounting shows **36% of neuronal ATP pays for static synaptic weight maintenance** ($\propto \sum w$), giving a principled physical foundation for sleep downscaling and microglia pruning.
   - **Diffusive Astrocyte Networks Stabilize STDP** (Virkar et al., [arXiv:1605.03090v1](https://arxiv.org/pdf/1605.03090v1)): Coupling STDP synapses to a **spatially diffusive glial/astrocyte network** self-organizes network dynamics to exact criticality ($\lambda \approx 1$) while preserving learned memories; turning off inter-astrocyte diffusion causes runaway instability.
   - **Energy Budgets Govern Synaptic Reliability** (Malkin, O'Donnell & Houghton, [arXiv:2602.15787v1](https://arxiv.org/pdf/2602.15787v1)): Synaptic transmission precision obeys a strict energy law ($\mu^2/\sigma^2 \propto E^5$), and plasticity updates synaptic energy budgets ($\Delta E^{5/2} \propto |\Delta \mu|^2 / \mu_0$)—replacing ad-hoc reliability heuristics with Bayesian energy allocation.
   - **Dendritic Predictive Coding + Local Branch Plasticity** (Mikulasch et al., [arXiv:2205.05303v1](https://arxiv.org/pdf/2205.05303v1); Sacramento et al., [arXiv:1810.11393v1](https://arxiv.org/pdf/1810.11393v1); Echeveste & Gros, [arXiv:1410.0557v1](https://arxiv.org/pdf/1410.0557v1)): Basal E/I balance computes local prediction errors and apical top-down compartments compare predictions against backpropagating spikes, using local branch voltage/$\text{Ca}^{2+}$ to gate branch-specific STDP.
   - **True Three-Factor R-STDP & Event-Driven Eligibility Traces** (Mozafari et al., [arXiv:1804.00227v3](https://arxiv.org/pdf/1804.00227v3); Korcsak-Gorzo et al., [arXiv:2511.21674v1](https://arxiv.org/pdf/2511.21674v1); Bellec et al., [arXiv:1901.09049v2](https://arxiv.org/pdf/1901.09049v2)): Combining unsupervised STDP in early layers (fed by ON/OFF DoG latency spikes) with R-STDP + adaptive reward/punishment homeostasis ($\phi_r, \phi_p$) achieves **97.2% MNIST accuracy with 20% of the data and no external classifier**; event-driven eligibility propagation (`e-prop+`) solves delayed dopamine credit assignment in continuous, unreset networks scaling to 2M neurons.
   - **Sleep–Wake Consolidation for Recurrent STDP** (Massey et al., [arXiv:2601.08447v1](https://arxiv.org/pdf/2601.08447v1); Tonielli et al., [arXiv:2601.17523v1](https://arxiv.org/pdf/2601.17523v1)): A 10–20% sleep duty cycle with order-preserving power-law decay and/or biophysical NREM slow oscillations (high SFA, reduced inhibition, depression-biased inter-layer STDP) prevents recurrent STDP collapse (43.2% $\to$ 94.9%), boosts few-shot categorization (+9.9 pp), and reduces post-sleep ATP consumption by **18%**.

Crucially, **every single upgrade in the MMN v2.0 blueprint below fits inside your existing struct sizes with ZERO extra bytes** (`BaseNeuron` = 256 B with 55 B free padding; `Synapse` = 28 B with 6 B unused fields).

---

## 2. Synthesis of the Author's Design Vision (Chats + Specs)

Across the three Gemini chat exports (`chats with AI/gemini-chat-1795960871164.md`, `gemini-chat-1795961361187.md`, `gemini-chat-1795961289925.md`) and `specs/01`–`15`, the design evolved through five coherent layers:

| Layer | Design Intent (Chats & Specs) | Current Repo Artifact |
|---|---|---|
| **1. Biophysical Single Neuron** | Organelle-grounded LIF+: resting `-70 mV`, threshold `-55 mV`, spike `+40 mV`, absolute + relative refractory, $\text{Na}^+/\text{K}^+$ pump ATP cost, mitochondria ($\text{O}_2$/glucose $\to$ ATP), $\text{Ca}^{2+}$ excitotoxicity (`die_gracefully` + Phoenix resurrection), Gaussian heterogeneity. | `specs/02_neuron_spec.md`, `specs/04_electrics_and_chemistry_spec.md`, `specs/07_network_and_limits.md`, `specs/11_heterogeneity_and_validation.md` |
| **2. Monolith Microchip Neuron (MMN v1.1)** | GPU-aligned cache-friendly "microcomputer" cell with: (i) multi-compartment dendritic NMDA AND-gates (`branches[16]`), (ii) ATP-gated dynamic firing threshold, (iii) internal oscillator phase clock (`internal_phase`), and (iv) branch-targeted Precise STDP (`local_trace`). | `specs/14_spec_mmnv1.md`, `cuda/base_neuron.h` |
| **3. Active Dendrites & HTM / Thousand Brains** | Inspired by Hawkins & Ahmad (2016) and Clay et al. (2024): proximal feedforward branches (`0..3`) drive spikes; distal basal/apical branches (`4..15`) induce a **Predictive State** (`FLAG_IS_PREDICTIVE`) that wins minicolumn WTA, suppresses redundant neighbors, and triggers surprise bursting on unpredicted inputs. | `gemini-chat-1795961361187.md`, `docs/02_solution_architecture.md`, `graph.rs:299-365` |
| **4. Ecosystem & Structural Plasticity** | `EnvironmentRegulator` translating GPU tick latency into hypoxia/starvation (`specs/15_environment_regulator.md`); Astrocytes supplying ATP & clearing glutamate; Microglia pruning weak/idle synapses; Neurogenesis growing spatially proximate synapses; Sleep cycles flushing `metabolic_wear`. | `specs/12_structural_plasticity.md`, `specs/15_environment_regulator.md`, `src/network/graph.rs` |
| **5. Target Application (PoC)** | Real-time continual edge learning on **NVIDIA Jetson Orin Nano** (Rust + CUDA Unified Memory): first validate genuine autonomous learning on MNIST, then run a live dual robotic-arm duel vs. a frozen RL baseline under sudden environmental perturbations (lighting shift, added payload, disabled joint). | `gemini-chat-1795960871164.md`, `src/runner/modes.rs` |

---

## 3. Forensic Audit of Current `neuromorphic-engine` Blockers

Every finding below was verified directly against the current repository source files.

### A. Catastrophic Physics & Sign Bugs

| ID | Blocker | Primary Source Citation | Exact Mechanism & Impact |
|---|---|---|---|
| **B1** | **NMDA spike hyperpolarizes soma by up to `-250 mV`** | `cuda/base_neuron.cu:229-236,1091`, `base_neuron.h:67` | `nmda_threshold = -50.0 mV`. When proximal branch `i <= 3` crosses `-50 mV` (e.g., `v = -45 mV`), `soma_impact = v * NMDA_SPIKE_GAIN` computes `-45 * 5.0 = -225 mV` instead of `(v - (-70.0)) * gain`. Because soma voltage has no leak or lower clamp, any proximal NMDA spike permanently silences the neuron. |
| **B2** | **Zero somatic membrane leak + positively biased thermal noise** | `cuda/base_neuron.h:50,87,94,149,234`, `base_neuron.cu:82-89,1055` | `VOLTAGE_DECAY_RATE (0.1f)`, `LOW_ATP_LEAK_MULTIPLIER`, `VOLTAGE_DRIFT_RATE`, and `BaseNeuron.leak_coeff` are **never used** in `.cu`. Meanwhile `get_thermal_noise` maps to `[-1.0, +1.5) * noise_scale` (mean `+0.25 * noise_scale` mV/tick). Without somatic leak, every neuron drifts monotonically into noise-driven firing. |
| **B3** | **Inhibitory synapses treated as tombstones & resurrected as excitatory** | `modes.rs:256-257,363-364,1426-1427`, `base_neuron.cu:513-519,709,982,1002`, `graph.rs:257-278` | Graph generators create inhibitory synapses with negative weights (`-base_weight`), but all synapse kernels (`:709, :982, :1002`) treat `s->weight < 0.0f` as **soft-deleted tombstones** and skip them. Every 100 ticks, `apply_synaptic_scaling()` (`graph.rs:275`) clamps `new_weight.max(0.01)`, turning both dead tombstones (`-1.0`) and inhibitory synapses into live `+0.01` weights. |
| **B4** | **Single spike bleeds neurotransmitter for 25–125 consecutive ticks** | `base_neuron.h:125`, `base_neuron.cu:398,465-470,497-503` | A single spike adds `BULK_NEUROTRANSMITTER_RELEASE = 25.0f`, but delivery subtracts only `effective_signal / dopa = weight / dopa`. For `weight = 1.0, dopa = 5.0`, one presynaptic spike keeps injecting `+40 mV/tick` for **125 consecutive ticks**! |

### B. STDP, Dendritic Trace & Sensory Encoding Blockers

| ID | Blocker | Primary Source Citation | Exact Mechanism & Impact |
|---|---|---|---|
| **B5** | **Dendritic `local_trace` never decays & zeros all non-NMDA STDP** | `base_neuron.cu:229-230,413,436,1092`, `unit_stdp_tests.rs:86,126,140-183,239,721-755` | `local_trace` initializes to `0`, is only set to `255` on NMDA spike, and **never decays**. Without an NMDA spike (which triggers B1!), `branch_activity = 0.0` and STDP is identically zero. Five unit tests hack `branches[0].local_trace = 255` manually; `test_stdp_dopamine_scaling` (`:140-183`) passes vacuously with `delta_1 == 0.0` and `delta_5 == 0.0`. |
| **B6** | **Photoreceptors blinded (bit 6 unset) & permanently excluded from STDP** | `base_neuron.cu:317-326,380,387-395,411,433,1036`, `graph.rs:462-495`, `ffi.rs:91`, `modes.rs:1345` | `NetworkGraph::connect()` never sets bit 6 (`is_photoreceptor = 0x40`). Because photoreceptors are non-spiking (`threshold ≈ 0`, voltage in `[-65, -40]`), `last_spike_tick == 0` and `spike_trace == 0` forever—so Retina $\to$ Processing synapses neither transmit (after tick 0) nor undergo STDP. Worse, `apply_sdr_tuning()` targets `layer_id == 4` (photoreceptors in MNIST!) and drags their threshold down to `-65 mV`, causing **black background pixels** (`-40 mV`) to spike continuously after ~8,000 ticks. |
| **B7** | **Dopamine corrupts transmission; punishment inverts all synapses** | `base_neuron.cu:497-503,733-737`, `modes.rs:1680-1692` | `available_chemical = buffer * dopa` couples dopamine directly to glutamatergic signaling. Under MNIST punishment (`dopa = -0.1`), `available_chemical = -2.5 < weight`, injecting **`-100 mV` across every excitatory synapse** (inverting excitation into massive inhibition). At `dopa = 0`, the entire brain goes deaf. |
| **B8** | **No eligibility trace + 5× repeated LTD bug + unused STDP windows** | `base_neuron.h:117-128`, `base_neuron.cu:407-455` | Instantaneous dopamine multiplication cannot bridge multi-hop or reward-delayed credit assignment. LTD (`:433`) fires on every tick where `current_tick - src_last_spike <= delay + 2` (up to 5× per single presynaptic spike). `STDP_TAU_PLUS/MINUS` (`20 ms`) are unused; actual `STDP_DECAY = 0.99f` yields $\tau \approx 100\text{ ms}$ and freezes whenever `process_spike` is skipped. |

### C. ATP & Metabolic Coupling Blockers

| ID | Blocker | Primary Source Citation | Exact Mechanism & Impact |
|---|---|---|---|
| **B9** | **ATP starvation is mathematically impossible** | `base_neuron.h:40-41,49`, `base_neuron.cu:133-141`, `src/main.rs:68-69` | After a `-25` ATP spike cost (`100 -> 75`), `ATP_RECOVERY_RATE = 37.5` restores `+18.75` ATP on tick 1 (`75 -> 93.75`) and reaches `98.44%` within the 2-tick refractory period. Worse, `main.rs:68-69` sets `global_oxygen_level = 100.0` (spec is `0.0..1.0`), clamping ATP to `max_atp` every tick in MNIST. |
| **B10** | **ATP has zero coupling to synaptic plasticity** | `base_neuron.cu:407-455,472-477` | Neither LTP nor LTD checks `energy_ATP`, pays a metabolic consolidation cost, or modulates plasticity amplitude/window. |
| **B11** | **`dynamic_threshold` sign inversion on positive thresholds** | `base_neuron.cu:328-329,586`, `modes.rs:1450`, `graph.rs:416,485` | `activation_threshold * (1 - 0.5*(1 - energy_ratio))` raises negative thresholds (`-52 -> -26 mV`) when hungry, but **lowers** positive thresholds (`+20 -> +10 mV`, e.g., MNIST outputs at `:1450`), causing runaway firing during starvation. WTA votes on static threshold, desyncing WTA from spiking. |
| **B12** | **Inverted `if/else` for wear/vesicles + dead `internal_phase`** | `base_neuron.cu:130,331-369,505-508,1072`, `base_neuron.h:78` | `metabolic_wear`, `vesicles_pool -= 1`, and nociceptor sensitization are in the **non-spiking `else` branch** (`:356-369`), with `AGING_WEAR_INC = 0.0f` (sleep never triggers). `internal_phase` starts at `0` and increments `+1 mod 256` identically for all live neurons, so `phase_diff == 0` permanently. |

### D. Structural, Pipeline & CPU/CUDA Parity Blockers

| ID | Blocker | Primary Source Citation | Exact Mechanism & Impact |
|---|---|---|---|
| **B13** | **Double Classifier WTA + Column-0 collision** | `graph.rs:309-364,403-460`, `modes.rs:1441-1451,1640,1649` | `apply_classifier_wta` runs inside `graph.tick()` **and** again at `modes.rs:1649`, applying `-100 mV` and `spike_trace *= 0.01`, biased toward index 0 (`break`), *after* STDP already ran. Meanwhile all 10 outputs default to `column_id=0, minicolumn_id=0`, colliding with 20 processing neurons in cortical WTA. |
| **B14** | **CUDA WTA uncompilable & inverted vs. Rust CPU** | `base_neuron.cu:533-542,586-695,772-779,848-861,1128-1133`, `graph.rs:285-398` | CUDA `pack_wta` omits positive voltage shift (negative floats outrank positive floats); tick mask mismatches (`% 1048576` vs `% 1024`) with a `uint32_t*` $\to$ `uint16_t*` type error (`:632`); `launch_microglia_service` is double-defined (`:772, :848`) calling nonexistent kernels; bursting polarity and inhibition flags diverge from CPU; `graph.rs:385` passes standard Rust heap `Vec` pointers directly to CUDA. |
| **B15** | **`spikes_in_last_window` homeostatic drift overwhelms STDP** | `base_neuron.cu:349,458-462,755,968-970`, `modes.rs:1486-1854` | MNIST never calls Astrocyte service; `spikes_in_last_window` accumulates for 1,000 ticks (overflowing `u8` at 256) and applies `-0.05/tick` or `+0.01/tick` per synapse on every tick—orders of magnitude larger than STDP updates (`~0.0005`). |
| **B16** | **Branch index & topology wiring mismatches** | `graph.rs:114,749-763,859-904`, `modes.rs:1464,1474` | `grow_dendritic_tree` populates only branches `0..8` with random types ignoring the `0..3` proximal vs `4..15` distal split; MNIST feedforward synapses (`0..12`) land 2/3 on distal predictive branches; `snapshot_synapses` masks 3 bits (`0x07`) instead of 4 (`0x0F`); `voxel_grid` is stale after coordinate updates. |

---

## 4. Primary arXiv Literature Synthesis

All claims and equations below are drawn directly from full-text primary arXiv papers retrieved via the `literature-search-arxiv` skill.

### Pillar 1: True ATP-Coupled Metaboplasticity & Synaptic Caching

1. **Inverted-U Bioenergetics & Intrinsic Excitability Coupling** — Öner & Denktaş (2025), *Metaboplasticity: The Reciprocal Regulation of Neuronal Activity and Cellular Energetics* ([arXiv:2512.21659v1](https://arxiv.org/pdf/2512.21659v1), §§1.1–1.2, 2.1–2.3, 3.2–4.3):
   - Identifies two distinct molecular ATP sensors on neuronal excitability:
     1. **$\text{K}_{\text{ATP}}$ channels (acute protective brake):** High ATP inhibits $\text{K}_{\text{ATP}}$ (closed). Dropping ATP opens $\text{K}_{\text{ATP}}$, hyperpolarizing $V_m$ toward $E_K \approx -80\text{ mV}$ to silence spikes and conserve ATP.
     2. **$\text{Na}^+/\text{K}^+$-ATPase failure (terminal hypoxia):** Severe ATP collapse halts ion pumping, causing gradual depolarization toward $0\text{ mV}$ and excitotoxic death.
   - Identifies **AMPK/mTOR gating of LTP**: Low cellular ATP/ADP activates AMPK, which inhibits mTOR and **suppresses late-phase LTP (L-LTP) protein synthesis**, preventing memory consolidation when energy is scarce.
   - Demonstrates an **"Inverted-U" relationship** in a 5,000-neuron conductance-based LIF (gLIF) microcircuit ($4:1$ E:I ratio, $\tau_m = C_m / g_L = 20\text{ ms}$, pair-based STDP $\tau_\pm = 20\text{ ms}$): hypometabolism flattens the STDP kernel and freezes weights near baseline; hypermetabolism sharpens STDP and collapses sparse coding into seizure-like vertical hypersynchrony; **normometabolism ($\sim 4.75\text{–}5.5\text{ Hz}$)** maximizes representational entropy and structured Hebbian learning without artificial global weight normalizations.

2. **Biophysically Calibrated 4-Term Neuronal ATP Power Budget** — Tonielli, Lupo, Pastorelli et al. (2026), *Unsupervised sleep-like intra- and inter-layer plasticity categorizes and improves energy efficiency in a multilayer spiking network* ([arXiv:2601.17523v1](https://arxiv.org/pdf/2601.17523v1), §4.1, Eqs. 1–5, Table 3):
   - Derives an exact, experimentally calibrated per-neuron metabolic power equation (calibrated to human cortical gray matter: $p_{\text{gray}} = 1.94 \times 10^9\text{ ATP s}^{-1}\text{/neuron}$ at $\bar{\nu} = 4\text{ Hz}$):
     $$p_i(t) = \underbrace{b_0}_{\text{4\% soma baseline}} + \underbrace{b_1 \sum_j w_{j\to i}(t)}_{\text{36\% spine/weight maintenance}} + \underbrace{b_2 \nu_i(t)}_{\text{16\% action potentials}} + \underbrace{b_3 \sum_j \nu_j(t) w_{j\to i}(t)}_{\text{44\% synaptic transmission}}$$
   - **Profound design consequence:** **36% of total neuronal ATP is spent continuously maintaining synaptic weights** ($\sum_j w_{j\to i}$), and **44% is spent on synaptic transmission** ($\sum_j \nu_j w_{j\to i}$), while somatic action potentials account for only **16%**. Your current engine charges ATP almost solely on spikes (`ATP_SPIKE_COST`), omitting the 80% synaptic metabolic load that naturally drives weight sparsification and microglia pruning!

3. **Synaptic Caching & Competitive Sparse Plasticity** — van Rossum (2023), *Competitive plasticity to reduce the energetic costs of learning* ([arXiv:2304.02594v1](https://arxiv.org/pdf/2304.02594v1), pp. 4–12):
   - Models the metabolic cost of plasticity itself: $M_\alpha = \sum_{i,t} |\delta w_i(t)|^\alpha$ ($M_0$ = count of consolidation/tag events; $M_1$ = total accumulated protein-synthesis weight change). Naive all-synapse updates waste $10^3\text{–}10^5\times$ energy in large networks.
   - Proves two biologically grounded energy-saving laws that fit directly onto MMN:
     1. **Synaptic Caching (Early-LTP vs. Late-LTP):** Split effective weight into $w = w_{\text{pers}} + w_{\text{trans}}$. Cheap fast STDP updates accumulate in $w_{\text{trans}}$ (slowly decaying at $\sim 10^{-3}$/sample); only when $|w_{\text{trans}}| \ge \theta_{\text{cons}}$ (and local ATP is sufficient!) is $w_{\text{trans}}$ consolidated into persistent $w_{\text{pers}}$ and reset to 0—eliminating random-walk energy thrashing and DRAM/VRAM write traffic.
     2. **Branch-/Path-Restricted Competitive Plasticity:** Updating only synapses with large candidate updates along active coordinated paths makes learning energy **independent of total network size** without sacrificing final accuracy (Fig. 3d, Fig. 4b).

---

### Pillar 2: Diffusive Glial (Astrocyte) Transport Stabilizes STDP at Criticality

- Virkar, Shew, Restrepo & Ott (2016), *Metabolite transport through glial networks stabilizes the dynamics of learning* ([arXiv:1605.03090v1](https://arxiv.org/pdf/1605.03090v1), §§II–III, Eqs. 2–5, Figs. 2–5):
  - Couples an STDP neural network to a **gap-junction connected glial/astrocyte network** ($U_{ij}$), where each astrocyte $i$ receives capillary supply $C_1$, diffuses resources with neighboring astrocytes ($D_G$) and its local synapses ($D_S$), while presynaptic spikes deplete synaptic resource $R_\eta$ by $C_2$:
    $$w^t_{nm} = \min\!\big(\bar{w},\; R^t_\eta \cdot \hat{w}^t_{nm}\big)$$
    $$R_i^{t+1} = R_i^t + C_1 + D_G \sum_j U_{ij}(R_j^t - R_i^t) + D_S \sum_\eta G_{i\eta}(R_\eta^t - R_i^t)$$
    $$R_\eta^{t+1} = \max\!\Big(0,\; R_\eta^t + D_S\big(R_{i(\eta)}^t - R_\eta^t\big) - C_2 s^t_{m(\eta)}\Big)$$
  - **Three proven theorems/results directly validating your Astrocyte service:**
    1. **Self-organized criticality ($\lambda \approx 1$):** Regardless of whether the network starts subcritical ($\lambda^0 = 0.5$) or epileptic/supercritical ($\lambda^0 = 1.5$), resource-transport feedback converges rapidly to the critical branching state $\lambda \approx 1$ (Fig. 2a), maximizing dynamic range and information capacity.
    2. **Diffusion between astrocytes is strictly required:** Setting $D_G = 0$ (like `neuromorphic-engine`'s current independent per-neuron `astrocyte_neurons_kernel`!) destroys stability and triggers runaway $\lambda \to 2$ (Fig. 3a–b).
    3. **Memory retention without catastrophic drift:** Sequential stimulation ($G_1 \to G_2$) selectively strengthens $G_1 \to G_2$ and weakens $G_2 \to G_1$, and the learned pattern persists permanently after returning to $\lambda \approx 1$ (Fig. 4d), with $<0.3\%$ sensitivity to $\pm 25\%$ parameter perturbations (Fig. 5).

---

### Pillar 3: Energy Budgets Govern Synaptic Precision & Reliability

- Malkin, O'Donnell & Houghton (2026), *Energy budgets govern synaptic precision and its regulation during plasticity* ([arXiv:2602.15787v1](https://arxiv.org/pdf/2602.15787v1), Eqs. 7, 11–20, 25–31, 44):
  - Across five experimental cortical and hippocampal STDP/LTP datasets (Sjöström 2001/2007, Larkman 1992, Hannay 1993), proves synapses operate near a **minimum-energy boundary** governed by presynaptic $\text{Ca}^{2+}$ pumping ($95\%$) + vesicle turnover ($5\%$):
    $$E(n, p) = 0.95\left(\frac{p}{1 - p}\right)^{1/4} + 0.05\,n$$
  - Yields a closed-form **Precision–Energy Power Law**:
    $$\text{SNR} = \frac{\mu^2}{\sigma^2} \propto (E^*)^5, \qquad \frac{p^*}{1 - p^*} \propto (E^*)^4, \qquad n^* \propto E^*$$
  - **Plasticity-Driven Energy Reallocation (Eqs. 25, 29):** Synapses undergoing large plasticity updates receive proportionally larger energy budgets, sharpening their release reliability $p$ and protecting learned memories (Bayesian importance weighting):
    $$\Delta E^{5/2} \approx m\,\frac{|\Delta \mu|^2}{\mu_0} + c, \qquad E_1 = \big(E_0^{5/2} + \Delta E^{5/2}\big)^{2/5}$$
  - **Direct MMN impact:** Replaces your ad-hoc deterministic reliability hack (`base_neuron.cu:481-488`) with an ATP-grounded quantal release probability $p(E_{ij})$ that automatically allocates metabolic reliability to newly learned, high-importance synapses while keeping unimportant synapses cheap and noisy!

---

### Pillar 4: Active Multi-Compartment Dendrites & Local Voltage/$\text{Ca}^{2+}$ STDP

1. **Dendritic Predictive Coding with Spiking Neurons** — Mikulasch, Rudelt, Wibral & Priesemann (2022), *Dendritic predictive coding: A theory of cortical computation with spiking neurons* ([arXiv:2205.05303v1](https://arxiv.org/pdf/2205.05303v1), §§2.2–3.2, Infoboxes 2.1–2.3, Fig. 1–2):
   - Eliminates separate error neurons by computing prediction errors **directly in basal and apical dendritic voltages** of pyramidal neurons:
     - **Basal compartments ($b_{jk}$):** Fast lateral inhibition (PV interneurons) locally cancels predictable bottom-up feedforward inputs: $\tau_b \dot{b}_{jk} = -b_{jk} + D_{kj} r_k^{i-1} - \sum_l W_{jkl} r_l^i$.
     - **Apical compartments ($a_j$):** Top-down feedback predicts somatic activity (read via backpropagating action potential, bAP): $\tau_a \dot{a}_j = -a_j - r_j^i + \sum_l D_{jl}^{i+1} r_l^{i+1}$.
     - **Soma:** Integrates dendritic errors ($u_j = \sum_k b_{jk}/\sigma^2_{i-1} + a_j/\sigma^2_i$) and spikes only when a spike reduces total prediction error—producing an ultra-sparse, energy-minimal spike code.
   - **Branch-Local Inhibitory Gating of STDP (Fig. 2):** Local GABAergic inhibition on a specific dendritic branch suppresses local $\text{Ca}^{2+}$ within $<15\,\mu\text{m}$ and flips excitatory plasticity on that branch from LTP to LTD—meaning your `Compartment` architecture should keep **branch-local E/I balance** and let local branch voltage/$\text{Ca}^{2+}$ modulate branch STDP!
2. **Dendritic Microcircuits for Deep Credit Assignment** — Sacramento, Costa, Bengio & Senn (2018), *Dendritic cortical microcircuits approximate the backpropagation algorithm* ([arXiv:1810.11393v1](https://arxiv.org/pdf/1810.11393v1)): Shows that continuous-time apical prediction errors (mismatch between lateral SST interneurons and top-down feedback) drive local dendritic plasticity approximating backpropagation without separate inference/learning phases.
3. **Two-Trace NMDA + $\text{Ca}^{2+}$ Dendritic STDP** — Echeveste & Gros (2014/2015), *Two-trace model for spike-timing-dependent synaptic plasticity* ([arXiv:1410.0557v1](https://arxiv.org/pdf/1410.0557v1)): Models dendritic spine STDP with two compact interacting exponential traces (activated NMDA fraction + postsynaptic $\text{Ca}^{2+}$), reproducing both pairwise STDP and triplet/rate nonlinearities with minimal state.

---

### Pillar 5: Three-Factor R-STDP & Event-Driven Eligibility Propagation (`e-prop+`)

1. **Pure STDP + R-STDP Achieving 97.2% on MNIST Without Backprop** — Mozafari, Ganjtabesh, Nowzari-Dalini, Thorpe & Masquelier (2019), *Bio-inspired digit recognition using reward-modulated STDP in deep convolutional networks* ([arXiv:1804.00227v3](https://arxiv.org/pdf/1804.00227v3), §§2.2–2.6, 3.1–3.3, 4–5, Tables 1–3):
   - **Input Coding:** Convolve pixels with **ON- and OFF-center Difference-of-Gaussians (DoG)** filters and encode intensity as **spike latency** (brighter/stronger contrast spikes earlier; at most 1 spike/neuron per stimulus wave).
   - **Hierarchical Rule Split:** Train early sensory layers ($S1, S2$) with **unsupervised STDP + $k$-WTA + local spatial inhibition** (extracts common features, prevents overfitting); train the higher associative/decision layer ($S3$) with **Reward-Modulated STDP (R-STDP)** (extracts task-diagnostic features and discards distractors).
   - **Exact R-STDP Rule with Adaptive Homeostasis (Eqs. 1–2, Table 3):**
     $$\delta_{ij} = \begin{cases} \alpha \phi_r a_r^+ + \beta \phi_p a_p^- & \text{if } t_j - t_i \le 0 \\ \alpha \phi_r a_r^- + \beta \phi_p a_p^+ & \text{if } t_j - t_i > 0 \text{ or pre } j \text{ silent} \end{cases}, \qquad \Delta w_{ij} = \delta_{ij}\, w_{ij}(1 - w_{ij})$$
     - **Adaptive reward/punishment scaling:** $\phi_r = N_{\text{miss}}/N$, $\phi_p = N_{\text{hit}}/N$ over recent window $N$. When accuracy is low, rewards dominate and punishments are gentle; as accuracy rises, errors receive sharper correction.
     - **Asymmetric magnitudes (Table 3):** $a_r^+ = +0.004,\; a_r^- = -0.003,\; a_p^- = -0.004,\; a_p^+ = +0.0005$ (8× smaller anti-Hebbian potentiation on punishment to prevent weight explosion!).
     - **Two-timescale stability (§5):** When training multiple R-STDP layers concurrently, the deeper output layer must learn **slower** than the penultimate layer to avoid chasing moving representations.
   - **Data Efficiency (Fig. 3):** Reaches **97.2% MNIST accuracy** with neuron-only decision making (no SVM), and retains nearly full accuracy using only **20% of the training set**, outperforming supervised backprop SNNs in the low-data regime—ideal for real-time edge adaptation.

2. **Event-Driven Three-Factor Eligibility Propagation (`e-prop+`)** — Korcsak-Gorzo, Espinoza Valverde, Stapmanns, van Albada & Diesmann (2025), *Event-driven eligibility propagation in large sparse networks: efficiency shaped by biological realism* ([arXiv:2511.21674v1](https://arxiv.org/pdf/2511.21674v1), §§3.1–3.3, 5.2–5.5, Appendices B–E, Eqs. 13, 28, 32–33, 42–44, 78–81, Alg. 5; extending Bellec et al., [arXiv:1901.09049v2](https://arxiv.org/pdf/1901.09049v2)):
   - **Solves Delayed Dopamine / Feedback Credit Assignment (Eqs. 80–81):** Pairs an arriving delayed third factor $L_j^{t - d^{\text{ls}}}$ (e.g., dopamine or broadcast error) with the time-aligned historical eligibility trace $e_{ji}^{t - d - d^{\text{ls}}}$, proving convergence as Delayed Gradient Descent even with non-zero axonal/neuromodulatory delays.
   - **Locality Proof (§3.3.6, Fig. S7):** Eligibility trace decay time constants do **not** need to match the remote readout neuron's $\tau^{\text{m,out}}$—purely local synaptic time constants work as well or better.
   - **Continuous Unreset Learning + EMA Firing-Rate Homeostasis (Eqs. 42, 44):** Replaces trial-reset batching with continuous streaming dynamics and an $O(1)$ Exponential Moving Average rate regularizer:
     $$f_j^t = \beta f_j^{t-1} + (1 - \beta) z_j^t, \qquad g_{ji}^{\text{reg},t} = c^{\text{reg}}(f_j^t - f^*) \mathcal{G}_\beta(e_{ji}^t)$$
   - **Hybrid GPU/HPC Architecture (Alg. 5, Appendix D–E):** At cortical firing rates ($3\text{–}5\text{ Hz}$) and high fan-in, neurons update time-driven while sparse synapses update **event-driven on postsynaptic-centric (CSC) slabs**, storing a compact postsynaptic ring buffer truncated at `eprop_isi_trace_cutoff` ($\sim 5\tau_e$) so memory stays bounded while scaling to **2 million neurons / 20 billion plastic synapses**.

---

### Pillar 6: Sleep–Wake Homeostatic Consolidation for Recurrent STDP

1. **Order-Preserving Power-Law Sleep Regularization** — Massey, Hubin, Nichele & Sæbø (2026), *Sleep-Based Homeostatic Regularization for Stabilizing STDP in Recurrent SNNs* ([arXiv:2601.08447v1](https://arxiv.org/pdf/2601.08447v1), §§2.2–3, Eqs. 2–5, Table 1–2):
   - In recurrent E/I SNNs with pair-based STDP + inverted inhibitory STDP (iSTDP, Eq. 3) + adaptive thresholds ($\tau_{\text{th}} = 100\text{ ms}$), sign-clamping alone suffers catastrophic weight explosion (**43.2% accuracy**).
   - Periodic offline sleep phases (zero sensory input, Gaussian noise driving spontaneous replay while STDP stays active) apply a strictly local, $O(1)$-per-synapse **order-preserving power-law decay** toward target $w_{\text{tgt}}$:
     $$w_i(t+1) = w_{\text{tgt}} \left(\frac{w_i(t)}{w_{\text{tgt}}}\right)^{\lambda}, \qquad \lambda \approx 0.9997$$
     with early exit once total synaptic weight drops to $\alpha_{\text{base}} \mathcal{W}(0)$ (Eq. 5).
   - **Quantitative Impact:** Jumps geometric classification from **43.20% $\to$ 94.93%** and raises MNIST-family (MNIST/KMNIST/FMNIST/NotMNIST) mean accuracy from **~25% $\to$ ~62%** at an optimal **10%–20% sleep duty cycle** (over-sleeping $>20\%$ degrades accuracy via over-regularization).

2. **Biophysical NREM Slow-Oscillation Sleep with Inter-Layer Plasticity** — Tonielli et al. (2026) ([arXiv:2601.17523v1](https://arxiv.org/pdf/2601.17523v1), §§2.2–2.4, 4.5–4.8, Tables 1–2, A.2–A.5):
   - Instead of only passive decay, switching cortical state parameters from **Wake** (apical amplification, low SFA $b=0.01\text{ pA}$, symmetric STDP $\alpha=1$) to **NREM Sleep** (apical isolation, strong SFA $b=120\text{ pA}, \tau_\omega=400\text{ ms}$, $8\times$ weaker local inhibition, depression-biased multiplicative STDP $\alpha=20$) spontaneously induces delta slow oscillations and nested up-states.
   - **Crucial finding:** Keeping **inter-layer** ($\text{th}\leftrightarrow\text{cx}$) pathways plastic alongside recurrent ($\text{cx}\to\text{cx}$) synapses during NREM simultaneously: (i) prunes over-specialized example weights (`0.67×`), (ii) strengthens shared class-level associations (`1.80×`), (iii) boosts 3-shot MNIST accuracy by **+9.9 pp** ($59.7\% \to 69.6\%$) and forms 3-level semantic hierarchies on CIFAR-10, (iv) cuts awake cortical firing rate by **22%**, and (v) achieves **18% total ATP power savings** (nearly double the 10% savings of intra-layer-only sleep).

---

## 5. Recommended Implementation Architecture: MMN v2.0 (Zero-Byte Growth)

To achieve true STDP/ATP learning **without breaking your GPU cache alignment or bloating VRAM**, every mechanism below maps cleanly into the existing **256-byte `BaseNeuron`** and **28-byte `Synapse`** structs.

### 5.1 Zero-Bloat Memory Layout Upgrade

#### `Synapse` (remains exactly **28 bytes**, 0 bytes added)
Currently (`cuda/base_neuron.h:271-281`), `ticks_below_threshold` (4 B) and `_padding[2]` (2 B) are completely unused. Repurpose them:

```cpp
typedef struct {
    uint32_t source_id;             // 0..4   Presynaptic neuron ID
    uint32_t target_id;             // 4..8   Postsynaptic neuron ID
    float    weight;                // 8..12  Persistent structural weight w_pers (>= 0; < 0 ONLY for tombstone!)
    float    eligibility_trace;     // 12..16 Three-factor STDP eligibility e_ij (decays tau_e ~ 200-500 ms)
    float    synaptic_cache;        // 16..20 Transient E-LTP weight w_trans (van Rossum synaptic caching)
    uint32_t last_activation_tick;  // 20..24 Last spike delivery tick (for microglia & event-driven dt)
    uint16_t energy_budget_q8;      // 24..26 Fixed-point synaptic ATP/energy budget E_ij (Malkin 2026, Q8.8)
    uint8_t  ticks_until_delivery;  // 26..27 Axonal transmission countdown (0 = idle, 1..255 = in-flight)
    uint8_t  flags;                 // 27..28 Bits 0-3: branch_id (0..15), Bit 4: is_inhib, Bit 5: is_myelin, Bit 6: is_plastic, Bit 7: is_input
} Synapse; // 28 bytes exact
```
*(Notice: replacing the leaking `neurotransmitter_buffer` float with instantaneous/exponential postsynaptic conductance in the target `Compartment` eliminates Bug B4 completely while freeing 4 bytes for `synaptic_cache`, AND repurposing unused `ticks_below_threshold` holds `eligibility_trace`!)*

#### `Compartment` (remains exactly **8 bytes**, 0 bytes added)
```cpp
typedef struct {
    uint8_t  branch_type;       // 0=Empty, 1=Proximal/Feedforward (0..3), 2=Basal/Lateral (4..11), 3=Apical/TopDown (12..15)
    uint8_t  refractory_timer;  // Cooldown ticks after local NMDA/Ca2+ spike
    uint16_t voltage;           // Fixed-point compartment potential V_b (-100..+150 mV)
    uint16_t nmda_threshold;    // Fixed-point local nonlinearity threshold (e.g., -50 mV)
    uint8_t  local_trace;       // Decaying dendritic activity/Ca2+ trace (0..255, decays every tick!)
    uint8_t  local_inh_trace;   // Formerly _pad: local GABA inhibition trace (0..255, Mikulasch branch VDP gating)
} Compartment; // 8 bytes exact
```

#### `BaseNeuron` (remains exactly **256 bytes**, `alignas(64)`, 0 bytes added)
Use 20 bytes from existing `_pad_block1[28]` and `_pad_block2[11]`:
- `float adaptation_w;` — Spike-Frequency Adaptation (SFA) current $\omega_i$ (AdEx/ALIF; switches `b` between Wake and NREM Sleep per Tonielli 2026 & Bellec 2020).
- `float ema_firing_rate;` — Continuous EMA rate $f_j^t$ (Korcsak-Gorzo `e-prop+` Eq. 42, replacing overflowing `u8 spikes_in_last_window`).
- `float total_in_weight;` — Cached $\zeta_i = \sum_j w_{j \to i}$ updated on consolidation/pruning (for Tonielli Eq. 1's 36% weight-maintenance ATP cost!).
- `float threshold_offset;` — Additive homeostatic threshold adaptation $\Delta V_{\text{th},i} \ge 0$ (never mutating signed `activation_threshold` multiplicatively!).
- `uint16_t astrocyte_id;` — Index into the **diffusive Astrocyte lattice** (Virkar et al. 2016)!
- `uint8_t phase_freq;` — Intrinsic oscillator stride (default 1, or heterogeneous per band: gamma/theta/alpha so `internal_phase` actually produces functional phase-locking instead of constant `diff = 0`).

---

### 5.2 Exact Corrected Mathematical Model (Per 1 ms Tick)

#### 1. Somatic & Dendritic Physics (Fixes B1, B2, B4, B11, B12)
For each active branch $b \in \{0,\dots,15\}$:
- **Exponential branch leak toward $V_{\text{rest}} = -70\text{ mV}$:**
  $$V_b \leftarrow V_{\text{rest}} + (V_b - V_{\text{rest}}) \cdot e^{-\Delta t / \tau_b}$$
- **Mandatory trace decay every tick (fixes B5):**
  $$\text{local\_trace}_b \leftarrow \lfloor 0.92 \cdot \text{local\_trace}_b \rfloor, \qquad \text{local\_inh\_trace}_b \leftarrow \lfloor 0.85 \cdot \text{local\_inh\_trace}_b \rfloor$$
  Whenever branch depolarization $\Delta V_b = \max(0, V_b - V_{\text{rest}})$ is non-zero, set $\text{local\_trace}_b = \max(\text{local\_trace}_b, \text{clamp}(\Delta V_b / 20.0 \cdot 128))$ so passive suprathreshold inputs still participate in STDP, while an **NMDA spike** ($\Delta V_b > \Delta V_{\text{NMDA}}$, i.e., $V_b > -50\text{ mV}$) boosts $\text{local\_trace}_b \leftarrow 255$ (cooperative dendritic LTP!).
- **Sign-correct NMDA amplification (fixes B1):**
  $$\Delta V_{\text{NMDA}} = \max(0,\; V_b - V_{\text{rest}}) \cdot \text{NMDA\_GAIN}$$
  - **Proximal (`0..3`):** Injects $+\Delta V_{\text{NMDA}}$ into soma.
  - **Basal (`4..11`):** Contextual lateral prediction (HTM / dendritic hPC). Sets `predictive_ticks = 20` and `FLAG_IS_PREDICTIVE` without firing soma alone.
  - **Apical (`12..15`):** Top-down feedback. During **Wake** (Apical Amplification), multiplies proximal gain or adds predictive boost; during **NREM Sleep** (Apical Isolation, Tonielli 2026), apical-to-soma coupling is gated to `0`.

For the soma (conductance-style LIF + SFA + $\text{K}_{\text{ATP}}$ brake):
- **Somatic membrane leak (fixes B2):**
  $$V_i(t+\Delta t) = V_i(t) + \frac{\Delta t}{\tau_m}\Big[-(V_i(t) - V_{\text{rest}}) - g_{\text{KATP}}(\text{ATP}_i)(V_i(t) - E_K) - \omega_i(t)\Big] + \Delta V_{\text{dend},i} + \xi_i(t)$$
  where:
  - **Zero-mean thermal noise:** $\xi_i(t) \sim \text{Uniform}(-1, +1) \cdot \sigma_{\text{noise}}$ (removes `+0.25` bias!).
  - **Biophysical $\text{K}_{\text{ATP}}$ hyperpolarizing conductance** (Öner & Denktaş 2025): $g_{\text{KATP}} = g_{\max}\,\max(0, 1 - \text{ATP}_i / \text{ATP}_{\text{stress}})^2$, pulling $V_i$ toward $E_K = -80\text{ mV}$ as ATP drops!
  - **Terminal $\text{Na}^+/\text{K}^+$-ATPase failure:** Only if $\text{ATP}_i \le 0$ under prolonged hypoxia does leak stop and $V_i$ drift toward $0\text{ mV} \to$ apoptosis.
  - **Spike-Frequency Adaptation (SFA):** $\omega_i \leftarrow \omega_i e^{-\Delta t / \tau_\omega} + b_{\text{state}} \cdot S_i(t)$ (Wake: small $b$; NREM Sleep: large $b$ to induce slow oscillations!).
- **Sign-safe additive dynamic threshold (fixes B11):**
  $$V_{\text{th,dyn},i} = V_{\text{th,base},i} + \Delta V_{\text{homeo},i} + \beta_{\text{ATP}} \cdot \max\!\Big(0,\; 1 - \frac{\text{ATP}_i}{\text{ATP}_{\max}}\Big)$$
  With $\beta_{\text{ATP}} = +15.0\text{ mV}$, low ATP **always raises the firing threshold** regardless of whether $V_{\text{th,base}}$ is negative (`-52 mV`) or positive (`+20 mV`). Both WTA voting and spike generation MUST evaluate the exact same $V_{\text{th,dyn},i}$!

#### 2. True 4-Term ATP Economics + Diffusive Astrocyte Network (Fixes B9, B10)
1. **Calibrated Per-Tick ATP Consumption (Tonielli et al. 2026 Eq. 1):**
   $$\Delta \text{ATP}_{\text{cost},i} = c_0 + c_1 \sum_{j} w_{j \to i} + c_2 S_i(t) + c_3 \sum_{j \text{ fired}} w_{j \to i} + c_{\text{LTP}} \sum_j |\Delta w_{\text{pers},ij}|$$
   - Calibrate baseline constants so resting (`0 Hz`) + synaptic maintenance consumes $\sim 0.05\text{ ATP/tick}$, a spike costs $c_2 = 8.0\text{ ATP}$, synaptic transmission scales with incoming weights ($c_3$), and permanent L-LTP consolidation pays $c_{\text{LTP}}$.
   - **Fix `main.rs:68-69`:** Normalize `global_oxygen_level` and `global_glucose_level` strictly to `[0.0, 1.0]`.
   - Calibrate mitochondrial + astrocytic recovery to $\sim 0.4\text{–}0.8\text{ ATP/tick}$ at `O2 = 1.0, Glucose = 1.0` so sustained firing above $\sim 40\text{–}80\text{ Hz}$ genuinely drains ATP into the $\text{K}_{\text{ATP}}$ / AMPK self-limiting regime (giving realistic 5–20 Hz sparse coding!).
2. **Diffusive Astrocyte Lattice (Virkar et al. 2016 Eqs. 4–5):**
   - Replace the isolated per-neuron `astrocyte_neurons_kernel` with a lightweight **spatial 3D grid of $T$ Astrocyte tiles** (e.g., 1 astrocyte per cortical minicolumn or $4\times 4\times 4$ voxel tile; each astrocyte stores `float atp_pool` and connects to its 6 grid neighbors).
   - Every $K$ ticks (e.g., 10 ms):
     $$R_a \leftarrow R_a + C_1 \cdot O_2 \cdot \text{Glucose} + D_G \sum_{b \in \mathcal{N}(a)} (R_b - R_a) + D_S \sum_{i \in \text{tile}(a)} (\text{ATP}_i - R_a)$$
     $$\text{ATP}_i \leftarrow \text{clamp}\big(\text{ATP}_i + D_S (R_{a(i)} - \text{ATP}_i),\; 0,\; \text{ATP}_{\max}\big)$$
   - **Emergent property:** Overactive hot-spot columns deplete their local astrocyte tile and borrow diffusively from quiet neighbors, naturally stabilizing recurrent STDP at criticality ($\lambda \approx 1$) without artificial global weight normalization!

#### 3. Decoupled Synaptic Transmission + Quantal Energy Reliability (Fixes B3, B4, B7)
- **Strict Dale's Law Encoding (fixes B3):** `weight >= 0.0f` for **all** live synapses (excitatory and inhibitory). `weight < 0.0f` is reserved exclusively for tombstones. Sign is determined solely by `is_inhib = (flags & 0x10) != 0`.
- **Decouple Dopamine from Glutamate Transmission (fixes B7):** Dopamine modulates **plasticity**, NOT raw glutamatergic sign!
- **One-Shot Impulse Delivery (fixes B4):** When presynaptic neuron fires, set `ticks_until_delivery = is_myelinated ? 1 : source->axonal_delay`. On countdown reaching `0`, deliver one discrete synaptic impulse:
  - Effective weight $w_{\text{eff}} = \text{clamp}(w_{\text{pers}} + w_{\text{trans}}, w_{\min}, w_{\max}) \cdot \text{metabolic\_gain}(\text{ATP}_{\text{pre}}, \text{ATP}_{\text{post}})$.
  - **Energy-Budget Release Reliability (Malkin et al. 2026 Eq. 13):** Derive release probability $p(E_{ij}) = \frac{b}{1+b}$ with $b \propto (E_{ij})^4$ (using fast stateless PCG32 roll); high-budget consolidated synapses transmit reliably ($p \to 0.95$), while low-budget unvalidated synapses stay stochastic and cheap ($p \approx 0.3\text{–}0.5$).
  - Deposit $+w_{\text{eff}} \cdot \text{GAIN}$ (or $-w_{\text{eff}} \cdot \text{GAIN}$ if `is_inhib`) into `target->branches[branch_id].voltage`, and if `is_inhib`, also bump `target->branches[branch_id].local_inh_trace`.

#### 4. True Three-Factor Dendritic STDP + ATP-Gated Synaptic Caching (Fixes B5, B8, B10)
Separate learning cleanly into **three biologically grounded stages** that operate in parallel on GPU:

1. **Stage 1 — Local Pair-Based + Branch-Gated Eligibility Trace $e_{ij}$ (Every Spike Event):**
   - Decay presynaptic/postsynaptic traces strictly every tick (even during refractory/inhibition!) with true $\tau_+ = \tau_- = 20\text{ ms}$ ($\alpha_{\text{trace}} = e^{-1/20} \approx 0.9512$).
   - **Excitatory synapses (`!is_inhib`):**
     - On **postsynaptic spike** (`target->last_spike_tick == current_tick`):
       $$e_{ij} \leftarrow e_{ij} + A_+ \cdot x_{\text{pre},i}(t) \cdot \text{branch\_gate}_b(t)$$
     - On **presynaptic spike arrival** (`just_delivered`, fired ONCE, fixing the 5× LTD bug B8!):
       $$e_{ij} \leftarrow e_{ij} - A_- \cdot x_{\text{post},j}(t) \cdot \text{branch\_gate}_b(t)$$
     - **Dendritic + Local-Inhibition Gate (Mikulasch 2022 + MMN):**
       $$\text{branch\_gate}_b = \frac{\text{local\_trace}_b}{255.0} \cdot \Big(1 - \gamma_{\text{inh}} \frac{\text{local\_inh\_trace}_b}{255.0}\Big)$$
       (Local GABA on branch $b$ suppresses or reverses LTP on that branch!)
   - **Inhibitory synapses (`is_inhib`, iSTDP — Massey 2026 Eq. 3 & Vogels et al.):**
     - Apply symmetric/anti-Hebbian iSTDP targeting postsynaptic firing rate $f^*$ (`ema_firing_rate`):
       $$\Delta w_{ij}^{\text{inh}} = \eta_{\text{inh}} \big(x_{\text{post},j} - \rho_0\big) S_{\text{pre},i} + \eta_{\text{inh}} x_{\text{pre},i} S_{\text{post},j}$$
       This maintains **tight local E/I balance** automatically!
   - Decay eligibility trace continuously: $e_{ij}(t+1) = e_{ij}(t) \cdot e^{-\Delta t / \tau_e}$ ($\tau_e \approx 200\text{–}500\text{ ms}$, bridging delayed rewards / distal loops!).

2. **Stage 2 — Three-Factor Neuromodulation $\to$ Cheap Transient Cache $w_{\text{trans}}$ (Mozafari 2019 + e-prop+ 2025):**
   - **Unsupervised sensory layers (L4/early L2/3):** Modulator $M(t) = 1.0$ (pure STDP + lateral k-WTA extracts invariant features).
   - **Associative / Decision / Motor layers (L2/3 $\to$ L5):** Dopamine TD-error / reward modulator $M(t) = \delta_{\text{DA}}(t) \in [-1, +1]$:
     - On reward ($\delta_{\text{DA}} > 0$): scale by adaptive $\phi_r = N_{\text{miss}}/N$ and asymmetric $(a_r^+, a_r^-)$ (Mozafari Eq. 1).
     - On punishment ($\delta_{\text{DA}} < 0$): scale by $\phi_p = N_{\text{hit}}/N$ with strong depression of causal $e_{ij} > 0$ and $8\times$ smaller reversal on $e_{ij} < 0$.
     - On neutral ($\delta_{\text{DA}} = 0$): zero weight drift!
   - Update soft-bounded transient cache:
     $$w_{\text{trans},ij} \leftarrow \gamma_{\text{cache}} w_{\text{trans},ij} + \eta \cdot M(t) \cdot e_{ij}(t) \cdot w_{\text{norm}}(1 - w_{\text{norm}})$$
     where $w_{\text{norm}} = w_{\text{pers},ij} / w_{\max}$.

3. **Stage 3 — ATP-Gated Late-Phase Consolidation (AMPK/mTOR Gate + Malkin Energy Reallocation):**
   - Consolidation from $w_{\text{trans}} \to w_{\text{pers}}$ triggers **only when**:
     1. $|w_{\text{trans},ij}| \ge \theta_{\text{cons}}$ (van Rossum synaptic caching threshold — prevents small noisy random-walk writes!), **AND**
     2. Postsynaptic $\text{ATP}_j > \text{ATP}_{\text{AMPK}}$ (e.g., $> 35\%$ of $\text{ATP}_{\max}$ — Öner & Denktaş AMPK/mTOR bioenergetic gate!).
   - Upon consolidation:
     - $w_{\text{pers},ij} \leftarrow \text{clamp}(w_{\text{pers},ij} + w_{\text{trans},ij},\; w_{\min},\; w_{\max})$
     - Deduct metabolic consolidation cost from $\text{ATP}_j$: $\text{ATP}_j \leftarrow \text{ATP}_j - c_{\text{LTP}} |w_{\text{trans},ij}|$
     - Update synaptic energy budget (Malkin 2026 Eq. 29): $E_{ij}^{5/2} \leftarrow E_{ij}^{5/2} + m \frac{|w_{\text{trans},ij}|^2}{w_{\text{pers},ij} + \epsilon}$ (investing precision into important learned synapses!)
     - Reset $w_{\text{trans},ij} \leftarrow 0$.

#### 5. Biophysical Wake–NREM Sleep–Consolidation Cycle (Massey 2026 + Tonielli 2026)
Trigger sleep automatically when mean `metabolic_wear` exceeds threshold **or** on a **10%–20% duty cycle** (e.g., 100–200 sleep ticks per 1,000 awake ticks, with early-exit when total synaptic conductance $\mathcal{W}(t) \le \alpha_{\text{base}} \mathcal{W}(0)$ and mean ATP $\ge 90\%$):
1. **Sensory disconnection + Apical Isolation:** Zero external inputs; gate apical branches (`12..15`) off.
2. **Slow-Oscillation Mode:** Raise cortical SFA jump $b$ (inducing endogenous delta/up-down states), lower local inhibition gain, inject zero-mean spontaneous noise.
3. **Dual Homeostatic Consolidation (Both Intra- and Inter-Layer!):**
   - Keep STDP active with depression bias ($\alpha_{\text{sleep}} > 1$, slow $\eta_{\text{sleep}}$) so spontaneous replay consolidates shared class/engram structure while weakening over-specific weights.
   - Apply $O(1)$ order-preserving power-law downscaling (Massey Eq. 4): $w_{\text{pers}} \leftarrow w_{\text{tgt}}(w_{\text{pers}} / w_{\text{tgt}})^\lambda$ ($\lambda \approx 0.9997$).
4. **ATP-Driven Microglia Pruning:** Prune synapses whose persistent weight $w_{\text{pers}} < w_{\text{prune}}$ **and** energy budget $E_{ij}$ has decayed due to inactivity—immediately reducing the neuron's 36% weight-maintenance ATP bill (`total_in_weight`)!
5. **Recovery:** Replenish ATP pools, clear `calcium_level` and `metabolic_wear`, re-pack tombstoned synapses and re-sort by `(target_id, source_id)`.

#### 6. Retinal / Sensor Spike Encoding (Fixes B6 — Enables MNIST & Camera PoC)
Replace non-spiking analog photoreceptors with a biologically faithful **Retinal Ganglion Layer**:
- **Pre-filter:** Apply 2–6 **ON-center / OFF-center Difference-of-Gaussians (DoG)** kernels (Mozafari 2019 §2.2) to the 28×28 MNIST image (or camera frame).
- **Spiking output:** Emit spikes via **Intensity-to-Latency coding** (strongest contrast fires at $t = 1\text{ ms}$, weaker later up to $T_{\text{window}} = 50\text{ ms}$, at most 1–3 spikes per window) or **rate-calibrated Poisson spikes** (`0..100 Hz`), setting `last_spike_tick` and `spike_trace = 1.0` properly so `Retina -> Hidden` STDP fires cleanly!
- **Inter-stimulus gap:** Follow each $50\text{–}100\text{ ms}$ stimulus presentation with a $20\text{–}30\text{ ms}$ silent/inhibitory relaxation gap (instead of 500 ms continuous bleed) so temporal spike order is sharp and ATP recovers between samples.

#### 7. High-Performance CUDA / Jetson Orin Nano Execution Strategy
1. **Fix CUDA/Rust Single Source of Truth:**
   - Move `WtaPacked` bit-packing, `Synapse` flags, and physics constants into a shared C header (`cuda/base_neuron.h`) audited by `assert_eq!(size_of::<...>())` tests in `ffi.rs`.
   - Fix `pack_wta` positive shift (`v + 1000.0f`), unify 10-bit tick mask (`% 1024`), remove duplicate `launch_microglia_service`, and fix `graph.rs` Unified Memory allocation (`cudaMallocManaged` backing buffer instead of raw Rust `Vec` heap pointers on Jetson!).
2. **Postsynaptic-Centric (CSC) Event-Driven Synapse Kernel + Warp-Level Aggregation:**
   - Keep synapses sorted by `(target_id, branch_id, source_id)` with a CSR/CSC offset array `target_syn_offsets[N + 1]`.
   - Follow Korcsak-Gorzo et al. (2025, Alg. 5): maintain a **compact active-spike queue** (at 5 Hz cortical firing, only ~0.5% of neurons spike per 1 ms tick!). Only iterate synapses whose presynaptic or postsynaptic neuron spiked (or has pending delivery/consolidation), cutting memory traffic by **>50×** on Jetson Orin Nano.
   - For dense layers (e.g., 1M synapses), use Warp-Level Aggregation (`__shfl_down_sync` segmented sum by `target_id` + `branch_id`) before writing to `branches[branch_id].voltage` to eliminate atomic contention.

---

## 6. Phased Implementation & Validation Roadmap

Do **not** attempt to tune MNIST or the robotic arm until Phases A and B pass hard quantitative assertions.

| Phase | Goal | Concrete Changes | Hard Pass / Fail Gate |
|---|---|---|---|
| **Phase A: Physics & Parity Repair** | Eliminate all 16 verified bugs (B1–B16) so single-neuron and microcircuit physics are mathematically sound. | Fix NMDA `(v - V_rest)*gain` (B1); add somatic leak + zero-mean noise (B2); keep inhibitory weights positive + `is_inhib` flag (B3); one-shot synaptic impulse delivery (B4); decay `local_trace` every tick (B5); decouple dopamine from transmission (B7); fix 5× LTD bug (B8); normalize `O2/Glucose = 1.0` & fix additive `V_th,dyn` (B9, B11); fix inverted wear/vesicles `else` (B12); remove double classifier WTA & column-0 collision (B13); fix CUDA WTA & Unified Memory (B14). | All 30+ tests pass **without** manual `local_trace = 255` hacks; `test_stdp_dopamine_scaling` asserts `delta_1 > 0.001` and `delta_5 ≈ 5 * delta_1`; CPU vs. CUDA golden-state parity within `1e-4`. |
| **Phase B: True ATP/Metaboplasticity & Astrocyte Criticality** | Make ATP a genuine first-class regulator of excitability, precision, and STDP. | Implement 4-term ATP cost (`base + weight_maint + spike + tx + LTP`), $\text{K}_{\text{ATP}}$ hyperpolarization, AMPK LTP gate, synaptic caching (`w_trans -> w_pers`), Malkin energy-budget reliability $p(E_{ij})$, and 3D diffusive Astrocyte grid ($D_G, D_S$). | **Crucible validations:** (1) Inverted-U sweep reproduces hypometabolic freeze vs. normometabolic sparse coding (~5–15 Hz) vs. hypermetabolic seizure; (2) Diffusive astrocyte test stabilizes initial $\lambda^0 \in \{0.5, 1.5\}$ to $\lambda \approx 1.0$, and turning off $D_G=0$ causes divergence (Virkar replication); (3) Starvation halts L-LTP consolidation while conserving survival ATP. |
| **Phase C: Hierarchical STDP + Three-Factor R-STDP on MNIST** | Prove genuine, non-hacked STDP/ATP pattern learning end-to-end. | Replace analog photoreceptors with ON/OFF DoG + latency-spiking retina; wire Layer 1 (unsupervised STDP + k-WTA + iSTDP) $\to$ Layer 2 (associative/output R-STDP with eligibility traces $\tau_e = 250\text{ ms}$, Mozafari $\phi_r/\phi_p$ and asymmetric $a_r^\pm/a_p^\pm$); remove stochastic babbling hacks (`modes.rs:1564-1610`). | **Target milestones:** (1) Unsupervised L1 receptive fields visibly form oriented strokes/digits; (2) Pure STDP + R-STDP (no backprop, no SVM, no teacher current injection) achieves **>85% MNIST** on 2-layer dense MMN and **>92–95%** with local receptive-field/convolutional columnar wiring; (3) Works with only 20% of training data. |
| **Phase D: Sleep–Wake Consolidation & Energy Scaling** | Stabilize long-horizon continual learning and prove metabolic efficiency. | Implement 10–20% NREM sleep duty cycle (SFA jump + apical isolation + depression-biased inter-layer STDP + Massey power-law decay $\lambda=0.9997$ + ATP-driven microglia pruning). | (1) Post-sleep awake firing rate drops $\ge 15\%$ and total ATP power drops $\ge 15\%$ with **maintained or higher** accuracy; (2) Sequential class learning (digits 0–4 then 5–9) shows dramatically reduced catastrophic forgetting vs. no-sleep control; (3) Event-driven CSC CUDA kernel sustains $\ge 1{,}000\text{ TPS}$ on 10k neurons / 1M synapses on Jetson Orin Nano. |
| **Phase E: Robotic Arm Continual-Learning PoC** | Execute the dual-arm Jetson Orin Nano demonstration (`gemini-chat-1795960871164.md`). | Feed event-encoded camera contrast + proprioceptive joint angles into proximal branches, motor efference/goal context into apical/basal branches, and grasp success/failure TD-error into delayed dopamine ($\tau_e = 500\text{–}1000\text{ ms}$); keep live online R-STDP + ATP homeostasis running during lighting/weight/joint perturbations. | Online recovery of grasp success within 1–3 minutes of live physical perturbation where the frozen RL baseline fails. |

---

## 7. Primary Sources & arXiv Papers Used

*This research report was produced using the `literature-search-arxiv` skill and direct inspection of primary arXiv papers and `neuromorphic-engine` source files. Always review the arXiv API Terms of Use (https://info.arxiv.org/help/api/index.html) and verify the individual license of each retrieved paper for any redistribution or derivative restrictions.*

### Full-Text Primary arXiv Papers Analyzed
1. **Öner, E., & Denktaş, C. (2025).** *Metaboplasticity: The Reciprocal Regulation of Neuronal Activity and Cellular Energetics.* arXiv:2512.21659v1 — https://arxiv.org/pdf/2512.21659v1
2. **Malkin, J., O'Donnell, C., & Houghton, C. (2026).** *Energy budgets govern synaptic precision and its regulation during plasticity.* arXiv:2602.15787v1 — https://arxiv.org/pdf/2602.15787v1
3. **Virkar, Y. S., Shew, W. L., Restrepo, J. G., & Ott, E. (2016).** *Metabolite transport through glial networks stabilizes the dynamics of learning.* Phys. Rev. E 94, 042310; arXiv:1605.03090v1 — https://arxiv.org/pdf/1605.03090v1
4. **van Rossum, M. C. W. (2023).** *Competitive plasticity to reduce the energetic costs of learning.* arXiv:2304.02594v1 — https://arxiv.org/pdf/2304.02594v1
5. **Tonielli, L., Lupo, C., Pastorelli, E., De Bonis, G., Simula, F., Lonardo, A., & Paolucci, P. S. (2026).** *Unsupervised sleep-like intra- and inter-layer plasticity categorizes and improves energy efficiency in a multilayer spiking network.* arXiv:2601.17523v1 — https://arxiv.org/pdf/2601.17523v1 (HTML: https://arxiv.org/html/2601.17523v1)
6. **Massey, A., Hubin, A., Nichele, S., & Sæbø, S. (2026).** *Sleep-Based Homeostatic Regularization for Stabilizing Spike-Timing-Dependent Plasticity in Recurrent Spiking Neural Networks.* arXiv:2601.08447v1 — https://arxiv.org/pdf/2601.08447v1 (HTML: https://arxiv.org/html/2601.08447v1)
7. **Mozafari, M., Ganjtabesh, M., Nowzari-Dalini, A., Thorpe, S. J., & Masquelier, T. (2019).** *Bio-inspired digit recognition using reward-modulated spike-timing-dependent plasticity in deep convolutional networks.* Pattern Recognition; arXiv:1804.00227v3 — https://arxiv.org/pdf/1804.00227v3
8. **Mikulasch, F. A., Rudelt, L., Wibral, M., & Priesemann, V. (2022).** *Dendritic predictive coding: A theory of cortical computation with spiking neurons.* arXiv:2205.05303v1 — https://arxiv.org/pdf/2205.05303v1
9. **Korcsak-Gorzo, A., Espinoza Valverde, J. A., Stapmanns, J., Plesser, H. E., Dahmen, D., Bolten, M., van Albada, S. J., & Diesmann, M. (2025).** *Event-driven eligibility propagation in large sparse networks: efficiency shaped by biological realism.* arXiv:2511.21674v1 — https://arxiv.org/pdf/2511.21674v1 (HTML: https://arxiv.org/html/2511.21674v1)

### Additional Supporting arXiv Papers Surveyed via `literature-search-arxiv`
10. **Bellec, G., Scherr, F., Hajek, E., Salaj, D., Legenstein, R., & Maass, W. (2019/2020).** *Biologically inspired alternatives to backpropagation through time for learning in recurrent neural nets (e-prop).* arXiv:1901.09049v2 — https://arxiv.org/pdf/1901.09049v2
11. **Sacramento, J., Costa, R. P., Bengio, Y., & Senn, W. (2018).** *Dendritic cortical microcircuits approximate the backpropagation algorithm.* NeurIPS 2018; arXiv:1810.11393v1 — https://arxiv.org/pdf/1810.11393v1
12. **Echeveste, R., & Gros, C. (2014/2015).** *Two-trace model for spike-timing-dependent synaptic plasticity.* Neural Computation 27(3); arXiv:1410.0557v1 — https://arxiv.org/pdf/1410.0557v1
13. **Aceituno, P. V., Ehsani, M., & Jost, J. (2019).** *Synaptic Time-Dependent Plasticity Leads to Efficient Coding of Predictions.* arXiv:1907.10879v1 — https://arxiv.org/pdf/1907.10879v1
14. **Karbowski, J. (2019).** *Metabolic constraints on synaptic learning and memory.* arXiv:1910.07414v1 — https://arxiv.org/pdf/1910.07414v1
15. **Noori, H. R. (2009).** *ATP Hysteresis in Tripartite Synapses.* arXiv:0906.3678v2 — https://arxiv.org/pdf/0906.3678v2
16. **Barretto-Bittar, J., Levina, A., & Giannakakis, E. (2026).** *Diffusion of Neuromodulators for Temporal Credit Assignment.* arXiv:2603.08949v1 — https://arxiv.org/pdf/2603.08949v1
17. **Capone, C., Lupo, C., Muratore, P., & Paolucci, P. S. (2022).** *Beyond spiking networks: the computational advantages of dendritic amplification and input segregation.* arXiv:2211.02553v1 — https://arxiv.org/pdf/2211.02553v1
18. **Greedy, W., Zhu, H. W., Pemberton, J., Mellor, J., & Costa, R. P. (2022).** *Single-phase deep learning in cortico-cortical networks.* arXiv:2206.11769v2 — https://arxiv.org/pdf/2206.11769v2

### Primary Local Sources Audited
- Chat transcripts: `chats with AI/gemini-chat-1795960871164.md`, `chats with AI/gemini-chat-1795961361187.md`, `chats with AI/gemini-chat-1795961289925.md`
- Engine code & specs: `cuda/base_neuron.h`, `cuda/base_neuron.cu`, `src/engine/ffi.rs`, `src/engine/constants.rs`, `src/engine/environment.rs`, `src/network/graph.rs`, `src/runner/modes.rs`, `src/main.rs`, `src/mnist/mod.rs`, `tests/unit_stdp_tests.rs`, `tests/unit_mnist_tests.rs`, `specs/02_neuron_spec.md`, `specs/04_electrics_and_chemistry_spec.md`, `specs/06_mechanics_and_math.md`, `specs/07_network_and_limits.md`, `specs/11_heterogeneity_and_validation.md`, `specs/12_structural_plasticity.md`, `specs/14_spec_mmnv1.md`, `specs/15_environment_regulator.md`, `docs/02_solution_architecture.md`, `docs/research/research.md`

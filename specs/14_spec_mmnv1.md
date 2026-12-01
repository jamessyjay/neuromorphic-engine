# 🧠 Spec: Monolith Microchip Neuron (MMN v2.0 - Phase 2 ATP Metaboplasticity & Eligibility)

This specification describes the cache-aligned "Microchip Neuron" logic (active dendrites, ATP hunger gating, 4-term physical ATP budget, $\text{K}_{\text{ATP}}$ brake, Malkin energy-budget metaplasticity, branch-local GABA gating, homeostatic iSTDP, 3-factor eligibility with synaptic caching & AMPK/mTOR consolidation, 3D diffusive astrocyte lattice, and TD RPE / Mozafari critic) matching the Phase 2 implementation in `cuda/base_neuron.h`, `cuda/base_neuron.cu`, `src/engine/ffi.rs`, `src/engine/constants.rs`, `src/network/graph.rs`, and `src/engine/environment.rs`.

## 1. Memory Layout

Struct sizes remain strictly fixed and byte-identical across Rust and CUDA (`BaseNeuron` = **256 bytes, `alignas(64)`**; `Compartment` = **8 bytes**; `Synapse` = **28 bytes**).

### 1.1. Branch Structure (`Compartment`, 8 bytes)

| Parameter | Type | Size | Description |
|:---|:---|:---|:---|
| `branch_type` | `u8` | 1 B | `0=Empty`, `1=Basal`, `2=Trunk`, `3=Tuft` |
| `refractory_timer` | `u8` | 1 B | Branch cooldown ticks after an NMDA spike |
| `voltage` | `u16` | 2 B | Fixed-point branch potential (`-100..+555 mV`, shifted `+100 * 100`) |
| `nmda_threshold` | `u16` | 2 B | Fixed-point threshold for NMDA spike (default `-50.0 mV`) |
| `local_trace` | `u8` | 1 B | **Natural STDP:** Decaying dendritic EPSP / NMDA activity trace (`0..255`, `* 0.92`) |
| `local_inh_trace` | `u8` | 1 B | **Branch GABA Gating:** Decaying dendritic GABA trace (`0..255`, `* 0.85`, atomic max) |

### 1.2. Main Structure (`BaseNeuron`, 256 bytes, `alignas(64)`) & `Synapse` (28 bytes)

- `BaseNeuron` (`256 B`, `alignas(64)`):
  - Block 1 (`0..63 B`): `id`, `type_`, `death_reason`, `is_alive`, `internal_phase` (`(phase + max(1, phase_freq)) % 256`), `column_id`, `minicolumn_id`, `layer_id`, `status_flags`, somatic voltages/traces, and Phase 2 fields (`36..52 B`): `adaptation_w: f32` (200 ms SFA), `ema_firing_rate: f32` (500 ms EMA Hz), `total_in_weight: f32` (live incoming weight sum), `threshold_offset: f32` (additive mV offset), `_pad_block1[12]`.
  - Block 2 (`64..127 B`): metabolic state (`energy_atp`, `max_atp`, `leak_coeff`, `calcium_level`, `vesicles_pool`, `refractory_time_left`, `ref_coord_x/y`, `x, y, z`, `dead_ticks`, `metabolic_wear`, `spikes_in_last_window`, `predictive_ticks`, `last_spike_tick`, `axonal_delay`), Phase 2 fields (`113..116 B`): `phase_freq: u8` (default `1`), `astrocyte_id: u16` (4x4x4 tile `0..63`), `_pad_block2[8]`, `active_branches_mask`.
  - Blocks 3–4 (`128..255 B`): **`branches[16]`** (`16 * 8 = 128 B`).
- `Synapse` (`28 B`): `source_id` (`0..4`), `target_id` (`4..8`), `weight >= 0.0` (`8..12`; `< 0.0` strictly denotes a dead tombstone), `neurotransmitter_buffer` (`12..16`), `last_activation_tick` (`16..20`), `eligibility_q12: i16` (`20..22`, Q3.12 scale `4096`), `synaptic_cache_q11: i16` (`22..24`, Q4.11 scale `2048`), `energy_budget_q8: u16` (`24..26`, Q8.8 scale `256`, default `512` = `2.0`), `ticks_until_delivery: u8` (`26`), `flags: u8` (`27`: Bits `0..3` = `branch_id`, Bit `4` = `is_inhibitory`, Bit `5` = `is_myelinated`, Bit `6` = `is_photoreceptor`).

---

## 2. Core Mechanisms (MMN v2.0 Phase 2 Physics)

### 2.1. Multiplexing & Contextual Prediction (`branches[16]`)

- **Proximal (`0..3`):** Feedforward inputs; crossing `nmda_threshold` triggers massive depolarizing NMDA drive:
  $$\Delta V_{\text{NMDA}} = \min\!\left(150.0,\; \max(0.0,\; V_b - V_{\text{rest}}) \cdot \text{NMDA\_SPIKE\_GAIN}\right)$$
- **Distal/Apical (`4..15`):** Contextual prediction inputs; crossing `nmda_threshold` sets `predictive_ticks = 20` and `FLAG_IS_PREDICTIVE` without triggering a large somatic spike.
- **Predictive Boost Cap & Surprise Bursting:** In `process_spike`, predictive somatic priming is capped at $\min(V_{\text{rest}} + \text{PREDICTIVE\_VOLTAGE\_BOOST},\; V_{\text{dyn\_thresh}} - 1.0)$ so context lowers proximal coincidence threshold without firing alone. In minicolumn WTA, if no winner is predictive, lateral inhibition is omitted so suprathreshold cells burst naturally (`!winner_was_predictive`).

### 2.2. 4-Term ATP Budget, $\text{K}_{\text{ATP}}$ Brake, SFA/EMA & Dynamic Threshold (`ATP_RECOVERY_RATE = 0.75`)

- **4-Term Physical ATP Power Budget:**
  1. Basal somatic leak (`BASELINE_LEAK_RATE = 0.015` + hypoxia penalty when `O2 < 0.3`; divided by `5.0` during `tick < 5000` grace).
  2. Incoming synaptic maintenance (`ATP_WEIGHT_MAINT_COEFF = 0.004 * max(0, total_in_weight)`).
  3. Action potential somatic cost (`ATP_SPIKE_COST = 8.0`).
  4. Postsynaptic ion-pump transmission cost (`(|actual_delta_v| / 40.0) * ATP_TX_COST_COEFF (0.6)`), plus protein-synthesis cost `ATP_LLTP_COST_COEFF (2.0) * |w_trans|` on L-LTP consolidation.
- **$\text{K}_{\text{ATP}}$ Hyperpolarizing Brake & SFA:** Applied in `process_spike` (non-photoreceptors) **before** threshold check: when `energy_ATP < ATP_STRESS_THRESHOLD (35.0)`, $g_{\text{KATP}} = G_{\max}(1 - \text{ATP}/35.0)^2$ ($G_{\max} = 0.4$) pulls $V$ toward $E_K = -80.0\text{ mV}$; `adaptation_w` (`tau = 200 ms`, jump `+1.0`, coupling `0.1`) and `ema_firing_rate` (`tau = 500 ms`, Hz) track firing history.
- **Dynamic Threshold (`compute_dynamic_threshold`):**
  $$\text{ratio} = \mathrm{clamp}\!\left(\frac{\text{energy\_ATP}}{\max(1.0, \text{max\_atp})},\; 0.01,\; 1.0\right)$$
  $$V_{\text{threshold\_dynamic}} = V_{\text{activation\_threshold}} + \text{threshold\_offset} + \text{ATP\_HUNGER\_MAX\_OFFSET} \cdot \beta \cdot (1.0 - \text{ratio})$$
  where `ATP_HUNGER_MAX_OFFSET = 50.0 mV` and `ATP_HUNGER_BETA = 0.5`.

### 2.3. The Internal Clock (`phase_freq`)

Each live neuron shifts its clock (`internal_phase = (internal_phase + max(1, phase_freq)) % 256`). During synaptic delivery, circular distance $d \in [0, 128]$ scales effective signal by $1.0 - d/128.0$.

### 2.4. Three-Factor Eligibility, Synaptic Caching, AMPK/mTOR Gate & Malkin Metaplasticity

1. **Presynaptic Trace:** Decays every tick in `prepare` by `STDP_TRACE_DECAY = 0.9512294f` ($\exp(-1/20)$ matching `STDP_TAU_PLUS = 20 ms`), resetting to `1.0` on spike.
2. **Dendritic Trace (`local_trace`) & Branch GABA Gate (`local_inh_trace`):** `local_trace` decays `* 0.92` (`evaluate_branches`); `local_inh_trace` decays `* 0.85`, bumped via lock-free atomic max on inhibitory delivery, gating excitatory STDP by `max(0, 1 - BRANCH_GABA_GAMMA_INH * local_inh_trace / 255.0)`.
3. **Three-Factor Eligibility (`eligibility_q12`) & Cache (`synaptic_cache_q11`):** Fast-path idle skip when `eligibility_q12 == 0 && synaptic_cache_q11 == 0`. Stage 1 updates dimensionless `e_ij` ($\tau_e = 250\text{ ms}$, decay `0.996008`); Stage 2 transfers neuromodulated `e_ij` into transient cache `w_trans` (`synaptic_cache_q11`, decay `0.999`) scaled by Malkin metaplasticity susceptibility $\eta_{\text{meta}} = 1 / (1 + \alpha_{\text{meta}} \max(0, E_{ij} - E_0))$ ($\alpha_{\text{meta}} = 0.5, E_0 = 2.0$). Effective delivery weight clamps `w_pers + w_trans`.
4. **AMPK/mTOR Consolidation & Malkin Eq. 13 / Eq. 29:** L-LTP flushes `w_trans -> weight` only when `|w_trans| >= 0.00095 && target->energy_ATP > 0.35 * max_atp`, deducting `2.0 * |w_trans|` ATP and reallocating budget via $E_{\text{new}}^{5/2} = E_{\text{old}}^{5/2} + 5.0 \cdot w_{\text{trans}}^2 / (w_{\text{pers}} + 0.1)$. When `syn_energy < 2.0`, Malkin Eq. 13 $p(E_{ij}) = E^4 / (1 + E^4)$ governs probabilistic PCG32 synaptic release.
5. **Homeostatic Inhibitory STDP (iSTDP):** On `is_inhibitory` synapses, Vogels/Massey iSTDP regulates `target->ema_firing_rate` toward `ISTDP_TARGET_RATE_HZ = 10.0 Hz` (`ISTDP_LEARNING_RATE = 0.02`, preserving Dale's Law `weight >= MIN_SYNAPSE_WEIGHT = 0.01`).

### 2.5. 3D Diffusive Astrocyte Lattice & `RewardCritic`

- **`AstrocyteGrid` (`src/network/graph.rs`):** `4x4x4 = 64` spatial tiles indexed by `astrocyte_id` from `(x, y, z) >> 14`. Per-tick `step_astrocyte_diffusion` runs zero-flux Neumann 6-neighbor 3D Laplacian diffusion (`d_g` clamped to `<= 1/6` CFL bound), capillary supply (`supply_rate * O2 * Glucose`), and conservative tile-neuron ATP exchange (`d_s` gated on `O2 >= 0.3 && Glucose >= 0.1`), with `set_astrocyte_diffusion(d_g, d_s)` supporting $D_G = 0$ ablation. `connect()` and `sync_total_in_weights()` track live `total_in_weight` excluding `< 0.0` tombstones.
- **`RewardCritic` (`src/engine/environment.rs`):** Computes TD(0) reward prediction error $\delta_{\text{DA}} = r + \gamma V(t) - V(t-1)$ and Mozafari et al. (2019) sliding-window adaptive scaling $(\phi_r = N_{\text{miss}}/N,\; \phi_p = N_{\text{hit}}/N)$ with `N == 0` guard.

## 3. Gate 2 (Tier 0B Criticality) Verification

Verified via `--eval-tier 0 --eval-out reports/eval_phase2_tier0b.json`:
- **Anti-Cheat Audit:** `PASS (0 violations)`
- **Axis 1 (Biophysical & Metabolic Fidelity):** `15.0/15.0 [PASS]`
- **Axis 2 (Autonomous Stability & E/I Criticality):** `15.0/15.0 [PASS]` (Inverted-U ATP sweep: Hypo `0.00 Hz` / L-LTP frozen `dw = 0.00000` with `cache = 43`, Normo `8.16 Hz` sparse firing / consolidated `dw = 0.03467`, Hyper `52.06 Hz` runaway; 100k-tick criticality: $D_G > 0$ converges from $\lambda^0 = 0.487 \to 0.906$ and $\lambda^0 = 1.905 \to 0.943$ while $D_G = 0$ diverges to `1.285` / `1.363`).

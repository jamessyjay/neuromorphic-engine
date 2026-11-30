# 🧠 Spec: Monolith Microchip Neuron (MMN v1.1 - Repaired Phase 1 Baseline)

This specification describes the cache-aligned "Microchip Neuron" logic (active dendrites, ATP hunger gating, phase resonance, and natural dendritic STDP) matching the Phase 1 implementation in `cuda/base_neuron.h`, `cuda/base_neuron.cu`, and `src/engine/ffi.rs`.

## 1. Memory Layout

Struct sizes remain strictly fixed and byte-identical across Rust and CUDA (`BaseNeuron` = **256 bytes, `alignas(64)`**; `Compartment` = **8 bytes**; `Synapse` = **28 bytes**).

### 1.1. Branch Structure (`Compartment`, 8 bytes)

| Parameter | Type | Size | Description |
|:---|:---|:---|:---|
| `branch_type` | `u8` | 1 B | `0=Empty`, `1=Basal`, `2=Trunk`, `3=Tuft` |
| `refractory_timer` | `u8` | 1 B | Branch cooldown ticks after an NMDA spike |
| `voltage` | `u16` | 2 B | Fixed-point branch potential (`-100..+555 mV`, shifted `+100 * 100`) |
| `nmda_threshold` | `u16` | 2 B | Fixed-point threshold for NMDA spike (default `-50.0 mV`) |
| `local_trace` | `u8` | 1 B | **Natural STDP:** Decaying dendritic EPSP / NMDA activity trace (`0..255`) |
| `_pad` | `u8` | 1 B | Reserved (Phase 2: `local_inh_trace`) |

### 1.2. Main Structure (`BaseNeuron`, 256 bytes, `alignas(64)`) & `Synapse` (28 bytes)

- `BaseNeuron`: `id`, `type_` (`NeuronType`), `is_alive`, `internal_phase` (`(phase + 1) % 256`), `column_id`, `minicolumn_id`, `layer_id`, `status_flags`, somatic voltages/traces, metabolic state (`energy_atp`, `max_atp`, `leak_coeff`, `calcium_level`, `vesicles_pool`, `metabolic_wear`), 3D coords (`x, y, z`), `active_branches_mask`, and **`branches[16]`** (`16 * 8 = 128 B`).
- `Synapse` (`28 B`): `weight >= 0.0` (Dale's Law; `< 0.0` strictly denotes a dead tombstone), `flags`: Bits `0..3` = `branch_id` (`0..15`), Bit `4` = `is_inhibitory`, Bit `5` = `is_myelinated`, Bit `6` = `is_photoreceptor`.

---

## 2. Core Mechanisms (Phase 1 Repaired Physics)

### 2.1. Multiplexing & Contextual Prediction (`branches[16]`)

- **Proximal (`0..3`):** Feedforward inputs; crossing `nmda_threshold` triggers massive depolarizing NMDA drive:
  $$\Delta V_{\text{NMDA}} = \min\!\left(150.0,\; \max(0.0,\; V_b - V_{\text{rest}}) \cdot \text{NMDA\_SPIKE\_GAIN}\right)$$
- **Distal/Apical (`4..15`):** Contextual prediction inputs; crossing `nmda_threshold` sets `predictive_ticks = 20` and `FLAG_IS_PREDICTIVE` without triggering a large somatic spike.
- **Predictive Boost Cap & Surprise Bursting:** In `process_spike`, predictive somatic priming is capped at $\min(V_{\text{rest}} + \text{PREDICTIVE\_VOLTAGE\_BOOST},\; V_{\text{dyn\_thresh}} - 1.0)$ so context lowers proximal coincidence threshold without firing alone. In minicolumn WTA, if no winner is predictive, lateral inhibition is omitted so suprathreshold cells burst naturally (`!winner_was_predictive`).

### 2.2. ATP-Gating & Realistic Recovery (`ATP_RECOVERY_RATE = 1.5`)

Sign-safe additive hunger threshold shared identically across `process_spike`, CPU WTA, and CUDA WTA (`compute_dynamic_threshold`):
$$\text{ratio} = \mathrm{clamp}\!\left(\frac{\text{energy\_ATP}}{\max(1.0, \text{max\_atp})},\; 0.01,\; 1.0\right)$$
$$V_{\text{threshold\_dynamic}} = V_{\text{activation\_threshold}} + \text{ATP\_HUNGER\_MAX\_OFFSET} \cdot \beta \cdot (1.0 - \text{ratio})$$
where `ATP_HUNGER_MAX_OFFSET = 50.0 mV` and `ATP_HUNGER_BETA = 0.5`. Both negative and positive base thresholds rise monotonically under energy deficit. `metabolic_wear` (`AGING_WEAR_INC = 0.0005`), `vesicles_pool`, and nociceptor sensitization update strictly inside the spike-firing branch.

### 2.3. The Internal Clock (Phase Resonance)

Each live neuron shifts its clock (`internal_phase = (internal_phase + 1) % 256`). During synaptic delivery, circular distance $d \in [0, 128]$ scales effective signal by $1.0 - d/128.0$.

### 2.4. Natural Precise STDP & Single-Fire LTD

1. **Presynaptic Trace:** Decays every tick in `prepare` (even while inhibited or refractory) by `STDP_TRACE_DECAY = 0.9512294f` ($\exp(-1/20)$ matching `STDP_TAU_PLUS = 20 ms`), resetting to `1.0` on spike.
2. **Dendritic Trace (`local_trace`):** Decays every tick in `evaluate_branches` by `BRANCH_TRACE_DECAY = 0.92f`; raised naturally up to `128` by sub-NMDA depolarization and excitatory synaptic EPSPs (`atomic_max_local_trace`), and set to `255` on NMDA spikes (zero manual test injection needed).
3. **STDP Application:** Scaled by `target->branches[branch_id].local_trace / 255.0`. Causal LTP runs once on `target->last_spike_tick == current_tick`; acausal LTD is strictly gated on `delivered_this_tick` so each presynaptic spike triggers LTD at most once.

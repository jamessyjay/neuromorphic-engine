# Mechanics and Math Logic (Phase 1 Repaired Physics)

This document describes the mathematical rules implemented in `cuda/base_neuron.cu` and `src/network/graph.rs`. All physics is written natively without external ML framework shortcuts.

## 1. Global Environment (`Environment` Singleton)

A neuron executes inside a shared `Environment` struct (`0.0 <= global_oxygen_level <= 1.0`, `0.0 <= global_glucose_level <= 1.0`, `dopamine_multiplier`, `toxin_levels`, `light_level`, `stdp_learning_rate`, `wakefulness_multiplier`, `thermal_noise_scale`). Physical O2/glucose defaults are `1.0` (`DEFAULT_OXYGEN`, `DEFAULT_GLUCOSE`), enforced by the Tier 0 anti-cheat audit.

## 2. Somatic Membrane Leak & Zero-Mean Noise

- **Subthreshold Membrane Leak:** For non-spiking neurons (excluding `Photoreceptor` and `Pacemaker`), membrane voltage relaxes exponentially toward `resting_voltage` (`-70.0 mV`) from both depolarized and hyperpolarized sides:
  $$V \leftarrow V + (V_{\text{rest}} - V) \cdot \min(0.5,\; \text{VOLTAGE\_DECAY\_RATE} \cdot \max(0.1,\; \text{leak\_coeff}))$$
  and is clamped to `[-100.0, +150.0] mV`.
- **Thermal Noise:** PCG32-lite PRNG maps uniformly with exact zero mean in `[-THERMAL_NOISE_SCALE / 2, +THERMAL_NOISE_SCALE / 2] * thermal_noise_scale`.

## 3. Synaptic Transmission, Dale's Law & Dopamine Decoupling

- **Dale's Law:** Every active synapse stores `weight >= 0.0` (`MIN_SYNAPSE_WEIGHT = 0.01`, `MAX_SYNAPSE_WEIGHT = 50.0`). Polarity (`is_inhibitory`) is stored in `flags & 0x10`; negative weights (`< 0.0`) are reserved exclusively for pruned tombstones and skipped by transmission, STDP, and homeostatic scaling.
- **One-Shot Impulse & Receptor Saturation:** On presynaptic spike, glutamate release loads `neurotransmitter_buffer += BULK_NEUROTRANSMITTER_RELEASE` (`25.0`). Upon axonal delivery, transmitted chemical is capped at `min(neurotransmitter_buffer, weight)` and spike-driven synapses immediately clear `neurotransmitter_buffer = 0.0` (one-shot cleft clearance; photoreceptors use continuous dark-current modulation).
- **Perisomatic GABA_A Inhibition:** Inhibitory synapses hyperpolarize the target dendritic compartment (`-voltage_impact`) and, for proximal perisomatic branches (`branch_id <= 3`), also apply direct somatic shunting `-min(30.0, voltage_impact * BASAL_SOMA_GAIN)`.
- **Dopamine Decoupling:** `dopamine_multiplier` modulates STDP plasticity only—never excitatory or inhibitory synaptic transmission (negative punishment cannot invert AMPA signs).

## 4. Refractory Period & Classifier WTA

- **Absolute Refractory (`2` ticks):** After spiking (`+40.0 mV`), `current_voltage` clamps to `resting_voltage - 10.0` (`-80.0 mV`) while `refractory_time_left > 0`.
- **Classifier WTA:** Selects the highest-voltage spiking neuron in `[output_layer_start, output_layer_end)` (eliminating index-0 tie bias) and runs once per `graph.tick()`.

## 5. STDP Plasticity & Homeostasis

- **Trace Decay:** Presynaptic `spike_trace` decays every tick by `STDP_TRACE_DECAY` ($\approx 0.9512$, `20 ms` time constant) even under inhibition; dendritic `local_trace` decays by `BRANCH_TRACE_DECAY = 0.92` and rises naturally from EPSP delivery and NMDA spikes.
- **Single-Fire Timing:** Causal LTP strengthens synapses on postsynaptic spike ticks (`src_last_spike < target_last_spike`); acausal LTD weakens synapses once on `delivered_this_tick` (`target_last_spike < src_last_spike`).
- **Gentle Homeostasis:** Periodic synaptic penalty (`0.001`) and recovery (`0.0001`), saturating `spikes_in_last_window` (`u8`), and 100-tick Astrocyte service sweeps keep firing bounded without overwhelming STDP.

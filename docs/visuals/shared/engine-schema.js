/* docs/visuals/shared/engine-schema.js
 * Canonical Phase 1 schema & pure physics helpers mirrored directly from:
 * - cuda/base_neuron.h & cuda/base_neuron.cu
 * - src/engine/ffi.rs & src/engine/constants.rs
 * - src/network/graph.rs, src/runner/modes.rs, src/monitor/streamer.rs
 * - visualizer/js/config.js
 * Reusable offline (file://) via window.NeuromorphicSchema or CommonJS require().
 */
(function (root) {
  "use strict";

  var CONSTANTS = {
    NEURON_RESTING_VOLTAGE: -70.0,
    NEURON_THRESHOLD: -55.0,
    PYRAMIDAL_THRESHOLD: -52.0,
    ACTION_POTENTIAL_PEAK: 40.0,
    HYPERPOLARIZATION_OFFSET: 10.0,
    VOLTAGE_MIN_CLAMP: -100.0,
    VOLTAGE_MAX_CLAMP: 150.0,
    VOLTAGE_SHIFT: 100.0,
    VOLTAGE_SCALE: 100.0,
    VOLTAGE_DECAY_RATE: 0.1,
    MIN_LEAK_COEFF: 0.1,
    MAX_SOMATIC_LEAK_RATE: 0.5,
    ABSOLUTE_REFRACTORY_PERIOD: 2.0,
    ATP_RECOVERY_RATE: 1.5,
    ATP_SPIKE_COST: 25.0,
    MAX_ATP: 100.0,
    MIN_ATP_RATIO: 0.01,
    ATP_HUNGER_BETA: 0.5,
    ATP_HUNGER_MAX_OFFSET: 50.0,
    ATP_HUNGER_MAX_RISE: 25.0,
    METABOLIC_SHUTDOWN_ENTER_ATP: 15.0,
    METABOLIC_SHUTDOWN_EXIT_ATP: 40.0,
    RESURRECTION_TICK_DELAY: 1000,
    NETWORK_GRACE_PERIOD_TICKS: 5000,
    CALCIUM_SPIKE_GAIN: 5.0,
    CALCIUM_RECOVERY_RATE: 1.0,
    FATAL_CALCIUM_LEVEL: 1000.0,
    AGING_WEAR_INC: 0.0005,
    MAX_METABOLIC_WEAR: 0.98,
    NUM_BRANCHES: 16,
    PROXIMAL_BRANCH_COUNT: 4,
    PROXIMAL_BRANCH_MAX_ID: 3,
    BRANCH_LEAK_COEFF: 0.9,
    PASSIVE_LEAK_PERCENT: 0.05,
    BASAL_SOMA_GAIN: 0.1,
    TRUNK_MULTIPLIER: 2.0,
    TUFT_MULTIPLIER: 0.5,
    TRUNK_PASSIVE_COST_MULTIPLIER: 0.1,
    NMDA_SPIKE_GAIN: 5.0,
    DEFAULT_NMDA_THRESHOLD: -50.0,
    BRANCH_REFRACTORY_TICKS: 3,
    PREDICTIVE_VOLTAGE_BOOST: 15.0,
    PREDICTIVE_STATE_TICKS: 20,
    PREDICTIVE_THRESHOLD_MARGIN: 1.0,
    BRANCH_TRACE_DECAY: 0.92,
    LOCAL_TRACE_MAX: 255,
    SUB_NMDA_TRACE_MAX: 128.0,
    SUB_NMDA_DEPOL_SPAN: 20.0,
    SUB_NMDA_TRACE_PER_MV: 6.4,
    EPSP_TRACE_MIN: 16.0,
    EPSP_TRACE_SCALE: 3.2,
    MAX_PERISOMATIC_SHUNT_MV: 30.0,
    STDP_TAU_PLUS: 20.0,
    STDP_TAU_MINUS: 20.0,
    STDP_A_PLUS: 0.005,
    STDP_A_MINUS: 0.007,
    STDP_LEARNING_RATE: 3.0,
    STDP_TRACE_DECAY: 0.9512294,
    STDP_LTD_HIGH_WEIGHT_RATIO: 0.9,
    STDP_LTD_DAMP_THRESHOLD: 45.0,
    STDP_LTD_HIGH_WEIGHT_DAMP: 0.2,
    STDP_PUNISH_LTP_BASE: 2.0,
    STDP_PUNISH_LTP_WEIGHT_GAIN: 2.0,
    STDP_PUNISH_LTD_SCALE: 0.1,
    MAX_SYNAPSE_WEIGHT: 50.0,
    MIN_SYNAPSE_WEIGHT: 0.01,
    BULK_NEUROTRANSMITTER_RELEASE: 25.0,
    RECEPTOR_SCALE_CONSTANT: 40.0,
    SYNAPSE_SCALING_HIGH: 25,
    SYNAPSE_SCALING_LOW: 1,
    SYNAPSE_PENALTY: 0.001,
    SYNAPSE_RECOVERY: 0.0001,
    SYNAPSE_RECOVERY_MAX_WEIGHT: 5.0,
    ASTROCYTE_CLEAN_THRESHOLD: 50.0,
    ASTROCYTE_CLEAN_AMOUNT: 10.0,
    ASTROCYTE_ATP_SUPPLY: 10.0,
    PRUNING_THRESHOLD: 0.25,
    PRUNING_MIN_INACTIVE_TICKS: 100,
    PRUNING_INACTIVITY_SATURATION_TICKS: 1000.0,
    MIN_SYNAPSES_PER_NEURON: 3,
    MICROGLIA_INTERVAL: 500,
    NEUROGENESIS_INTERVAL: 500,
    PHASE_CYCLE_PERIOD: 256,
    PHASE_HALF_PERIOD: 128,
    MAX_WTA_COLUMNS: 1000,
    MAX_MINICOLUMNS_PER_COL: 50,
    WTA_INHIBIT_REFRACTORY_TICKS: 5.0,
    MNIST_OUTPUT_COLUMN_ID: 10
  };

  var NEURON_TYPES = [
    {
      id: 0,
      name: "Pyramidal",
      enumName: "TYPE_PYRAMIDAL",
      color: "#00aaff",
      baseRestingMv: -70.0,
      baseThresholdMv: -52.0,
      role: "Primary excitatory cortical projection neuron (L2/3 & L6); drives feedforward NMDA integration and distal HTM predictive voting.",
      idleRule: "Subthreshold leak toward resting_voltage; boosted up to dyn_thresh - 1.0 mV during predictive_ticks.",
      spikeRule: "Excitatory (Dale's Law: weight >= 0); spikes to +40 mV, costs 25 ATP, adds +5 Ca2+, enters 2 ms refractory.",
      branchFocus: "Proximal Basal (0..3) + Distal Contextual (4..11) + Apical Tuft (12..15)",
      benchmarkMix: "L6 (30%) + L2/3 (25%)"
    },
    {
      id: 1,
      name: "Bipolar",
      enumName: "TYPE_BIPOLAR",
      color: "#44ff44",
      baseRestingMv: -70.0,
      baseThresholdMv: -55.0,
      role: "Retinal / early relay excitatory interneuron transferring graded sensory signals between input tiers.",
      idleRule: "Standard subthreshold somatic leak toward resting_voltage; skipped by minicolumn WTA competition.",
      spikeRule: "Excitatory pulse emission at dynamic_threshold; standard 25 ATP cost and +5 Ca2+ gain.",
      branchFocus: "Proximal & Basal relay compartments",
      benchmarkMix: "Retinal / sensory relay pipelines"
    },
    {
      id: 2,
      name: "Interneuron",
      enumName: "TYPE_INTERNEURON",
      color: "#ffaa00",
      baseRestingMv: -65.0,
      baseThresholdMv: -50.0,
      role: "Fast GABAergic inhibitory regulator (L1 & local column) balancing excitation via perisomatic shunting.",
      idleRule: "Higher resting (-65 mV) and threshold (-50 mV); participates in minicolumn WTA competition alongside Pyramidal cells.",
      spikeRule: "Synapses set flags bit 4 (is_inhibitory); hyperpolarizes target branch and directly shunts soma on branches 0..3.",
      branchFocus: "Targets postsynaptic branches 0..3 for fast somatic GABA_A shunting",
      benchmarkMix: "L1 (5% in benchmark; 20% in MNIST column setup)"
    },
    {
      id: 3,
      name: "Pacemaker",
      enumName: "TYPE_PACEMAKER",
      color: "#ff00ff",
      baseRestingMv: -60.0,
      baseThresholdMv: -55.0,
      role: "Autonomous endogenous oscillator driving rhythmic network drive without requiring external input.",
      idleRule: "Exempt from subthreshold somatic leak; adds +3.5 mV/tick (PACEMAKER_DEPOLARIZATION) autonomously.",
      spikeRule: "Fires rhythmically once voltage crosses dynamic_threshold, resetting through refractory hyperpolarization.",
      branchFocus: "Minimal dendritic reliance; intrinsic somatic ramp",
      benchmarkMix: "0.02 proportion in auto-generated topologies"
    },
    {
      id: 4,
      name: "Purkinje",
      enumName: "TYPE_PURKINJE",
      color: "#ff4444",
      baseRestingMv: -65.0,
      baseThresholdMv: -50.0,
      role: "High-fan-in motor/output layer neuron (L5) integrating processed columnar activity.",
      idleRule: "Standard subthreshold leak toward -65 mV; excluded from minicolumn WTA lateral suppression.",
      spikeRule: "Outputs motor/readout spikes at -50 mV base threshold; retains full 16-branch compartment array.",
      branchFocus: "Broad proximal/distal dendritic integration",
      benchmarkMix: "L5 (20%)"
    },
    {
      id: 5,
      name: "Photoreceptor",
      enumName: "TYPE_PHOTORECEPTOR",
      color: "#ff0044",
      baseRestingMv: -65.0,
      baseThresholdMv: 0.0,
      role: "Graded sensory transducer converting pixel intensity [0..1] into tonic glutamate leak without classic spikes.",
      idleRule: "Approaches target = -65 + (1 - input) * 25 at speed 0.2; exempt from standard subthreshold leak.",
      spikeRule: "Does not spike normally (threshold 0 mV); tonic synaptic release (+2.0/tick) above -41 mV dark-current threshold.",
      branchFocus: "Source-only sensory layer (flags bit 6 is_photoreceptor)",
      benchmarkMix: "L4 (20% in benchmark) or 784 pixel inputs in MNIST"
    },
    {
      id: 6,
      name: "Nociceptor",
      enumName: "TYPE_NOCICEPTOR",
      color: "#00ffff",
      baseRestingMv: -70.0,
      baseThresholdMv: -45.0,
      role: "Pain/stress detector exhibiting activity-dependent hyper-sensitization upon repeated noxious firing.",
      idleRule: "High base threshold (-45 mV) filters weak baseline fluctuations; standard somatic leak applies.",
      spikeRule: "Each spike lowers activation_threshold by -2.0 mV (clamped at -60.0 mV floor) for rapid sensitization.",
      branchFocus: "High-threshold somatic / noxious warning trigger",
      benchmarkMix: "Specialized sensorimotor / stress tests"
    }
  ];

  var COMPARTMENT_LAYOUT = {
    sizeBytes: 8,
    fields: [
      { name: "branch_type", offset: 0, size: 1, type: "u8", group: "dend", desc: "0=Empty, 1=Basal, 2=Trunk, 3=Tuft" },
      { name: "refractory_timer", offset: 1, size: 1, type: "u8", group: "dend", desc: "Branch cooldown ticks (3 ticks after NMDA spike)" },
      { name: "voltage", offset: 2, size: 2, type: "u16", group: "phys", desc: "Fixed-point mV: (v + 100) * 100 [-100..+555.35 mV]" },
      { name: "nmda_threshold", offset: 4, size: 2, type: "u16", group: "phys", desc: "Fixed-point NMDA threshold (default -50.0 mV -> 5000)" },
      { name: "local_trace", offset: 6, size: 1, type: "u8", group: "meta", desc: "Dendritic STDP activity trace [0..255], decays *0.92/tick" },
      { name: "_pad", offset: 7, size: 1, type: "u8", group: "pad", desc: "1B padding aligning Compartment to 8B (Phase 2: local_inh_trace)" }
    ]
  };

  var SYNAPSE_LAYOUT = {
    sizeBytes: 28,
    fields: [
      { name: "source_id", offset: 0, size: 4, type: "u32", group: "geom", desc: "Index of presynaptic BaseNeuron" },
      { name: "target_id", offset: 4, size: 4, type: "u32", group: "geom", desc: "Index of postsynaptic BaseNeuron" },
      { name: "weight", offset: 8, size: 4, type: "f32", group: "phys", desc: "Non-negative weight [0.01..50.0] (Dale's Law); <0.0 = tombstone" },
      { name: "neurotransmitter_buffer", offset: 12, size: 4, type: "f32", group: "meta", desc: "Vesicle cleft buffer; cleared one-shot upon delivery" },
      { name: "last_activation_tick", offset: 16, size: 4, type: "u32", group: "meta", desc: "Tick of last chemical delivery (used by microglia inactivity pruning)" },
      { name: "ticks_below_threshold", offset: 20, size: 4, type: "u32", group: "meta", desc: "Low-activity counter tracked for pruning diagnostics" },
      { name: "ticks_until_delivery", offset: 24, size: 1, type: "u8", group: "phys", desc: "Axonal delay countdown (0 if myelinated)" },
      { name: "flags", offset: 25, size: 1, type: "u8", group: "dend", desc: "Bitfield: 0..3 branch_id, 4 inhibitory, 5 myelinated, 6 photoreceptor" },
      { name: "_padding", offset: 26, size: 2, type: "[u8; 2]", group: "pad", desc: "2B alignment padding to 28 bytes" }
    ],
    flagBits: [
      { bit: "0..3", mask: "0x0F", name: "branch_id", desc: "Target dendritic compartment 0..15 (0..3 proximal, 4..11 distal, 12..15 apical)" },
      { bit: "4", mask: "0x10", name: "is_inhibitory", desc: "Dale's Law sign bit: 1 = GABAergic hyperpolarizing / somatic shunt" },
      { bit: "5", mask: "0x20", name: "is_myelinated", desc: "1 = zero axonal conduction delay (MYELINATED_DELIVERY_TICKS = 0)" },
      { bit: "6", mask: "0x40", name: "is_photoreceptor", desc: "1 = tonic graded neurotransmitter release instead of spike burst" },
      { bit: "7", mask: "0x80", name: "reserved", desc: "Unused bit reserved for Phase 2+ synapse metadata" }
    ]
  };

  var BASE_NEURON_LAYOUT = {
    sizeBytes: 256,
    alignBytes: 64,
    cacheLines: [
      {
        label: "Block 1 (0..63)",
        subtitle: "64B | ID & Physics",
        fields: [
          { name: "id", offset: 0, size: 4, type: "u32", group: "geom", desc: "Unique neuron index in contiguous buffer" },
          { name: "type_", offset: 4, size: 1, type: "u8", group: "geom", desc: "NeuronType discriminant (0..6)" },
          { name: "death_reason", offset: 5, size: 1, type: "u8", group: "meta", desc: "0=None, 1=ATP, 2=Calcium, 3=Glucose, 4=MetabolicShutdown" },
          { name: "is_alive", offset: 6, size: 1, type: "u8", group: "meta", desc: "1=Alive, 0=Apoptotic (counts dead_ticks toward Phoenix 1000)" },
          { name: "internal_phase", offset: 7, size: 1, type: "u8", group: "phys", desc: "8-bit circadian/phase clock (phase + 1) % 256 for resonance gating" },
          { name: "column_id", offset: 8, size: 2, type: "u16", group: "geom", desc: "Cortical column index (e.g. 0..9; Col 10 reserved for MNIST outputs)" },
          { name: "minicolumn_id", offset: 10, size: 1, type: "u8", group: "geom", desc: "Minicolumn index inside column (stride 50)" },
          { name: "layer_id", offset: 11, size: 1, type: "u8", group: "geom", desc: "Cortical layer ID (1, 2, 4, 5, 6)" },
          { name: "status_flags", offset: 12, size: 4, type: "u32", group: "phys", desc: "Bit 0: FLAG_IS_INHIBITED (WTA), Bit 1: FLAG_IS_PREDICTIVE" },
          { name: "current_voltage", offset: 16, size: 4, type: "f32", group: "phys", desc: "Somatic membrane potential (mV), clamped [-100, +150]" },
          { name: "activation_threshold", offset: 20, size: 4, type: "f32", group: "phys", desc: "Base firing threshold (e.g. -52 mV Pyramidal, shifted by ATP hunger)" },
          { name: "resting_voltage", offset: 24, size: 4, type: "f32", group: "phys", desc: "Baseline equilibrium potential (typically -70 mV +/- variance)" },
          { name: "spike_trace", offset: 28, size: 4, type: "f32", group: "phys", desc: "Presynaptic STDP exponential trace, decays *0.9512294/tick, 1.0 on spike" },
          { name: "external_input", offset: 32, size: 4, type: "f32", group: "phys", desc: "Normalized sensory drive [0..1] for Photoreceptors" },
          { name: "_pad_block1", offset: 36, size: 28, type: "[u8; 28]", group: "pad", desc: "28B alignment padding ending Cache Line 0 at byte 64" }
        ]
      },
      {
        label: "Block 2 (64..127)",
        subtitle: "64B | Biochem & Coords",
        fields: [
          { name: "energy_atp", offset: 64, size: 4, type: "f32", group: "meta", desc: "Current cellular ATP [0..max_atp]; spike costs 25, recovers +1.5 asymptotic" },
          { name: "max_atp", offset: 68, size: 4, type: "f32", group: "meta", desc: "Individual neuron ATP ceiling (~100 +/- 5 SD)" },
          { name: "leak_coeff", offset: 72, size: 4, type: "f32", group: "phys", desc: "Membrane leak multiplier (~1.0 +/- 0.05 SD)" },
          { name: "calcium_level", offset: 76, size: 4, type: "f32", group: "meta", desc: "Intracellular Ca2+; +5/spike, -1/tick recovery, fatal >= 1000" },
          { name: "vesicles_pool", offset: 80, size: 4, type: "f32", group: "meta", desc: "Available transmitter vesicles (~100 +/- 10); -1 per spike" },
          { name: "refractory_time_left", offset: 84, size: 4, type: "f32", group: "phys", desc: "Remaining refractory ticks (2 ms spike / 5 ms WTA inhibition)" },
          { name: "ref_coord_x", offset: 88, size: 4, type: "f32", group: "geom", desc: "Reference frame coordinate X (Thousand Brains object slot)" },
          { name: "ref_coord_y", offset: 92, size: 4, type: "f32", group: "geom", desc: "Reference frame coordinate Y" },
          { name: "x", offset: 96, size: 2, type: "u16", group: "geom", desc: "Packed 3D X position (0..65535) for spatial hashing & -3/2 law" },
          { name: "y", offset: 98, size: 2, type: "u16", group: "geom", desc: "Packed 3D Y position (0..65535)" },
          { name: "z", offset: 100, size: 2, type: "u16", group: "geom", desc: "Packed 3D Z position (0..65535), encodes cortical layer height" },
          { name: "dead_ticks", offset: 102, size: 2, type: "u16", group: "meta", desc: "Ticks spent dead toward RESURRECTION_TICK_DELAY (1000)" },
          { name: "metabolic_wear", offset: 104, size: 2, type: "u16", group: "meta", desc: "Fixed-point cumulative spike fatigue (+0.0005/spike normalized)" },
          { name: "spikes_in_last_window", offset: 106, size: 1, type: "u8", group: "meta", desc: "Saturating u8 spike count reset every Astrocyte cycle (100 ticks)" },
          { name: "predictive_ticks", offset: 107, size: 1, type: "u8", group: "phys", desc: "Countdown (20 ms) while distal branch priming lowers effective threshold" },
          { name: "last_spike_tick", offset: 108, size: 4, type: "u32", group: "phys", desc: "Tick of most recent soma spike (STDP causal/acausal reference)" },
          { name: "axonal_delay", offset: 112, size: 1, type: "u8", group: "phys", desc: "Unmyelinated conduction delay (mean 2 ticks, min 1 tick)" },
          { name: "_pad_block2", offset: 113, size: 11, type: "[u8; 11]", group: "pad", desc: "11B alignment padding inside Cache Line 1" },
          { name: "active_branches_mask", offset: 124, size: 4, type: "u32", group: "dend", desc: "16-bit mask enabling active compartments in branches[0..15]" }
        ]
      },
      {
        label: "Block 3 (128..191)",
        subtitle: "64B | Branches 0..7",
        fields: [
          { name: "branches[0..3] (Proximal)", offset: 128, size: 32, type: "[Compartment; 4]", group: "dend", desc: "32B: Feedforward compartments; NMDA spike gives 5x(V - V_rest) somatic drive; GABA_A shunts soma" },
          { name: "branches[4..7] (Distal Basal)", offset: 160, size: 32, type: "[Compartment; 4]", group: "dend", desc: "32B: First 4 horizontal/contextual compartments; NMDA sets predictive_ticks=20" }
        ]
      },
      {
        label: "Block 4 (192..255)",
        subtitle: "64B | Branches 8..15",
        fields: [
          { name: "branches[8..11] (Distal Basal)", offset: 192, size: 32, type: "[Compartment; 4]", group: "dend", desc: "32B: Remaining horizontal/long-range contextual compartments" },
          { name: "branches[12..15] (Apical Tuft)", offset: 224, size: 32, type: "[Compartment; 4]", group: "dend", desc: "32B: Top-down L1 feedback compartments (branch_type=3, Tuft gain 0.5)" }
        ]
      }
    ]
  };

  var CORTICAL_LAYERS = [
    { id: 1, name: "L1 - Feedback / Commutation", zMin: 60001, zMax: 65535, benchmarkShare: "5% (Interneuron)", mnistShare: "20% (Interneuron)", role: "Top-down feedback & GABAergic lateral regulation", color: "#ffaa00" },
    { id: 2, name: "L2/3 - Identity / Objects", zMin: 40001, zMax: 60000, benchmarkShare: "25% (Pyramidal)", mnistShare: "30% (Pyramidal)", role: "Horizontal inter-column voting & object recognition", color: "#00aaff" },
    { id: 4, name: "L4 - Sensory Input", zMin: 25001, zMax: 40000, benchmarkShare: "20% (Photoreceptor)", mnistShare: "784 Photoreceptors + L4 pool", role: "Primary thalamocortical / retinal feedforward sensory entry", color: "#ff0044" },
    { id: 5, name: "L5 - Motor / Output", zMin: 10001, zMax: 25000, benchmarkShare: "20% (Purkinje)", mnistShare: "20% Proc + Col 10 Outputs (1784..1793)", role: "Columnar readout & motor/classifier winner output", color: "#ff4444" },
    { id: 6, name: "L6 - Location (Ref Frames)", zMin: 0, zMax: 10000, benchmarkShare: "30% (Pyramidal)", mnistShare: "30% (Pyramidal)", role: "Egocentric/allocentric reference-frame state; direct L6->L5 banned", color: "#38bdf8" }
  ];

  var CONNECTIVITY_RULES = [
    { id: "mini", label: "Minicolumn Vertical Stitch", prob: "p = 0.90", targetBranch: "Proximal 0..3", color: "#00aaff", desc: "Same column & same minicolumn vertical connections target proximal branches 0..3." },
    { id: "vert", label: "Intra-Column Vertical (|dL| in {1,2})", prob: "p = 0.80", targetBranch: "Proximal 0..3", color: "#34d399", desc: "Adjacent-layer vertical columnar connections drive feedforward NMDA integration." },
    { id: "sparse", label: "Intra-Column Sparse", prob: "p = 0.10", targetBranch: "Proximal 0..3", color: "#94a3b8", desc: "Background intra-column recurrence between non-adjacent layers." },
    { id: "horiz", label: "L2/3 Horizontal Voting", prob: "p = 0.05", targetBranch: "Distal 4..11", color: "#a78bfa", desc: "Cross-column L2/3 consensus projections land on distal branches to trigger predictive states." },
    { id: "long", label: "Long-Range Inter-Column", prob: "p = 0.01", targetBranch: "Distal 4..11", color: "#fbbf24", desc: "Ultra-sparse cross-column projections scaled by distance law P(L) ~ L^(-3/2)." },
    { id: "ban", label: "Banned: L6 -> L5 Direct", prob: "p = 0.00", targetBranch: "Banned", color: "#f87171", desc: "Explicitly forbidden cortical shortcut: L6 must route via L4 -> L2/3 before reaching L5." },
    { id: "gaba", label: "Perisomatic GABA_A Shunt", prob: "Inhibitory Bit 4", targetBranch: "Branches 0..3", color: "#ffaa00", desc: "Interneuron synapses on proximal branches 0..3 both hyperpolarize the dendrite and shunt the soma directly." }
  ];

  var TICK_PIPELINE = {
    cpu: [
      { id: "prep", title: "1. Prepare & Dendrites (Rayon Batches)", file: "src/network/graph.rs / cuda/base_neuron.cu", fn: "tick_neuron_prepare_cpu_batch", reads: "energy_atp, calcium_level, branches[0..15], thermal_noise_scale", writes: "spike_trace (*0.9512), internal_phase, energy_atp, local_trace (*0.92), current_voltage, predictive_ticks", note: "Runs across 512-neuron Rayon chunks; clears FLAG_IS_INHIBITED first and decays spike_trace even when refractory." },
      { id: "wta", title: "2. Minicolumn WTA & Surprise Bursting", file: "src/network/graph.rs", fn: "tick (AtomicU64 CAS bulletin)", reads: "current_voltage, compute_dynamic_threshold(n), FLAG_IS_PREDICTIVE", writes: "status_flags |= FLAG_IS_INHIBITED, current_voltage = resting - 10, refractory_time_left = 5", note: "Predictive winners boost priority (+1000) and suppress non-winners; if NO winner is predictive, inhibition is omitted so surprise cells burst naturally." },
      { id: "spike", title: "3. Somatic Spike or Leak (Rayon Batches)", file: "cuda/base_neuron.cu", fn: "tick_neuron_spike_cpu_batch -> process_spike", reads: "current_voltage, compute_dynamic_threshold(n), energy_atp, predictive_ticks", writes: "current_voltage (+40 or leak), last_spike_tick, refractory_time_left (2), spike_trace (1.0), metabolic_wear, vesicles_pool", note: "Applies capped predictive priming (<= dyn_thresh - 1.0), hysteresis shutdown (<15 / >=40 ATP), spike firing or subthreshold somatic leak." },
      { id: "syn", title: "4. Synapses, Delivery & STDP (Rayon Batches)", file: "cuda/base_neuron.cu", fn: "tick_synapses_cpu_batch -> process_synapse", reads: "source.last_spike_tick, target.last_spike_tick, internal_phase, dopamine_multiplier, stdp_learning_rate", writes: "neurotransmitter_buffer (one-shot clear), branches[b].voltage & local_trace, target soma shunt, weight, last_activation_tick", note: "Dale's Law (weight >= 0), dopamine decoupled from vesicle gain, phase resonance gain, single-fire LTD gated by delivered_this_tick." },
      { id: "cls", title: "5. Optional Classifier WTA", file: "src/network/graph.rs", fn: "apply_classifier_wta", reads: "neurons[output_layer_start..output_layer_end]", writes: "Loses -> FLAG_IS_INHIBITED, current_voltage = resting - 10", note: "Selects max-voltage spiking winner without index-0 bias; MNIST Col 10 already runs minicolumn WTA cleanly without double suppression." }
    ],
    gpu: [
      { id: "prep", title: "1. Prep & Warp-Vote Kernel", file: "cuda/base_neuron.cu", fn: "tick_neurons_prep_and_vote_kernel", reads: "BaseNeuron[idx], Environment, minicolumn_winners[MAX_WTA_SLOTS]", writes: "neuron biology, local_trace, packed 64-bit winner CAS per column_id*50 + minicolumn_id", note: "Uses __shfl_down_sync warp reduction before global atomicCAS into bounded minicolumn_winners[MAX_WTA_SLOTS] (50,000)." },
      { id: "wta", title: "2. WTA Apply & Spike Kernel", file: "cuda/base_neuron.cu", fn: "wta_apply_and_spike_kernel -> process_spike", reads: "minicolumn_winners[winner_idx], dynamic_threshold, energy_atp", writes: "WTA inhibition flags/reset, or spike emission / subthreshold leak", note: "Bounds-checked against MAX_WTA_SLOTS; preserves parity with CPU surprise-burst rule (winner_was_predictive)." },
      { id: "syn", title: "3. Parallel Synapse & STDP Kernel", file: "cuda/base_neuron.cu", fn: "tick_synapses_kernel -> process_synapse", reads: "Synapse[idx], __ldg alive flags, source/target neurons", writes: "atomic_add_packed_voltage, atomic_max_local_trace (32-bit word CAS), somatic shunt atomicAdd, weight", note: "Single cudaDeviceSynchronize() barrier at end of launch_tick_neurons." }
    ],
    services: [
      { name: "Astrocyte Service", cadence: "Every 100 ticks (MNIST) / periodic", file: "cuda/base_neuron.cu", fn: "launch_astrocyte_service", desc: "Supplies +10 ATP if ATP < 50 (capped at max_atp), clears excess neurotransmitter_buffer (>50 by 10), resets spikes_in_last_window." },
      { name: "Microglia Service", cadence: "MICROGLIA_INTERVAL = 500 ticks", file: "cuda/base_neuron.cu", fn: "launch_microglia_service", desc: "Tombstones dead endpoints (weight = -1) and probabilistically prunes weak (<0.25) inactive (>100 ticks) synapses keeping >=3 outgoing." },
      { name: "Neurogenesis & Scaling", cadence: "NEUROGENESIS_INTERVAL = 500 ticks", file: "src/network/graph.rs", fn: "run_neurogenesis_service / apply_synaptic_scaling", desc: "3D voxel-grid proximity growth following P(L) ~ L^(-3/2); synaptic scaling skips <0 tombstones." },
      { name: "Environment Regulator", cadence: "Every tick (if dynamic homeostasis)", file: "src/engine/environment.rs", fn: "EnvironmentRegulator::update_and_get", desc: "Modulates oxygen, glucose, and wakefulness dynamically based on tick execution latency vs target budget." }
    ]
  };

  var OBSERVABILITY_WS = {
    endpoint: "ws://127.0.0.1:3030/stream",
    staticVisualizer: "http://127.0.0.1:3030/index.html",
    initialStateSample: {
      type: "InitialState",
      payload: {
        total_neurons: 1794,
        total_synapses: 17811,
        neurons: [
          [0, 14210.0, 22400.0, 32000.0, 5, 0, 4, 0, 0],
          [784, 10842.0, 11215.0, 45200.0, 0, 0, 2, 0, 2],
          [1784, 17768.0, 32768.0, 60000.0, 0, 10, 5, 0, 0]
        ],
        synapses: [
          [784, 1784, 1.42],
          [912, 810, 0.88]
        ]
      }
    },
    tickUpdateSample: {
      type: "TickUpdate",
      payload: {
        tick: 500,
        total_spikes: 148,
        global_oxygen: 1.0,
        global_glucose: 1.0,
        global_dopamine: 1.85,
        neurons: [
          { id: 0, v: 0.0, a: 100.0, f: 0 },
          { id: 784, v: 1.0, a: 74.2, f: 2 },
          { id: 1784, v: 0.0, a: 88.6, f: 0 }
        ],
        synapses: "Optional: resent every WS_SYNAPSE_FORCE_SYNC_INTERVAL (500) ticks",
        synapse_count: 17811,
        retina_frame: [0.0, 0.12, 0.94, 0.88],
        predictions: [0.08, 0.02, 0.14, 0.05, 0.07, 0.49, 0.03, 0.04, 0.06, 0.02]
      }
    },
    incomingSample: {
      UpdateEnvironment: {
        type: "UpdateEnvironment",
        payload: {
          dopamine_multiplier: 2.5,
          stdp_learning_rate: 0.15
        }
      },
      SaveBrain: {
        type: "SaveBrain"
      }
    }
  };

  function computeDynamicThreshold(baseThresh, atp, maxAtp) {
    var safeMax = Math.max(1.0, maxAtp || CONSTANTS.MAX_ATP);
    var ratio = Math.min(1.0, Math.max(CONSTANTS.MIN_ATP_RATIO, atp / safeMax));
    return baseThresh + CONSTANTS.ATP_HUNGER_MAX_RISE * (1.0 - ratio);
  }

  function phaseResonanceGain(srcPhase, tgtPhase) {
    var diff = Math.abs((srcPhase | 0) - (tgtPhase | 0)) % CONSTANTS.PHASE_CYCLE_PERIOD;
    if (diff > CONSTANTS.PHASE_HALF_PERIOD) {
      diff = CONSTANTS.PHASE_CYCLE_PERIOD - diff;
    }
    return {
      diff: diff,
      gain: 1.0 - diff / CONSTANTS.PHASE_HALF_PERIOD
    };
  }

  function simulateNeuronTrace(opts) {
    var ticks = opts.ticks || 60;
    var atp = opts.atp !== undefined ? opts.atp : 100.0;
    var maxAtp = 100.0;
    var baseRest = opts.baseRest !== undefined ? opts.baseRest : -70.0;
    var baseThresh = opts.baseThresh !== undefined ? opts.baseThresh : -52.0;
    var leakCoeff = opts.leakCoeff !== undefined ? opts.leakCoeff : 1.0;
    var epspDrive = opts.epspDrive !== undefined ? opts.epspDrive : 22.0;
    var predictive = !!opts.predictive;
    var vSoma = baseRest;
    var vBranch = baseRest;
    var refracSoma = 0;
    var refracBranch = 0;
    var trace = 0;
    var series = [];

    for (var t = 0; t < ticks; t++) {
      // Inject periodic proximal EPSP pulses at t=6, 18, 20, 34
      var pulse = (t === 6 || t === 18 || t === 20 || t === 34 || t === 35) ? epspDrive : 0.0;
      trace *= CONSTANTS.BRANCH_TRACE_DECAY;
      if (refracBranch > 0) {
        refracBranch -= 1;
        vBranch = CONSTANTS.VOLTAGE_MIN_CLAMP;
      } else {
        vBranch += pulse;
        vBranch = baseRest + (vBranch - baseRest) * CONSTANTS.BRANCH_LEAK_COEFF;
        var passiveLeak = Math.max(0.0, vBranch - baseRest) * CONSTANTS.PASSIVE_LEAK_PERCENT;
        vSoma += passiveLeak;
        vBranch -= passiveLeak;

        if (vBranch > CONSTANTS.DEFAULT_NMDA_THRESHOLD) {
          trace = CONSTANTS.LOCAL_TRACE_MAX;
          var nmdaDrive = Math.min(CONSTANTS.VOLTAGE_MAX_CLAMP, Math.max(0.0, vBranch - baseRest) * CONSTANTS.NMDA_SPIKE_GAIN);
          vSoma += nmdaDrive;
          vBranch = CONSTANTS.VOLTAGE_MIN_CLAMP;
          refracBranch = CONSTANTS.BRANCH_REFRACTORY_TICKS;
        } else {
          var vAbove = Math.max(0.0, vBranch - baseRest);
          var depolTrace = Math.min(CONSTANTS.SUB_NMDA_TRACE_MAX, vAbove * CONSTANTS.SUB_NMDA_TRACE_PER_MV);
          if (depolTrace > trace) trace = depolTrace;
          vSoma += vAbove * CONSTANTS.BASAL_SOMA_GAIN;
        }
      }

      var dynThresh = computeDynamicThreshold(baseThresh, atp, maxAtp);
      var predCap = Math.min(baseRest + CONSTANTS.PREDICTIVE_VOLTAGE_BOOST, dynThresh - CONSTANTS.PREDICTIVE_THRESHOLD_MARGIN);
      var spiked = false;

      if (refracSoma > 0) {
        refracSoma -= 1;
        vSoma = baseRest - CONSTANTS.HYPERPOLARIZATION_OFFSET;
      } else {
        if (predictive && vSoma < predCap) {
          vSoma = predCap;
        }
        if (vSoma > dynThresh && atp >= CONSTANTS.ATP_SPIKE_COST) {
          vSoma = CONSTANTS.ACTION_POTENTIAL_PEAK;
          refracSoma = CONSTANTS.ABSOLUTE_REFRACTORY_PERIOD;
          spiked = true;
        } else {
          var leakRate = Math.min(CONSTANTS.MAX_SOMATIC_LEAK_RATE, CONSTANTS.VOLTAGE_DECAY_RATE * Math.max(CONSTANTS.MIN_LEAK_COEFF, leakCoeff));
          vSoma += (baseRest - vSoma) * leakRate;
          vSoma = Math.max(CONSTANTS.VOLTAGE_MIN_CLAMP, Math.min(CONSTANTS.VOLTAGE_MAX_CLAMP, vSoma));
        }
      }

      series.push({
        t: t,
        vSoma: vSoma,
        vBranch: vBranch,
        dynThresh: dynThresh,
        predCap: predCap,
        localTrace: Math.round(trace),
        spiked: spiked
      });
    }
    return series;
  }

  function computeStdpDelta(dtMs, dopamine, localTrace, weight) {
    var branchActivity = Math.max(0, Math.min(255, localTrace)) / CONSTANTS.LOCAL_TRACE_MAX;
    if (dtMs === 0) return 0.0;
    if (dtMs > 0) {
      // Causal LTP (pre before post): src_trace = exp(-dt/20)
      var srcTrace = Math.exp(-dtMs / CONSTANTS.STDP_TAU_PLUS);
      var ltpMult = 0.1 * CONSTANTS.STDP_LEARNING_RATE * CONSTANTS.STDP_A_PLUS * dopamine;
      if (ltpMult >= 0) {
        var headroom = (CONSTANTS.MAX_SYNAPSE_WEIGHT - weight) / CONSTANTS.MAX_SYNAPSE_WEIGHT;
        return srcTrace * branchActivity * ltpMult * headroom;
      }
      var wf = weight / CONSTANTS.MAX_SYNAPSE_WEIGHT;
      return srcTrace * branchActivity * ltpMult * (CONSTANTS.STDP_PUNISH_LTP_BASE + wf * CONSTANTS.STDP_PUNISH_LTP_WEIGHT_GAIN);
    }
    // Acausal LTD (post before pre, single-fire per delivery): target.spike_trace = exp(-|dt|/20)
    var tgtTrace = Math.exp(dtMs / CONSTANTS.STDP_TAU_MINUS);
    var ltdMult = 0.1 * CONSTANTS.STDP_LEARNING_RATE * CONSTANTS.STDP_A_MINUS * dopamine;
    if (ltdMult >= 0) {
      var wfLtd = weight / CONSTANTS.MAX_SYNAPSE_WEIGHT;
      var scale = weight < CONSTANTS.STDP_LTD_DAMP_THRESHOLD ? 1.0 : CONSTANTS.STDP_LTD_HIGH_WEIGHT_DAMP;
      return -tgtTrace * branchActivity * ltdMult * scale * (1.0 + wfLtd);
    }
    var hr = (CONSTANTS.MAX_SYNAPSE_WEIGHT - weight) / CONSTANTS.MAX_SYNAPSE_WEIGHT;
    return -tgtTrace * branchActivity * ltdMult * hr * CONSTANTS.STDP_PUNISH_LTD_SCALE;
  }

  function renderBiologicalNeuronSvg(typeId) {
    var nt = NEURON_TYPES[typeId] || NEURON_TYPES[0];
    var c = nt.color;
    var body = "";
    var title = nt.name + " Biological Morphology";
    var subtitle = "";

    if (typeId === 0) {
      subtitle = "Triangular soma + apical trunk/tuft + basal skirt + myelinated axon";
      body =
        // Apical tuft
        '<path d="M 130 62 L 130 34 M 130 44 L 104 20 M 130 44 L 156 20 M 130 34 L 118 14 M 130 34 L 142 14 M 104 20 L 92 14 M 156 20 L 168 14" stroke="' + c + '" stroke-width="1.8" fill="none" stroke-linecap="round"/>' +
        // Apical trunk
        '<path d="M 130 96 L 130 62" stroke="' + c + '" stroke-width="3.2" fill="none"/>' +
        // Basal dendrites
        '<path d="M 110 124 L 74 136 M 74 136 L 54 146 M 74 136 L 62 122 M 150 124 L 186 136 M 186 136 L 206 146 M 186 136 L 198 122 M 114 128 L 96 154 M 146 128 L 164 154" stroke="' + c + '" stroke-width="1.6" fill="none" stroke-linecap="round"/>' +
        // Pyramidal soma
        '<polygon points="130,90 106,128 154,128" fill="' + c + '" fill-opacity="0.28" stroke="' + c + '" stroke-width="2.2"/>' +
        '<circle cx="130" cy="115" r="7" fill="' + c + '" fill-opacity="0.75"/>' +
        // Axon + myelin sheaths + nodes of Ranvier + terminals
        '<line x1="130" y1="128" x2="130" y2="196" stroke="' + c + '" stroke-width="1.6"/>' +
        '<rect x="125" y="138" width="10" height="16" rx="4" fill="#38bdf8" fill-opacity="0.45" stroke="#93c5fd" stroke-width="1"/>' +
        '<rect x="125" y="160" width="10" height="16" rx="4" fill="#38bdf8" fill-opacity="0.45" stroke="#93c5fd" stroke-width="1"/>' +
        '<path d="M 130 196 L 114 208 M 130 196 L 146 208 M 130 196 L 130 210" stroke="' + c + '" stroke-width="1.5"/>' +
        // Callouts
        '<text x="176" y="24" fill="#8ea3c2" font-family="monospace" font-size="9">Apical Tuft</text>' +
        '<text x="164" y="80" fill="#8ea3c2" font-family="monospace" font-size="9">Apical Trunk</text>' +
        '<text x="14" y="134" fill="#8ea3c2" font-family="monospace" font-size="9">Basal Dendrites</text>' +
        '<text x="150" y="168" fill="#93c5fd" font-family="monospace" font-size="9">Myelin + Nodes</text>';
    } else if (typeId === 1) {
      subtitle = "Fusiform soma with opposite dendritic & axonal poles";
      body =
        // Top dendritic arbor
        '<path d="M 130 82 L 130 48 M 130 56 L 106 30 M 130 56 L 154 30 M 106 30 L 94 20 M 154 30 L 166 20 M 130 48 L 130 22" stroke="' + c + '" stroke-width="1.9" fill="none" stroke-linecap="round"/>' +
        // Fusiform soma
        '<ellipse cx="130" cy="110" rx="16" ry="28" fill="' + c + '" fill-opacity="0.28" stroke="' + c + '" stroke-width="2.2"/>' +
        '<circle cx="130" cy="110" r="7" fill="' + c + '" fill-opacity="0.75"/>' +
        // Bottom axonal arbor
        '<path d="M 130 138 L 130 182 M 130 182 L 108 202 M 130 182 L 152 202 M 130 182 L 130 206" stroke="' + c + '" stroke-width="1.8" fill="none" stroke-linecap="round"/>' +
        '<circle cx="108" cy="202" r="3" fill="' + c + '"/><circle cx="152" cy="202" r="3" fill="' + c + '"/><circle cx="130" cy="206" r="3" fill="' + c + '"/>' +
        '<text x="164" y="42" fill="#8ea3c2" font-family="monospace" font-size="9">Dendritic Pole</text>' +
        '<text x="154" y="114" fill="#8ea3c2" font-family="monospace" font-size="9">Fusiform Soma</text>' +
        '<text x="162" y="192" fill="#8ea3c2" font-family="monospace" font-size="9">Axon Boutons</text>';
    } else if (typeId === 2) {
      subtitle = "Multipolar basket/stellate soma with dense local GABAergic plexus";
      body =
        // Symmetric dendrites
        '<path d="M 130 108 L 78 64 M 78 64 L 56 54 M 78 64 L 68 82 M 130 108 L 182 64 M 182 64 L 204 54 M 182 64 L 192 82 M 130 108 L 68 122 M 68 122 L 46 132 M 130 108 L 192 122 M 192 122 L 214 132 M 130 108 L 102 168 M 130 108 L 158 168" stroke="' + c + '" stroke-width="1.7" fill="none" stroke-linecap="round"/>' +
        // Local inhibitory axonal plexus (basket arcs)
        '<path d="M 130 124 C 130 164 82 174 72 192 M 130 124 C 130 164 178 174 188 192 M 96 176 Q 130 206 164 176" stroke="#fbbf24" stroke-width="1.3" stroke-dasharray="3,2" fill="none"/>' +
        '<circle cx="72" cy="192" r="3" fill="#fbbf24"/><circle cx="188" cy="192" r="3" fill="#fbbf24"/><circle cx="130" cy="192" r="3" fill="#fbbf24"/>' +
        // Stellate soma
        '<polygon points="130,88 148,100 144,122 116,122 112,100" fill="' + c + '" fill-opacity="0.30" stroke="' + c + '" stroke-width="2.2"/>' +
        '<circle cx="130" cy="108" r="7" fill="' + c + '" fill-opacity="0.8"/>' +
        '<text x="14" y="46" fill="#8ea3c2" font-family="monospace" font-size="9">Stellate Dendrites</text>' +
        '<text x="12" y="206" fill="#fbbf24" font-family="monospace" font-size="9">Perisomatic GABA_A Basket</text>';
    } else if (typeId === 3) {
      subtitle = "Autonomous pacemaker soma with endogenous rhythmic depolarization";
      body =
        '<circle cx="130" cy="100" r="46" fill="none" stroke="' + c + '" stroke-opacity="0.25" stroke-width="1.4" stroke-dasharray="4,3"/>' +
        '<circle cx="130" cy="100" r="34" fill="none" stroke="' + c + '" stroke-opacity="0.45" stroke-width="1.4" stroke-dasharray="4,3"/>' +
        '<path d="M 130 78 L 118 46 M 130 78 L 144 46 M 108 100 L 76 96 M 152 100 L 184 96" stroke="' + c + '" stroke-width="1.6" fill="none" stroke-linecap="round"/>' +
        '<circle cx="130" cy="100" r="22" fill="' + c + '" fill-opacity="0.3" stroke="' + c + '" stroke-width="2.4"/>' +
        '<circle cx="130" cy="100" r="8" fill="' + c + '" fill-opacity="0.85"/>' +
        '<path d="M 130 122 L 130 188 M 130 188 L 116 204 M 130 188 L 144 204" stroke="' + c + '" stroke-width="1.8" fill="none"/>' +
        // Embedded oscillation sparkline
        '<path d="M 174 166 L 184 166 L 188 150 L 194 174 L 200 166 L 210 166 L 214 150 L 220 174 L 226 166" stroke="' + c + '" stroke-width="1.6" fill="none"/>' +
        '<text x="14" y="42" fill="#8ea3c2" font-family="monospace" font-size="9">Rhythmic Pacemaker Ring</text>' +
        '<text x="166" y="192" fill="#8ea3c2" font-family="monospace" font-size="9">+3.5 mV/ms Drive</text>';
    } else if (typeId === 4) {
      subtitle = "Pear-shaped soma supporting dense planar fan dendritic arbor";
      body =
        // Fan arbor
        '<path d="M 130 108 L 130 82 M 130 82 L 90 54 M 130 82 L 170 54 M 90 54 L 58 34 M 90 54 L 84 22 M 90 54 L 110 24 M 170 54 L 150 24 M 170 54 L 176 22 M 170 54 L 202 34 M 58 34 L 40 20 M 58 34 L 62 16 M 110 24 L 118 14 M 150 24 L 142 14 M 202 34 L 198 16 M 202 34 L 220 20 M 130 82 L 130 20 M 130 46 L 114 34 M 130 46 L 146 34" stroke="' + c + '" stroke-width="1.5" fill="none" stroke-linecap="round"/>' +
        // Pear-shaped soma
        '<path d="M 130 104 C 148 104 152 146 130 146 C 108 146 112 104 130 104 Z" fill="' + c + '" fill-opacity="0.32" stroke="' + c + '" stroke-width="2.2"/>' +
        '<circle cx="130" cy="128" r="7" fill="' + c + '" fill-opacity="0.8"/>' +
        '<path d="M 130 146 L 130 198 M 130 198 L 116 210 M 130 198 L 144 210" stroke="' + c + '" stroke-width="1.8" fill="none"/>' +
        '<text x="12" y="88" fill="#8ea3c2" font-family="monospace" font-size="9">Planar Fan Arbor</text>' +
        '<text x="158" y="132" fill="#8ea3c2" font-family="monospace" font-size="9">Pear Soma (L5)</text>';
    } else if (typeId === 5) {
      subtitle = "Outer segment opsin discs + cilium + inner segment + synaptic pedicle";
      body =
        // Outer segment shell + stacked discs
        '<rect x="114" y="18" width="32" height="58" rx="8" fill="' + c + '" fill-opacity="0.18" stroke="' + c + '" stroke-width="2"/>' +
        '<line x1="118" y1="28" x2="142" y2="28" stroke="' + c + '" stroke-width="1.5"/>' +
        '<line x1="118" y1="36" x2="142" y2="36" stroke="' + c + '" stroke-width="1.5"/>' +
        '<line x1="118" y1="44" x2="142" y2="44" stroke="' + c + '" stroke-width="1.5"/>' +
        '<line x1="118" y1="52" x2="142" y2="52" stroke="' + c + '" stroke-width="1.5"/>' +
        '<line x1="118" y1="60" x2="142" y2="60" stroke="' + c + '" stroke-width="1.5"/>' +
        '<line x1="118" y1="68" x2="142" y2="68" stroke="' + c + '" stroke-width="1.5"/>' +
        // Connecting cilium
        '<rect x="126" y="76" width="8" height="12" fill="' + c + '" fill-opacity="0.5"/>' +
        // Inner segment + mitochondria ellipse
        '<rect x="110" y="88" width="40" height="40" rx="10" fill="' + c + '" fill-opacity="0.24" stroke="' + c + '" stroke-width="2"/>' +
        '<ellipse cx="122" cy="108" rx="4" ry="10" fill="#fbbf24" fill-opacity="0.6"/>' +
        '<ellipse cx="138" cy="108" rx="4" ry="10" fill="#fbbf24" fill-opacity="0.6"/>' +
        // Soma + pedicle
        '<line x1="130" y1="128" x2="130" y2="142" stroke="' + c + '" stroke-width="2.5"/>' +
        '<circle cx="130" cy="156" r="14" fill="' + c + '" fill-opacity="0.32" stroke="' + c + '" stroke-width="2"/>' +
        '<circle cx="130" cy="156" r="6" fill="' + c + '" fill-opacity="0.85"/>' +
        '<line x1="130" y1="170" x2="130" y2="192" stroke="' + c + '" stroke-width="2"/>' +
        '<path d="M 116 204 L 144 204 L 136 192 L 124 192 Z" fill="' + c + '" fill-opacity="0.4" stroke="' + c + '" stroke-width="1.8"/>' +
        '<text x="156" y="46" fill="#8ea3c2" font-family="monospace" font-size="9">Opsin Discs</text>' +
        '<text x="156" y="110" fill="#8ea3c2" font-family="monospace" font-size="9">Inner Segment</text>' +
        '<text x="154" y="202" fill="#8ea3c2" font-family="monospace" font-size="9">Tonic Pedicle</text>';
    } else {
      subtitle = "Pseudounipolar T-stem neuron: peripheral nociceptive arbor -> DRG soma -> central terminal";
      body =
        // Peripheral free nerve endings (left)
        '<path d="M 76 146 L 44 134 M 76 146 L 40 156 M 76 146 L 54 176 M 44 134 L 24 126 M 44 134 L 28 144 M 40 156 L 20 162" stroke="' + c + '" stroke-width="1.6" fill="none" stroke-linecap="round"/>' +
        // T-axon span
        '<line x1="76" y1="146" x2="210" y2="146" stroke="' + c + '" stroke-width="2.2"/>' +
        '<path d="M 210 146 L 234 132 M 210 146 L 236 146 M 210 146 L 234 160" stroke="' + c + '" stroke-width="1.7" fill="none"/>' +
        // T-stem + offset DRG soma
        '<line x1="136" y1="146" x2="136" y2="96" stroke="' + c + '" stroke-width="2.4"/>' +
        '<circle cx="136" cy="70" r="26" fill="' + c + '" fill-opacity="0.28" stroke="' + c + '" stroke-width="2.2"/>' +
        '<circle cx="136" cy="70" r="8" fill="' + c + '" fill-opacity="0.8"/>' +
        '<text x="16" y="112" fill="#8ea3c2" font-family="monospace" font-size="9">Free Nerve Endings</text>' +
        '<text x="168" y="74" fill="#8ea3c2" font-family="monospace" font-size="9">DRG Soma</text>' +
        '<text x="152" y="136" fill="#8ea3c2" font-family="monospace" font-size="9">T-Stem Axon</text>' +
        '<text x="164" y="176" fill="#8ea3c2" font-family="monospace" font-size="9">Central Terminal</text>';
    }

    return '<svg viewBox="0 0 260 220" xmlns="http://www.w3.org/2000/svg">' +
      '<rect width="260" height="220" fill="#0d1420"/>' +
      body +
      '<text x="10" y="213" fill="#5d7294" font-family="sans-serif" font-size="9">' + title + "</text>" +
      "</svg>" +
      '<div style="font-size:11px; color:var(--muted); padding:6px 8px; border-top:1px solid var(--border); background:var(--surface);">' +
      subtitle + "</div>";
  }

  function createRng(seed) {
    var s = (seed >>> 0) || 1337;
    function next01() {
      s ^= (s << 13) >>> 0;
      s ^= s >>> 17;
      s ^= (s << 5) >>> 0;
      return ((s >>> 0) % 10000) / 10000.0;
    }
    function gauss(mu, sigma) {
      var u1 = Math.max(0.0001, next01());
      var u2 = next01();
      var z = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
      return mu + sigma * z;
    }
    function rangeInt(min, maxExcl) {
      return min + Math.floor(next01() * (maxExcl - min));
    }
    return { next01: next01, gauss: gauss, rangeInt: rangeInt };
  }

  function generateSingleColumn(mode, seed) {
    var rng = createRng(seed || 42);
    var colMode = mode === "mnist" ? "mnist" : "benchmark";
    var neuronsPerCol = 100;
    var centerX = 10000.0;
    var centerY = 10000.0;
    var neurons = [];
    var synapses = [];

    for (var i = 0; i < neuronsPerCol; i++) {
      var propIdx = Math.floor((i / neuronsPerCol) * 1000.0);
      var typeId, layerId, zMin, zMax;
      if (colMode === "benchmark") {
        if (propIdx < 300) { typeId = 0; layerId = 6; zMin = 0; zMax = 10000; }
        else if (propIdx < 500) { typeId = 4; layerId = 5; zMin = 10001; zMax = 25000; }
        else if (propIdx < 700) { typeId = 5; layerId = 4; zMin = 25001; zMax = 40000; }
        else if (propIdx < 950) { typeId = 0; layerId = 2; zMin = 40001; zMax = 60000; }
        else { typeId = 2; layerId = 1; zMin = 60001; zMax = 65535; }
      } else {
        if (propIdx < 300) { typeId = 0; layerId = 6; zMin = 10000; zMax = 20000; }
        else if (propIdx < 500) { typeId = 4; layerId = 5; zMin = 20001; zMax = 30000; }
        else if (propIdx < 800) { typeId = 0; layerId = 2; zMin = 30001; zMax = 50000; }
        else { typeId = 2; layerId = 1; zMin = 50001; zMax = 55000; }
      }

      var nt = NEURON_TYPES[typeId];
      var dx = (rng.next01() * 2.0 - 1.0) * 3000.0;
      var dy = (rng.next01() * 2.0 - 1.0) * 3000.0;
      var x = Math.round(Math.max(0, Math.min(65535, centerX + dx)));
      var y = Math.round(Math.max(0, Math.min(65535, centerY + dy)));
      var z = Math.round(zMin + rng.next01() * (zMax - zMin));

      var branches = [];
      for (var b = 0; b < 16; b++) {
        branches.push({
          idx: b,
          branch_type: 0,
          role: b <= 3 ? "Proximal" : (b <= 11 ? "Distal" : "Apical Tuft"),
          voltage: -70.0,
          nmda_threshold: -50.0,
          local_trace: 0,
          incomingCount: 0
        });
      }
      // grow_dendritic_tree: activate 2..4 branches across 0..15
      var numB = rng.rangeInt(2, 5);
      var pool = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
      for (var p = pool.length - 1; p > 0; p--) {
        var j = rng.rangeInt(0, p + 1);
        var tmp = pool[p];
        pool[p] = pool[j];
        pool[j] = tmp;
      }
      var mask = 0;
      for (var k = 0; k < numB; k++) {
        var bIdx = pool[k];
        branches[bIdx].branch_type = bIdx <= 11 ? 1 : 3;
        mask |= (1 << bIdx);
      }

      var maxAtp = Math.max(60.0, rng.gauss(100.0, 5.0));
      var restV = rng.gauss(nt.baseRestingMv, 2.0);
      var threshV = rng.gauss(nt.baseThresholdMv, 2.0);
      var delay = Math.max(1, Math.round(rng.gauss(2.0, 1.0)));

      neurons.push({
        id: i,
        type_: typeId,
        typeName: nt.name,
        color: nt.color,
        column_id: 0,
        minicolumn_id: Math.floor(i / 20),
        layer_id: layerId,
        x: x,
        y: y,
        z: z,
        resting_voltage: restV,
        activation_threshold: threshV,
        dynamic_threshold: computeDynamicThreshold(threshV, maxAtp, maxAtp),
        current_voltage: restV,
        energy_atp: maxAtp,
        max_atp: maxAtp,
        leak_coeff: Math.max(0.1, rng.gauss(1.0, 0.05)),
        vesicles_pool: Math.max(10.0, rng.gauss(100.0, 10.0)),
        axonal_delay: delay,
        internal_phase: rng.rangeInt(0, 256),
        active_branches_mask: mask,
        branches: branches,
        outgoingCount: 0,
        incomingCount: 0
      });
    }

    function addSynapse(srcIdx, tgtIdx, weight, branchId, isMyel) {
      var src = neurons[srcIdx];
      var tgt = neurons[tgtIdx];
      var bIdx = branchId & 0x0F;
      var isInhib = src.type_ === 2;
      var isPhoto = src.type_ === 5;
      var flags = bIdx | (isInhib ? 0x10 : 0) | (isMyel ? 0x20 : 0) | (isPhoto ? 0x40 : 0);

      tgt.active_branches_mask |= (1 << bIdx);
      if (tgt.branches[bIdx].branch_type === 0) {
        tgt.branches[bIdx].branch_type = bIdx <= 11 ? 1 : 3;
      }
      tgt.branches[bIdx].incomingCount += 1;
      src.outgoingCount += 1;
      tgt.incomingCount += 1;

      synapses.push({
        source_id: srcIdx,
        target_id: tgtIdx,
        weight: Math.abs(weight),
        branch_id: bIdx,
        is_inhibitory: isInhib,
        is_myelinated: isMyel,
        is_photoreceptor: isPhoto,
        delay: isMyel ? 0 : src.axonal_delay,
        flags: flags
      });
    }

    // Intra-column connectivity matching setup_benchmark (p=0.90 minicolumn, 0.80 adj layer, 0.10 sparse, L6->L5 banned)
    var targetSynCount = 950;
    var guard = 0;
    while (synapses.length < targetSynCount && guard < 20000) {
      guard++;
      var sIdx = rng.rangeInt(0, neuronsPerCol);
      var tIdx = rng.rangeInt(0, neuronsPerCol);
      if (sIdx === tIdx) continue;
      var nS = neurons[sIdx];
      var nT = neurons[tIdx];
      if (nS.layer_id === 6 && nT.layer_id === 5) continue;

      var prob;
      if (nS.minicolumn_id === nT.minicolumn_id) {
        prob = 0.90;
      } else {
        var diff = Math.abs(nS.layer_id - nT.layer_id);
        prob = (diff === 1 || diff === 2) ? 0.80 : 0.10;
      }
      if (rng.next01() < prob) {
        var w = Math.max(0.5, Math.min(10.0, rng.gauss(4.0, 1.0)));
        var isMyel = rng.next01() < 0.2;
        var br = rng.rangeInt(0, 4); // Intra-column feedforward lands on proximal 0..3
        addSynapse(sIdx, tIdx, w, br, isMyel);
      }
    }

    // Orphan elimination (>= 3 outgoing synapses, L4->L2/3 check)
    for (var ni = 0; ni < neuronsPerCol; ni++) {
      var needed = Math.max(0, 3 - neurons[ni].outgoingCount);
      for (var a = 0; a < needed; a++) {
        for (var tries = 0; tries < 25; tries++) {
          var cand = rng.rangeInt(0, neuronsPerCol);
          if (cand === ni) continue;
          if (neurons[ni].layer_id === 6 && neurons[cand].layer_id === 5) continue;
          addSynapse(ni, cand, 2.5, 0, false);
          break;
        }
      }
    }

    return { mode: colMode, neurons: neurons, synapses: synapses };
  }

  function renderNav(activeFile) {
    var navEl = document.getElementById("atlas-nav");
    if (!navEl) return;
    var pages = [
      { href: "index.html", label: "Atlas Hub" },
      { href: "01_neuron_types_and_memory.html", label: "01 Neuron & Memory" },
      { href: "02_signal_dynamics_and_stdp.html", label: "02 Signal & STDP" },
      { href: "03_cortical_columns_and_connectome.html", label: "03 Columns & WTA" },
      { href: "04_tick_pipeline_and_observability.html", label: "04 Pipeline & WS" },
      { href: "05_single_column_explorer.html", label: "05 Column (100N)" }
    ];
    var linksHtml = pages.map(function (p) {
      var cls = p.href === activeFile ? "atlas-link active" : "atlas-link";
      return '<a class="' + cls + '" href="' + p.href + '">' + p.label + "</a>";
    }).join("");
    navEl.innerHTML =
      '<div class="atlas-brand">' +
        '<span>Neuromorphic Engine</span>' +
        '<span class="badge">Phase 1 Architecture</span>' +
      "</div>" +
      '<nav class="atlas-links">' + linksHtml + "</nav>";
  }

  var api = {
    CONSTANTS: CONSTANTS,
    NEURON_TYPES: NEURON_TYPES,
    COMPARTMENT_LAYOUT: COMPARTMENT_LAYOUT,
    SYNAPSE_LAYOUT: SYNAPSE_LAYOUT,
    BASE_NEURON_LAYOUT: BASE_NEURON_LAYOUT,
    CORTICAL_LAYERS: CORTICAL_LAYERS,
    CONNECTIVITY_RULES: CONNECTIVITY_RULES,
    TICK_PIPELINE: TICK_PIPELINE,
    OBSERVABILITY_WS: OBSERVABILITY_WS,
    computeDynamicThreshold: computeDynamicThreshold,
    phaseResonanceGain: phaseResonanceGain,
    simulateNeuronTrace: simulateNeuronTrace,
    computeStdpDelta: computeStdpDelta,
    renderBiologicalNeuronSvg: renderBiologicalNeuronSvg,
    generateSingleColumn: generateSingleColumn,
    renderNav: renderNav
  };

  root.NeuromorphicSchema = api;
  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  }
})(typeof window !== "undefined" ? window : globalThis);

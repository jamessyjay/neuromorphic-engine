// src/constants.rs
// Centralized registry for all neuromorphic engine constants
#![allow(dead_code)]

// --- Simulation Timing & Intervals ---
/// Interval (in ticks) between periodic maintenance tasks (e.g., global syncs)
pub const SERVICE_TICK_INTERVAL: u32 = 10;
/// Interval (in ticks) at which neurogenesis (spawning new neurons/synapses) is evaluated
pub const NEUROGENESIS_INTERVAL: u32 = 500;
/// Interval (in ticks) for printing telemetry/status updates to the console
pub const TELEMETRY_PRINT_INTERVAL: u32 = 500;
/// Interval (in ticks) for collecting internal metrics (for graphs and analytics)
pub const METRICS_COLLECTION_INTERVAL: u32 = 50;
/// Sliding window size (in ticks) used for calculating moving averages (e.g., spike rates)
pub const WINDOW_SIZE: u32 = 20;

/// Ticks between WebSocket frame broadcasts during fast benchmark modes
pub const WS_SNAPSHOT_INTERVAL_BENCHMARK: u32 = 15;
/// Ticks between WebSocket frame broadcasts during normal simulation mode
pub const WS_SNAPSHOT_INTERVAL_SIMULATION: u32 = 15;
/// Interval to re-broadcast initial state so late clients can sync
pub const WS_INITIAL_STATE_INTERVAL: u32 = 5000;
/// Delay in milliseconds between UI updates to throttle at ~60fps
pub const WS_THROTTLE_MS: u64 = 16;
/// How many ticks a spike visually lingers on the UI before fading out completely
pub const VISUAL_SPIKE_PERSISTENCE_TICKS: u32 = 25;
/// Minimum analog external_input for a photoreceptor to render active/lit on the 3D UI
pub const VISUAL_PHOTORECEPTOR_ACTIVE_THRESHOLD: f32 = 0.05;
/// Interval in ticks when we should yield the async executor
pub const ASYNC_YIELD_INTERVAL: u32 = 50;

/// Default number of ticks to run a standard headless simulation if not specified
pub const DEFAULT_SIMULATION_TICKS: u32 = 5000;
/// Default number of ticks for the benchmark mode if not overridden
pub const DEFAULT_BENCHMARK_TICKS: u32 = 50_000;
/// Default network size (neurons) for benchmarks
pub const DEFAULT_BENCHMARK_NEURONS: usize = 1000;
/// Default network size (synapses) for benchmarks
pub const DEFAULT_BENCHMARK_SYNAPSES: usize = 25_000;
/// Ticks during which the network receives nursery protection (ATP minimum)
pub const NURSERY_PROTECTION_TICKS: u32 = 5000;

// --- Stimulus & Pavlovian Conditioning ---
/// Default tick interval between automated stimulus injections
pub const STIMULUS_DEFAULT_INTERVAL: u32 = 1000;
/// Default window size (in ticks) during which a stimulus remains active
pub const STIMULUS_DEFAULT_WINDOW: u32 = 50;

// --- Network Defaults ---
/// Maximum squared spatial distance for preferred local synapse connections
pub const CLUSTERING_RADIUS_SQ: f32 = 400.0; // Distance sq < 20.0^2
/// Probability of random spontaneous synapse formation during neurogenesis
pub const STOCHASTIC_GROWTH_PROB: f64 = 0.01;
/// Default starting weight for a newly spawned synapse
pub const DEFAULT_WEIGHT: f32 = 2.0;
/// Standard deviation for Gaussian randomization of starting synapse weights
pub const WEIGHT_SIGMA: f32 = 1.0;
/// Baseline structural weight given to seed/initial connections
pub const SEED_WEIGHT: f32 = 0.5;

/// Probability of a synapse ignoring spatial clustering and forming a long-range connection
pub const LONG_RANGE_PROB: f64 = 0.02;
/// Probability that a newly created neuron will be inhibitory (GABAergic)
pub const INHIBITORY_PROB: f64 = 0.1;
/// Probability that a new axon/synapse will be myelinated (faster transmission)
pub const MYELIN_PROB: f64 = 0.2;
/// Probability that a newly created excitatory neuron will be Pyramidal type
pub const PYRAMIDAL_PROB: f64 = 0.7;

// --- Biological Thresholds & Limits (SYNCHRONIZED WITH base_neuron.h) ---
/// If a synapse's weight falls below this during sleep/cleanup, it gets pruned
pub const PRUNING_WEIGHT_THRESHOLD: f32 = 0.1;
/// If a synapse hasn't been active for this many ticks, it becomes a candidate for pruning
pub const PRUNING_TICK_THRESHOLD: u32 = 2000;
/// Absolute maximum weight any synapse can reach (Hard limit)
pub const MAX_SYNAPSE_WEIGHT: f32 = 50.0; // FIXED (was 30.0)
/// Engine hard limit on total number of synapses across the whole graph
pub const MAX_SYNAPSES_TOTAL: usize = 1_000_000;
/// Engine hard limit on maximum outgoing synapses from a single neuron
pub const MAX_SYNAPSES_PER_NEURON: usize = 2000;
/// Maximum synapse weight specifically enforced during certain benchmark tests
pub const MAX_SYNAPSE_WEIGHT_BENCHMARK: f32 = 10.0;
/// Minimum synapse weight specifically enforced during certain benchmark tests
pub const MIN_SYNAPSE_WEIGHT_BENCHMARK: f32 = 0.5;

/// Maximum metabolic energy (ATP) capacity for a healthy neuron
pub const MAX_ATP: f32 = 100.0;
/// ATP level below which a neuron enters a quiet 'sleep' state to recover
pub const EMERGENCY_ATP_THRESHOLD: f32 = 20.0; // Sleep threshold (Silence)
/// ATP level below which a neuron permanently dies (apoptosis)
pub const EMERGENCY_ATP_DEATH_THRESHOLD: f32 = 0.01; // Death threshold

/// Toxicity level at which astrocytes actively begin cleaning the local environment
pub const ASTROCYTE_CLEAN_THRESHOLD: f32 = 50.0;
/// Amount of toxicity removed by astrocytes per cleaning cycle
pub const ASTROCYTE_CLEAN_AMOUNT: f32 = 10.0;

// --- Physics (Mirrored from CUDA for initialization) ---
/// Voltage multiplier/gain applied when an NMDA dendritic spike triggers
pub const NMDA_SPIKE_GAIN: f32 = 5.0; // RENAMED (was NMDA_SPIKE_THRESHOLD)
/// Baseline resting membrane potential (mV) of a standard neuron
pub const RESTING_VOLTAGE: f32 = -70.0;
/// Membrane potential (mV) required to trigger an Action Potential
pub const THRESHOLD_VOLTAGE: f32 = -55.0;
/// Peak voltage (mV) reached during an Action Potential
pub const SPIKE_VOLTAGE: f32 = 40.0;
/// Voltage threshold used by the UI/Metrics to register that a spike occurred
pub const SPIKE_DETECTION_VOLTAGE: f32 = 39.0;
/// High depolarization state just below firing (used for logic branching)
pub const SUBTHRESHOLD_VOLTAGE: f32 = -40.0;
/// Rate of voltage decay/leak back toward resting potential per tick
pub const VOLTAGE_STEP: f32 = 0.7;
/// Peak voltage generated by Photoreceptor neurons in bright light
pub const EYE_VOLTAGE_HIGH: f32 = -30.0;
/// Baseline voltage for Photoreceptor neurons in total darkness
pub const EYE_VOLTAGE_LOW: f32 = -70.0;
/// Absolute minimum hyperpolarization limit for the soma
pub const SOMA_VOLTAGE_MIN: f32 = -90.0;
/// Absolute maximum depolarization limit for the soma
pub const SOMA_VOLTAGE_MAX: f32 = 60.0;

// --- Environment Defaults ---
/// Baseline global oxygen level in the simulation environment
pub const DEFAULT_OXYGEN: f32 = 1.0;
/// Oxygen level considered critical hypoxia, triggering massive cellular shutdown
pub const HYPOXIC_OXYGEN: f32 = 0.01;
/// Baseline global glucose (energy source) level
pub const DEFAULT_GLUCOSE: f32 = 1.0;
/// Baseline dopamine multiplier (1.0 = neutral STDP learning rate)
pub const DEFAULT_DOPAMINE: f32 = 1.0;
/// Depressed dopamine state (suppresses learning and plasticity)
pub const LOW_DOPAMINE: f32 = 0.1;
/// Highly elevated dopamine state (accelerates STDP and reinforcement)
pub const HIGH_DOPAMINE: f32 = 5.0;
/// Moderately elevated dopamine for specific reward events
pub const BOOSTED_DOPAMINE: f32 = 4.0;
/// Specific dopamine level injected during Emergence tests
pub const EMERGENCE_DOPAMINE: f32 = 5.0;
/// Dopamine level required to encourage structural morphology changes
pub const MORPHOLOGY_DOPAMINE: f32 = 2.0;
/// Baseline environmental toxicity (starts clean)
pub const DEFAULT_TOXINS: f32 = 0.0;
/// Baseline ambient light level (darkness)
pub const DEFAULT_LIGHT: f32 = 0.0;
/// High ambient light level (triggers photoreceptors strongly)
pub const LIGHT_HIGH: f32 = 0.8;
/// Dim ambient light level
pub const LIGHT_LOW: f32 = 0.1;

// --- Visualization Defaults ---
/// Default width for rendered metric charts
pub const CANVAS_WIDTH: u32 = 1200;
/// Extra large height for complex multi-panel charts
pub const CANVAS_HEIGHT_XL: u32 = 1000;
/// Large height for standard multi-panel charts
pub const CANVAS_HEIGHT_LG: u32 = 800;
/// Outer margin in pixels for rendered charts
pub const CHART_MARGIN: u32 = 10;
/// Space reserved for X/Y axis labels in charts
pub const LABEL_AREA_SIZE: u32 = 40;
/// Font size for main chart titles
pub const CAPTION_FONT_SIZE: u32 = 20;
/// Maximum ticks displayed on the X-axis for short timescale charts
pub const TICK_LIMIT_CHART: f32 = 1000.0;
/// Universal minimum Y-axis bound for percentage metrics (e.g., ATP)
pub const METRIC_MIN_F32: f32 = 0.0;
/// Universal maximum Y-axis bound for percentage metrics (e.g., ATP)
pub const METRIC_MAX_F32: f32 = 100.0;
/// Y-axis minimum bound for plotting membrane voltage
pub const VOLTAGE_MIN_F32: f32 = -90.0;
/// Y-axis maximum bound for plotting membrane voltage
pub const VOLTAGE_MAX_F32: f32 = 60.0; // FIXED (so charts don't clip peaks)
/// Y-axis bound for plotting neurotransmitter buffer levels
pub const BUFFER_MAX_F32: f32 = 20.0;
/// Y-axis bound for plotting synaptic weights
pub const WEIGHT_MAX_F32: f32 = 50.0; // FIXED (matches MAX_SYNAPSE_WEIGHT)
/// Y-axis bound for plotting global dopamine levels
pub const DOPAMINE_MAX_F32: f32 = 8.0; // FIXED (for hardcore boost from stimulus.rs)
/// Time limit for testing emergent behaviors
pub const EMERGENCE_TIME_LIMIT: f32 = 2000.0;
/// Time limit for testing structural morphology changes
pub const MORPHOLOGY_TIME_LIMIT: f32 = 3000.0;
/// Time limit for testing reflex arcs
pub const REFLEX_TIME_LIMIT: f32 = 1000.0;
/// Time limit for testing inhibitory network effects
pub const INHIBITION_TIME_LIMIT: f32 = 1000.0;
/// Time limit for testing synaptic plasticity (STDP)
pub const PLASTICITY_TIME_LIMIT: f32 = 1000.0;

// --- Random Seeds (Phase 39 Cleanup) ---
/// RNG seed used for reproducible benchmarks
pub const SEED_BENCHMARK: u64 = 42;
/// RNG seed used for standard predictable simulations
pub const SEED_SIMULATION: u64 = 1337;
/// RNG seed used for inhibition tests
pub const SEED_INHIBITION: u64 = 999;
/// RNG seed used for reflex tests
pub const SEED_REFLEX: u64 = 888;
/// RNG seed used for network stress tests
pub const SEED_STRESS: u64 = 666;
/// RNG seed used for dopamine modulation tests
pub const SEED_DOPAMINE: u64 = 777;
/// RNG seed used for emergence complexity tests
pub const SEED_EMERGENCE: u64 = 1234;

// --- Telemetry & Analytics ---
pub const SECONDS_PER_TICK: f64 = 0.001; // 1 tick = 1ms of biological time
pub const WEIGHT_BINS_COUNT: usize = 10;
pub const ATP_BINS_COUNT: usize = 5;
pub const MAX_U16_AS_F32: f32 = 65535.0; // Normalization constant for 16-bit fixed-point metrics
pub const FATIGUE_SLEEP_THRESHOLD: f32 = 60_000.0; // Metabolic wear limit to trigger Sleep Cycle

// --- Constants from Phase 34 Tests ---
pub const VOLTAGE_10_PACKED: u16 = 11000;  // (10.0 + 100.0) * 100.0
pub const VOLTAGE_50_PACKED: u16 = 15000;  // (50.0 + 100.0) * 100.0
pub const VOLTAGE_60_PACKED: u16 = 16000;  // (60.0 + 100.0) * 100.0

// --- Data Packing & Geometry ---
pub const MAX_COORD: f32 = 100.0; // Spatial boundary size (100x100x100)
pub const COORD_SCALE: f32 = 655.35; // 65535.0 / 100.0 (maps 0.0..100.0 to 0..65535)
pub const VOLTAGE_PACK_SCALE: f32 = 100.0; // Fixed-point compartment mV packing scale (1 unit = 0.01 mV)
pub const ZERO_VOLTAGE_PACKED: u16 = 10000; // (0.0 + 100.0) * 100.0
pub const RESTING_VOLTAGE_PACKED: u16 = 3000; // (-70.0 + 100.0) * 100.0
pub const NMDA_THRESHOLD_PACKED: u16 = 5000; // (-50.0 + 100.0) * 100.0
// --- Topology & Columnar Architecture Constants (v0.5.0) ---
pub const COLUMNS_COUNT: u16 = 10;
pub const NEURONS_PER_COLUMN: u32 = 1000;

// Z-axis boundaries for cortical layers (0 to 65535)
pub const LAYER_6_Z_MIN: u16 = 0;
pub const LAYER_6_Z_MAX: u16 = 10000;   // Location (Reference Frames)

pub const LAYER_5_Z_MIN: u16 = 10001;
pub const LAYER_5_Z_MAX: u16 = 25000;   // Motor (Output)

pub const LAYER_4_Z_MIN: u16 = 25001;
pub const LAYER_4_Z_MAX: u16 = 40000;   // Sensory (Input)

pub const LAYER_2_3_Z_MIN: u16 = 40001;
pub const LAYER_2_3_Z_MAX: u16 = 60000; // Identity (Objects)

pub const LAYER_1_Z_MIN: u16 = 60001;
pub const LAYER_1_Z_MAX: u16 = 65535;   // Feedback (Commutation)

// --- Modes & UI Testing Constants ---

/// Number of ticks to wait before ending the UI visualizer test (300 seconds * 10 ticks/sec roughly)
pub const UI_TEST_DURATION_SECS: u64 = 300;
/// Center coordinate for testing UI topologies (maps to 50 in world space)
pub const UI_COORD_CENTER: u16 = 32768;
/// Right edge coordinate for testing UI topologies (maps to 91 in world space)
pub const UI_COORD_RIGHT: u16 = 60000;
/// Left edge coordinate for testing UI topologies (maps to 7 in world space)
pub const UI_COORD_LEFT: u16 = 5000;
/// Synapse weight for the UI test mode
pub const UI_TEST_SYNAPSE_WEIGHT: f32 = 50.0;
/// Voltage level for artificially forcing a neuron to spike
pub const FORCED_SPIKE_VOLTAGE: f32 = 40.0;
/// Base ATP level to set when artificially resetting a neuron
pub const FULL_ATP_LEVEL: f32 = 100.0;


// --- Virtual Retina & Sensory Hub Constants (v0.5.0) ---
pub const INPUT_DIM: usize = 32;
pub const TOTAL_INPUT_CHANNELS: usize = 1024; // 32 * 32
pub const SDR_TARGET_SPARSITY: f32 = 0.05; // 5% active input neurons
pub const STIMULUS_VOLTAGE_BOOST: f32 = 150.0;

// --- Stimulus & Conditioning Constants ---
/// Percentage of the network dedicated to sensory input (Bell + Meat)
pub const SENSOR_GROUP_PERCENTAGE: f32 = 0.04;
/// The ideal time window (in ticks/ms) between stimulus A (Bell) and B (Meat) for optimal STDP learning
pub const STDP_IDEAL_WINDOW_TICKS: u32 = 30;
/// Multiplier applied to dopamine when the reward (Meat) is presented
pub const REWARD_DOPAMINE_MULTIPLIER: f32 = 5.0;
/// Rate at which dopamine decays back to the baseline of 1.0
pub const DOPAMINE_DECAY_RATE: f32 = 0.1;
/// Number of training cycles before doing a test cycle (only bell, no meat)
pub const TRAINING_CYCLES_BEFORE_TEST: u32 = 5;

// --- Metrics & Data Scaling Constants ---
/// ATP percentage threshold below which the neuron visually indicates low energy in UI
pub const VISUAL_LOW_ATP_THRESHOLD: f32 = 25.0;
/// Minimum ATP maintained by the nursery protection mechanism during startup ticks
pub const NURSERY_MIN_ATP: f32 = 50.0;
/// Conversion factor for seconds to milliseconds
pub const SECONDS_TO_MS: f32 = 1000.0;
/// Divisor for UI sampling intervals based on total elements
pub const UI_SAMPLING_DIVISOR: f32 = 1000.0;
/// Convert Bytes to Kilobytes
pub const BYTES_TO_KB: f32 = 1024.0;
/// Hardcoded interval at which we forcefully broadcast full synapse array to the UI
pub const WS_SYNAPSE_FORCE_SYNC_INTERVAL: u32 = 500;

// --- Network Generation Proportions ---
/// Proportion of sensors in auto-generated networks
pub const SENSOR_PROPORTION: f32 = 0.04;
/// Proportion of motors in auto-generated networks
pub const MOTOR_PROPORTION: f32 = 0.04;
/// Proportion of pacemakers in auto-generated networks
pub const PACEMAKER_PROPORTION: f32 = 0.02;
/// Proportion of interneurons in auto-generated networks
pub const INTERNEURON_PROPORTION: f32 = 0.15;

// --- Physical Bounds & Constants ---
/// Max bounds for coordinates mapped to UI Space 
pub const COORD_MAX: u16 = 65535;
/// Multiplier used to adjust the spatial clustering radius logic
pub const SPATIAL_RADIUS_MULTIPLIER: f32 = 0.15;
/// Scale modifier for base initial synapse weights
pub const BASE_WEIGHT_MODIFIER: f32 = 2.0;
/// The maximum number of dendritic branches available on a Pyramidal neuron
pub const DENDRITIC_BRANCH_COUNT: u8 = 8;
/// A standard semi-depolarized state voltage used to seed networks to avoid immediate flatlines
pub const PRE_SEED_VOLTAGE: f32 = -30.0;

// --- Benchmark Mode Default Arguments ---
/// Number of ticks for scaling mode tests
pub const SCALING_BENCHMARK_TICKS: u32 = 500;
/// Density multiplier: how many synapses per neuron we request in the benchmark
pub const SCALING_SYNAPSE_DENSITY: usize = 10;

// --- Connection Default Weights ---
/// Synapse weight connecting an external eye/sensor to the first brain layer
pub const WEIGHT_EYE_TO_BRAIN: f32 = 15.0;
/// Synapse weight connecting the brain output to a motor/muscle node
pub const WEIGHT_BRAIN_TO_MUSCLE: f32 = 12.0;
/// Heavy synapse weight used to strongly bias network tests
pub const WEIGHT_STRONG_BIAS: f32 = 10.0;
/// Base testing connection weight
pub const WEIGHT_TEST_DEFAULT: f32 = 5.0;
/// Injected voltage step size during manual test ticks
pub const VOLTAGE_INJECTION_STEP: f32 = 15.0;
/// Supercharged voltage injection for emergence testing
pub const VOLTAGE_EMERGENCE_INJECTION: f32 = 17.5;
/// High voltage used to force a neuron to spike
pub const VOLTAGE_FORCED_SPIKE: f32 = 20.0;
/// Number of simulated test ticks
pub const TOTAL_TEST_TICKS: u32 = 3000;
/// Number of simulated long test ticks
pub const TOTAL_LONG_TEST_TICKS: u32 = 50000;
/// Hypoxic trigger for oxygen deprivation tests
pub const HYPOXIA_TICK_TRIGGER: u32 = 300;

// --- Light Cycle Testing Constants ---
/// The duration (in ticks) of one full light/dark phase in reflex testing
pub const LIGHT_CYCLE_DURATION: u32 = 50;

// --- Test Durations ---
/// Duration for medium length testing scenarios
pub const MEDIUM_TEST_TICKS: u32 = 2000;
/// Duration for long running test scenarios (e.g. stress tests)
pub const LONG_TEST_TICKS: u32 = 5000;

// --- Dopamine Rush Test Intervals ---
/// End tick for the low dopamine phase
pub const DOPAMINE_PHASE_1_END: u32 = 200;
/// End tick for the high dopamine phase
pub const DOPAMINE_PHASE_2_END: u32 = 600;
/// End tick for the recovery phase
pub const DOPAMINE_PHASE_3_END: u32 = 1000;

// --- Emergence & Morphology Test Constants ---
/// Total number of neurons generated for chaos emergence testing
pub const EMERGENCE_NETWORK_SIZE: u32 = 500;
/// Number of neurons targeted for shock voltage injection in emergence tests
pub const EMERGENCE_INJECTION_TARGETS: u32 = 200;
/// Interval in ticks between periodic shock voltage injections
pub const EMERGENCE_INJECTION_INTERVAL: u32 = 200;
/// Interval in ticks between manual voltage bumps in morphology audits
pub const MORPHOLOGY_INJECTION_INTERVAL: u32 = 25;

// --- Backend Benchmark Constraints & Tolerances ---
/// Acceptable performance degradation factor for memory serialization limits
pub const BENCHMARK_MAX_DEGRADATION_FACTOR: f64 = 2.5;
/// Minimum allowed Transactions Per Second (TPS) for engine health checks
pub const BENCHMARK_MIN_ACCEPTABLE_TPS: f64 = 500.0;
/// Standard benchmark test layout size for single-pass I/O and latency checks
pub const BENCH_STANDARD_SIZE: usize = 1000;
/// Standard benchmark synapse allocation count
pub const BENCH_STANDARD_SYNAPSES: usize = 5000;
/// Standard benchmark simulated tick duration
pub const BENCH_STANDARD_TICKS: u32 = 100;
/// List of network sizes to simulate iteratively during scalability benchmarking
pub const BENCHMARK_SCALING_SIZES: [usize; 5] = [1000, 2000, 4000, 8000, 16000];
/// Default number of ticks simulated in scaling benchmark sizes
pub const BENCHMARK_SCALING_TICKS: u32 = 50;
/// List of benchmark IO intervals to run serialization stress tests against
pub const BENCHMARK_IO_INTERVALS: [u32; 5] = [100, 50, 10, 5, 1];

// --- Microglia & Pruning Constants (v0.4.9) ---
/// The weight threshold below which synapses are considered weak and can be probablistically pruned
pub const PRUNING_THRESHOLD: f32 = 0.25;
/// Execution interval for the Microglia background service
pub const MICROGLIA_INTERVAL: u32 = 500;
/// The absolute minimum number of outgoing synapses a neuron must retain to prevent network fragmentation
pub const MIN_SYNAPSES_PER_NEURON: usize = 3;

// Dendritic Branches and Columnar Structures
pub const NUM_BRANCHES: usize = 16;
pub const BRANCH_MASK_PROXIMAL: u32 = 0x000F; // Branches 0-3
pub const BRANCH_MASK_DISTAL: u32 = 0x0FF0;   // Branches 4-11
pub const BRANCH_MASK_APICAL: u32 = 0xF000;   // Branches 12-15

// WTA Flags (status_flags)
pub const FLAG_IS_INHIBITED: u32 = 1 << 0;
pub const FLAG_IS_PREDICTIVE: u32 = 1 << 1;

// --- Phase 1 Parity Constants (SYNCHRONIZED WITH base_neuron.h) ---
/// Minimum safe ATP energy ratio floor used in dynamic threshold hunger scaling
pub const MIN_ATP_RATIO: f32 = 0.01;
/// ATP hunger sensitivity multiplier (mV/ATP% scaling factor)
pub const ATP_HUNGER_BETA: f32 = 0.5;
/// Maximum additive threshold offset scale (mV) under complete ATP depletion
pub const ATP_HUNGER_MAX_OFFSET: f32 = 50.0;
/// Maximum dynamic threshold increase (mV) at zero ATP (`ATP_HUNGER_MAX_OFFSET * ATP_HUNGER_BETA`)
pub const ATP_HUNGER_MAX_RISE: f32 = ATP_HUNGER_MAX_OFFSET * ATP_HUNGER_BETA;
/// Baseline spike threshold (mV) for cortical Pyramidal neurons
pub const PYRAMIDAL_THRESHOLD: f32 = -52.0;
/// Normalized spike threshold (mV) for feedforward PV Interneuron relays
pub const INTERNEURON_THRESHOLD: f32 = -55.0;
/// Number of proximal feedforward dendritic branches (indices 0..4)
pub const PROXIMAL_BRANCH_COUNT: u8 = 4;
/// Dedicated column ID isolating MNIST classifier output neurons from processing WTA
pub const MNIST_OUTPUT_COLUMN_ID: u16 = 10;
/// Bitmask extracting the 4-bit target branch ID (0..15) from Synapse::flags
pub const SYNAPSE_BRANCH_MASK: u8 = 0x0F;
/// Synapse::flags bit 4 marking an inhibitory GABAergic synapse
pub const SYNAPSE_FLAG_INHIBITORY: u8 = 0x10;
/// Synapse::flags bit 5 marking a myelinated fast-delivery synapse
pub const SYNAPSE_FLAG_MYELINATED: u8 = 0x20;
/// Synapse::flags bit 6 marking a tonic photoreceptor synapse
pub const SYNAPSE_FLAG_PHOTORECEPTOR: u8 = 0x40;
/// Synapse::flags bit 7 marking an unsupervised STDP synapse (ignores dopamine gate)
pub const SYNAPSE_FLAG_UNSUPERVISED: u8 = 0x80;
/// Unallocated dendritic compartment slot type
pub const BRANCH_TYPE_EMPTY: u8 = 0;
/// Proximal or distal basal dendritic compartment type
pub const BRANCH_TYPE_BASAL: u8 = 1;
/// Primary apical trunk dendritic compartment type
pub const BRANCH_TYPE_TRUNK: u8 = 2;
/// Apical tuft contextual dendritic compartment type
pub const BRANCH_TYPE_TUFT: u8 = 3;
/// Highest branch index (0..=11) assigned as basal before apical tuft (12..15)
pub const BASAL_BRANCH_MAX_ID: u8 = 11;

// --- Phase 2 Layout & Metaboplasticity Constants (SYNCHRONIZED WITH base_neuron.h) ---
/// ATP threshold below which K_ATP brake and AMPK metabolic stress activate
pub const ATP_STRESS_THRESHOLD: f32 = 35.0;
/// Calibrated mitochondrial ATP recovery rate so >=30 Hz bursts enter K_ATP/AMPK stress
pub const ATP_RECOVERY_RATE: f32 = 0.75;
/// Somatic action potential ATP cost (~16% cortical budget at 10 Hz)
pub const ATP_SPIKE_COST: f32 = 8.0;
/// Basal Na+/K+ somatic maintenance ATP drain per tick
pub const BASELINE_LEAK_RATE: f32 = 0.015;
/// Per-tick ATP maintenance drain per unit incoming synaptic weight
pub const ATP_WEIGHT_MAINT_COEFF: f32 = 0.004;
/// Postsynaptic ATP cost per unit effective synaptic signal delivered
pub const ATP_TX_COST_COEFF: f32 = 0.6;
/// Protein-synthesis ATP cost per unit |w_trans| flushed on L-LTP consolidation
pub const ATP_LLTP_COST_COEFF: f32 = 2.0;
/// Potassium reversal potential E_K (mV) for K_ATP hyperpolarizing brake
pub const KATP_REVERSAL_MV: f32 = -80.0;
/// Peak dimensionless K_ATP conductance step (< 1.0 prevents Euler overshoot past E_K)
pub const KATP_G_MAX: f32 = 0.4;
/// Per-tick decay exp(-1/200) for 200 ms spike-frequency adaptation current
pub const SFA_DECAY: f32 = 0.9950125;
/// Adaptation current increment (adaptation_w) added on each somatic spike
pub const SFA_SPIKE_JUMP: f32 = 1.0;
/// Dimensionless somatic step coupling applying -adaptation_w
pub const SFA_VOLTAGE_COUPLING: f32 = 0.1;
/// Per-tick decay exp(-1/500) for 500 ms EMA firing rate (tau = 500 ms)
pub const EMA_RATE_DECAY: f32 = 0.998002;
/// Homeostatic target firing rate f* (Hz) for Vogels/Massey inhibitory STDP
pub const ISTDP_TARGET_RATE_HZ: f32 = 10.0;
/// Baseline learning rate for homeostatic inhibitory STDP weight adaptation
pub const ISTDP_LEARNING_RATE: f32 = 0.02;
/// Per-tick decay of branch-local GABA inhibition trace (Mikulasch 2022)
pub const BRANCH_INH_TRACE_DECAY: f32 = 0.85;
/// Branch-local GABA suppression gain on excitatory STDP (Mikulasch 2022)
pub const BRANCH_GABA_GAMMA_INH: f32 = 1.0;
/// Per-tick decay exp(-1/250) for 250 ms three-factor eligibility trace
pub const ELIGIBILITY_DECAY_250MS: f32 = 0.996008;
/// Per-tick decay of unconsolidated transient E-LTP synaptic cache
pub const CACHE_DECAY: f32 = 0.999;
/// Consolidation threshold |w_trans| (>= 2 Q4.11 LSBs) gating L-LTP flush
pub const CACHE_CONSOLIDATION_THRESH: f32 = 0.00095;
/// Minimum ATP/max_atp ratio (> 35%) required by AMPK/mTOR L-LTP consolidation gate
pub const AMPK_ATP_GATE_RATIO: f32 = 0.35;
/// Quartic odds coefficient k_E in Malkin quantal release law p = b/(1+b)
pub const MALKIN_RELIABILITY_K: f32 = 1.0;
/// Quartic energy-to-odds exponent in Malkin quantal release law
pub const MALKIN_RELIABILITY_POWER: f32 = 4.0;
/// Metaplasticity stiffness slope protecting high-budget synapses above E_0
pub const MALKIN_ALPHA_META: f32 = 0.5;
/// Plasticity-driven energy budget reallocation gain m (Malkin 2026 Eq. 29)
pub const MALKIN_REALLOC_GAIN: f32 = 5.0;
/// Denominator floor epsilon preventing division blow-up in Malkin reallocation
pub const MALKIN_WEIGHT_EPS: f32 = 0.1;
/// Exponent 5/2 in Malkin energy-budget reallocation law
pub const MALKIN_POWER_EXP: f32 = 2.5;
/// Inverse exponent 2/5 in Malkin energy-budget reallocation law
pub const MALKIN_INV_EXP: f32 = 0.4;
/// Q3.12 fixed-point scale factor for Synapse::eligibility_q12
pub const ELIGIBILITY_Q12_SCALE: f32 = 4096.0;
/// Q4.11 fixed-point scale factor for Synapse::synaptic_cache_q11
pub const SYNAPTIC_CACHE_Q11_SCALE: f32 = 2048.0;
/// Q8.8 fixed-point scale factor for Synapse::energy_budget_q8
pub const ENERGY_BUDGET_Q8_SCALE: f32 = 256.0;
/// Default per-synapse ATP energy budget E_0 (Malkin et al. 2026)
pub const DEFAULT_ENERGY_BUDGET: f32 = 2.0;
/// Default Q8.8 synaptic energy budget (2.0 * 256)
pub const DEFAULT_ENERGY_BUDGET_Q8: u16 = 512;
/// Default internal_phase stride per tick
pub const DEFAULT_PHASE_FREQ: u8 = 1;
/// Bit offset of local_inh_trace inside 32-bit word at Compartment::nmda_threshold
pub const COMPARTMENT_INH_TRACE_BIT_SHIFT: u32 = 24;
/// Minimum clamped synaptic weight preserving Dale's Law above tombstone threshold
pub const MIN_SYNAPSE_WEIGHT: f32 = 0.01;
/// Startup grace-period duration (ticks) during which passive ATP drain is attenuated
pub const NETWORK_GRACE_PERIOD_TICKS: u32 = 5000;
/// Startup grace-period divisor attenuating passive ATP drain before grace ends
pub const GRACE_PERIOD_DRAIN_DIVISOR: f32 = 5.0;
/// ATP floor entering metabolic shutdown hysteresis state
pub const METABOLIC_SHUTDOWN_ENTER_ATP: f32 = 15.0;
/// ATP recovery ceiling required to exit metabolic shutdown hysteresis state
pub const METABOLIC_SHUTDOWN_EXIT_ATP: f32 = 40.0;
/// Synaptic receptor scaling converting effective chemical signal to branch mV
pub const RECEPTOR_SCALE_CONSTANT: f32 = 40.0;
/// Period of the 8-bit circular internal phase oscillator
pub const PHASE_CYCLE_PERIOD: u32 = 256;
/// Float maximum value (255.0) for normalizing dendritic local_trace and local_inh_trace
pub const LOCAL_TRACE_MAX_F: f32 = 255.0;
/// Multiplicative transmitter attenuation applied when a low-reliability synapse fails
pub const SYNAPSE_RELIABILITY_PENALTY: f32 = 0.8;
/// Upper Q8.8 clamp for Synapse::energy_budget_q8 before u16 packing
pub const ENERGY_BUDGET_Q8_MAX_F: f32 = MAX_U16_AS_F32 / ENERGY_BUDGET_Q8_SCALE;

// --- Phase 2 M3: Astrocyte Lattice, Environment & RewardCritic Constants ---
/// Minimum oxygen level required for aerobic astrocyte-neuron lactate shuttling (matches base_neuron.h)
pub const MIN_OXYGEN_LEVEL: f32 = 0.3;
/// Minimum glucose level required for glycolytic astrocyte-neuron energy shuttling (matches base_neuron.h)
pub const MIN_GLUCOSE_LEVEL: f32 = 0.1;
/// Side length of the 4x4x4 3D diffusive astrocyte lattice
pub const ASTROCYTE_GRID_DIM: usize = 4;
/// Total tile count in the 4x4x4 astrocyte lattice (4^3 = 64)
pub const ASTROCYTE_GRID_TILES: usize = ASTROCYTE_GRID_DIM * ASTROCYTE_GRID_DIM * ASTROCYTE_GRID_DIM;
/// X-axis stride (16) flattening 3D tile coordinates into 0..63
pub const ASTROCYTE_GRID_STRIDE_X: usize = ASTROCYTE_GRID_DIM * ASTROCYTE_GRID_DIM;
/// Bit shift mapping 16-bit world coordinates (0..65535) into 0..3 tile indices
pub const ASTROCYTE_COORD_SHIFT: u16 = 14;
/// Initial ATP reserve per astrocyte tile matching neuron max capacity
pub const ASTROCYTE_INIT_POOL: f32 = MAX_ATP;
/// Minimum per-tile astrocyte ATP pool floor
pub const ASTROCYTE_MIN_POOL: f32 = 0.0;
/// Maximum per-tile astrocyte ATP pool capacity matching MAX_ATP
pub const ASTROCYTE_MAX_POOL: f32 = MAX_ATP;
/// Minimum neuronal ATP clamp floor during astrocyte-neuron exchange
pub const ASTROCYTE_NEURON_ATP_FLOOR: f32 = 0.0;
/// Default inter-astrocyte 6-neighbor Laplacian diffusion rate D_G (< 1/6 for 3D stability)
pub const ASTROCYTE_DEFAULT_DG: f32 = 0.1;
/// Minimum non-negative diffusion/exchange rate floor for the astrocyte lattice
pub const ASTROCYTE_MIN_DIFFUSION: f32 = 0.0;
/// Explicit 3D 6-neighbor Euler CFL stability upper bound (1/6) for astrocyte diffusion D_G
pub const ASTROCYTE_MAX_DG: f32 = 1.0 / 6.0;
/// Default astrocyte-to-neuron ATP exchange rate D_S (Virkar et al. 2016)
pub const ASTROCYTE_DEFAULT_DS: f32 = 0.02;
/// Maximum normalized per-tick astrocyte-neuron exchange fraction D_S
pub const ASTROCYTE_MAX_DS: f32 = 1.0;
/// Default capillary ATP supply rate scaled by oxygen and glucose
pub const ASTROCYTE_DEFAULT_SUPPLY_RATE: f32 = 0.5;
/// Weight threshold below which synapses are treated as dead tombstones
pub const SYNAPSE_TOMBSTONE_THRESHOLD: f32 = 0.0;
/// Sentinel weight (-1.0) marking a pruned/deleted synapse tombstone
pub const SYNAPSE_TOMBSTONE_WEIGHT: f32 = -1.0;
/// Peak circadian wakefulness multiplier at simulation tick 0
pub const WAKEFULNESS_MAX_MULTIPLIER: f32 = 1.5;
/// Baseline circadian wakefulness multiplier after nursery window
pub const WAKEFULNESS_BASELINE: f32 = 1.0;
/// Per-tick exponential washout decay pulling dopamine_multiplier toward baseline
pub const DOPAMINE_WASHOUT_DECAY: f32 = 0.95;
/// Default TD(0) temporal discount factor gamma for RewardCritic RPE
pub const CRITIC_DEFAULT_GAMMA: f32 = 0.95;
/// Default TD(0) critic value learning rate alpha_v
pub const CRITIC_DEFAULT_VALUE_LR: f32 = 0.1;
/// Minimum valid bound [0, 1] for RewardCritic discount gamma and value learning rate
pub const CRITIC_PARAM_MIN: f32 = 0.0;
/// Maximum valid bound [0, 1] for RewardCritic discount gamma and value learning rate
pub const CRITIC_PARAM_MAX: f32 = 1.0;
/// Default sliding outcome window N for Mozafari adaptive (phi_r, phi_p) scaling
pub const CRITIC_DEFAULT_WINDOW: usize = 100;
/// Cold-start reward scaling fallback phi_r when N == 0 (guards zero division)
pub const MOZAFARI_COLD_START_PHI_R: f32 = 1.0;
/// Cold-start punishment scaling fallback phi_p when N == 0 (guards zero division)
pub const MOZAFARI_COLD_START_PHI_P: f32 = 0.0;
/// Mozafari 2019 reward causal LTP rate a_r^+
pub const MOZAFARI_A_R_PLUS: f32 = 0.004;
/// Mozafari 2019 reward acausal LTD rate a_r^-
pub const MOZAFARI_A_R_MINUS: f32 = -0.003;
/// Mozafari 2019 punishment causal LTD rate a_p^-
pub const MOZAFARI_A_P_MINUS: f32 = -0.004;
/// Mozafari 2019 punishment acausal anti-Hebbian LTP rate a_p^+
pub const MOZAFARI_A_P_PLUS: f32 = 0.0005;

// --- Phase 2 M4: Gate 2 (Tier 0B Axis 2) Evaluation Constants ---
/// Maximum supported evaluation tier CLI argument (0, 1, or 2)
pub const EVAL_MAX_TIER: u8 = 2;
/// Scorecard axis ID for Biophysical & Metabolic Fidelity
pub const EVAL_AXIS1_ID: u8 = 1;
/// Maximum points awarded for Axis 1
pub const EVAL_AXIS1_MAX_POINTS: f32 = 15.0;
/// Scorecard axis ID for Autonomous Stability & E/I Criticality
pub const EVAL_AXIS2_ID: u8 = 2;
/// Maximum points awarded for Axis 2
pub const EVAL_AXIS2_MAX_POINTS: f32 = 15.0;
/// Scorecard axis ID for Online Few-Shot Acquisition
pub const EVAL_AXIS3_ID: u8 = 3;
/// Maximum points awarded for Axis 3
pub const EVAL_AXIS3_MAX_POINTS: f32 = 20.0;
/// Expected MNIST training image count for dataset integrity check
pub const EVAL_MNIST_TRAIN_COUNT: usize = 60_000;
/// Expected MNIST unseen test image count for dataset integrity check
pub const EVAL_MNIST_TEST_COUNT: usize = 10_000;
/// Scorecard axis ID for Continual Learning & Retention
pub const EVAL_AXIS4_ID: u8 = 4;
/// Maximum points awarded for Axis 4
pub const EVAL_AXIS4_MAX_POINTS: f32 = 15.0;
/// Scorecard axis ID for On-the-Fly Perturbation Adaptation
pub const EVAL_AXIS5_ID: u8 = 5;
/// Maximum points awarded for Axis 5
pub const EVAL_AXIS5_MAX_POINTS: f32 = 15.0;
/// Scorecard axis ID for Metabolic & Spike Efficiency
pub const EVAL_AXIS6_ID: u8 = 6;
/// Maximum points awarded for Axis 6
pub const EVAL_AXIS6_MAX_POINTS: f32 = 10.0;
/// Scorecard axis ID for Edge Real-Time Execution & Parity
pub const EVAL_AXIS7_ID: u8 = 7;
/// Maximum points awarded for Axis 7
pub const EVAL_AXIS7_MAX_POINTS: f32 = 10.0;
/// Partial Axis 7 points awarded for FFI struct layout parity
pub const EVAL_AXIS7_LAYOUT_POINTS: f32 = 2.0;
/// Zero points constant for failing or pending evaluation axes
pub const EVAL_ZERO_POINTS: f32 = 0.0;
/// Deterministic RNG seed shared across Axis 2 evaluation probes
pub const EVAL_PROBE_RNG_SEED: u64 = 42;
/// Minimum normometabolic sparse firing rate (Hz) for Inverted-U ATP sweep
pub const EVAL_INV_U_NORMO_MIN_HZ: f32 = 5.0;
/// Maximum normometabolic sparse firing rate (Hz) for Inverted-U ATP sweep
pub const EVAL_INV_U_NORMO_MAX_HZ: f32 = 15.0;
/// Excitatory neuron count in Inverted-U E/I microcircuit
pub const EVAL_INV_U_NUM_E: usize = 48;
/// Inhibitory neuron count in Inverted-U E/I microcircuit
pub const EVAL_INV_U_NUM_I: usize = 12;
/// Connection probability inside Inverted-U E/I microcircuit (<2048 synapses -> single deterministic chunk)
pub const EVAL_INV_U_P_CONN: f64 = 0.50;
/// Hypermetabolic wakefulness drive removing K_ATP/ATP-hunger brake cleanly above normo rate
pub const EVAL_INV_U_HYPER_WAKEFULNESS: f32 = 3.0;
/// E->E synaptic weight in Inverted-U E/I microcircuit
pub const EVAL_INV_U_W_EE: f32 = 0.72;
/// E->I synaptic weight in Inverted-U E/I microcircuit
pub const EVAL_INV_U_W_EI: f32 = 0.45;
/// I->E synaptic weight in Inverted-U E/I microcircuit
pub const EVAL_INV_U_W_IE: f32 = 0.78;
/// I->I synaptic weight in Inverted-U E/I microcircuit
pub const EVAL_INV_U_W_II: f32 = 0.30;
/// STDP learning rate used in Inverted-U E/I sweep (fixed weights isolate ATP excitability)
pub const EVAL_INV_U_STDP_LR: f32 = 0.0;
/// Thermal noise scale used in Inverted-U E/I sweep
pub const EVAL_INV_U_NOISE_SCALE: f32 = 1.5;
/// External drive voltage pulse (mV) applied stochastically to E cells in Inverted-U sweep
pub const EVAL_INV_U_DRIVE_MV: f32 = 1.40;
/// Per-tick per-neuron external drive probability in Inverted-U sweep
pub const EVAL_INV_U_DRIVE_PROB: f64 = 0.5;
/// Warmup ticks before firing-rate measurement in Inverted-U sweep
pub const EVAL_INV_U_WARMUP_TICKS: u32 = 300;
/// Measurement window ticks in Inverted-U sweep
pub const EVAL_INV_U_MEASURE_TICKS: u32 = 2000;
/// Hypo-ATP oxygen level for population firing sweep (in [0, 1])
pub const EVAL_INV_U_HYPO_O2: f32 = 0.26;
/// Hypo-ATP glucose level for population & LTP sweep (in [0, 1])
pub const EVAL_INV_U_HYPO_GLUCOSE: f32 = 0.05;
/// Hypo-ATP oxygen level for AMPK L-LTP freeze sub-probe (in [0, 1])
pub const EVAL_INV_U_LTP_HYPO_O2: f32 = 0.24;
/// Initial excitatory weight for AMPK L-LTP pairing sub-probe
pub const EVAL_INV_U_PAIR_INIT_W: f32 = 1.0;
/// STDP learning rate for AMPK L-LTP pairing sub-probe
pub const EVAL_INV_U_PAIR_STDP_LR: f32 = 0.1;
/// Depolarizing current pulse (mV) eliciting natural spikes in L-LTP pairing sub-probe
pub const EVAL_INV_U_PAIR_PULSE_MV: f32 = 120.0;
/// First post-grace tick at which target fires 1 baseline spike to initialize spike window naturally
pub const EVAL_INV_U_PAIR_BASELINE_TICK: u32 = NETWORK_GRACE_PERIOD_TICKS + 1;
/// Settling ticks allowing Hypo-ATP to reach AMPK stress before causal pairings
pub const EVAL_INV_U_PAIR_SETTLE_END_TICK: u32 = 5550;
/// Number of causal pre->post pairings in AMPK L-LTP sub-probe
pub const EVAL_INV_U_PAIR_COUNT: u32 = 5;
/// Spacing (ticks) between causal pairings to avoid metabolic shutdown under Hypo-ATP
pub const EVAL_INV_U_PAIR_SPACING_TICKS: u32 = 60;
/// Causal post-spike lag (ticks) after presynaptic spike matching 2-tick axonal latency
pub const EVAL_INV_U_PAIR_LAG_TICKS: u32 = 3;
/// Post-pairing settling ticks after final causal pair
pub const EVAL_INV_U_PAIR_TAIL_TICKS: u32 = 20;
/// Maximum allowed persistent weight drift when AMPK/mTOR freezes L-LTP
pub const EVAL_LLTP_FROZEN_TOL: f32 = 1e-6;
/// Minimum required consolidated persistent weight gain under Normo-ATP
pub const EVAL_LLTP_MIN_CONSOLIDATED_DW: f32 = 0.01;
/// Minimum branching parameter lambda defining E/I criticality band
pub const EVAL_CRIT_LAMBDA_MIN: f32 = 0.90;
/// Maximum branching parameter lambda defining E/I criticality band
pub const EVAL_CRIT_LAMBDA_MAX: f32 = 1.10;
/// Minimum asynchronous population firing rate (Hz) at E/I criticality
pub const EVAL_CRIT_RATE_MIN_HZ: f32 = 3.0;
/// Maximum asynchronous population firing rate (Hz) at E/I criticality
pub const EVAL_CRIT_RATE_MAX_HZ: f32 = 20.0;
/// Excitatory neuron count in 100k-tick diffusive astrocyte criticality probe
pub const EVAL_CRIT_NUM_E: usize = 48;
/// Inhibitory neuron count in 100k-tick diffusive astrocyte criticality probe
pub const EVAL_CRIT_NUM_I: usize = 12;
/// Central hotspot astrocyte tile coordinate (maps to tile x=1, y=1, z=1)
pub const EVAL_CRIT_TILE_COORD: u16 = 20_000;
/// Total simulation ticks (100k) for Gate 2 E/I criticality convergence probe
pub const EVAL_CRIT_TICKS: u32 = 100_000;
/// Early measurement window (ticks) capturing initial branching parameter lambda^0
pub const EVAL_CRIT_EARLY_TICKS: u32 = 2000;
/// Late measurement window (ticks) capturing converged lambda and mean firing rate
pub const EVAL_CRIT_LATE_TICKS: u32 = 10_000;
/// Localized hotspot oxygen level for criticality probe (in [0, 1], >= MIN_OXYGEN_LEVEL)
pub const EVAL_CRIT_O2: f32 = 0.31;
/// Inter-astrocyte Laplacian diffusion rate D_G for healthy criticality condition
pub const EVAL_CRIT_DG: f32 = 0.15;
/// Astrocyte-to-neuron lactate exchange rate D_S for criticality probe
pub const EVAL_CRIT_DS: f32 = 0.15;
/// Capillary supply rate for criticality probe tiles
pub const EVAL_CRIT_SUPPLY_RATE: f32 = 0.50;
/// STDP/iSTDP learning rate for 100k-tick criticality convergence
pub const EVAL_CRIT_STDP_LR: f32 = 0.15;
/// Thermal noise scale for criticality probe
pub const EVAL_CRIT_NOISE_SCALE: f32 = 2.5;
/// E->E connection probability in criticality recurrent E/I network
pub const EVAL_CRIT_P_EE: f64 = 0.30;
/// E->I connection probability in criticality recurrent E/I network
pub const EVAL_CRIT_P_EI: f64 = 0.40;
/// I->E connection probability in criticality recurrent E/I network
pub const EVAL_CRIT_P_IE: f64 = 0.36;
/// I->I connection probability in criticality recurrent E/I network
pub const EVAL_CRIT_P_II: f64 = 0.25;
/// Subcritical initial E->E weight targeting lambda^0 < 0.90 (near 0.5)
pub const EVAL_CRIT_W_EE_SUB: f32 = 0.28;
/// Supercritical initial E->E weight targeting lambda^0 > 1.10 (above 1.5)
pub const EVAL_CRIT_W_EE_SUP: f32 = 1.05;
/// Initial E->I weight in criticality network
pub const EVAL_CRIT_W_EI: f32 = 0.35;
/// Initial I->E weight in criticality network
pub const EVAL_CRIT_W_IE: f32 = 0.34;
/// Initial I->I weight in criticality network
pub const EVAL_CRIT_W_II: f32 = 0.25;
/// Minimum inter-pulse interval (ticks) for sparse thalamic criticality volleys
pub const EVAL_CRIT_PULSE_MIN_INTERVAL: u32 = 30;
/// Maximum inter-pulse interval (ticks) for sparse thalamic criticality volleys
pub const EVAL_CRIT_PULSE_MAX_INTERVAL: u32 = 55;
/// Number of E neurons stimulated per sparse thalamic volley
pub const EVAL_CRIT_PULSE_FANOUT: usize = 5;
/// Depolarizing pulse (mV) driving sparse thalamic volleys in criticality probe
pub const EVAL_CRIT_PULSE_MV: f32 = 120.0;
/// 2-tick causal propagation hop window for branching ratio A1 / A0
pub const EVAL_CRIT_HOP_TICKS: u32 = 2;
/// Minimal axonal delay (ticks) assigned to criticality probe neurons
pub const EVAL_CRIT_AXONAL_DELAY: u8 = 1;

// --- Phase 3: Online MNIST Retina, Stage 3A/3B & Gate 3 Constants ---
/// Standard MNIST image width and height (28x28 pixels)
pub const MNIST_IMG_DIM: usize = 28;
/// Total pixel count per MNIST digit image (28 * 28)
pub const MNIST_IMG_PIXELS: usize = MNIST_IMG_DIM * MNIST_IMG_DIM;
/// Number of digit classes in MNIST (0..=9)
pub const MNIST_NUM_CLASSES: usize = 10;
/// Spatial radius of 2D Difference-of-Gaussians kernel (3 -> 7x7 filter)
pub const DOG_KERNEL_RADIUS: isize = 3;
/// Inner excitatory Gaussian sigma for DoG center-surround filter
pub const DOG_SIGMA_INNER: f32 = 1.0;
/// Outer inhibitory Gaussian sigma for DoG center-surround filter
pub const DOG_SIGMA_OUTER: f32 = 2.0;
/// Minimum normalized ON/OFF DoG response required to emit a retinal latency spike
pub const DOG_CONTRAST_THRESHOLD: f32 = 0.03;
/// Upper DoG contrast normalization divisor mapping salient edges smoothly into 1..T_stim
pub const DOG_RESPONSE_NORM: f32 = 0.45;
/// Latency wave stimulus window duration per MNIST image (ms / ticks)
pub const MNIST_STIM_TICKS: u32 = 8;
/// End of Stage 3A 2-layer propagation readout window (8 stim + 6 hop ticks)
pub const MNIST_3A_READOUT_TICKS: u32 = 14;
/// Stage 3A readout & feedback tick immediately following the propagation window
pub const MNIST_3A_FEEDBACK_TICK: u32 = 15;
/// End of Stage 3B 3-layer propagation readout window covering S1->P1->S2->L3 (8 stim + 10 hops)
pub const MNIST_READOUT_TICKS: u32 = 18;
/// Stage 3B readout & feedback tick immediately following the propagation window
pub const MNIST_FEEDBACK_TICK: u32 = 19;
/// Silent inter-stimulus relaxation duration per MNIST image (ms / ticks, > 20 ms STDP window)
pub const MNIST_RELAX_TICKS: u32 = 21;
/// Number of unseen t10k test samples evaluated in short (<5k image) diagnostic runs
pub const MNIST_DIAG_TEST_SAMPLES: usize = 1_000;
/// Stream length threshold switching from diagnostic t10k subset to full 10,000-sample t10k evaluation
pub const MNIST_FULL_EVAL_MIN_IMAGES: usize = 5_000;
/// Minimum analog depolarizing pulse (mV) injected into low-contrast late Bipolar cells (lat = MNIST_STIM_TICKS)
pub const RETINA_DRIVE_MIN_MV: f32 = 25.0;
/// Direct sensory depolarizing pulse (mV) injected into high-contrast earliest Bipolar cells (lat = 1)
pub const RETINA_SPIKE_DRIVE_MV: f32 = 80.0;
/// Layer ID assigned to Phase 3 retinal Bipolar neurons (isolated from L4 SDR tuning)
pub const MNIST_RETINA_LAYER_ID: u8 = 0;
/// Axonal delay (ticks) assigned to feedforward retinal/relay neurons
pub const MNIST_FEEDFORWARD_DELAY: u8 = 1;
/// Mature Q8.8 synaptic energy budget (> DEFAULT_ENERGY_BUDGET_Q8) enabling deterministic latency relay
pub const MNIST_MATURE_ENERGY_BUDGET_Q8: u16 = 513;
/// High Q8.8 metaplastic stiffness protecting pooling relays & consolidated V1/V2 filters from drift
pub const MNIST_RELAY_ENERGY_BUDGET_Q8: u16 = 65_000;
/// Pooled spatial dimension (14x14) used by Stage 3A 2-layer retina
pub const MNIST_3A_RETINA_DIM: usize = 14;
/// Stage 3A ON+OFF retinal ganglion cell count (14 * 14 * 2 = 392)
pub const MNIST_3A_RETINA_CELLS: usize = MNIST_3A_RETINA_DIM * MNIST_3A_RETINA_DIM * 2;
/// Stage 3A retinotopic L1 spatial column grid width/height ((14 - 6) / 2 + 1 = 5)
pub const MNIST_3A_L1_GRID: usize = 5;
/// Stage 3A retinotopic L1 receptive field patch width/height over 14x14 DoG maps
pub const MNIST_3A_L1_KERNEL: usize = 6;
/// Stage 3A retinotopic L1 spatial stride across 14x14 retina
pub const MNIST_3A_L1_STRIDE: usize = 2;
/// Stage 3A L1 local feature maps per retinotopic patch column
pub const MNIST_3A_L1_MAPS: usize = 24;
/// Stage 3A L1 warmup per-column k-WTA cap enforcing sharp local prototype competition
pub const MNIST_3A_L1_WARMUP_KWTA_K: usize = 1;
/// Stage 3A unsupervised L1 excitatory feature neuron count (5 * 5 * 24 = 600)
pub const MNIST_3A_L1_COUNT: usize = MNIST_3A_L1_GRID * MNIST_3A_L1_GRID * MNIST_3A_L1_MAPS;
/// Stage 3A local inhibitory Interneuron count (1 per 5x5 patch column = 25)
pub const MNIST_3A_INH_COUNT: usize = MNIST_3A_L1_GRID * MNIST_3A_L1_GRID;
/// Stage 3A post-warmup L1 per-column lateral inhibition k-WTA cap per wave
pub const MNIST_3A_L1_KWTA_K: usize = 3;
/// Stage 3A output decision neuron count per digit class (opponent Out_c^+, Out_c^- pair)
pub const MNIST_3A_OUT_PER_CLASS: usize = 2;
/// Stage 3A unsupervised L1 warmup images before critical-period consolidation
pub const MNIST_3A_L1_WARMUP_IMAGES: usize = 1_000;
/// Stage 3A initial Retina -> L1 weight lower bound (sub-NMDA proportional integration)
pub const MNIST_3A_W_RET_MIN: f32 = 0.06;
/// Stage 3A initial Retina -> L1 weight upper bound
pub const MNIST_3A_W_RET_MAX: f32 = 0.14;
/// Stage 3A initial L1 -> Output excitatory e-prop+ weight lower bound
pub const MNIST_3A_W_OUT_MIN: f32 = 0.028;
/// Stage 3A initial L1 -> Output excitatory e-prop+ weight upper bound
pub const MNIST_3A_W_OUT_MAX: f32 = 0.032;
/// Stage 3A feedforward weight between L1 E cells and local Interneurons
pub const MNIST_3A_W_EI: f32 = 0.45;
/// Stage 3A feedback inhibitory weight between Interneurons and L1 E cells
pub const MNIST_3A_W_IE: f32 = 0.35;
/// Stage 3B full-resolution ON+OFF DoG retinal ganglion cell count (28 * 28 * 2 = 1568)
pub const MNIST_3B_RETINA_CELLS: usize = MNIST_IMG_PIXELS * 2;
/// Stage 3B V1 (S1) receptive field patch width/height over 28x28 DoG maps
pub const MNIST_3B_S1_KERNEL: usize = 5;
/// Stage 3B V1 (S1) spatial stride across 28x28 retina -> 12x12 column grid
pub const MNIST_3B_S1_STRIDE: usize = 2;
/// Stage 3B V1 (S1) column grid width/height ((28 - 5) / 2 + 1 = 12)
pub const MNIST_3B_S1_GRID: usize = 12;
/// Stage 3B V1 (S1) shared orientation/stroke feature maps per column
pub const MNIST_3B_S1_MAPS: usize = 16;
/// Stage 3B P1 max-latency pooling stride (12 / 2 = 6 -> 6x6x16 = 576 relays)
pub const MNIST_3B_P1_GRID: usize = 6;
/// Stage 3B V2 (S2) receptive field width/height over 6x6 P1 grid -> 5x5 grid
pub const MNIST_3B_S2_KERNEL: usize = 2;
/// Stage 3B V2 (S2) spatial grid width/height (6 - 2 + 1 = 5)
pub const MNIST_3B_S2_GRID: usize = 5;
/// Stage 3B V2 (S2) shared higher-order motif feature maps per column
pub const MNIST_3B_S2_MAPS: usize = 64;
/// Stage 3B L3 output decision neuron count per digit class (opponent Out_c^+, Out_c^- pair)
pub const MNIST_3B_OUT_PER_CLASS: usize = 2;
/// Stage 3B S1 initial weight lower bound (strictly sub-NMDA prevents map saturation ties)
pub const MNIST_3B_S1_W_INIT_MIN: f32 = 0.06;
/// Stage 3B S1 initial weight upper bound
pub const MNIST_3B_S1_W_INIT_MAX: f32 = 0.14;
/// Stage 3B S2 initial weight lower bound (strictly sub-NMDA over P1 patches)
pub const MNIST_3B_S2_W_INIT_MIN: f32 = 0.06;
/// Stage 3B S2 initial weight upper bound
pub const MNIST_3B_S2_W_INIT_MAX: f32 = 0.11;
/// Stage 3B Output (L3) initial excitatory e-prop+ weight lower bound
pub const MNIST_3B_W_OUT_MIN: f32 = 0.028;
/// Stage 3B Output (L3) initial excitatory e-prop+ weight upper bound
pub const MNIST_3B_W_OUT_MAX: f32 = 0.032;
/// Number of proximal branches used for L1/S2 -> Output e-prop+ (distributed across 4 proximal branches)
pub const MNIST_OUT_BRANCH_COUNT: usize = 4;
/// Stage 3B relay weight connecting pooling cells cleanly across stages
pub const MNIST_3B_W_POOL_RELAY: f32 = 1.6;
/// Soft upper weight bound for Stage 3A L1 unsupervised features
pub const MNIST_3A_L1_W_MAX: f32 = 0.45;
/// Soft upper weight bound for Stage 3B S1 unsupervised features
pub const MNIST_3B_S1_W_MAX: f32 = 0.45;
/// Soft upper weight bound for Stage 3B S2 unsupervised features
pub const MNIST_3B_S2_W_MAX: f32 = 0.45;
/// Soft upper weight cap on Stage 3A L1 -> Output e-prop+ synapses (sub-NMDA proportional range)
pub const MNIST_3A_OUT_W_MAX: f32 = 0.18;
/// Soft upper weight cap on Stage 3B S2 -> Output e-prop+ synapses (sub-NMDA proportional range)
pub const MNIST_3B_OUT_W_MAX: f32 = 0.25;
/// Constant homeostatic incoming weight budget (sum) per Stage 3A L1 feature neuron
pub const MNIST_3A_L1_WEIGHT_BUDGET: f32 = 7.2;
/// Constant homeostatic incoming weight budget (sum) per Stage 3B S1 feature neuron
pub const MNIST_3B_S1_WEIGHT_BUDGET: f32 = 5.0;
/// Constant homeostatic incoming weight budget (sum) per Stage 3B S2 feature neuron
pub const MNIST_3B_S2_WEIGHT_BUDGET: f32 = 5.0;
/// Base STDP learning rate scaled cleanly with C++ STDP_LEARNING_RATE=3.3
pub const MNIST_STDP_LR: f32 = 1.0;
/// Pre-silent heterosynaptic LTD step on winning unsupervised feature neurons (Mozafari competition)
pub const MNIST_UNSUP_SILENT_LTD_LR: f32 = 0.05;
/// Cold-start floor on punishment scaling factor phi_p calibrated for Mozafari drift equilibrium
pub const MNIST_MIN_PHI_P: f32 = 0.10;
/// Unsupervised S1 warmup image count before opening S2 plasticity in Stage 3B
pub const MNIST_L1_WARMUP_IMAGES: usize = 500;
/// Unsupervised S2 warmup end image index before locking S1/S2 and opening L3 e-prop+
pub const MNIST_L2_WARMUP_END_IMAGES: usize = 2_000;
/// Mozafari reward dopamine pulse magnitude applied on hit trials
pub const MNIST_REWARD_DA_GAIN: f32 = 5.0;
/// Mozafari punishment dopamine pulse magnitude applied on miss trials (eff_miss = 5.0 == eff_hit)
pub const MNIST_PUNISH_DA_GAIN: f32 = 2.5;
/// TD(0) binary reward delivered to RewardCritic on hit trials
pub const MNIST_CRITIC_HIT_REWARD: f32 = 1.0;
/// TD(0) binary reward delivered to RewardCritic on miss trials
pub const MNIST_CRITIC_MISS_REWARD: f32 = 0.0;
/// Sliding outcome window size used by MNIST RewardCritic
pub const MNIST_CRITIC_WINDOW: usize = 100;
/// Homeostatic adaptive threshold increment added to winning feature cells after spiking (mV)
pub const MNIST_THETA_PLUS_MV: f32 = 2.5;
/// Homeostatic adaptive threshold relief lowering quiet feature cell thresholds per silent wave (mV)
pub const MNIST_THETA_RELIEF_MV: f32 = 0.06;
/// Per-image decay factor relaxing feature neuron homeostatic threshold_offset toward 0
pub const MNIST_THETA_DECAY: f32 = 0.994;
/// Shared feature-map threshold increment on winning Stage 3B map (mV)
pub const MNIST_3B_MAP_THETA_PLUS_MV: f32 = 0.25;
/// Shared feature-map threshold relief per quiet trial (mV)
pub const MNIST_3B_MAP_THETA_RELIEF_MV: f32 = 0.08;
/// Maximum allowed positive/negative intrinsic threshold_offset clamp (mV)
pub const MNIST_THETA_CLAMP_MV: f32 = 40.0;
/// Priority weight separating earliest wave spike ticks before branch-drive tie-breaking in map winner selection
pub const MNIST_MAP_WINNER_TICK_WEIGHT: f32 = 1000.0;
/// Packed NMDA threshold keeping linear proximal feature/readout branches sub-NMDA under bursts
pub const MNIST_LINEAR_BRANCH_NMDA_PACKED: u16 = u16::MAX;
/// e-prop+ broadcast learning rate for Stage 3A L1 -> Output readout
pub const MNIST_EPROP_3A_LR: f32 = 0.006;
/// e-prop+ broadcast learning rate for Stage 3B S2 -> Output readout
pub const MNIST_EPROP_3B_LR: f32 = 0.006;
/// Gentle homeostatic weight decay pulling L3 readout synapses toward initial midpoint w_mid
pub const MNIST_EPROP_WEIGHT_DECAY: f32 = 0.0002;
/// Temperature scaling per-class opponent wave score differences in local logistic readout
pub const MNIST_EPROP_SIGMOID_TEMP: f32 = 8.0;
/// Mild positive-class gradient balance in per-class logistic e-prop+ (1.0 preserves symmetric logit scale)
pub const MNIST_EPROP_SIGMOID_POS_WEIGHT: f32 = 1.0;
/// Base monotonic wave score added per genuine somatic spike
pub const MNIST_EPROP_SPIKE_SCORE_BASE: f32 = 8.0;
/// Earliness wave score bonus per tick ahead of readout end
pub const MNIST_EPROP_SPIKE_PHASE_BONUS: f32 = 0.8;
/// Scale integrating proximal dendritic depolarization per tick without refractory sign inversion
pub const MNIST_EPROP_BRANCH_INTEGRAL_SCALE: f32 = 0.04;
/// Upper clamp on Malkin energy budget preventing premature L3 rigidity before 60k images
pub const MNIST_EPROP_MAX_META_BUDGET: f32 = 3.0;
/// Dimensionally scaled Malkin Eq. 29 energy reallocation gain for sub-NMDA L3 e-prop+ weights (prevents Q8.8 underflow)
pub const MNIST_EPROP_MALKIN_GAIN: f32 = 2_500.0;
/// Warmup k-WTA cap per S2 column enforcing sharp motif specialization before L3 training
pub const MNIST_3B_S2_WARMUP_KWTA_K: usize = 1;
/// Post-warmup k winners allowed per S2 column in Stage 3B for richer L3 readout codes
pub const MNIST_3B_S2_KWTA_K: usize = 6;
/// Spatial Z coordinate of Phase 3 retinal Bipolar plane in 3D visualizer
pub const MNIST_Z_RETINA: u16 = 6_000;
/// Spatial Z coordinate of Phase 3 V1/L1 cortical feature columns
pub const MNIST_Z_L1: u16 = 22_000;
/// Spatial Z coordinate of Phase 3 P1/Interneuron layer
pub const MNIST_Z_P1: u16 = 32_000;
/// Spatial Z coordinate of Phase 3 V2/L2 cortical columns
pub const MNIST_Z_L2: u16 = 42_000;
/// Spatial Z coordinate of Phase 3 L3 output decision layer
pub const MNIST_Z_OUTPUT: u16 = 60_000;
/// Golden-angle spiral increment (radians) distributing maps cleanly into 3D cortical cylinders
pub const MNIST_VIS_GOLDEN_ANGLE_RAD: f32 = 2.3999632;
/// 3D cylinder radius for Stage 3A L1 5x5 retinotopic columns
pub const MNIST_VIS_3A_COL_RADIUS: f32 = 2_400.0;
/// 3D cylinder depth span for Stage 3A L1 columns
pub const MNIST_VIS_3A_COL_Z_SPAN: f32 = 16_000.0;
/// 3D cylinder radius for Stage 3B S1 12x12 retinotopic columns
pub const MNIST_VIS_3B_S1_COL_RADIUS: f32 = 1_100.0;
/// 3D cylinder depth span for Stage 3B S1 columns
pub const MNIST_VIS_3B_S1_Z_SPAN: f32 = 7_500.0;
/// 3D cylinder radius for Stage 3B P1 6x6 pooling columns
pub const MNIST_VIS_3B_P1_COL_RADIUS: f32 = 1_600.0;
/// 3D cylinder depth span for Stage 3B P1 columns
pub const MNIST_VIS_3B_P1_Z_SPAN: f32 = 5_500.0;
/// 3D cylinder radius for Stage 3B S2 5x5 retinotopic columns
pub const MNIST_VIS_3B_S2_COL_RADIUS: f32 = 2_600.0;
/// 3D cylinder depth span for Stage 3B S2 columns
pub const MNIST_VIS_3B_S2_Z_SPAN: f32 = 12_000.0;
/// Spatial Y coordinate for excitatory Out_c^+ output neurons in visualizer
pub const MNIST_VIS_OUT_Y_POS: u16 = 30_000;
/// Spatial Y coordinate for opponent Out_c^- output neurons in visualizer
pub const MNIST_VIS_OUT_Y_NEG: u16 = 35_500;
/// Baseline mV offset mapping opponent wave score differences into UI classifier bars (> -50 mV winner gate)
pub const MNIST_VIS_PRED_BASE_MV: f32 = -45.0;
/// Gain scaling opponent wave score differences into UI classifier voltage range
pub const MNIST_VIS_PRED_GAIN: f32 = 1.5;
/// Fraction of 60k MNIST training stream evaluated for the 20%-data few-shot checkpoint
pub const MNIST_FEWSHOT_SPLIT_IMAGES: usize = 12_000;
/// Target unseen t10k accuracy (%) required for Stage 3B Gate 3 Tier 1A (>= 90.0%)
pub const EVAL_AXIS3_STAGE3B_TARGET_ACC: f32 = 90.0;
/// Minimum required 20%-data retention ratio vs full-stream peak accuracy (85%)
pub const EVAL_AXIS3_FEWSHOT_RATIO: f32 = 0.85;
/// Deterministic RNG seed for Phase 3 network construction & stream ordering
pub const MNIST_PIPELINE_SEED: u64 = 1337;
/// Parallel Rayon chunk size for CPU neuron prepare/spike batches
pub const NEURON_PAR_CHUNK_SIZE: usize = 8192;
/// Parallel Rayon chunk size for CPU synapse update batches
pub const SYNAPSE_PAR_CHUNK_SIZE: usize = 65_536;
/// Window spike count above which homeostatic synaptic penalty applies (matches base_neuron.h)
pub const SYNAPSE_SCALING_HIGH: u8 = 25;
/// Window spike count below which homeostatic synaptic recovery applies (matches base_neuron.h)
pub const SYNAPSE_SCALING_LOW: u8 = 1;

// --- Phase 4: NREM Sleep, Continual Retention, Live Perturbations & Gate 4 Constants ---
/// Permanent lesion death reason code (matches base_neuron.h DEATH_LESION)
pub const DEATH_REASON_LESION: u8 = 5;
/// First apical dendritic branch index (branches 12..=15 isolated during NREM sleep)
pub const APICAL_BRANCH_MIN_ID: usize = 12;
/// Environment::wakefulness_multiplier sentinel activating NREM slow-oscillation sleep
pub const NREM_SLEEP_WAKEFULNESS: f32 = -1.0;
/// Gentle depression-biased STDP learning rate active during NREM spontaneous replay
pub const NREM_SLEEP_STDP_LR: f32 = 0.01;
/// Spontaneous thermal noise scale driving cortical NREM up/down slow oscillations
pub const NREM_SLEEP_NOISE_SCALE: f32 = 3.0;
/// Neuromodulator baseline multiplier during NREM sleep (dopamine = 1.0)
pub const NREM_SLEEP_DOPAMINE: f32 = 1.0;
/// NREM sleep block duration (ticks) inside 10-20% sleep-wake duty cycle
pub const NREM_SLEEP_BLOCK_TICKS: u32 = 160;
/// Awake training images between periodic NREM sleep blocks (~4,000-1,0000 ticks -> ~12% duty)
pub const NREM_SLEEP_PERIOD_IMAGES: usize = 250;
/// Order-preserving Massey Eq. 4 power-law downscaling exponent per sleep tick
pub const MASSEY_SLEEP_LAMBDA: f32 = 0.9997;
/// Reference target weight w_tgt for Massey Eq. 4 order-preserving downscaling
pub const MASSEY_TARGET_WEIGHT: f32 = 0.08;
/// Minimum Q8.8 energy budget (2.5 * 256) exempting consolidated spines from Massey decay
pub const NREM_PROTECTED_ENERGY_BUDGET_Q8: u16 = 640;
/// Weight threshold below which low-budget readout synapses are pruned by microglia during sleep
pub const NREM_PRUNE_WEIGHT_THRESH: f32 = 0.022;
/// Weight threshold below which weak background shared S1/S2 feature weights are pruned during sleep
pub const NREM_PRUNE_FEATURE_WEIGHT_THRESH: f32 = 0.018;
/// Upper Q8.8 energy budget threshold (2.03 * 256) eligible for microglia pruning during sleep
pub const NREM_PRUNE_ENERGY_BUDGET_Q8: u16 = 520;
/// Minimum energy budget threshold (> 2.0) marking positively tagged spines for sleep consolidation
pub const NREM_CONSOLIDATION_TAG_THRESH: f32 = 2.01;
/// Minimum fraction of live incoming spines tagged above threshold identifying a trained class column for CREB consolidation
pub const NREM_CONSOL_TAGGED_FRAC: f32 = 0.05;
/// Protein-synthesis consolidation boost added to positively tagged spines during NREM sleep
pub const NREM_CONSOLIDATION_ENERGY_BOOST: f32 = 14.0;
/// Upper Q8.8 budget cap for sleep-consolidated memory spines (higher stiffness ceiling)
pub const MNIST_EPROP_MAX_CONSOL_BUDGET: f32 = 32.0;
/// Mature energy budget (in float Q8.8 units = 513/256) preserving CSR event_index eligibility
pub const MNIST_MATURE_ENERGY_BUDGET: f32 = (MNIST_MATURE_ENERGY_BUDGET_Q8 as f32) / ENERGY_BUDGET_Q8_SCALE;
/// Post-sleep homeostatic excitability tightening (mV) on S2 (0.0 preserves learned feature readout margins)
pub const NREM_POST_SLEEP_THETA_BOOST_MV: f32 = 0.0;
/// Upper cap on cumulative post-sleep homeostatic excitability tightening (mV) on S2
pub const NREM_POST_SLEEP_THETA_CAP_MV: f32 = 0.0;
/// Post-sleep excitability cap (mV) on S1 (0.0 preserves learned V1 feature selectivity)
pub const NREM_POST_SLEEP_S1_THETA_MV: f32 = 0.0;
/// Post-sleep threshold tightening (mV) on retinal Bipolar cells filtering late low-contrast halo noise
pub const NREM_POST_SLEEP_RETINA_THETA_MV: f32 = 10.5;
/// Post-sleep sparsified k-WTA cap per Stage 3B S2 column trimming noisy co-activations (6 -> 4)
pub const MNIST_3B_S2_POST_SLEEP_KWTA_K: usize = 4;
/// Threshold energy budget (above awake L3 cap) separating sleep-consolidated spines from waking spines
pub const MALKIN_CONSOL_THRESHOLD: f32 = MNIST_EPROP_MAX_META_BUDGET;
/// Quadratic/power stiffness gain shielding sleep-consolidated memories during Split-MNIST
pub const MALKIN_CONSOL_STIFF_GAIN: f32 = 2.5;
/// Steepness exponent on consolidated excess energy budget (E - E_consol)^p
pub const MALKIN_CONSOL_STIFF_POWER: f32 = 2.0;
/// Surprise mismatch floor (1 - p_target) triggering biological reconsolidation on reactivated classes
pub const MALKIN_RECONSOL_SURPRISE_THRESH: f32 = 0.35;
/// Fractional relaxation pulling reactivated high-error spines back toward E_0 per miss wave
pub const MALKIN_RECONSOL_RELAX_RATE: f32 = 0.45;
/// Minimum third-factor magnitude triggering L3 e-prop+ synaptic iteration
pub const EPROP_THIRD_FACTOR_EPS: f32 = 1e-6;
/// Pre-synaptic eligibility base floor & span coefficient in L3 wave timing window
pub const EPROP_PRE_ELIG_BASE: f32 = 0.5;
/// Rotation angle (degrees) for live mid-stream geometric perturbation (Axis 5)
pub const PERTURB_ROTATE_45_DEG: f32 = 45.0;
/// Degrees-to-radians conversion factor (pi / 180)
pub const DEG_TO_RAD: f32 = std::f32::consts::PI / 180.0;
/// Fraction of hidden cortical neurons permanently lesioned in Axis 5 lesion probe (10%)
pub const PERTURB_LESION_FRACTION: f32 = 0.10;
/// Deterministic RNG seed selecting lesioned hidden neurons in Axis 5 lesion probe
pub const PERTURB_LESION_SEED: u64 = 4040;
/// Maximum allowed recovery duration (ticks) in Axis 5 live perturbation benchmark
pub const PERTURB_MAX_RECOVERY_TICKS: u32 = 100_000;
/// Maximum MNIST image count fitting within PERTURB_MAX_RECOVERY_TICKS (100k / 40 ticks)
pub const PERTURB_MAX_RECOVERY_IMAGES: usize = 2_500;
/// Highest digit label belonging to Split-MNIST Task A (digits 0..=4)
pub const EVAL_AXIS4_SPLIT_TASK_A_MAX_LABEL: u8 = 4;
/// Unseen Split-MNIST Task A & B training stream cap balancing thorough acquisition and eval runtime
pub const EVAL_AXIS4_TASK_IMAGES: usize = 12_000;
/// Maximum permitted Task A accuracy drop (percentage points) after Task B training
pub const EVAL_AXIS4_MAX_RETENTION_DROP_PP: f32 = 15.0;
/// Minimum retention advantage ratio required over no-sleep/no-metaplasticity ablation (2x)
pub const EVAL_AXIS4_MIN_ABLATION_GAIN_RATIO: f32 = 2.0;
/// Minimum Task B acquisition accuracy (%) ensuring Task A retention is not trivial freeze
pub const EVAL_AXIS4_MIN_TASK_B_ACC: f32 = 75.0;
/// Minimum fraction of pre-perturbation accuracy recovered in Axis 5 (80%)
pub const EVAL_AXIS5_MIN_RECOVERY_RATIO: f32 = 0.80;
/// Sleep block duration (ticks) evaluated in Axis 6 metabolic & spike efficiency benchmark
pub const EVAL_AXIS6_SLEEP_TICKS: u32 = 1_500;
/// Minimum post-sleep 4-term ATP power reduction (%) required in Axis 6
pub const EVAL_AXIS6_MIN_ATP_SAVINGS_PCT: f32 = 15.0;
/// Minimum post-sleep awake firing-rate reduction (%) required in Axis 6
pub const EVAL_AXIS6_MIN_RATE_SAVINGS_PCT: f32 = 15.0;
/// Maximum allowed post-sleep active firing neuron fraction per tick (10%)
pub const EVAL_AXIS6_MAX_ACTIVE_FRAC: f32 = 0.10;
/// Minimum unseen t10k accuracy (%) preserved after NREM sleep (user Stage 3B target)
pub const EVAL_AXIS6_MIN_POST_SLEEP_ACC: f32 = 90.0;
/// Maximum allowed unseen t10k accuracy drop (pp) across a sleep consolidation cycle
pub const EVAL_AXIS6_MAX_ACC_DROP_PP: f32 = 1.0;
/// Percentage scale constant (100.0) for metric reductions and ratios
pub const PERCENT_SCALE_F32: f32 = 100.0;

// --- Run Telemetry & Synaptic Diagnostics Constants ---
/// Block width (images) summarizing rolling learning-curve progression at end of run
pub const DIAG_LEARNING_BLOCK_IMAGES: usize = 500;
/// Detailed per-image progress printout limit at the start of MNIST stream
pub const DIAG_PROGRESS_DETAILED_LIMIT: usize = 200;
/// Image stride for periodic training/inference progress logging after initial window
pub const DIAG_PROGRESS_STEP_IMAGES: usize = 100;
/// Minimum training images required before running unseen t10k snapshot evaluation
pub const DIAG_MIN_TEST_EVAL_IMAGES: usize = 500;
/// Image interval for periodic full-synapse WebSocket broadcast in UI mode
pub const DIAG_UI_SYNAPSE_SYNC_IMAGES: usize = 50;
/// Silent output wave percentage threshold triggering a responsiveness warning
pub const DIAG_SILENT_OUT_WARN_PCT: f32 = 5.0;
/// Minimum per-class unseen recall (%) before flagging class starvation/collapse
pub const DIAG_MIN_CLASS_RECALL_WARN_PCT: f32 = 20.0;
/// Adaptive weight quartile boundary Q1 (25% of observed max weight)
pub const DIAG_WEIGHT_Q1_FRAC: f32 = 0.25;
/// Adaptive weight quartile boundary Q2 (50% of observed max weight)
pub const DIAG_WEIGHT_Q2_FRAC: f32 = 0.50;
/// Adaptive weight quartile boundary Q3 (75% of observed max weight)
pub const DIAG_WEIGHT_Q3_FRAC: f32 = 0.75;
/// Percentile fraction for median synaptic weight (p50)
pub const DIAG_WEIGHT_P50_FRAC: f32 = 0.50;
/// Percentile fraction for 90th-percentile synaptic weight (p90)
pub const DIAG_WEIGHT_P90_FRAC: f32 = 0.90;
/// Tolerance above MIN_SYNAPSE_WEIGHT classifying synapses pinned at weight floor
pub const DIAG_WEIGHT_FLOOR_EPS: f32 = 1e-4;
/// Upper spatial length bound (units) for bin 1 in wiring distribution (< 10)
pub const DIAG_LEN_BIN_1: f32 = 10.0;
/// Upper spatial length bound (units) for bin 2 in wiring distribution (10-20)
pub const DIAG_LEN_BIN_2: f32 = 20.0;
/// Upper spatial length bound (units) for bin 3 in wiring distribution (20-40)
pub const DIAG_LEN_BIN_3: f32 = 40.0;
/// Upper spatial length bound (units) for bin 4 in wiring distribution (40-80)
pub const DIAG_LEN_BIN_4: f32 = 80.0;

// --- Legacy Nursery & Cortical Benchmark Topology Constants ---
/// STDP learning rate multiplier during legacy startup nursery window
pub const NURSERY_STDP_LR: f32 = 0.2;
/// Baseline STDP learning rate after legacy startup nursery window ends
pub const POST_NURSERY_STDP_LR: f32 = 0.1;
/// Baseline STDP learning rate for headless cortical benchmark mode
pub const BENCH_STDP_LR: f32 = 0.01;
/// Baseline thermal noise multiplier for cortical benchmark mode
pub const BENCH_THERMAL_NOISE_SCALE: f32 = 1.0;
/// Number of cortical columns per grid row in 10-column benchmark layout
pub const BENCH_COL_GRID_COLS: usize = 5;
/// X-axis pitch separating neighboring cortical columns in benchmark world space
pub const BENCH_COL_SPACING_X: f32 = 12_000.0;
/// Y-axis pitch separating neighboring cortical column rows in benchmark world space
pub const BENCH_COL_SPACING_Y: f32 = 20_000.0;
/// Spatial coordinate offset anchoring column 0 away from origin boundary
pub const BENCH_COL_ORIGIN_OFFSET: f32 = 10_000.0;
/// Normalization scale (1,000 neurons/column) mapping intra-column layer proportions
pub const BENCH_PROPORTION_SCALE: f32 = 1_000.0;
/// Upper normalized index bound for Layer 6 neurons per cortical column (30%)
pub const BENCH_L6_PROP_MAX: usize = 300;
/// Upper normalized index bound for Layer 5 neurons per cortical column (20%)
pub const BENCH_L5_PROP_MAX: usize = 500;
/// Upper normalized index bound for Layer 4 neurons per cortical column (20%)
pub const BENCH_L4_PROP_MAX: usize = 700;
/// Upper normalized index bound for Layer 2/3 neurons per cortical column (25%)
pub const BENCH_L23_PROP_MAX: usize = 950;
/// Number of neurons grouped into each vertical minicolumn
pub const BENCH_NEURONS_PER_MINICOLUMN: usize = 20;
/// Half-width spatial scatter around column center in benchmark topology (u16 units)
pub const BENCH_LOCAL_SCATTER_SPAN: f32 = 3_000.0;
/// Connection probability within the same cortical minicolumn
pub const BENCH_PROB_MINICOLUMN: f64 = 0.90;
/// Connection probability across adjacent cortical layers within a column
pub const BENCH_PROB_INTRA_COL_ADJ: f64 = 0.80;
/// Background intra-column connection probability across non-adjacent layers
pub const BENCH_PROB_INTRA_COL_SPARSE: f64 = 0.10;
/// Horizontal connection probability across different columns in Layer 2/3
pub const BENCH_PROB_L23_HORIZONTAL: f64 = 0.05;
/// Ultra-sparse long-range inter-column connection probability
pub const BENCH_PROB_LONG_RANGE: f64 = 0.01;
/// Lower clamp on random initial synaptic weights in cortical benchmark generator
pub const BENCH_INIT_WEIGHT_MIN: f32 = 0.5;
/// Upper clamp on random initial synaptic weights in cortical benchmark generator
pub const BENCH_INIT_WEIGHT_MAX: f32 = 10.0;
/// Fraction of neurons pre-seeded to depolarized voltage at benchmark startup
pub const BENCH_PRESEED_PROB: f64 = 0.1;
/// Minimum outgoing connections guaranteed per neuron during orphan wiring pass
pub const BENCH_MIN_OUTGOING_SYNAPSES: usize = 3;
/// Distance-sort penalty deprioritizing out-of-layer orphan wiring targets
pub const BENCH_LAYER_MISMATCH_PENALTY: f32 = 100_000_000.0;
/// Default initial synaptic weight assigned by orphan-prevention rescue pass
pub const BENCH_ORPHAN_SYNAPSE_WEIGHT: f32 = 2.5;

use neuromorphic_engine::engine::constants::*;
use neuromorphic_engine::engine::environment::RewardCritic;
use neuromorphic_engine::engine::ffi::{
    init_neuron, tick_neuron_prepare_cpu, tick_neuron_spike_cpu, tick_synapse_cpu, BaseNeuron,
    Compartment, Environment, NeuronType, Synapse,
};
use neuromorphic_engine::network::graph::NetworkGraph;
use std::mem::{align_of, offset_of, size_of};

/// Shared deterministic neuron seed for standalone kernel unit tests.
const TEST_NEURON_SEED: u32 = 42;
/// Expected size (bytes) of FFI BaseNeuron struct.
const EXPECTED_NEURON_BYTES: usize = 256;
/// Expected alignment (bytes) of FFI BaseNeuron struct.
const EXPECTED_NEURON_ALIGN: usize = 64;
/// Expected size (bytes) of FFI Compartment struct.
const EXPECTED_COMPARTMENT_BYTES: usize = 8;
/// Expected size (bytes) of FFI Synapse struct.
const EXPECTED_SYNAPSE_BYTES: usize = 28;
/// Expected byte offset of Compartment::local_inh_trace.
const OFFSET_COMP_LOCAL_INH_TRACE: usize = 7;
/// Expected byte offset of BaseNeuron::adaptation_w.
const OFFSET_NEURON_ADAPTATION_W: usize = 36;
/// Expected byte offset of BaseNeuron::ema_firing_rate.
const OFFSET_NEURON_EMA_RATE: usize = 40;
/// Expected byte offset of BaseNeuron::total_in_weight.
const OFFSET_NEURON_TOTAL_IN_W: usize = 44;
/// Expected byte offset of BaseNeuron::threshold_offset.
const OFFSET_NEURON_THRESH_OFFSET: usize = 48;
/// Expected byte offset of BaseNeuron::phase_freq.
const OFFSET_NEURON_PHASE_FREQ: usize = 113;
/// Expected byte offset of BaseNeuron::astrocyte_id.
const OFFSET_NEURON_ASTROCYTE_ID: usize = 114;
/// Expected byte offset of Synapse::eligibility_q12.
const OFFSET_SYNAPSE_ELIGIBILITY: usize = 20;
/// Expected byte offset of Synapse::synaptic_cache_q11.
const OFFSET_SYNAPSE_CACHE: usize = 22;
/// Expected byte offset of Synapse::energy_budget_q8.
const OFFSET_SYNAPSE_ENERGY_BUDGET: usize = 24;
/// Zero thermal noise / toxin / light value for deterministic kernel tests.
const ZERO_F32: f32 = 0.0;
/// Single-tick index used for isolated prepare/spike tests.
const TICK_ONE: u32 = 1;
/// Post-grace tick avoiding startup grace-period drain divisor.
const POST_GRACE_TICK: u32 = NETWORK_GRACE_PERIOD_TICKS + 1;
/// Positive additive threshold offset (+10 mV) for dynamic threshold testing.
const TEST_THRESH_OFFSET_MV: f32 = 10.0;
/// Half-capacity ATP level (50.0) staying above K_ATP threshold (35.0) to isolate hunger rise.
const HALF_CAPACITY_ATP: f32 = MAX_ATP * 0.5;
/// Sub-threshold voltage after 10% somatic leak for testing baseline pyramidal firing (-48.0 mV).
const TEST_BASELINE_PRE_LEAK_V: f32 = -45.5;
/// Pre-leak voltage landing around -45.0 mV (fires at full ATP, blocked at 50% ATP hunger).
const TEST_HUNGER_TEST_PRE_LEAK_V: f32 = -42.0;
/// Pre-leak voltage landing around -37.0 mV (fires even under 50% ATP hunger -39.5 mV).
const TEST_HUNGER_SUPRA_PRE_LEAK_V: f32 = -33.0;
/// Positive base activation threshold (+10 mV) verifying sign-safe additive hunger shift.
const TEST_POS_BASE_THRESH_MV: f32 = 10.0;
/// Pre-leak voltage (+20 mV -> +13 mV) verifying positive threshold rises (+22.5 mV) under low ATP.
const TEST_POS_HUNGER_PRE_LEAK_V: f32 = 20.0;
/// Pre-leak voltage (+30 mV -> +24 mV) verifying spike above +22.5 mV shifted threshold.
const TEST_POS_HUNGER_SUPRA_V: f32 = 30.0;
/// Incoming synaptic weight sum (50.0) used to verify 4-term ATP maintenance drain.
const TEST_MAINT_TOTAL_IN_W: f32 = 50.0;
/// Tight floating-point tolerance for exact ATP power budget comparisons.
const ATP_TOLERANCE: f32 = 1e-4;
/// Postsynaptic excitatory test weight above reliability threshold (0.5).
const TEST_RELIABLE_WEIGHT: f32 = 0.5;
/// Initial neurotransmitter buffer equal to bulk spike release.
const TEST_BULK_BUFFER: f32 = 25.0;
/// Saturated dendritic branch voltage (150 mV) yielding zero actual_delta_v for Term 4 check.
const BRANCH_MAX_CLAMP_MV: f32 = 150.0;
/// Expected voltage impact for weight=0.5 excitatory delivery (0.5 * 40.0 = 20.0 mV).
const EXPECTED_DELIVERY_MV: f32 = TEST_RELIABLE_WEIGHT * RECEPTOR_SCALE_CONSTANT;
/// Expected Term 4 ATP cost for weight=0.5 delivery ((20/40) * 0.6 = 0.30).
const EXPECTED_TX_ATP_COST: f32 = (EXPECTED_DELIVERY_MV / RECEPTOR_SCALE_CONSTANT) * ATP_TX_COST_COEFF;
/// Stressed ATP value (20.0) inside (15.0, 35.0) triggering K_ATP without shutdown.
const TEST_KATP_STRESS_ATP: f32 = 20.0;
/// Healthy ATP value (40.0) above ATP_STRESS_THRESHOLD (35.0) for K_ATP control.
const TEST_KATP_HEALTHY_ATP: f32 = 40.0;
/// Borderline sub-spike voltage (-50.0 mV) suppressed by K_ATP hyperpolarizing brake.
const TEST_BORDERLINE_VOLT_MV: f32 = -50.0;
/// Voltage offset used to check resting-state K_ATP pull toward E_K = -80 mV.
const TEST_KATP_REST_CHECK_MV: f32 = -60.0;
/// Pre-populated adaptation_w testing SFA hyperpolarization (-10.0 mV).
const TEST_HIGH_SFA_W: f32 = 100.0;
/// 10 Hz periodic spike interval (100 ms).
const TEST_EMA_INTERVAL_10HZ: u32 = 100;
/// 20 Hz periodic spike interval (50 ms).
const TEST_EMA_INTERVAL_20HZ: u32 = 50;
/// Total ticks (3000 ms = 6 * tau) for EMA firing rate convergence test.
const TEST_EMA_TICKS: u32 = 3000;
/// Minimum expected EMA firing rate (Hz) for 10 Hz train.
const TEST_EMA_10HZ_MIN: f32 = 9.0;
/// Maximum expected EMA firing rate (Hz) for 10 Hz train.
const TEST_EMA_10HZ_MAX: f32 = 11.5;
/// Minimum expected EMA firing rate (Hz) for 20 Hz train.
const TEST_EMA_20HZ_MIN: f32 = 17.0;
/// Custom phase_freq stride (3) tested alongside default 1 and fallback 0.
const TEST_PHASE_FREQ_THREE: u8 = 3;
/// Number of trials for Malkin Eq. 13 probabilistic release test.
const TEST_MALKIN_TRIALS: u32 = 100;
/// Q8.8 budget representing E = 1.0 (p = 0.5 under Eq. 13).
const MALKIN_BUDGET_E1_Q8: u16 = 256;
/// Q8.8 budget representing E = 6.0 (eta_meta = 1/3).
const MALKIN_BUDGET_E6_Q8: u16 = 1536;
/// Minimum probabilistic deliveries out of 100 expected at E = 1.0 (p = 0.5).
const MALKIN_E1_MIN_DELIV: u32 = 25;
/// Maximum probabilistic deliveries out of 100 expected at E = 1.0 (p = 0.5).
const MALKIN_E1_MAX_DELIV: u32 = 75;
/// Unit excitatory weight for Malkin & 3-factor STDP pairing tests.
const TEST_UNIT_WEIGHT: f32 = 1.0;
/// STDP learning rate used in synapse plasticity unit tests.
const TEST_STDP_LR: f32 = 0.1;
/// Maximum expected metaplasticity stiffness ratio (E=6 vs E=2, theoretical 1/3).
const TEST_META_MAX_RATIO: f32 = 0.45;
/// Initial branch local_inh_trace (200) verifying 0.85 per-tick decay.
const TEST_INH_TRACE_INIT: u8 = 200;
/// Expected local_inh_trace after 1 tick of 0.85 decay (floor(200 * 0.85) = 170).
const TEST_INH_TRACE_TICK1: u8 = 170;
/// Expected local_inh_trace after 2 ticks of 0.85 decay (floor(170 * 0.85) = 144).
const TEST_INH_TRACE_TICK2: u8 = 144;
/// Elevated target EMA firing rate (25 Hz > 10 Hz) driving iSTDP potentiation.
const TEST_ISTDP_HIGH_RATE_HZ: f32 = 25.0;
/// Depressed target EMA firing rate (2 Hz < 10 Hz) driving iSTDP depression.
const TEST_ISTDP_LOW_RATE_HZ: f32 = 2.0;
/// Decay window (250 ticks = tau_e) verifying 1/e eligibility retention.
const TEST_ELIGIBILITY_DECAY_TICKS: u32 = 250;
/// Low AMPK-stress ATP level (30.0 <= 35.0) freezing L-LTP consolidation.
const TEST_AMPK_STRESS_ATP: f32 = 30.0;
/// Minimum relative weight boost when synaptic_cache_q11 > 0 contributes to delivery.
const TEST_CACHE_DELIVERY_MIN_RATIO: f32 = 1.0;
/// STDP learning rate amplifying single-pair consolidation for Malkin Eq. 29 LSB visibility.
const TEST_MALKIN_HIGH_STDP_LR: f32 = 1.5;
/// Sub-NMDA excitatory weight (+10 mV) keeping branch EPSPs below NMDA threshold during GABA gating.
const TEST_SUB_NMDA_WEIGHT: f32 = 0.25;
/// Settling ticks allowing dendritic traces to decay cleanly before causal pairing.
const TEST_TRACE_SETTLE_TICKS: u32 = 100;
/// Causal post-spike lag (ticks) matching 2-tick myelinated synaptic latency.
const TEST_PAIR_CAUSAL_LAG_TICKS: u32 = 4;
/// Minimum retained eligibility fraction after 250 ms tau_e decay (theoretical 0.368).
const TEST_ELIG_DECAY_MIN_RATIO: f32 = 0.30;
/// Maximum retained eligibility fraction after 250 ms tau_e decay (theoretical 0.368).
const TEST_ELIG_DECAY_MAX_RATIO: f32 = 0.44;
/// Minimum ratio separating resting and K_ATP-stressed neuron max_atp clamp.
const TEST_KATP_MAX_ATP_DIVISOR: f32 = 0.99;
/// Minimum mV depolarization confirming synaptic delivery occurred in Malkin reliability trials.
const TEST_DELIVERY_EPSP_MIN_MV: f32 = 1.0;
/// Maximum allowed GABA-gated branch eligibility denominator factor (<= 1/4 of ungated branch).
const TEST_GABA_SUPPRESSION_FACTOR: i16 = 4;
/// Tight tolerance for L-LTP protein-synthesis ATP deduction accounting for sub-tick recovery.
const TEST_LLTP_ATP_TOLERANCE: f32 = 1e-3;
/// Tight tolerance for Mozafari R-STDP asymmetric delta assertions.
const TEST_MOZAFARI_TOLERANCE: f32 = 1e-7;
/// Target TD(0) sample reward used in RewardCritic verification.
const TEST_CRITIC_SAMPLE_REWARD: f32 = 1.0;
/// Target TD(0) sample state value V(t) used in RewardCritic verification.
const TEST_CRITIC_SAMPLE_VALUE: f32 = 2.0;
/// Expected Mozafari phi_r after 1 miss + 3 hits in 4-slot window.
const TEST_MOZAFARI_PHI_R_QUARTER: f32 = 0.25;
/// Expected Mozafari phi_p after 1 miss + 3 hits in 4-slot window.
const TEST_MOZAFARI_PHI_P_THREE_QUARTERS: f32 = 0.75;
/// Natural normoxic ATP recovery ticks allowing AMPK/mTOR gate to open cleanly.
const TEST_AMPK_RECOVERY_TICKS: u32 = 150;
/// Astrocyte diffusion D_G used in depleted-tile rescue comparison.
const TEST_ASTRO_DG: f32 = 0.1;
/// Astrocyte-neuron exchange rate D_S used in depleted-tile rescue comparison.
const TEST_ASTRO_DS: f32 = 0.05;
/// Ticks run to verify diffusive astrocyte rescue from depleted tile 0.
const TEST_ASTRO_TICKS: u32 = 20;
/// Two-sided TD discount factor used in RewardCritic unit verification.
const TEST_CRITIC_GAMMA: f32 = 0.9;
/// TD baseline learning rate used in RewardCritic unit verification.
const TEST_CRITIC_LR: f32 = 0.2;
/// Sliding outcome window length used in RewardCritic unit verification.
const TEST_CRITIC_WIN: usize = 4;

fn clean_env(dopamine: f32, stdp_lr: f32, wakefulness: f32) -> Environment {
    Environment {
        global_oxygen_level: DEFAULT_OXYGEN,
        global_glucose_level: DEFAULT_GLUCOSE,
        dopamine_multiplier: dopamine,
        toxin_levels: DEFAULT_TOXINS,
        light_level: DEFAULT_LIGHT,
        stdp_learning_rate: stdp_lr,
        wakefulness_multiplier: wakefulness,
        thermal_noise_scale: ZERO_F32,
    }
}

fn pack_v(v: f32) -> u16 {
    ((v + MAX_COORD) * MAX_COORD).clamp(ZERO_F32, MAX_U16_AS_F32) as u16
}

fn unpack_v(packed: u16) -> f32 {
    (packed as f32) / MAX_COORD - MAX_COORD
}

/// Verifies Phase 2 zero-byte-growth FFI struct layouts, field offsets, Default impls, and init_neuron defaults.
#[test]
fn test_phase2_ffi_layouts_and_defaults() {
    assert_eq!(size_of::<Compartment>(), EXPECTED_COMPARTMENT_BYTES);
    assert_eq!(offset_of!(Compartment, local_inh_trace), OFFSET_COMP_LOCAL_INH_TRACE);
    assert_eq!(size_of::<BaseNeuron>(), EXPECTED_NEURON_BYTES);
    assert_eq!(align_of::<BaseNeuron>(), EXPECTED_NEURON_ALIGN);
    assert_eq!(offset_of!(BaseNeuron, adaptation_w), OFFSET_NEURON_ADAPTATION_W);
    assert_eq!(offset_of!(BaseNeuron, ema_firing_rate), OFFSET_NEURON_EMA_RATE);
    assert_eq!(offset_of!(BaseNeuron, total_in_weight), OFFSET_NEURON_TOTAL_IN_W);
    assert_eq!(offset_of!(BaseNeuron, threshold_offset), OFFSET_NEURON_THRESH_OFFSET);
    assert_eq!(offset_of!(BaseNeuron, phase_freq), OFFSET_NEURON_PHASE_FREQ);
    assert_eq!(offset_of!(BaseNeuron, astrocyte_id), OFFSET_NEURON_ASTROCYTE_ID);
    assert_eq!(size_of::<Synapse>(), EXPECTED_SYNAPSE_BYTES);
    assert_eq!(offset_of!(Synapse, eligibility_q12), OFFSET_SYNAPSE_ELIGIBILITY);
    assert_eq!(offset_of!(Synapse, synaptic_cache_q11), OFFSET_SYNAPSE_CACHE);
    assert_eq!(offset_of!(Synapse, energy_budget_q8), OFFSET_SYNAPSE_ENERGY_BUDGET);

    let comp = Compartment::default();
    assert_eq!(comp.branch_type, BRANCH_TYPE_EMPTY);
    assert_eq!(comp.voltage, RESTING_VOLTAGE_PACKED);
    assert_eq!(comp.nmda_threshold, NMDA_THRESHOLD_PACKED);
    assert_eq!(comp.local_trace, 0);
    assert_eq!(comp.local_inh_trace, 0);

    let syn = Synapse::default();
    assert_eq!(syn.energy_budget_q8, DEFAULT_ENERGY_BUDGET_Q8);
    assert_eq!(syn.eligibility_q12, 0);
    assert_eq!(syn.synaptic_cache_q11, 0);
    assert_eq!(syn.weight, ZERO_F32);

    let mut neuron = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe { init_neuron(&mut neuron, 1, NeuronType::Pyramidal, TEST_NEURON_SEED) };
    assert_eq!(neuron.phase_freq, DEFAULT_PHASE_FREQ);
    assert_eq!(neuron.astrocyte_id, 0);
    assert_eq!(neuron.adaptation_w, ZERO_F32);
    assert_eq!(neuron.ema_firing_rate, ZERO_F32);
    assert_eq!(neuron.total_in_weight, ZERO_F32);
    assert_eq!(neuron.threshold_offset, ZERO_F32);
    assert_eq!(neuron.branches[0].local_inh_trace, 0);
}

/// Verifies compute_dynamic_threshold shifts additively by threshold_offset and sign-safe ATP hunger ratio.
#[test]
fn test_dynamic_threshold_offset_and_energy_ratio() {
    let env = clean_env(DEFAULT_DOPAMINE, ZERO_F32, WAKEFULNESS_BASELINE);

    // 1) Baseline offset=0.0 fires at -48 mV while threshold_offset=+10 mV (-42 mV) blocks it.
    let mut n_base = unsafe { std::mem::zeroed::<BaseNeuron>() };
    let mut n_shift = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe {
        init_neuron(&mut n_base, 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut n_shift, 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
    }
    for n in [&mut n_base, &mut n_shift] {
        n.resting_voltage = RESTING_VOLTAGE;
        n.activation_threshold = PYRAMIDAL_THRESHOLD;
        n.leak_coeff = 1.0;
        n.max_atp = MAX_ATP;
        n.energy_atp = MAX_ATP;
        n.current_voltage = TEST_BASELINE_PRE_LEAK_V;
    }
    n_shift.threshold_offset = TEST_THRESH_OFFSET_MV;
    unsafe {
        tick_neuron_prepare_cpu(&mut n_base, env, TICK_ONE);
        tick_neuron_spike_cpu(&mut n_base, env, TICK_ONE);
        tick_neuron_prepare_cpu(&mut n_shift, env, TICK_ONE);
        tick_neuron_spike_cpu(&mut n_shift, env, TICK_ONE);
    }
    assert_eq!(n_base.last_spike_tick, TICK_ONE);
    assert_eq!(n_shift.last_spike_tick, 0);

    // 2) 50% ATP (> 35 so K_ATP is off) raises threshold by +12.5 mV (-52 -> -39.5 mV).
    let mut n_low_sub = unsafe { std::mem::zeroed::<BaseNeuron>() };
    let mut n_low_sup = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe {
        init_neuron(&mut n_low_sub, 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut n_low_sup, 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
    }
    for n in [&mut n_low_sub, &mut n_low_sup] {
        n.resting_voltage = RESTING_VOLTAGE;
        n.activation_threshold = PYRAMIDAL_THRESHOLD;
        n.leak_coeff = 1.0;
        n.max_atp = MAX_ATP;
        n.energy_atp = HALF_CAPACITY_ATP;
    }
    n_low_sub.current_voltage = TEST_HUNGER_TEST_PRE_LEAK_V;
    n_low_sup.current_voltage = TEST_HUNGER_SUPRA_PRE_LEAK_V;
    unsafe {
        tick_neuron_prepare_cpu(&mut n_low_sub, env, TICK_ONE);
        tick_neuron_spike_cpu(&mut n_low_sub, env, TICK_ONE);
        tick_neuron_prepare_cpu(&mut n_low_sup, env, TICK_ONE);
        tick_neuron_spike_cpu(&mut n_low_sup, env, TICK_ONE);
    }
    assert_eq!(n_low_sub.last_spike_tick, 0);
    assert_eq!(n_low_sup.last_spike_tick, TICK_ONE);

    // 3) Positive base threshold (+10 mV) rises monotonically to +22.5 mV at 50% ATP.
    let mut n_pos_sub = unsafe { std::mem::zeroed::<BaseNeuron>() };
    let mut n_pos_sup = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe {
        init_neuron(&mut n_pos_sub, 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut n_pos_sup, 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
    }
    for n in [&mut n_pos_sub, &mut n_pos_sup] {
        n.resting_voltage = RESTING_VOLTAGE;
        n.activation_threshold = TEST_POS_BASE_THRESH_MV;
        n.leak_coeff = 1.0;
        n.max_atp = MAX_ATP;
        n.energy_atp = HALF_CAPACITY_ATP;
    }
    n_pos_sub.current_voltage = TEST_POS_HUNGER_PRE_LEAK_V;
    n_pos_sup.current_voltage = TEST_POS_HUNGER_SUPRA_V;
    unsafe {
        tick_neuron_prepare_cpu(&mut n_pos_sub, env, TICK_ONE);
        tick_neuron_spike_cpu(&mut n_pos_sub, env, TICK_ONE);
        tick_neuron_prepare_cpu(&mut n_pos_sup, env, TICK_ONE);
        tick_neuron_spike_cpu(&mut n_pos_sup, env, TICK_ONE);
    }
    assert_eq!(n_pos_sub.last_spike_tick, 0);
    assert_eq!(n_pos_sup.last_spike_tick, TICK_ONE);
}

/// Verifies all 4 terms of the physical ATP power budget plus L-LTP protein-synthesis consolidation cost.
#[test]
fn test_four_term_atp_power_budget() {
    let env = clean_env(DEFAULT_DOPAMINE, ZERO_F32, WAKEFULNESS_BASELINE);

    // Terms 1 & 2: Base somatic leak + incoming weight maintenance at post-grace tick.
    let mut n_zero = unsafe { std::mem::zeroed::<BaseNeuron>() };
    let mut n_weighted = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe {
        init_neuron(&mut n_zero, 2, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut n_weighted, 2, NeuronType::Pyramidal, TEST_NEURON_SEED);
    }
    n_zero.max_atp = MAX_ATP;
    n_zero.energy_atp = MAX_ATP;
    n_weighted.max_atp = MAX_ATP;
    n_weighted.energy_atp = MAX_ATP;
    n_weighted.total_in_weight = TEST_MAINT_TOTAL_IN_W;
    unsafe {
        tick_neuron_prepare_cpu(&mut n_zero, env, POST_GRACE_TICK);
        tick_neuron_prepare_cpu(&mut n_weighted, env, POST_GRACE_TICK);
    }
    let drain_zero = MAX_ATP - n_zero.energy_atp;
    let drain_weighted = MAX_ATP - n_weighted.energy_atp;
    assert!((drain_zero - BASELINE_LEAK_RATE).abs() < ATP_TOLERANCE);
    assert!(
        ((drain_weighted - drain_zero) - TEST_MAINT_TOTAL_IN_W * ATP_WEIGHT_MAINT_COEFF).abs()
            < ATP_TOLERANCE
    );

    // Term 3: Action potential deducts ATP_SPIKE_COST.
    let mut n_spike = n_zero;
    n_spike.current_voltage = FORCED_SPIKE_VOLTAGE;
    let pre_spike_atp = n_spike.energy_atp;
    unsafe { tick_neuron_spike_cpu(&mut n_spike, env, POST_GRACE_TICK) };
    assert!((pre_spike_atp - n_spike.energy_atp - ATP_SPIKE_COST).abs() < ATP_TOLERANCE);

    // Term 4: Synaptic delivery deducts ATP proportional to realized voltage excursion.
    let mut neurons_tx = [unsafe { std::mem::zeroed::<BaseNeuron>() }; 2];
    unsafe {
        init_neuron(&mut neurons_tx[0], 0, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut neurons_tx[1], 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
    }
    neurons_tx[1].max_atp = MAX_ATP;
    neurons_tx[1].energy_atp = MAX_ATP;
    neurons_tx[1].active_branches_mask |= 1;
    neurons_tx[1].branches[0].branch_type = BRANCH_TYPE_BASAL;
    neurons_tx[1].branches[0].voltage = RESTING_VOLTAGE_PACKED;

    let mut syn = Synapse {
        source_id: 0,
        target_id: 1,
        weight: TEST_RELIABLE_WEIGHT,
        neurotransmitter_buffer: TEST_BULK_BUFFER,
        ticks_until_delivery: 0,
        ..Default::default()
    };
    unsafe { tick_synapse_cpu(&mut syn, neurons_tx.as_mut_ptr(), env, POST_GRACE_TICK) };
    assert!((MAX_ATP - neurons_tx[1].energy_atp - EXPECTED_TX_ATP_COST).abs() < ATP_TOLERANCE);

    // When target branch is already clamped at max voltage, realized delta_v == 0 -> zero Term 4 cost.
    neurons_tx[1].energy_atp = MAX_ATP;
    neurons_tx[1].branches[0].voltage = pack_v(BRANCH_MAX_CLAMP_MV);
    syn.neurotransmitter_buffer = TEST_BULK_BUFFER;
    unsafe { tick_synapse_cpu(&mut syn, neurons_tx.as_mut_ptr(), env, POST_GRACE_TICK + 1) };
    assert!((MAX_ATP - neurons_tx[1].energy_atp).abs() < ATP_TOLERANCE);

    // L-LTP consolidation cost: compare dopamine = HIGH_DOPAMINE (consolidates) vs 0.0 (no flush).
    let mut base_graph = NetworkGraph::new();
    let src = base_graph.add_neuron(NeuronType::Pyramidal) as usize;
    let tgt = base_graph.add_neuron(NeuronType::Pyramidal) as usize;
    base_graph.neurons[src].column_id = 0;
    base_graph.neurons[src].axonal_delay = 1;
    base_graph.neurons[tgt].column_id = 1;
    base_graph.neurons[tgt].active_branches_mask |= 1;
    base_graph.neurons[tgt].branches[0].branch_type = BRANCH_TYPE_BASAL;
    base_graph.connect(src as u32, tgt as u32, TEST_UNIT_WEIGHT, 0, false, true);
    base_graph.set_astrocyte_diffusion(ZERO_F32, ZERO_F32);

    let run_pair = |dopamine: f32| -> (f32, f32) {
        let mut graph = base_graph.clone();
        let pair_env = clean_env(dopamine, TEST_STDP_LR, WAKEFULNESS_BASELINE);
        // Fire target once at tick 1 so spikes_in_last_window >= 1 genuinely without SYNAPSE_RECOVERY.
        graph.neurons[tgt].current_voltage = FORCED_SPIKE_VOLTAGE;
        for t in TICK_ONE..=TEST_TRACE_SETTLE_TICKS {
            graph.tick(t, pair_env);
        }
        graph.neurons[src].current_voltage = FORCED_SPIKE_VOLTAGE;
        for t in (TEST_TRACE_SETTLE_TICKS + 1)..=(TEST_TRACE_SETTLE_TICKS + TEST_PAIR_CAUSAL_LAG_TICKS) {
            graph.tick(t, pair_env);
        }
        graph.neurons[tgt].current_voltage = FORCED_SPIKE_VOLTAGE;
        graph.tick(TEST_TRACE_SETTLE_TICKS + TEST_PAIR_CAUSAL_LAG_TICKS + 1, pair_env);
        (graph.neurons[tgt].energy_atp, graph.synapses[0].weight - TEST_UNIT_WEIGHT)
    };
    let (atp_no_da, dw_no_da) = run_pair(ZERO_F32);
    let (atp_hi_da, dw_hi_da) = run_pair(HIGH_DOPAMINE);
    assert_eq!(dw_no_da, ZERO_F32);
    assert!(dw_hi_da > CACHE_CONSOLIDATION_THRESH);
    assert!((atp_no_da - atp_hi_da - ATP_LLTP_COST_COEFF * dw_hi_da).abs() < TEST_LLTP_ATP_TOLERANCE);
}

/// Verifies K_ATP hyperpolarizing brake (with photoreceptor exemption), SFA, EMA rate, and phase_freq stride.
#[test]
fn test_katp_brake_sfa_ema_and_phase_freq() {
    let env = clean_env(DEFAULT_DOPAMINE, ZERO_F32, WAKEFULNESS_BASELINE);

    // (a) K_ATP brake pulls resting voltage toward E_K = -80 mV and blocks borderline firing.
    let mut n_stress = unsafe { std::mem::zeroed::<BaseNeuron>() };
    let mut n_healthy = unsafe { std::mem::zeroed::<BaseNeuron>() };
    let mut n_photo = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe {
        init_neuron(&mut n_stress, 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut n_healthy, 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut n_photo, 2, NeuronType::Photoreceptor, TEST_NEURON_SEED);
    }
    n_stress.energy_atp = TEST_KATP_STRESS_ATP;
    n_stress.current_voltage = TEST_KATP_REST_CHECK_MV;
    n_healthy.energy_atp = TEST_KATP_HEALTHY_ATP;
    n_healthy.current_voltage = TEST_KATP_REST_CHECK_MV;
    n_photo.energy_atp = TEST_KATP_STRESS_ATP;
    n_photo.current_voltage = TEST_KATP_REST_CHECK_MV;
    unsafe {
        tick_neuron_spike_cpu(&mut n_stress, env, TICK_ONE);
        tick_neuron_spike_cpu(&mut n_healthy, env, TICK_ONE);
        tick_neuron_spike_cpu(&mut n_photo, env, TICK_ONE);
    }
    assert!(n_stress.current_voltage < n_healthy.current_voltage);
    assert!(n_photo.current_voltage > n_stress.current_voltage);

    // Borderline spike suppression under K_ATP brake.
    n_stress.energy_atp = TEST_KATP_STRESS_ATP;
    n_stress.current_voltage = TEST_BORDERLINE_VOLT_MV;
    n_stress.activation_threshold = PYRAMIDAL_THRESHOLD;
    n_stress.max_atp = TEST_KATP_STRESS_ATP / TEST_KATP_MAX_ATP_DIVISOR;
    unsafe { tick_neuron_spike_cpu(&mut n_stress, env, TICK_ONE + 1) };
    assert_eq!(n_stress.last_spike_tick, 0);

    // (b) SFA increments adaptation_w by 1.0, decays at SFA_DECAY, and hyperpolarizes borderline spike.
    let mut n_sfa = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe { init_neuron(&mut n_sfa, 3, NeuronType::Pyramidal, TEST_NEURON_SEED) };
    n_sfa.current_voltage = FORCED_SPIKE_VOLTAGE;
    unsafe { tick_neuron_spike_cpu(&mut n_sfa, env, TICK_ONE) };
    assert!((n_sfa.adaptation_w - SFA_SPIKE_JUMP).abs() < ATP_TOLERANCE);
    unsafe { tick_neuron_prepare_cpu(&mut n_sfa, env, TICK_ONE + 1) };
    assert!((n_sfa.adaptation_w - SFA_SPIKE_JUMP * SFA_DECAY).abs() < ATP_TOLERANCE);

    n_sfa.refractory_time_left = ZERO_F32;
    n_sfa.energy_atp = MAX_ATP;
    n_sfa.max_atp = MAX_ATP;
    n_sfa.activation_threshold = PYRAMIDAL_THRESHOLD;
    n_sfa.adaptation_w = TEST_HIGH_SFA_W;
    n_sfa.current_voltage = TEST_BORDERLINE_VOLT_MV;
    unsafe { tick_neuron_spike_cpu(&mut n_sfa, env, TICK_ONE + 2) };
    assert_eq!(n_sfa.last_spike_tick, TICK_ONE);

    // (c) EMA firing rate converges near 10 Hz vs > 17 Hz for 10 Hz vs 20 Hz spike trains.
    let run_ema = |interval: u32| -> f32 {
        let mut n = unsafe { std::mem::zeroed::<BaseNeuron>() };
        unsafe { init_neuron(&mut n, 4, NeuronType::Pyramidal, TEST_NEURON_SEED) };
        for tick in TICK_ONE..=TEST_EMA_TICKS {
            n.energy_atp = n.max_atp;
            unsafe { tick_neuron_prepare_cpu(&mut n, env, tick) };
            if tick % interval == 0 {
                n.refractory_time_left = ZERO_F32;
                n.current_voltage = FORCED_SPIKE_VOLTAGE;
            }
            unsafe { tick_neuron_spike_cpu(&mut n, env, tick) };
        }
        n.ema_firing_rate
    };
    let rate_10 = run_ema(TEST_EMA_INTERVAL_10HZ);
    let rate_20 = run_ema(TEST_EMA_INTERVAL_20HZ);
    assert!(rate_10 >= TEST_EMA_10HZ_MIN && rate_10 <= TEST_EMA_10HZ_MAX);
    assert!(rate_20 > TEST_EMA_20HZ_MIN);

    // (d) phase_freq advances internal_phase mod 256 with fallback 1 when 0.
    let mut n_p1 = unsafe { std::mem::zeroed::<BaseNeuron>() };
    let mut n_p3 = unsafe { std::mem::zeroed::<BaseNeuron>() };
    let mut n_p0 = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe {
        init_neuron(&mut n_p1, 5, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut n_p3, 6, NeuronType::Pyramidal, TEST_NEURON_SEED);
        init_neuron(&mut n_p0, 7, NeuronType::Pyramidal, TEST_NEURON_SEED);
    }
    n_p3.phase_freq = TEST_PHASE_FREQ_THREE;
    n_p0.phase_freq = 0;
    n_p1.internal_phase = (PHASE_CYCLE_PERIOD - 1) as u8;
    n_p3.internal_phase = (PHASE_CYCLE_PERIOD - 1) as u8;
    unsafe {
        tick_neuron_prepare_cpu(&mut n_p1, env, TICK_ONE);
        tick_neuron_prepare_cpu(&mut n_p3, env, TICK_ONE);
        tick_neuron_prepare_cpu(&mut n_p0, env, TICK_ONE);
    }
    assert_eq!(n_p1.internal_phase, 0);
    assert_eq!(n_p3.internal_phase, (TEST_PHASE_FREQ_THREE - 1));
    assert_eq!(n_p0.internal_phase, DEFAULT_PHASE_FREQ);
}

/// Verifies Malkin Eq. 13 release reliability, metaplasticity stiffness, and Eq. 29 budget reallocation.
#[test]
fn test_malkin_reliability_metaplasticity_and_reallocation() {
    let env = clean_env(DEFAULT_DOPAMINE, ZERO_F32, WAKEFULNESS_BASELINE);

    // (a) Release reliability: E=2.0 -> 100%, E=1.0 -> ~50%, E=0.0 -> 0%.
    let count_deliveries = |budget_q8: u16| -> u32 {
        let mut neurons = [unsafe { std::mem::zeroed::<BaseNeuron>() }; 2];
        unsafe {
            init_neuron(&mut neurons[0], 0, NeuronType::Pyramidal, TEST_NEURON_SEED);
            init_neuron(&mut neurons[1], 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
        }
        neurons[1].active_branches_mask |= 1;
        neurons[1].branches[0].branch_type = BRANCH_TYPE_BASAL;
        let mut delivered = 0u32;
        for t in TICK_ONE..=TEST_MALKIN_TRIALS {
            neurons[1].energy_atp = MAX_ATP;
            neurons[1].branches[0].voltage = RESTING_VOLTAGE_PACKED;
            let mut syn = Synapse {
                source_id: 0,
                target_id: 1,
                weight: TEST_UNIT_WEIGHT,
                neurotransmitter_buffer: TEST_BULK_BUFFER,
                energy_budget_q8: budget_q8,
                ticks_until_delivery: 0,
                ..Default::default()
            };
            unsafe { tick_synapse_cpu(&mut syn, neurons.as_mut_ptr(), env, t) };
            if unpack_v(neurons[1].branches[0].voltage) > RESTING_VOLTAGE + TEST_DELIVERY_EPSP_MIN_MV {
                delivered += 1;
            }
        }
        delivered
    };
    assert_eq!(count_deliveries(DEFAULT_ENERGY_BUDGET_Q8), TEST_MALKIN_TRIALS);
    let e1_count = count_deliveries(MALKIN_BUDGET_E1_Q8);
    assert!(e1_count >= MALKIN_E1_MIN_DELIV && e1_count <= MALKIN_E1_MAX_DELIV);
    assert_eq!(count_deliveries(0), 0);

    // (b) & (c) Metaplasticity stiffness (E=6.0 vs E=2.0) and Eq. 29 budget reallocation on consolidation.
    let run_malkin_ltp = |budget_q8: u16| -> (f32, u16) {
        let mut graph = NetworkGraph::new();
        let src = graph.add_neuron(NeuronType::Pyramidal) as usize;
        let tgt = graph.add_neuron(NeuronType::Pyramidal) as usize;
        graph.neurons[src].column_id = 0;
        graph.neurons[src].axonal_delay = 1;
        graph.neurons[tgt].column_id = 1;
        graph.neurons[tgt].active_branches_mask |= 1;
        graph.neurons[tgt].branches[0].branch_type = BRANCH_TYPE_BASAL;
        graph.connect(src as u32, tgt as u32, TEST_UNIT_WEIGHT, 0, false, true);
        graph.synapses[0].energy_budget_q8 = budget_q8;

        let pair_env = clean_env(HIGH_DOPAMINE, TEST_MALKIN_HIGH_STDP_LR, WAKEFULNESS_BASELINE);
        graph.neurons[src].current_voltage = FORCED_SPIKE_VOLTAGE;
        for t in TICK_ONE..=TEST_PAIR_CAUSAL_LAG_TICKS {
            graph.tick(t, pair_env);
        }
        graph.neurons[tgt].current_voltage = FORCED_SPIKE_VOLTAGE;
        graph.tick(TEST_PAIR_CAUSAL_LAG_TICKS + 1, pair_env);
        (graph.synapses[0].weight - TEST_UNIT_WEIGHT, graph.synapses[0].energy_budget_q8)
    };
    let (dw_e2, new_q8_e2) = run_malkin_ltp(DEFAULT_ENERGY_BUDGET_Q8);
    let (dw_e6, _) = run_malkin_ltp(MALKIN_BUDGET_E6_Q8);
    assert!(dw_e2 > CACHE_CONSOLIDATION_THRESH);
    assert!(dw_e6 > ZERO_F32 && dw_e6 < dw_e2 * TEST_META_MAX_RATIO);

    let e_old = (DEFAULT_ENERGY_BUDGET_Q8 as f32) / ENERGY_BUDGET_Q8_SCALE;
    let e_pow = e_old.powf(MALKIN_POWER_EXP)
        + MALKIN_REALLOC_GAIN * (dw_e2 * dw_e2) / (TEST_UNIT_WEIGHT + MALKIN_WEIGHT_EPS);
    let expected_q8 = (e_pow.powf(MALKIN_INV_EXP) * ENERGY_BUDGET_Q8_SCALE).round() as u16;
    assert!(new_q8_e2 > DEFAULT_ENERGY_BUDGET_Q8);
    assert!((new_q8_e2 as i32 - expected_q8 as i32).abs() <= 1);
}

/// Verifies branch-local GABA decay, selective dendritic STDP suppression, and Vogels/Massey iSTDP.
#[test]
fn test_branch_gaba_gating_and_homeostatic_istdp() {
    let env = clean_env(DEFAULT_DOPAMINE, TEST_STDP_LR, WAKEFULNESS_BASELINE);

    // (a) Branch local_inh_trace decays at BRANCH_INH_TRACE_DECAY (0.85) per tick.
    let mut n_inh = unsafe { std::mem::zeroed::<BaseNeuron>() };
    unsafe { init_neuron(&mut n_inh, 1, NeuronType::Pyramidal, TEST_NEURON_SEED) };
    n_inh.active_branches_mask |= 1;
    n_inh.branches[0].branch_type = BRANCH_TYPE_BASAL;
    n_inh.branches[0].local_inh_trace = TEST_INH_TRACE_INIT;
    unsafe { tick_neuron_prepare_cpu(&mut n_inh, env, TICK_ONE) };
    assert_eq!(n_inh.branches[0].local_inh_trace, TEST_INH_TRACE_TICK1);
    unsafe { tick_neuron_prepare_cpu(&mut n_inh, env, TICK_ONE + 1) };
    assert_eq!(n_inh.branches[0].local_inh_trace, TEST_INH_TRACE_TICK2);

    // (b) GABA delivery onto branch 0 suppresses excitatory eligibility on branch 0 while branch 1 learns.
    let mut graph = NetworkGraph::new();
    let exc_src = graph.add_neuron(NeuronType::Pyramidal) as usize;
    let inh_src = graph.add_neuron(NeuronType::Interneuron) as usize;
    let tgt = graph.add_neuron(NeuronType::Pyramidal) as usize;
    graph.neurons[exc_src].column_id = 0;
    graph.neurons[inh_src].column_id = 1;
    graph.neurons[tgt].column_id = 2;
    // Use sub-NMDA excitatory weight (+10 mV) so branch EPSPs stay below -50 mV NMDA spike.
    graph.connect(exc_src as u32, tgt as u32, TEST_SUB_NMDA_WEIGHT, 0, false, true);
    graph.connect(exc_src as u32, tgt as u32, TEST_SUB_NMDA_WEIGHT, 1, false, true);
    graph.connect(inh_src as u32, tgt as u32, TEST_UNIT_WEIGHT, 0, true, true);

    let gaba_env = clean_env(ZERO_F32, TEST_STDP_LR, WAKEFULNESS_BASELINE);
    graph.neurons[exc_src].current_voltage = FORCED_SPIKE_VOLTAGE;
    graph.neurons[inh_src].current_voltage = FORCED_SPIKE_VOLTAGE;
    graph.tick(TICK_ONE, gaba_env);
    graph.tick(TICK_ONE + 1, gaba_env);
    graph.neurons[tgt].current_voltage = FORCED_SPIKE_VOLTAGE;
    graph.tick(TICK_ONE + 2, gaba_env);

    assert!(graph.synapses[0].eligibility_q12 * TEST_GABA_SUPPRESSION_FACTOR < graph.synapses[1].eligibility_q12);
    assert!(graph.synapses[1].eligibility_q12 > 0);

    // (c) Vogels/Massey iSTDP increases weight above f* = 10 Hz and decreases below f* (Dale floor 0.01).
    let mut pair = [unsafe { std::mem::zeroed::<BaseNeuron>() }; 2];
    unsafe {
        init_neuron(&mut pair[0], 0, NeuronType::Interneuron, TEST_NEURON_SEED);
        init_neuron(&mut pair[1], 1, NeuronType::Pyramidal, TEST_NEURON_SEED);
    }
    pair[1].active_branches_mask |= 1;
    pair[1].branches[0].branch_type = BRANCH_TYPE_BASAL;
    pair[1].ema_firing_rate = TEST_ISTDP_HIGH_RATE_HZ;
    pair[1].last_spike_tick = TICK_ONE;
    pair[0].spike_trace = 1.0;

    let mut inh_syn = Synapse {
        source_id: 0,
        target_id: 1,
        weight: TEST_UNIT_WEIGHT,
        flags: SYNAPSE_FLAG_INHIBITORY,
        ..Default::default()
    };
    unsafe { tick_synapse_cpu(&mut inh_syn, pair.as_mut_ptr(), env, TICK_ONE) };
    assert!(inh_syn.weight > TEST_UNIT_WEIGHT);

    let high_w = inh_syn.weight;
    pair[1].ema_firing_rate = TEST_ISTDP_LOW_RATE_HZ;
    pair[1].last_spike_tick = TICK_ONE + 1;
    unsafe { tick_synapse_cpu(&mut inh_syn, pair.as_mut_ptr(), env, TICK_ONE + 1) };
    assert!(inh_syn.weight < high_w);

    inh_syn.weight = MIN_SYNAPSE_WEIGHT;
    pair[1].last_spike_tick = TICK_ONE + 2;
    unsafe { tick_synapse_cpu(&mut inh_syn, pair.as_mut_ptr(), env, TICK_ONE + 2) };
    assert!(inh_syn.weight >= MIN_SYNAPSE_WEIGHT);
}

/// Verifies 3-factor eligibility trace decay, cache w_trans modulation, and AMPK/mTOR L-LTP consolidation gate.
#[test]
fn test_three_factor_eligibility_cache_and_ampk_gate() {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal) as usize;
    let tgt = graph.add_neuron(NeuronType::Pyramidal) as usize;
    graph.neurons[src].column_id = 0;
    graph.neurons[src].axonal_delay = 1;
    graph.neurons[tgt].column_id = 1;
    graph.neurons[tgt].active_branches_mask |= 1;
    graph.neurons[tgt].branches[0].branch_type = BRANCH_TYPE_BASAL;
    graph.connect(src as u32, tgt as u32, TEST_RELIABLE_WEIGHT, 0, false, true);
    graph.set_astrocyte_diffusion(ZERO_F32, ZERO_F32);

    // (a) Causal pairing with dopamine = 0 builds eligibility_q12 without changing cache or persistent weight.
    let zero_da_env = clean_env(ZERO_F32, TEST_STDP_LR, WAKEFULNESS_BASELINE);
    // Fire target once at tick 1 so spikes_in_last_window >= 1 genuinely without SYNAPSE_RECOVERY.
    graph.neurons[tgt].current_voltage = FORCED_SPIKE_VOLTAGE;
    for t in TICK_ONE..=TEST_TRACE_SETTLE_TICKS {
        graph.tick(t, zero_da_env);
    }
    graph.neurons[src].current_voltage = FORCED_SPIKE_VOLTAGE;
    for t in (TEST_TRACE_SETTLE_TICKS + 1)..=(TEST_TRACE_SETTLE_TICKS + TEST_PAIR_CAUSAL_LAG_TICKS) {
        graph.tick(t, zero_da_env);
    }
    graph.neurons[tgt].current_voltage = FORCED_SPIKE_VOLTAGE;
    let pair_tick = TEST_TRACE_SETTLE_TICKS + TEST_PAIR_CAUSAL_LAG_TICKS + 1;
    graph.tick(pair_tick, zero_da_env);
    let e_peak = graph.synapses[0].eligibility_q12;
    assert!(e_peak > 0);
    assert_eq!(graph.synapses[0].synaptic_cache_q11, 0);
    assert_eq!(graph.synapses[0].weight, TEST_RELIABLE_WEIGHT);

    // Verify ~250 ms exponential decay (~0.368x).
    for t in (pair_tick + 1)..=(pair_tick + TEST_ELIGIBILITY_DECAY_TICKS) {
        graph.tick(t, zero_da_env);
    }
    let ratio = (graph.synapses[0].eligibility_q12 as f32) / (e_peak as f32);
    assert!(ratio > TEST_ELIG_DECAY_MIN_RATIO && ratio < TEST_ELIG_DECAY_MAX_RATIO);

    // (b) Delayed dopamine under ATP <= 0.35*max_atp writes synaptic_cache_q11 > 0, boosts delivery, freezes weight.
    let mut ampk_graph = NetworkGraph::new();
    let a_src = ampk_graph.add_neuron(NeuronType::Pyramidal) as usize;
    let a_tgt = ampk_graph.add_neuron(NeuronType::Pyramidal) as usize;
    ampk_graph.neurons[a_src].column_id = 0;
    ampk_graph.neurons[a_src].axonal_delay = 1;
    ampk_graph.neurons[a_tgt].column_id = 1;
    ampk_graph.neurons[a_tgt].active_branches_mask |= 1;
    ampk_graph.neurons[a_tgt].branches[0].branch_type = BRANCH_TYPE_BASAL;
    ampk_graph.neurons[a_tgt].energy_atp = TEST_AMPK_STRESS_ATP + ATP_SPIKE_COST;
    ampk_graph.connect(a_src as u32, a_tgt as u32, TEST_RELIABLE_WEIGHT, 0, false, true);
    ampk_graph.set_astrocyte_diffusion(ZERO_F32, ZERO_F32);

    // Hold hypoglycemia/wakefulness=0 after grace period so ATP stays below AMPK threshold naturally.
    let mut stress_zero_da = clean_env(ZERO_F32, TEST_STDP_LR, ZERO_F32);
    stress_zero_da.global_glucose_level = EVAL_INV_U_HYPO_GLUCOSE;
    let mut stress_hi_da = clean_env(HIGH_DOPAMINE, TEST_STDP_LR, ZERO_F32);
    stress_hi_da.global_glucose_level = EVAL_INV_U_HYPO_GLUCOSE;
    ampk_graph.neurons[a_tgt].current_voltage = FORCED_SPIKE_VOLTAGE;
    let settle_end = POST_GRACE_TICK + TEST_TRACE_SETTLE_TICKS;
    for t in POST_GRACE_TICK..=settle_end {
        ampk_graph.tick(t, stress_zero_da);
    }
    ampk_graph.neurons[a_src].current_voltage = FORCED_SPIKE_VOLTAGE;
    for t in (settle_end + 1)..=(settle_end + TEST_PAIR_CAUSAL_LAG_TICKS) {
        ampk_graph.tick(t, stress_zero_da);
    }
    ampk_graph.neurons[a_tgt].current_voltage = FORCED_SPIKE_VOLTAGE;
    let ampk_pair_tick = settle_end + TEST_PAIR_CAUSAL_LAG_TICKS + 1;
    ampk_graph.tick(ampk_pair_tick, stress_zero_da);
    assert!(ampk_graph.neurons[a_tgt].energy_atp <= AMPK_ATP_GATE_RATIO * ampk_graph.neurons[a_tgt].max_atp);

    // Now inject dopamine reward while still ATP-stressed: forms cache w_trans, freezes w_pers.
    ampk_graph.tick(ampk_pair_tick + 1, stress_hi_da);
    assert!(ampk_graph.synapses[0].synaptic_cache_q11 > 0);
    assert_eq!(ampk_graph.synapses[0].weight, TEST_RELIABLE_WEIGHT);

    // Check effective delivery weight (w_pers + w_trans) delivers larger EPSP than persistent weight alone.
    let mut probe_pair = [ampk_graph.neurons[a_src], ampk_graph.neurons[a_tgt]];
    probe_pair[1].branches[0].voltage = RESTING_VOLTAGE_PACKED;
    probe_pair[1].energy_atp = MAX_ATP;
    let mut cached_syn = ampk_graph.synapses[0];
    cached_syn.neurotransmitter_buffer = TEST_BULK_BUFFER;
    cached_syn.ticks_until_delivery = 0;
    let mut uncached_syn = Synapse {
        source_id: a_src as u32,
        target_id: a_tgt as u32,
        weight: TEST_RELIABLE_WEIGHT,
        neurotransmitter_buffer: TEST_BULK_BUFFER,
        ..Default::default()
    };
    let mut probe_pair_ctrl = probe_pair;
    unsafe {
        tick_synapse_cpu(&mut cached_syn, probe_pair.as_mut_ptr(), stress_zero_da, ampk_pair_tick + 2);
        tick_synapse_cpu(&mut uncached_syn, probe_pair_ctrl.as_mut_ptr(), stress_zero_da, ampk_pair_tick + 2);
    }
    let dv_cached = unpack_v(probe_pair[1].branches[0].voltage) - RESTING_VOLTAGE;
    let dv_uncached = unpack_v(probe_pair_ctrl[1].branches[0].voltage) - RESTING_VOLTAGE;
    assert!(dv_cached > dv_uncached * TEST_CACHE_DELIVERY_MIN_RATIO);

    // (c) Restoring normoxic wakefulness lets ATP recover naturally past 35% and flushes cache -> weight.
    let recover_env = clean_env(ZERO_F32, TEST_STDP_LR, WAKEFULNESS_BASELINE);
    for t in (ampk_pair_tick + 2)..=(ampk_pair_tick + 2 + TEST_AMPK_RECOVERY_TICKS) {
        ampk_graph.tick(t, recover_env);
    }
    assert!(ampk_graph.neurons[a_tgt].energy_atp > AMPK_ATP_GATE_RATIO * ampk_graph.neurons[a_tgt].max_atp);
    assert!(ampk_graph.synapses[0].weight > TEST_RELIABLE_WEIGHT);
    assert_eq!(ampk_graph.synapses[0].synaptic_cache_q11, 0);
}

/// Verifies AstrocyteGrid 3D Laplacian diffusion rescues depleted tiles and total_in_weight tracks live synapses.
#[test]
fn test_astrocyte_grid_diffusion_and_total_in_weight() {
    let env = clean_env(DEFAULT_DOPAMINE, ZERO_F32, WAKEFULNESS_BASELINE);
    let mut g_diff = NetworkGraph::new();
    let n_diff = g_diff.add_neuron(NeuronType::Pyramidal) as usize;
    g_diff.neurons[n_diff].x = 0;
    g_diff.neurons[n_diff].y = 0;
    g_diff.neurons[n_diff].z = 0;
    g_diff.rebuild_voxel_grid();
    g_diff.neurons[n_diff].energy_atp = TEST_KATP_STRESS_ATP;
    g_diff.astrocyte_grid.supply_rate = ZERO_F32;
    g_diff.astrocyte_grid.pools[0] = ZERO_F32;

    let mut g_iso = g_diff.clone();
    g_diff.set_astrocyte_diffusion(TEST_ASTRO_DG, TEST_ASTRO_DS);
    g_iso.set_astrocyte_diffusion(ZERO_F32, TEST_ASTRO_DS);

    for t in TICK_ONE..=TEST_ASTRO_TICKS {
        g_diff.tick(t, env);
        g_iso.tick(t, env);
    }
    assert!(g_diff.neurons[n_diff].energy_atp > g_iso.neurons[n_diff].energy_atp);

    // Verify connect(), sync_total_in_weights(), and apply_synaptic_scaling() exclude tombstones.
    let mut g_w = NetworkGraph::new();
    let s0 = g_w.add_neuron(NeuronType::Pyramidal);
    let s1 = g_w.add_neuron(NeuronType::Pyramidal);
    let tgt = g_w.add_neuron(NeuronType::Pyramidal);
    g_w.connect(s0, tgt, TEST_UNIT_WEIGHT, 0, false, true);
    g_w.connect(s1, tgt, TEST_RELIABLE_WEIGHT, 1, false, true);
    assert!((g_w.neurons[tgt as usize].total_in_weight - (TEST_UNIT_WEIGHT + TEST_RELIABLE_WEIGHT)).abs() < ATP_TOLERANCE);

    g_w.synapses[1].weight = SYNAPSE_TOMBSTONE_WEIGHT;
    g_w.apply_synaptic_scaling();
    assert!((g_w.neurons[tgt as usize].total_in_weight - TEST_UNIT_WEIGHT).abs() < ATP_TOLERANCE);
}

/// Verifies RewardCritic TD RPE formula, cold-start zero-division guard, sliding window, and Mozafari scaling.
#[test]
fn test_reward_critic_td_rpe_and_mozafari_scaling() {
    let mut critic = RewardCritic::with_params(TEST_CRITIC_GAMMA, TEST_CRITIC_LR, TEST_CRITIC_WIN);
    assert_eq!(
        critic.scaling_factors(),
        (MOZAFARI_COLD_START_PHI_R, MOZAFARI_COLD_START_PHI_P)
    );

    let rpe = critic.compute_td_rpe(TEST_CRITIC_SAMPLE_REWARD, TEST_CRITIC_SAMPLE_VALUE);
    assert!(
        (rpe - (TEST_CRITIC_SAMPLE_REWARD + TEST_CRITIC_GAMMA * TEST_CRITIC_SAMPLE_VALUE)).abs()
            < ATP_TOLERANCE
    );
    critic.reset();

    let first_scaled = critic.step(TEST_CRITIC_SAMPLE_REWARD, Some(false));
    assert!((first_scaled - TEST_CRITIC_SAMPLE_REWARD).abs() < ATP_TOLERANCE);
    critic.record_hit();
    critic.record_hit();
    critic.record_hit();
    // Window [miss, hit, hit, hit] -> phi_r = 0.25, phi_p = 0.75.
    let (phi_r, phi_p) = critic.scaling_factors();
    assert!((phi_r - TEST_MOZAFARI_PHI_R_QUARTER).abs() < ATP_TOLERANCE);
    assert!((phi_p - TEST_MOZAFARI_PHI_P_THREE_QUARTERS).abs() < ATP_TOLERANCE);
    assert!(
        (critic.mozafari_delta(true, true) - phi_r * MOZAFARI_A_R_PLUS).abs()
            < TEST_MOZAFARI_TOLERANCE
    );
    assert!(
        (critic.mozafari_delta(false, true) - phi_p * MOZAFARI_A_P_MINUS).abs()
            < TEST_MOZAFARI_TOLERANCE
    );
}

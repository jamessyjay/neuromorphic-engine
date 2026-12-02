pub mod anti_cheat;
pub mod scorecard;

use crate::engine::constants::{
    AMPK_ATP_GATE_RATIO, ATP_STRESS_THRESHOLD, BRANCH_TYPE_BASAL, DEFAULT_DOPAMINE,
    DEFAULT_GLUCOSE, DEFAULT_LIGHT, DEFAULT_OXYGEN, DEFAULT_TOXINS, EPROP_THIRD_FACTOR_EPS,
    EVAL_AXIS1_ID, EVAL_AXIS1_MAX_POINTS, EVAL_AXIS2_ID, EVAL_AXIS2_MAX_POINTS,
    EVAL_AXIS3_FEWSHOT_RATIO, EVAL_AXIS3_ID, EVAL_AXIS3_MAX_POINTS, EVAL_AXIS3_STAGE3B_TARGET_ACC,
    EVAL_AXIS4_ID, EVAL_AXIS4_MAX_POINTS, EVAL_AXIS4_MAX_RETENTION_DROP_PP,
    EVAL_AXIS4_MIN_ABLATION_GAIN_RATIO, EVAL_AXIS4_MIN_TASK_B_ACC,
    EVAL_AXIS4_SPLIT_TASK_A_MAX_LABEL, EVAL_AXIS4_TASK_IMAGES, EVAL_AXIS5_ID,
    EVAL_AXIS5_MAX_POINTS, EVAL_AXIS5_MIN_RECOVERY_RATIO, EVAL_AXIS6_ID, EVAL_AXIS6_MAX_ACC_DROP_PP,
    EVAL_AXIS6_MAX_ACTIVE_FRAC, EVAL_AXIS6_MAX_POINTS, EVAL_AXIS6_MIN_ATP_SAVINGS_PCT,
    EVAL_AXIS6_MIN_POST_SLEEP_ACC, EVAL_AXIS6_MIN_RATE_SAVINGS_PCT, EVAL_AXIS6_SLEEP_TICKS,
    EVAL_AXIS7_ID, EVAL_AXIS7_LAYOUT_POINTS, EVAL_AXIS7_MAX_POINTS, EVAL_CRIT_AXONAL_DELAY,
    EVAL_CRIT_DG, EVAL_CRIT_DS, EVAL_CRIT_EARLY_TICKS, EVAL_CRIT_HOP_TICKS, EVAL_CRIT_LAMBDA_MAX,
    EVAL_CRIT_LAMBDA_MIN, EVAL_CRIT_LATE_TICKS, EVAL_CRIT_NOISE_SCALE, EVAL_CRIT_NUM_E,
    EVAL_CRIT_NUM_I, EVAL_CRIT_O2, EVAL_CRIT_PULSE_FANOUT, EVAL_CRIT_PULSE_MAX_INTERVAL,
    EVAL_CRIT_PULSE_MIN_INTERVAL, EVAL_CRIT_PULSE_MV, EVAL_CRIT_P_EE, EVAL_CRIT_P_EI,
    EVAL_CRIT_P_IE, EVAL_CRIT_P_II, EVAL_CRIT_RATE_MAX_HZ, EVAL_CRIT_RATE_MIN_HZ,
    EVAL_CRIT_STDP_LR, EVAL_CRIT_SUPPLY_RATE, EVAL_CRIT_TICKS, EVAL_CRIT_TILE_COORD,
    EVAL_CRIT_W_EE_SUB, EVAL_CRIT_W_EE_SUP, EVAL_CRIT_W_EI, EVAL_CRIT_W_IE, EVAL_CRIT_W_II,
    EVAL_INV_U_DRIVE_MV, EVAL_INV_U_DRIVE_PROB, EVAL_INV_U_HYPER_WAKEFULNESS,
    EVAL_INV_U_HYPO_GLUCOSE, EVAL_INV_U_HYPO_O2, EVAL_INV_U_LTP_HYPO_O2, EVAL_INV_U_MEASURE_TICKS,
    EVAL_INV_U_NOISE_SCALE, EVAL_INV_U_NORMO_MAX_HZ, EVAL_INV_U_NORMO_MIN_HZ, EVAL_INV_U_NUM_E,
    EVAL_INV_U_NUM_I, EVAL_INV_U_PAIR_BASELINE_TICK, EVAL_INV_U_PAIR_COUNT,
    EVAL_INV_U_PAIR_INIT_W, EVAL_INV_U_PAIR_LAG_TICKS, EVAL_INV_U_PAIR_PULSE_MV,
    EVAL_INV_U_PAIR_SETTLE_END_TICK, EVAL_INV_U_PAIR_SPACING_TICKS, EVAL_INV_U_PAIR_STDP_LR,
    EVAL_INV_U_PAIR_TAIL_TICKS, EVAL_INV_U_P_CONN, EVAL_INV_U_STDP_LR, EVAL_INV_U_WARMUP_TICKS,
    EVAL_INV_U_W_EE, EVAL_INV_U_W_EI, EVAL_INV_U_W_IE, EVAL_INV_U_W_II, EVAL_LLTP_FROZEN_TOL,
    EVAL_LLTP_MIN_CONSOLIDATED_DW, EVAL_MAX_TIER, EVAL_MNIST_TEST_COUNT, EVAL_MNIST_TRAIN_COUNT,
    EVAL_PROBE_RNG_SEED, EVAL_ZERO_POINTS, HIGH_DOPAMINE, METRIC_MAX_F32,
    MNIST_FEWSHOT_SPLIT_IMAGES, NETWORK_GRACE_PERIOD_TICKS,
    NREM_SLEEP_BLOCK_TICKS, PERCENT_SCALE_F32, PERTURB_LESION_FRACTION,
    PERTURB_LESION_SEED, PERTURB_MAX_RECOVERY_TICKS, PROXIMAL_BRANCH_COUNT, SECONDS_PER_TICK,
    WAKEFULNESS_BASELINE,
};
use crate::engine::ffi::{
    init_neuron, BaseNeuron, Compartment, Environment, NeuronType, Synapse,
};
use crate::eval::anti_cheat::{
    audit_environment_and_layouts, env_bounds_valid, layouts_valid, EvalProtocolFlags,
};
use crate::eval::scorecard::{AxisScore, EvalScorecard, MetricCheck};
use crate::mnist::pipeline::{MnistAblation, MnistArch, MnistPerturbation, MnistPipeline};
use crate::mnist::MnistDataset;
use crate::network::graph::NetworkGraph;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::io::{Error, ErrorKind};
use std::mem::{align_of, size_of};

fn clean_probe_env(dopamine_multiplier: f32, stdp_learning_rate: f32) -> Environment {
    Environment {
        global_oxygen_level: 1.0,
        global_glucose_level: 1.0,
        dopamine_multiplier,
        toxin_levels: 0.0,
        light_level: 0.0,
        stdp_learning_rate,
        wakefulness_multiplier: 1.0,
        thermal_noise_scale: 0.0,
    }
}

fn probe_somatic_leak() -> MetricCheck {
    let mut graph = NetworkGraph::new();
    let n = graph.add_neuron(NeuronType::Pyramidal) as usize;
    graph.neurons[n].resting_voltage = -70.0;
    graph.neurons[n].current_voltage = -60.0;
    graph.neurons[n].activation_threshold = -55.0;

    let env = clean_probe_env(1.0, 0.01);
    for tick in 1..=20 {
        graph.tick(tick, env);
    }

    let final_v = graph.neurons[n].current_voltage;
    let passed = final_v < -65.0 && final_v >= -70.5;
    MetricCheck {
        name: "Somatic Passive Leak (20 ticks from -60 mV)".to_string(),
        value: format!("{:.2} mV", final_v),
        target: "[-70.5, -65.0) mV".to_string(),
        passed,
    }
}

fn probe_proximal_nmda_sign() -> MetricCheck {
    let mut graph = NetworkGraph::new();
    let n = graph.add_neuron(NeuronType::Pyramidal) as usize;
    graph.neurons[n].resting_voltage = -70.0;
    graph.neurons[n].current_voltage = -70.0;
    graph.neurons[n].activation_threshold = -55.0;
    graph.neurons[n].active_branches_mask |= 1;
    graph.neurons[n].branches[0].branch_type = 1;
    graph.neurons[n].branches[0].voltage = 5500; // -45.0 mV
    graph.neurons[n].branches[0].nmda_threshold = 5000; // -50.0 mV

    let env = clean_probe_env(1.0, 0.01);
    graph.tick(1, env);

    let v_after = graph.neurons[n].current_voltage;
    let spiked = graph.neurons[n].last_spike_tick == 1;
    let passed = v_after > -70.0 || spiked;
    MetricCheck {
        name: "Proximal NMDA Depolarization Sign".to_string(),
        value: format!("{:.2} mV (spiked: {})", v_after, spiked),
        target: "> -70.0 mV or spike".to_string(),
        passed,
    }
}

fn natural_stdp_delta(dopamine: f32) -> f32 {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal);
    let tgt = graph.add_neuron(NeuronType::Pyramidal);
    let src_idx = src as usize;
    let tgt_idx = tgt as usize;

    graph.neurons[src_idx].column_id = 0;
    graph.neurons[src_idx].axonal_delay = 1;
    graph.neurons[tgt_idx].column_id = 1;
    graph.neurons[tgt_idx].active_branches_mask |= 1;
    graph.neurons[tgt_idx].branches[0].branch_type = 1;
    graph.neurons[tgt_idx].spikes_in_last_window = 10;

    graph.synapses.push(Synapse {
        source_id: src,
        target_id: tgt,
        weight: 1.0,
        ..Default::default()
    });

    let env = clean_probe_env(dopamine, 0.1);
    graph.neurons[src_idx].current_voltage = 40.0;
    for tick in 1..=4 {
        graph.tick(tick, env);
    }

    // Causal post-synaptic spike without manual local_trace injection
    graph.neurons[tgt_idx].current_voltage = 40.0;
    graph.tick(5, env);

    graph.synapses[0].weight - 1.0
}

fn probe_natural_stdp() -> MetricCheck {
    let delta_1 = natural_stdp_delta(1.0);
    let delta_5 = natural_stdp_delta(5.0);
    let passed = delta_1 > 0.001 && delta_5 > delta_1 * 4.0;
    MetricCheck {
        name: "Natural STDP Dopamine Scaling (Zero Hacks)".to_string(),
        value: format!("delta_1={:.5}, delta_5={:.5}", delta_1, delta_5),
        target: "delta_1 > 0.001 & delta_5 > 4*delta_1".to_string(),
        passed,
    }
}

fn probe_mnist_dataset(data_dir: &str) -> MetricCheck {
    match MnistDataset::load_from_dir(data_dir) {
        Ok(ds) => {
            let passed = ds.train.images.len() == EVAL_MNIST_TRAIN_COUNT
                && ds.test.images.len() == EVAL_MNIST_TEST_COUNT;
            MetricCheck {
                name: "MNIST Train/Unseen Test Dataset Integrity".to_string(),
                value: format!("{} train / {} test", ds.train.images.len(), ds.test.images.len()),
                target: format!("{} train / {} test", EVAL_MNIST_TRAIN_COUNT, EVAL_MNIST_TEST_COUNT),
                passed,
            }
        }
        Err(e) => MetricCheck {
            name: "MNIST Train/Unseen Test Dataset Integrity".to_string(),
            value: format!("Error: {}", e),
            target: format!("{} train / {} test", EVAL_MNIST_TRAIN_COUNT, EVAL_MNIST_TEST_COUNT),
            passed: false,
        },
    }
}

/// Builds a deterministic E/I microcircuit template shared identically across ATP sweep regimes.
fn build_inverted_u_template() -> NetworkGraph {
    let mut graph = NetworkGraph::new();
    let mut rng = StdRng::seed_from_u64(EVAL_PROBE_RNG_SEED);
    let total = EVAL_INV_U_NUM_E + EVAL_INV_U_NUM_I;
    for i in 0..total {
        let ntype = if i < EVAL_INV_U_NUM_E {
            NeuronType::Pyramidal
        } else {
            NeuronType::Interneuron
        };
        let id = graph.add_neuron(ntype) as usize;
        // Deterministic seed keeps neuron thresholds/ATP reproducible across eval runs.
        unsafe {
            init_neuron(
                &mut graph.neurons[id],
                id as u32,
                ntype,
                (EVAL_PROBE_RNG_SEED as u32) + (id as u32),
            );
        }
    }
    graph.rebuild_voxel_grid();
    for src in 0..total {
        for tgt in 0..total {
            if src == tgt || !rng.random_bool(EVAL_INV_U_P_CONN) {
                continue;
            }
            let (w, is_inh) = match (src < EVAL_INV_U_NUM_E, tgt < EVAL_INV_U_NUM_E) {
                (true, true) => (EVAL_INV_U_W_EE, false),
                (true, false) => (EVAL_INV_U_W_EI, false),
                (false, true) => (EVAL_INV_U_W_IE, true),
                (false, false) => (EVAL_INV_U_W_II, true),
            };
            let branch_id = (src as u8) % PROXIMAL_BRANCH_COUNT;
            graph.connect(src as u32, tgt as u32, w, branch_id, is_inh, true);
        }
    }
    graph.optimize_memory_layout();
    graph
}

/// Evaluates E-population firing rate and ATP on a shared E/I template under given metabolic parameters.
fn run_inv_u_population_regime(
    template: &NetworkGraph,
    oxygen: f32,
    glucose: f32,
    wakefulness: f32,
) -> (usize, f32, f32) {
    let mut graph = template.clone();
    // Isolate neuron-intrinsic ATP dynamics across identical network & external drive.
    graph.set_astrocyte_diffusion(EVAL_ZERO_POINTS, EVAL_ZERO_POINTS);
    let env = Environment {
        global_oxygen_level: oxygen,
        global_glucose_level: glucose,
        dopamine_multiplier: DEFAULT_DOPAMINE,
        toxin_levels: DEFAULT_TOXINS,
        light_level: DEFAULT_LIGHT,
        stdp_learning_rate: EVAL_INV_U_STDP_LR,
        wakefulness_multiplier: wakefulness,
        thermal_noise_scale: EVAL_INV_U_NOISE_SCALE,
    };

    let mut drive_rng = StdRng::seed_from_u64(EVAL_PROBE_RNG_SEED);
    let start_tick = NETWORK_GRACE_PERIOD_TICKS + 1;
    let measure_start = start_tick + EVAL_INV_U_WARMUP_TICKS;
    let end_tick = measure_start + EVAL_INV_U_MEASURE_TICKS - 1;
    let mut e_spikes = 0usize;

    for tick in start_tick..=end_tick {
        for i in 0..EVAL_INV_U_NUM_E {
            if drive_rng.random_bool(EVAL_INV_U_DRIVE_PROB) {
                graph.neurons[i].current_voltage += EVAL_INV_U_DRIVE_MV;
            }
        }
        graph.tick(tick, env);
        if tick >= measure_start {
            for i in 0..EVAL_INV_U_NUM_E {
                if graph.neurons[i].is_alive == 1 && graph.neurons[i].last_spike_tick == tick {
                    e_spikes += 1;
                }
            }
        }
    }

    let alive_e = graph.neurons[..EVAL_INV_U_NUM_E]
        .iter()
        .filter(|n| n.is_alive == 1)
        .count();
    let avg_atp = graph.neurons[..EVAL_INV_U_NUM_E]
        .iter()
        .map(|n| n.energy_atp)
        .sum::<f32>()
        / (EVAL_INV_U_NUM_E as f32);
    let rate_hz = (e_spikes as f32)
        / ((EVAL_INV_U_NUM_E as f32) * (EVAL_INV_U_MEASURE_TICKS as f32) * (SECONDS_PER_TICK as f32));
    (alive_e, rate_hz, avg_atp)
}

/// Evaluates AMPK/mTOR L-LTP consolidation vs cache freeze under genuine causal pre->post pairing.
fn run_inv_u_ltp_regime(oxygen: f32, glucose: f32, wakefulness: f32) -> (f32, f32, f32, i16) {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal);
    let tgt = graph.add_neuron(NeuronType::Pyramidal);
    let src_idx = src as usize;
    let tgt_idx = tgt as usize;
    unsafe {
        init_neuron(&mut graph.neurons[src_idx], src, NeuronType::Pyramidal, EVAL_PROBE_RNG_SEED as u32);
        init_neuron(&mut graph.neurons[tgt_idx], tgt, NeuronType::Pyramidal, (EVAL_PROBE_RNG_SEED as u32) + 1);
    }
    graph.rebuild_voxel_grid();
    graph.neurons[src_idx].column_id = 0;
    graph.neurons[src_idx].axonal_delay = EVAL_CRIT_AXONAL_DELAY;
    graph.neurons[tgt_idx].column_id = 1;
    graph.neurons[tgt_idx].active_branches_mask |= 1;
    graph.neurons[tgt_idx].branches[0].branch_type = BRANCH_TYPE_BASAL;
    graph.connect(src, tgt, EVAL_INV_U_PAIR_INIT_W, 0, false, true);
    // Disable astrocyte shuttle so intrinsic neuronal O2/glucose dynamics govern AMPK gate cleanly.
    graph.set_astrocyte_diffusion(EVAL_ZERO_POINTS, EVAL_ZERO_POINTS);

    let env = Environment {
        global_oxygen_level: oxygen,
        global_glucose_level: glucose,
        dopamine_multiplier: HIGH_DOPAMINE,
        toxin_levels: DEFAULT_TOXINS,
        light_level: DEFAULT_LIGHT,
        stdp_learning_rate: EVAL_INV_U_PAIR_STDP_LR,
        wakefulness_multiplier: wakefulness,
        thermal_noise_scale: EVAL_ZERO_POINTS,
    };

    let start_tick = NETWORK_GRACE_PERIOD_TICKS + 1;
    let pair_start = EVAL_INV_U_PAIR_SETTLE_END_TICK;
    let end_tick = pair_start
        + (EVAL_INV_U_PAIR_COUNT - 1) * EVAL_INV_U_PAIR_SPACING_TICKS
        + EVAL_INV_U_PAIR_LAG_TICKS
        + EVAL_INV_U_PAIR_TAIL_TICKS;

    for tick in start_tick..=end_tick {
        // Initial natural baseline spike sets target spike window >= 1 without poking counters.
        if tick == EVAL_INV_U_PAIR_BASELINE_TICK {
            graph.neurons[tgt_idx].current_voltage += EVAL_INV_U_PAIR_PULSE_MV;
        }
        if tick >= pair_start {
            let offset = tick - pair_start;
            let k = offset / EVAL_INV_U_PAIR_SPACING_TICKS;
            let phase = offset % EVAL_INV_U_PAIR_SPACING_TICKS;
            if k < EVAL_INV_U_PAIR_COUNT {
                if phase == 0 {
                    graph.neurons[src_idx].current_voltage += EVAL_INV_U_PAIR_PULSE_MV;
                } else if phase == EVAL_INV_U_PAIR_LAG_TICKS {
                    graph.neurons[tgt_idx].current_voltage += EVAL_INV_U_PAIR_PULSE_MV;
                }
            }
        }
        graph.tick(tick, env);
    }

    let tgt_atp = graph.neurons[tgt_idx].energy_atp;
    let max_atp = graph.neurons[tgt_idx].max_atp;
    let dw_pers = graph.synapses[0].weight - EVAL_INV_U_PAIR_INIT_W;
    let cache_q11 = graph.synapses[0].synaptic_cache_q11;
    (tgt_atp, max_atp, dw_pers, cache_q11)
}

/// Probes the Inverted-U ATP metaboplasticity sweep across Hypo, Normo, and Hyper ATP regimes.
fn probe_inverted_u_atp_sweep() -> MetricCheck {
    let template = build_inverted_u_template();
    let (hypo_alive, hypo_hz, hypo_atp) = run_inv_u_population_regime(
        &template,
        EVAL_INV_U_HYPO_O2,
        EVAL_INV_U_HYPO_GLUCOSE,
        WAKEFULNESS_BASELINE,
    );
    let (normo_alive, normo_hz, normo_atp) = run_inv_u_population_regime(
        &template,
        DEFAULT_OXYGEN,
        DEFAULT_GLUCOSE,
        WAKEFULNESS_BASELINE,
    );
    let (hyper_alive, hyper_hz, hyper_atp) = run_inv_u_population_regime(
        &template,
        DEFAULT_OXYGEN,
        DEFAULT_GLUCOSE,
        EVAL_INV_U_HYPER_WAKEFULNESS,
    );

    let (ltp_hypo_atp, ltp_hypo_max, dw_hypo, cache_hypo) = run_inv_u_ltp_regime(
        EVAL_INV_U_LTP_HYPO_O2,
        EVAL_INV_U_HYPO_GLUCOSE,
        WAKEFULNESS_BASELINE,
    );
    let (ltp_normo_atp, ltp_normo_max, dw_normo, cache_normo) = run_inv_u_ltp_regime(
        DEFAULT_OXYGEN,
        DEFAULT_GLUCOSE,
        WAKEFULNESS_BASELINE,
    );

    let hypo_ok = hypo_alive == EVAL_INV_U_NUM_E
        && hypo_atp < ATP_STRESS_THRESHOLD
        && hypo_hz < EVAL_INV_U_NORMO_MIN_HZ;
    let normo_ok = normo_alive == EVAL_INV_U_NUM_E
        && normo_hz >= EVAL_INV_U_NORMO_MIN_HZ
        && normo_hz <= EVAL_INV_U_NORMO_MAX_HZ;
    let hyper_ok = hyper_alive == EVAL_INV_U_NUM_E
        && hyper_hz > EVAL_INV_U_NORMO_MAX_HZ
        && hyper_hz > normo_hz;
    let ampk_freeze_ok = ltp_hypo_atp <= AMPK_ATP_GATE_RATIO * ltp_hypo_max
        && dw_hypo.abs() < EVAL_LLTP_FROZEN_TOL
        && cache_hypo > 0;
    let normo_ltp_ok = ltp_normo_atp > AMPK_ATP_GATE_RATIO * ltp_normo_max
        && dw_normo >= EVAL_LLTP_MIN_CONSOLIDATED_DW
        && cache_normo == 0;
    let passed = hypo_ok && normo_ok && hyper_ok && ampk_freeze_ok && normo_ltp_ok;

    MetricCheck {
        name: "Inverted-U ATP Sweep (Hypo Freeze / Normo Sparse / Hyper Runaway)".to_string(),
        value: format!(
            "hypo={:.2}Hz(ATP={:.1},dw={:.5},cache={}), normo={:.2}Hz(ATP={:.1},dw={:.5}), hyper={:.2}Hz(ATP={:.1})",
            hypo_hz, hypo_atp, dw_hypo, cache_hypo, normo_hz, normo_atp, dw_normo, hyper_hz, hyper_atp
        ),
        target: "hypo<5Hz & L-LTP frozen; normo in [5,15]Hz & dw>0.01; hyper>15Hz".to_string(),
        passed,
    }
}

/// Builds a recurrent E/I network localized in a central astrocyte hotspot tile.
fn build_criticality_network(w_ee_init: f32) -> NetworkGraph {
    let mut graph = NetworkGraph::new();
    let mut rng = StdRng::seed_from_u64(EVAL_PROBE_RNG_SEED);
    let total = EVAL_CRIT_NUM_E + EVAL_CRIT_NUM_I;
    for i in 0..total {
        let ntype = if i < EVAL_CRIT_NUM_E {
            NeuronType::Pyramidal
        } else {
            NeuronType::Interneuron
        };
        let id = graph.add_neuron(ntype) as usize;
        // Deterministic seed ensures reproducible E/I criticality trajectories across eval runs.
        unsafe {
            init_neuron(
                &mut graph.neurons[id],
                id as u32,
                ntype,
                (EVAL_PROBE_RNG_SEED as u32) + (id as u32),
            );
        }
        // Co-locate population in central hotspot tile so D_G>0 imports surrounding ATP reserves.
        graph.neurons[id].x = EVAL_CRIT_TILE_COORD;
        graph.neurons[id].y = EVAL_CRIT_TILE_COORD;
        graph.neurons[id].z = EVAL_CRIT_TILE_COORD;
        graph.neurons[id].axonal_delay = EVAL_CRIT_AXONAL_DELAY;
    }
    graph.rebuild_voxel_grid();

    for src in 0..total {
        for tgt in 0..total {
            if src == tgt {
                continue;
            }
            let src_e = src < EVAL_CRIT_NUM_E;
            let tgt_e = tgt < EVAL_CRIT_NUM_E;
            let (p, w, is_inh) = match (src_e, tgt_e) {
                (true, true) => (EVAL_CRIT_P_EE, w_ee_init, false),
                (true, false) => (EVAL_CRIT_P_EI, EVAL_CRIT_W_EI, false),
                (false, true) => (EVAL_CRIT_P_IE, EVAL_CRIT_W_IE, true),
                (false, false) => (EVAL_CRIT_P_II, EVAL_CRIT_W_II, true),
            };
            if rng.random_bool(p) {
                // Distribute across proximal branches 0..4 to avoid artificial single-branch NMDA saturation.
                let branch_id = (src as u8) % PROXIMAL_BRANCH_COUNT;
                graph.connect(src as u32, tgt as u32, w, branch_id, is_inh, true);
            }
        }
    }
    graph
}

/// Runs 100k-tick criticality trajectory and returns (alive, lambda_0, lambda_late, late_rate_hz, avg_atp).
fn run_criticality_condition(template: &NetworkGraph, d_g: f32) -> (usize, f32, f32, f32, f32) {
    let mut graph = template.clone();
    graph.set_astrocyte_diffusion(d_g, EVAL_CRIT_DS);
    graph.astrocyte_grid.supply_rate = EVAL_CRIT_SUPPLY_RATE;

    let env = Environment {
        global_oxygen_level: EVAL_CRIT_O2,
        global_glucose_level: DEFAULT_GLUCOSE,
        dopamine_multiplier: DEFAULT_DOPAMINE,
        toxin_levels: DEFAULT_TOXINS,
        light_level: DEFAULT_LIGHT,
        stdp_learning_rate: EVAL_CRIT_STDP_LR,
        wakefulness_multiplier: WAKEFULNESS_BASELINE,
        thermal_noise_scale: EVAL_CRIT_NOISE_SCALE,
    };

    let mut stim_rng = StdRng::seed_from_u64(EVAL_PROBE_RNG_SEED);
    let total = EVAL_CRIT_NUM_E + EVAL_CRIT_NUM_I;
    let start_tick = NETWORK_GRACE_PERIOD_TICKS + 1;
    let early_end = start_tick + EVAL_CRIT_EARLY_TICKS - 1;
    let end_tick = start_tick + EVAL_CRIT_TICKS - 1;
    let late_start = end_tick - EVAL_CRIT_LATE_TICKS + 1;

    let mut next_pulse_tick = start_tick + EVAL_CRIT_PULSE_MIN_INTERVAL;
    let mut active_pulse_start: Option<u32> = None;
    let mut cur_a0 = 0usize;
    let mut cur_a1 = 0usize;
    let mut early_a0_sum = 0usize;
    let mut early_a1_sum = 0usize;
    let mut late_a0_sum = 0usize;
    let mut late_a1_sum = 0usize;
    let mut late_spikes = 0usize;

    for tick in start_tick..=end_tick {
        if tick == next_pulse_tick {
            // Sparse randomized thalamic volley triggers causal cascade measurement window.
            for _ in 0..EVAL_CRIT_PULSE_FANOUT {
                let target = stim_rng.random_range(0..EVAL_CRIT_NUM_E);
                graph.neurons[target].current_voltage += EVAL_CRIT_PULSE_MV;
            }
            active_pulse_start = Some(tick);
            cur_a0 = 0;
            cur_a1 = 0;
            let interval = stim_rng.random_range(EVAL_CRIT_PULSE_MIN_INTERVAL..=EVAL_CRIT_PULSE_MAX_INTERVAL);
            next_pulse_tick = tick + interval;
        }

        graph.tick(tick, env);

        let mut tick_spikes = 0usize;
        for n in &graph.neurons {
            if n.is_alive == 1 && n.last_spike_tick == tick {
                tick_spikes += 1;
            }
        }
        if tick >= late_start {
            late_spikes += tick_spikes;
        }

        if let Some(p_start) = active_pulse_start {
            let rel = tick - p_start;
            if rel < EVAL_CRIT_HOP_TICKS {
                cur_a0 += tick_spikes;
            } else if rel < EVAL_CRIT_HOP_TICKS * 2 {
                cur_a1 += tick_spikes;
                if rel == EVAL_CRIT_HOP_TICKS * 2 - 1 {
                    if p_start <= early_end {
                        early_a0_sum += cur_a0;
                        early_a1_sum += cur_a1;
                    } else if p_start >= late_start {
                        late_a0_sum += cur_a0;
                        late_a1_sum += cur_a1;
                    }
                    active_pulse_start = None;
                }
            }
        }
    }

    let alive = graph.neurons.iter().filter(|n| n.is_alive == 1).count();
    let avg_atp = graph.neurons.iter().map(|n| n.energy_atp).sum::<f32>() / (total as f32);
    let lambda_0 = if early_a0_sum > 0 {
        (early_a1_sum as f32) / (early_a0_sum as f32)
    } else {
        EVAL_ZERO_POINTS
    };
    let lambda_late = if late_a0_sum > 0 {
        (late_a1_sum as f32) / (late_a0_sum as f32)
    } else {
        EVAL_ZERO_POINTS
    };
    let late_rate_hz = (late_spikes as f32)
        / ((total as f32) * (EVAL_CRIT_LATE_TICKS as f32) * (SECONDS_PER_TICK as f32));
    (alive, lambda_0, lambda_late, late_rate_hz, avg_atp)
}

/// Probes 100k-tick recurrent E/I criticality convergence with D_G > 0 vs D_G = 0 ablation.
fn probe_diffusive_astrocyte_criticality() -> MetricCheck {
    let sub_template = build_criticality_network(EVAL_CRIT_W_EE_SUB);
    let sup_template = build_criticality_network(EVAL_CRIT_W_EE_SUP);

    let (sub_alive, sub_l0, sub_l, sub_hz, sub_atp) =
        run_criticality_condition(&sub_template, EVAL_CRIT_DG);
    let (sup_alive, sup_l0, sup_l, sup_hz, sup_atp) =
        run_criticality_condition(&sup_template, EVAL_CRIT_DG);
    let (_, _, sub_iso_l, sub_iso_hz, sub_iso_atp) =
        run_criticality_condition(&sub_template, EVAL_ZERO_POINTS);
    let (_, _, sup_iso_l, sup_iso_hz, sup_iso_atp) =
        run_criticality_condition(&sup_template, EVAL_ZERO_POINTS);

    let total = EVAL_CRIT_NUM_E + EVAL_CRIT_NUM_I;
    let in_crit = |l: f32, hz: f32| -> bool {
        l >= EVAL_CRIT_LAMBDA_MIN
            && l <= EVAL_CRIT_LAMBDA_MAX
            && hz >= EVAL_CRIT_RATE_MIN_HZ
            && hz <= EVAL_CRIT_RATE_MAX_HZ
    };
    let sub_ok = sub_alive == total && sub_l0 < EVAL_CRIT_LAMBDA_MIN && in_crit(sub_l, sub_hz);
    let sup_ok = sup_alive == total && sup_l0 > EVAL_CRIT_LAMBDA_MAX && in_crit(sup_l, sup_hz);
    let iso_diverges = !in_crit(sub_iso_l, sub_iso_hz) || !in_crit(sup_iso_l, sup_iso_hz);
    let passed = sub_ok && sup_ok && iso_diverges;

    MetricCheck {
        name: "100k-Tick Diffusive Astrocyte E/I Criticality (D_G>0 vs D_G=0)".to_string(),
        value: format!(
            "sub(D_G>0): {:.3}->{:.3} ({:.1}Hz,ATP={:.1}); sup(D_G>0): {:.3}->{:.3} ({:.1}Hz,ATP={:.1}); D_G=0: sub={:.3}({:.1}Hz,ATP={:.1}), sup={:.3}({:.1}Hz,ATP={:.1})",
            sub_l0, sub_l, sub_hz, sub_atp, sup_l0, sup_l, sup_hz, sup_atp, sub_iso_l, sub_iso_hz, sub_iso_atp, sup_iso_l, sup_iso_hz, sup_iso_atp
        ),
        target: "D_G>0 converges to lambda in [0.90,1.10] & rate in [3,20]Hz; D_G=0 diverges"
            .to_string(),
        passed,
    }
}

fn probe_phase3_online_mnist(
    ds: &MnistDataset,
    mnist_check: MetricCheck,
) -> (bool, Vec<MetricCheck>, Option<MnistPipeline>) {
    let mut pipeline = MnistPipeline::new(MnistArch::Stage3B { shared_weights: true }, MnistAblation::None);
    let total_train = ds.train.images.len();
    let mut fewshot_acc = EVAL_ZERO_POINTS;

    for (idx, (img, &lbl)) in ds.train.images.iter().zip(ds.train.labels.iter()).enumerate() {
        let res = pipeline.present_image(img, lbl, true, false, |_, _, _, _, _| {});
        if (idx + 1) % EVAL_MNIST_TEST_COUNT == 0 || idx + 1 == total_train {
            println!(
                "[EVAL AXIS 3] Trained {}/{} | Rolling(100): {:.1}% | Target ATP: {:.1}",
                idx + 1,
                total_train,
                pipeline.rolling_accuracy(),
                res.target_atp
            );
        }
        if idx + 1 == MNIST_FEWSHOT_SPLIT_IMAGES {
            let (acc, fs_silent, fs_atp) = pipeline.evaluate_t10k_snapshot(&ds.test.images, &ds.test.labels);
            fewshot_acc = acc;
            println!(
                "[EVAL AXIS 3] 20%-Data Snapshot @ {}: t10k={:.2}% | SilentOut={:.2}% | Target ATP={:.1}",
                idx + 1,
                fewshot_acc,
                fs_silent,
                fs_atp
            );
        }
    }

    let (final_acc, silent_pct, mean_atp) = pipeline.evaluate_t10k_snapshot(&ds.test.images, &ds.test.labels);
    let fewshot_ratio = if final_acc > EVAL_ZERO_POINTS { fewshot_acc / final_acc } else { EVAL_ZERO_POINTS };

    let final_check = MetricCheck {
        name: "Stage 3B Unseen t10k Accuracy (60k Online Stream)".to_string(),
        value: format!("{:.2}% (SilentOut={:.2}%, Target ATP={:.1})", final_acc, silent_pct, mean_atp),
        target: format!(">= {:.1}% & SilentOut < 5.0%", EVAL_AXIS3_STAGE3B_TARGET_ACC),
        passed: final_acc >= EVAL_AXIS3_STAGE3B_TARGET_ACC && silent_pct < 5.0,
    };
    let fewshot_check = MetricCheck {
        name: "20%-Data Few-Shot Acquisition Ratio (12k / 60k)".to_string(),
        value: format!(
            "{:.1}% ({:.2}% / {:.2}%)",
            fewshot_ratio * METRIC_MAX_F32,
            fewshot_acc,
            final_acc
        ),
        target: format!(">= {:.0}%", EVAL_AXIS3_FEWSHOT_RATIO * METRIC_MAX_F32),
        passed: fewshot_ratio >= EVAL_AXIS3_FEWSHOT_RATIO,
    };
    let passed = mnist_check.passed && final_check.passed && fewshot_check.passed;
    (passed, vec![mnist_check, final_check, fewshot_check], Some(pipeline))
}

fn filter_mnist_split(
    images: &[Vec<f32>],
    labels: &[u8],
    task_a: bool,
    limit: Option<usize>,
) -> (Vec<Vec<f32>>, Vec<u8>) {
    let mut out_imgs = Vec::new();
    let mut out_lbls = Vec::new();
    for (img, &lbl) in images.iter().zip(labels.iter()) {
        let is_a = lbl <= EVAL_AXIS4_SPLIT_TASK_A_MAX_LABEL;
        if is_a == task_a {
            out_imgs.push(img.clone());
            out_lbls.push(lbl);
            if let Some(cap) = limit {
                if out_imgs.len() >= cap {
                    break;
                }
            }
        }
    }
    (out_imgs, out_lbls)
}

fn run_split_mnist_stream(
    ablation: MnistAblation,
    train_a: &(Vec<Vec<f32>>, Vec<u8>),
    train_b: &(Vec<Vec<f32>>, Vec<u8>),
    test_a: &(Vec<Vec<f32>>, Vec<u8>),
    test_b: &(Vec<Vec<f32>>, Vec<u8>),
) -> (f32, f32, f32) {
    let mut pipeline = MnistPipeline::new(MnistArch::Stage3B { shared_weights: true }, ablation);

    // Phase A: continuous stream on digits 0..=4 followed by NREM sleep consolidation before Task B.
    for (img, &lbl) in train_a.0.iter().zip(train_a.1.iter()) {
        let _ = pipeline.present_image(img, lbl, true, false, |_, _, _, _, _| {});
    }
    if ablation != MnistAblation::SleepMetaOff {
        let _ = pipeline.run_nrem_sleep_consolidation(EVAL_AXIS6_SLEEP_TICKS);
    }
    let (acc_a_before, _, _) = pipeline.evaluate_t10k_snapshot(&test_a.0, &test_a.1);

    // Phase B: unbroken continuation on digits 5..=9 with ZERO raw Task A replay.
    for (img, &lbl) in train_b.0.iter().zip(train_b.1.iter()) {
        let _ = pipeline.present_image(img, lbl, true, false, |_, _, _, _, _| {});
    }
    if ablation != MnistAblation::SleepMetaOff {
        let _ = pipeline.run_nrem_sleep_consolidation(NREM_SLEEP_BLOCK_TICKS);
    }

    let (acc_a_after, _, _) = pipeline.evaluate_t10k_snapshot(&test_a.0, &test_a.1);
    let (acc_b_after, _, _) = pipeline.evaluate_t10k_snapshot(&test_b.0, &test_b.1);
    (acc_a_before, acc_a_after, acc_b_after)
}

fn probe_phase4_split_mnist(ds: &MnistDataset) -> (bool, Vec<MetricCheck>) {
    let train_a = filter_mnist_split(&ds.train.images, &ds.train.labels, true, Some(EVAL_AXIS4_TASK_IMAGES));
    let train_b = filter_mnist_split(&ds.train.images, &ds.train.labels, false, Some(EVAL_AXIS4_TASK_IMAGES));
    let test_a = filter_mnist_split(&ds.test.images, &ds.test.labels, true, None);
    let test_b = filter_mnist_split(&ds.test.images, &ds.test.labels, false, None);

    let (a_before, a_after, b_after) = run_split_mnist_stream(MnistAblation::None, &train_a, &train_b, &test_a, &test_b);
    let drop_sleep = (a_before - a_after).max(EVAL_ZERO_POINTS);

    let (ab_a_before, ab_a_after, ab_b_after) = run_split_mnist_stream(MnistAblation::SleepMetaOff, &train_a, &train_b, &test_a, &test_b);
    let drop_ablation = (ab_a_before - ab_a_after).max(EVAL_ZERO_POINTS);

    println!(
        "[EVAL AXIS 4] Split-MNIST (0-4 -> 5-9): Sleep+Meta TaskA {:.2}%->{:.2}% (drop {:.2} pp) TaskB {:.2}% | NoSleep Ablation TaskA {:.2}%->{:.2}% (drop {:.2} pp) TaskB {:.2}%",
        a_before, a_after, drop_sleep, b_after, ab_a_before, ab_a_after, drop_ablation, ab_b_after
    );

    let retention_check = MetricCheck {
        name: "Split-MNIST Task A Retention (0-4 after 5-9, Zero Replay)".to_string(),
        value: format!("{:.2}% -> {:.2}% (drop {:.2} pp)", a_before, a_after, drop_sleep),
        target: format!("drop <= {:.1} pp", EVAL_AXIS4_MAX_RETENTION_DROP_PP),
        passed: drop_sleep <= EVAL_AXIS4_MAX_RETENTION_DROP_PP,
    };
    let task_b_check = MetricCheck {
        name: "Split-MNIST Task B Continual Acquisition (5-9)".to_string(),
        value: format!("{:.2}%", b_after),
        target: format!(">= {:.1}%", EVAL_AXIS4_MIN_TASK_B_ACC),
        passed: b_after >= EVAL_AXIS4_MIN_TASK_B_ACC,
    };
    let ablation_ratio = if drop_sleep > EPROP_THIRD_FACTOR_EPS {
        drop_ablation / drop_sleep
    } else {
        drop_ablation
    };
    let ablation_ok = drop_ablation >= EVAL_AXIS4_MIN_ABLATION_GAIN_RATIO * drop_sleep
        && drop_ablation > EVAL_AXIS4_MAX_RETENTION_DROP_PP;
    let ablation_check = MetricCheck {
        name: "Split-MNIST vs Sleep+Malkin-OFF Ablation".to_string(),
        value: format!(
            "sleep_drop={:.2} pp vs ablation_drop={:.2} pp ({:.2}x)",
            drop_sleep, drop_ablation, ablation_ratio
        ),
        target: format!(">= {:.1}x better retention than ablation", EVAL_AXIS4_MIN_ABLATION_GAIN_RATIO),
        passed: ablation_ok,
    };
    let passed = retention_check.passed && task_b_check.passed && ablation_check.passed;
    (passed, vec![retention_check, task_b_check, ablation_check])
}

fn eval_perturbation_recovery(
    trained: &MnistPipeline,
    ds: &MnistDataset,
    pert: MnistPerturbation,
    base_acc: f32,
) -> (f32, u32, bool) {
    let mut stream = trained.clone();
    if pert == MnistPerturbation::NeuronLesion10 {
        let _killed = stream.apply_hidden_lesion(PERTURB_LESION_FRACTION, PERTURB_LESION_SEED);
    }

    let test_imgs: Vec<Vec<f32>> = ds
        .test
        .images
        .iter()
        .map(|img| MnistPipeline::transform_mnist_image(img, pert))
        .collect();
    let max_images = (PERTURB_MAX_RECOVERY_TICKS / stream.trial_ticks().max(1)) as usize;
    let target_acc = base_acc * EVAL_AXIS5_MIN_RECOVERY_RATIO;
    let start_tick = stream.current_tick;
    let checkpoint_step = crate::engine::constants::MNIST_L1_WARMUP_IMAGES;
    let train_len = ds.train.images.len();

    let mut best_acc = EVAL_ZERO_POINTS;
    let mut recovery_ticks = PERTURB_MAX_RECOVERY_TICKS;
    let diag_n = crate::engine::constants::MNIST_DIAG_TEST_SAMPLES.min(test_imgs.len());
    for i in 0..max_images {
        let idx = i % train_len;
        let xformed = MnistPipeline::transform_mnist_image(&ds.train.images[idx], pert);
        let _ = stream.present_image(&xformed, ds.train.labels[idx], true, false, |_, _, _, _, _| {});
        let is_last = (i + 1) == max_images;
        let is_checkpoint = (i + 1) % checkpoint_step == 0 || is_last;
        if is_checkpoint {
            let (probe_acc, _, _) = stream.evaluate_t10k_snapshot(&test_imgs[..diag_n], &ds.test.labels[..diag_n]);
            if is_last || probe_acc >= target_acc {
                let (acc, _, _) = stream.evaluate_t10k_snapshot(&test_imgs, &ds.test.labels);
                let elapsed_ticks = stream.current_tick - start_tick;
                if acc > best_acc {
                    best_acc = acc;
                }
                if acc >= target_acc {
                    recovery_ticks = elapsed_ticks;
                    break;
                }
            }
        }
    }
    let passed = best_acc >= target_acc && recovery_ticks <= PERTURB_MAX_RECOVERY_TICKS;
    (best_acc, recovery_ticks, passed)
}

fn probe_phase4_live_perturbations(trained: &MnistPipeline, ds: &MnistDataset) -> (bool, Vec<MetricCheck>) {
    let (base_acc, _, _) = trained.evaluate_t10k_snapshot(&ds.test.images, &ds.test.labels);
    let target_acc = base_acc * EVAL_AXIS5_MIN_RECOVERY_RATIO;

    let specs = [
        ("Contrast Inversion", MnistPerturbation::ContrastInvert),
        ("45-deg Rotation", MnistPerturbation::Rotate45),
        ("10% Hidden Neuron Lesion", MnistPerturbation::NeuronLesion10),
    ];
    let mut checks = Vec::with_capacity(specs.len());
    let mut all_ok = true;
    for (label, pert) in specs {
        let (rec_acc, rec_ticks, ok) = eval_perturbation_recovery(trained, ds, pert, base_acc);
        println!(
            "[EVAL AXIS 5] {}: {:.2}% recovered vs target {:.2}% ({:.1}% of baseline {:.2}%) in {} ticks [{}]",
            label,
            rec_acc,
            target_acc,
            (rec_acc / base_acc.max(EPROP_THIRD_FACTOR_EPS)) * PERCENT_SCALE_F32,
            base_acc,
            rec_ticks,
            if ok { "PASS" } else { "FAIL" }
        );
        if !ok {
            all_ok = false;
        }
        checks.push(MetricCheck {
            name: format!("Live Perturbation Recovery: {}", label),
            value: format!(
                "{:.2}% ({:.1}% of baseline {:.2}%) in {} ticks",
                rec_acc,
                (rec_acc / base_acc.max(EPROP_THIRD_FACTOR_EPS)) * PERCENT_SCALE_F32,
                base_acc,
                rec_ticks
            ),
            target: format!(">= {:.2}% (80% baseline) within <= {} ticks", target_acc, PERTURB_MAX_RECOVERY_TICKS),
            passed: ok,
        });
    }
    (all_ok, checks)
}

fn probe_phase4_sleep_efficiency(trained: &MnistPipeline, ds: &MnistDataset) -> (bool, Vec<MetricCheck>) {
    let pre = trained.evaluate_t10k_with_power(&ds.test.images, &ds.test.labels, MnistPerturbation::None);
    let mut asleep = trained.clone();
    let sleep_stats = asleep.run_nrem_sleep_consolidation(EVAL_AXIS6_SLEEP_TICKS);
    let post = asleep.evaluate_t10k_with_power(&ds.test.images, &ds.test.labels, MnistPerturbation::None);

    let atp_savings_pct = ((pre.mean_four_term_power_per_tick - post.mean_four_term_power_per_tick)
        / pre.mean_four_term_power_per_tick.max(EPROP_THIRD_FACTOR_EPS))
        * PERCENT_SCALE_F32;
    let rate_savings_pct = ((pre.mean_spikes_per_img - post.mean_spikes_per_img)
        / pre.mean_spikes_per_img.max(EPROP_THIRD_FACTOR_EPS))
        * PERCENT_SCALE_F32;

    println!(
        "[EVAL AXIS 6] Pre-Sleep: Acc={:.2}%, Power={:.2} ATP/tick, Rate={:.1} spk/img | Post-Sleep: Acc={:.2}%, Power={:.2} (-{:.1}%), Rate={:.1} (-{:.1}%), ActiveFrac={:.3}, Pruned={}",
        pre.accuracy_pct,
        pre.mean_four_term_power_per_tick,
        pre.mean_spikes_per_img,
        post.accuracy_pct,
        post.mean_four_term_power_per_tick,
        atp_savings_pct,
        post.mean_spikes_per_img,
        rate_savings_pct,
        post.active_firing_frac_per_tick,
        sleep_stats.pruned_synapses
    );

    let power_check = MetricCheck {
        name: "Post-Sleep 4-Term ATP Power Reduction".to_string(),
        value: format!(
            "{:.1}% ({:.2} -> {:.2} ATP/tick, pruned {} syn)",
            atp_savings_pct,
            pre.mean_four_term_power_per_tick,
            post.mean_four_term_power_per_tick,
            sleep_stats.pruned_synapses
        ),
        target: format!(">= {:.1}%", EVAL_AXIS6_MIN_ATP_SAVINGS_PCT),
        passed: atp_savings_pct >= EVAL_AXIS6_MIN_ATP_SAVINGS_PCT,
    };
    let rate_check = MetricCheck {
        name: "Post-Sleep Awake Firing Rate & Sparsity".to_string(),
        value: format!(
            "-{:.1}% ({:.1} -> {:.1} spk/img, active_frac={:.2}%)",
            rate_savings_pct,
            pre.mean_spikes_per_img,
            post.mean_spikes_per_img,
            post.active_firing_frac_per_tick * PERCENT_SCALE_F32
        ),
        target: format!(
            "drop >= {:.1}% & active_frac <= {:.0}%",
            EVAL_AXIS6_MIN_RATE_SAVINGS_PCT,
            EVAL_AXIS6_MAX_ACTIVE_FRAC * PERCENT_SCALE_F32
        ),
        passed: rate_savings_pct >= EVAL_AXIS6_MIN_RATE_SAVINGS_PCT
            && post.active_firing_frac_per_tick <= EVAL_AXIS6_MAX_ACTIVE_FRAC,
    };
    let acc_check = MetricCheck {
        name: "Post-Sleep Unseen t10k Accuracy Preservation".to_string(),
        value: format!("{:.2}% (pre-sleep {:.2}%)", post.accuracy_pct, pre.accuracy_pct),
        target: format!(
            ">= {:.1}% & >= pre - {:.1} pp",
            EVAL_AXIS6_MIN_POST_SLEEP_ACC, EVAL_AXIS6_MAX_ACC_DROP_PP
        ),
        passed: post.accuracy_pct >= EVAL_AXIS6_MIN_POST_SLEEP_ACC
            && post.accuracy_pct >= pre.accuracy_pct - EVAL_AXIS6_MAX_ACC_DROP_PP,
    };
    let passed = power_check.passed && rate_check.passed && acc_check.passed;
    (passed, vec![power_check, rate_check, acc_check])
}

pub fn run_eval_tier(
    tier: u8,
    default_env: &Environment,
    data_dir: &str,
    out_path: Option<&str>,
) -> Result<EvalScorecard, Box<dyn std::error::Error>> {
    if tier > EVAL_MAX_TIER {
        return Err(Box::new(Error::new(
            ErrorKind::InvalidInput,
            format!("Unsupported eval tier {} (expected 0, 1, 2, or 'all')", tier),
        )));
    }

    let anti_cheat = audit_environment_and_layouts(default_env, &EvalProtocolFlags::default());

    let leak_check = probe_somatic_leak();
    let nmda_check = probe_proximal_nmda_sign();
    let stdp_check = probe_natural_stdp();
    let env_ok = env_bounds_valid(default_env);
    let env_check = MetricCheck {
        name: "Default Environment O2/Glucose Physical Bounds".to_string(),
        value: format!(
            "O2={:.2}, Glucose={:.2}",
            default_env.global_oxygen_level, default_env.global_glucose_level
        ),
        target: "[0.0, 1.0]".to_string(),
        passed: env_ok,
    };

    let axis1_passed = leak_check.passed && nmda_check.passed && stdp_check.passed && env_check.passed;
    let axis1 = AxisScore {
        id: EVAL_AXIS1_ID,
        name: "Biophysical & Metabolic Fidelity".to_string(),
        max_points: EVAL_AXIS1_MAX_POINTS,
        earned_points: if axis1_passed {
            EVAL_AXIS1_MAX_POINTS
        } else {
            EVAL_ZERO_POINTS
        },
        passed: axis1_passed,
        status: if axis1_passed { "PASS" } else { "FAIL" }.to_string(),
        metrics: vec![leak_check, nmda_check, stdp_check, env_check],
    };

    let inv_u_check = probe_inverted_u_atp_sweep();
    let crit_check = probe_diffusive_astrocyte_criticality();
    let axis2_passed = inv_u_check.passed && crit_check.passed;
    let axis2 = AxisScore {
        id: EVAL_AXIS2_ID,
        name: "Autonomous Stability & E/I Criticality".to_string(),
        max_points: EVAL_AXIS2_MAX_POINTS,
        earned_points: if axis2_passed {
            EVAL_AXIS2_MAX_POINTS
        } else {
            EVAL_ZERO_POINTS
        },
        passed: axis2_passed,
        status: if axis2_passed { "PASS" } else { "FAIL" }.to_string(),
        metrics: vec![inv_u_check, crit_check],
    };

    let mnist_check = probe_mnist_dataset(data_dir);
    let (ds_opt, trained_opt, axis3_tup, axis4_tup) = if tier == 0 {
        (
            None,
            None,
            (false, "Pending (Tier 1+)".to_string(), vec![mnist_check]),
            (false, "Pending (Tier 1+)".to_string(), vec![]),
        )
    } else {
        match MnistDataset::load_from_dir(data_dir) {
            Ok(ds) => {
                let (p3, m3, trained) = probe_phase3_online_mnist(&ds, mnist_check);
                let s3 = if p3 { "PASS" } else { "FAIL" }.to_string();
                let (p4, m4) = probe_phase4_split_mnist(&ds);
                let s4 = if p4 { "PASS" } else { "FAIL" }.to_string();
                (Some(ds), trained, (p3, s3, m3), (p4, s4, m4))
            }
            Err(_) => (
                None,
                None,
                (false, "FAIL".to_string(), vec![mnist_check]),
                (false, "FAIL".to_string(), vec![]),
            ),
        }
    };
    let (axis3_passed, axis3_status, axis3_metrics) = axis3_tup;
    let axis3 = AxisScore {
        id: EVAL_AXIS3_ID,
        name: "Online Few-Shot Acquisition".to_string(),
        max_points: EVAL_AXIS3_MAX_POINTS,
        earned_points: if axis3_passed {
            EVAL_AXIS3_MAX_POINTS
        } else {
            EVAL_ZERO_POINTS
        },
        passed: axis3_passed,
        status: axis3_status,
        metrics: axis3_metrics,
    };

    let (axis4_passed, axis4_status, axis4_metrics) = axis4_tup;
    let axis4 = AxisScore {
        id: EVAL_AXIS4_ID,
        name: "Continual Learning & Retention".to_string(),
        max_points: EVAL_AXIS4_MAX_POINTS,
        earned_points: if axis4_passed {
            EVAL_AXIS4_MAX_POINTS
        } else {
            EVAL_ZERO_POINTS
        },
        passed: axis4_passed,
        status: axis4_status,
        metrics: axis4_metrics,
    };

    let (axis5_passed, axis5_status, axis5_metrics, axis6_passed, axis6_status, axis6_metrics) =
        if tier < EVAL_MAX_TIER {
            (
                false,
                "Pending (Tier 2)".to_string(),
                vec![],
                false,
                "Pending (Tier 2)".to_string(),
                vec![],
            )
        } else if let (Some(ds), Some(trained)) = (ds_opt.as_ref(), trained_opt.as_ref()) {
            let (p5, m5) = probe_phase4_live_perturbations(trained, ds);
            let s5 = if p5 { "PASS" } else { "FAIL" }.to_string();
            let (p6, m6) = probe_phase4_sleep_efficiency(trained, ds);
            let s6 = if p6 { "PASS" } else { "FAIL" }.to_string();
            (p5, s5, m5, p6, s6, m6)
        } else {
            (
                false,
                "FAIL".to_string(),
                vec![],
                false,
                "FAIL".to_string(),
                vec![],
            )
        };

    let axis5 = AxisScore {
        id: EVAL_AXIS5_ID,
        name: "On-the-Fly Perturbation Adaptation".to_string(),
        max_points: EVAL_AXIS5_MAX_POINTS,
        earned_points: if axis5_passed {
            EVAL_AXIS5_MAX_POINTS
        } else {
            EVAL_ZERO_POINTS
        },
        passed: axis5_passed,
        status: axis5_status,
        metrics: axis5_metrics,
    };

    let axis6 = AxisScore {
        id: EVAL_AXIS6_ID,
        name: "Metabolic & Spike Efficiency".to_string(),
        max_points: EVAL_AXIS6_MAX_POINTS,
        earned_points: if axis6_passed {
            EVAL_AXIS6_MAX_POINTS
        } else {
            EVAL_ZERO_POINTS
        },
        passed: axis6_passed,
        status: axis6_status,
        metrics: axis6_metrics,
    };

    let layout_ok = layouts_valid();
    let layout_check = MetricCheck {
        name: "FFI Struct Layout Parity".to_string(),
        value: format!(
            "BaseNeuron={}B (align {}B), Compartment={}B, Synapse={}B",
            size_of::<BaseNeuron>(),
            align_of::<BaseNeuron>(),
            size_of::<Compartment>(),
            size_of::<Synapse>(),
        ),
        target: "256B (align 64B), 8B, 28B".to_string(),
        passed: layout_ok,
    };
    let axis7 = AxisScore {
        id: EVAL_AXIS7_ID,
        name: "Edge Real-Time Execution & Parity".to_string(),
        max_points: EVAL_AXIS7_MAX_POINTS,
        earned_points: if layout_ok {
            EVAL_AXIS7_LAYOUT_POINTS
        } else {
            EVAL_ZERO_POINTS
        },
        passed: false,
        status: if layout_ok {
            "Partial (Layout OK; CUDA parity & TPS pending Phase 5)"
        } else {
            "FAIL"
        }
        .to_string(),
        metrics: vec![layout_check],
    };

    let axes = vec![axis1, axis2, axis3, axis4, axis5, axis6, axis7];
    let scorecard = EvalScorecard::from_results(tier, anti_cheat, axes);
    if let Some(path) = out_path {
        scorecard.save_json(path)?;
    }
    Ok(scorecard)
}

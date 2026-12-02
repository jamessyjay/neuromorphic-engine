use neuromorphic_engine::engine::constants::{
    DEFAULT_ENERGY_BUDGET_Q8, DEFAULT_GLUCOSE, DEFAULT_LIGHT, DEFAULT_OXYGEN, DEFAULT_TOXINS,
    FLAG_IS_PREDICTIVE, MASSEY_TARGET_WEIGHT, MIN_SYNAPSES_PER_NEURON, MNIST_IMG_DIM,
    MNIST_IMG_PIXELS, MNIST_MATURE_ENERGY_BUDGET_Q8, NETWORK_GRACE_PERIOD_TICKS,
    NREM_PROTECTED_ENERGY_BUDGET_Q8, NREM_PRUNE_ENERGY_BUDGET_Q8, NREM_PRUNE_WEIGHT_THRESH,
    NREM_SLEEP_NOISE_SCALE, NREM_SLEEP_WAKEFULNESS, PERTURB_LESION_FRACTION, PERTURB_LESION_SEED,
    PROXIMAL_BRANCH_COUNT, RESTING_VOLTAGE, SFA_SPIKE_JUMP, SYNAPSE_TOMBSTONE_THRESHOLD,
    VOLTAGE_PACK_SCALE, WAKEFULNESS_BASELINE, ZERO_VOLTAGE_PACKED,
};
use neuromorphic_engine::engine::ffi::{Environment, NeuronType, Synapse};
use neuromorphic_engine::mnist::pipeline::{
    MnistAblation, MnistArch, MnistPerturbation, MnistPipeline,
};
use neuromorphic_engine::network::graph::NetworkGraph;

extern "C" {
    fn tick_neuron_prepare_cpu(
        neuron: *mut neuromorphic_engine::engine::ffi::BaseNeuron,
        env: Environment,
        current_tick: u32,
    );
    fn tick_neuron_spike_cpu(
        neuron: *mut neuromorphic_engine::engine::ffi::BaseNeuron,
        env: Environment,
        current_tick: u32,
    );
}

fn clean_env(wakefulness: f32, stdp_lr: f32) -> Environment {
    Environment {
        global_oxygen_level: DEFAULT_OXYGEN,
        global_glucose_level: DEFAULT_GLUCOSE,
        dopamine_multiplier: 1.0,
        toxin_levels: DEFAULT_TOXINS,
        light_level: DEFAULT_LIGHT,
        stdp_learning_rate: stdp_lr,
        wakefulness_multiplier: wakefulness,
        thermal_noise_scale: 0.0,
    }
}

#[test]
fn test_nrem_sleep_apical_isolation_and_sfa_jump() {
    let mut g_wake = NetworkGraph::new();
    let idx_w = g_wake.add_neuron(NeuronType::Pyramidal) as usize;
    let apical_idx = 13usize;
    let packed_depol = (ZERO_VOLTAGE_PACKED as f32 - 35.0 * VOLTAGE_PACK_SCALE) as u16;
    let packed_thresh = (ZERO_VOLTAGE_PACKED as f32 - 50.0 * VOLTAGE_PACK_SCALE) as u16;

    {
        let nw = &mut g_wake.neurons[idx_w];
        nw.active_branches_mask |= 1 << apical_idx;
        nw.branches[apical_idx].branch_type = 3; // BRANCH_TYPE_TUFT
        nw.branches[apical_idx].voltage = packed_depol;
        nw.branches[apical_idx].nmda_threshold = packed_thresh;
    }

    let mut g_sleep = g_wake.clone();
    g_wake.tick(1, clean_env(WAKEFULNESS_BASELINE, 0.0));
    g_sleep.tick(1, clean_env(NREM_SLEEP_WAKEFULNESS, 0.0));

    assert!(g_wake.neurons[idx_w].predictive_ticks > 0);
    assert_ne!(g_wake.neurons[idx_w].status_flags & FLAG_IS_PREDICTIVE, 0);
    assert_eq!(g_sleep.neurons[idx_w].predictive_ticks, 0);
    assert_eq!(g_sleep.neurons[idx_w].status_flags & FLAG_IS_PREDICTIVE, 0);

    // SFA jump should be much stronger in NREM sleep than during wakefulness.
    g_wake.neurons[idx_w].current_voltage = 40.0;
    g_sleep.neurons[idx_w].current_voltage = 40.0;
    g_wake.tick(2, clean_env(WAKEFULNESS_BASELINE, 0.0));
    g_sleep.tick(2, clean_env(NREM_SLEEP_WAKEFULNESS, 0.0));
    assert!(g_wake.neurons[idx_w].adaptation_w >= SFA_SPIKE_JUMP * 0.9);
    assert!(g_sleep.neurons[idx_w].adaptation_w > g_wake.neurons[idx_w].adaptation_w * 5.0);

    // Verify wakefulness == 0.0 keeps recovery disabled while NREM replenishes ATP.
    let mut g_zero = NetworkGraph::new();
    g_zero.set_astrocyte_diffusion(0.0, 0.0);
    let z = g_zero.add_neuron(NeuronType::Pyramidal) as usize;
    g_zero.neurons[z].energy_atp = 80.0;
    let mut g_rec = g_zero.clone();
    let tick_post_grace = NETWORK_GRACE_PERIOD_TICKS + 1;
    g_zero.tick(tick_post_grace, clean_env(0.0, 0.0));
    g_rec.tick(tick_post_grace, clean_env(NREM_SLEEP_WAKEFULNESS, 0.0));
    assert!(g_zero.neurons[z].energy_atp < 80.0);
    assert!(g_rec.neurons[z].energy_atp > 80.0);
}

#[test]
fn test_nrem_sleep_depression_biased_stdp_and_massey_decay() {
    let mut g = NetworkGraph::new();
    let s0 = g.add_neuron(NeuronType::Pyramidal);
    let s1 = g.add_neuron(NeuronType::Pyramidal);
    let s2 = g.add_neuron(NeuronType::Pyramidal);
    let tgt = g.add_neuron(NeuronType::Pyramidal);

    g.connect(s0, tgt, 0.20, 0, false, true);
    g.connect(s1, tgt, 0.14, 0, false, true);
    g.connect(s2, tgt, 0.25, 0, false, true);
    g.synapses[2].energy_budget_q8 = NREM_PROTECTED_ENERGY_BUDGET_Q8;

    let changed = g.apply_massey_sleep_decay(500, MASSEY_TARGET_WEIGHT, |_, _| false);
    assert!(changed >= 2);
    assert!(g.synapses[0].weight < 0.20);
    assert!(g.synapses[1].weight < 0.14);
    assert!(g.synapses[0].weight > g.synapses[1].weight);
    assert!((g.synapses[2].weight - 0.25).abs() < 1e-6);

    // Verify acausal LTD during NREM sleep is stronger than wakefulness.
    let run_acausal = |wakefulness: f32| -> f32 {
        let mut net = NetworkGraph::new();
        let pre = net.add_neuron(NeuronType::Pyramidal);
        let post = net.add_neuron(NeuronType::Pyramidal);
        net.neurons[pre as usize].axonal_delay = 1;
        net.neurons[post as usize].active_branches_mask |= 1;
        net.neurons[post as usize].branches[0].branch_type = 1;
        net.synapses.push(Synapse {
            source_id: pre,
            target_id: post,
            weight: 1.0,
            energy_budget_q8: DEFAULT_ENERGY_BUDGET_Q8,
            ..Default::default()
        });
        let env = clean_env(wakefulness, 0.5);
        net.neurons[post as usize].current_voltage = 40.0;
        net.tick(1, env);
        net.neurons[pre as usize].current_voltage = 40.0;
        net.tick(2, env);
        net.tick(3, env);
        net.tick(4, env);
        net.synapses[0].weight - 1.0
    };

    let dw_wake = run_acausal(WAKEFULNESS_BASELINE);
    let dw_sleep = run_acausal(NREM_SLEEP_WAKEFULNESS);
    assert!(dw_wake < 0.0);
    assert!(dw_sleep < dw_wake * 2.0, "dw_sleep={} dw_wake={}", dw_sleep, dw_wake);
}

#[test]
fn test_microglia_sleep_pruning_reduces_total_in_weight_and_atp_power() {
    let mut g = NetworkGraph::new();
    let tgt = g.add_neuron(NeuronType::Pyramidal);
    for idx in 0..(MIN_SYNAPSES_PER_NEURON + 2) {
        let src = g.add_neuron(NeuronType::Pyramidal);
        let (w, budget) = if idx < 2 {
            (NREM_PRUNE_WEIGHT_THRESH * 0.5, DEFAULT_ENERGY_BUDGET_Q8)
        } else {
            (1.5, NREM_PROTECTED_ENERGY_BUDGET_Q8)
        };
        g.connect(src, tgt, w, (idx as u8) % PROXIMAL_BRANCH_COUNT, false, true);
        if let Some(s) = g.synapses.last_mut() {
            s.energy_budget_q8 = budget;
        }
    }

    let p_before = g.measure_four_term_atp_power(0, 0.0);
    let stats = g.run_nrem_sleep_block(
        0,
        20,
        clean_env(WAKEFULNESS_BASELINE, 0.01),
        NREM_SLEEP_NOISE_SCALE,
        MASSEY_TARGET_WEIGHT,
        NREM_PRUNE_WEIGHT_THRESH,
        NREM_PRUNE_ENERGY_BUDGET_Q8,
        |_, _| false,
    );
    let p_after = g.measure_four_term_atp_power(0, 0.0);

    assert_eq!(stats.pruned_synapses, 2);
    assert!(g.synapses[0].weight < SYNAPSE_TOMBSTONE_THRESHOLD);
    assert!(g.synapses[1].weight < SYNAPSE_TOMBSTONE_THRESHOLD);
    assert!(stats.total_in_weight_after < stats.total_in_weight_before);
    assert!(p_after.maintenance < p_before.maintenance);
}

#[test]
fn test_image_perturbations_invert_and_rotate45() {
    let mut img = vec![0.0f32; MNIST_IMG_PIXELS];
    let center_row = MNIST_IMG_DIM / 2;
    for col in 6..22 {
        img[center_row * MNIST_IMG_DIM + col] = 1.0;
    }

    let inv = MnistPipeline::transform_mnist_image(&img, MnistPerturbation::ContrastInvert);
    assert!((inv[0] - 1.0).abs() < 1e-6);
    assert!((inv[center_row * MNIST_IMG_DIM + 10] - 0.0).abs() < 1e-6);

    let rot = MnistPipeline::transform_mnist_image(&img, MnistPerturbation::Rotate45);
    assert_eq!(rot.len(), MNIST_IMG_PIXELS);
    assert!(rot.iter().all(|&p| (0.0..=1.0).contains(&p)));
    assert!(rot[center_row * MNIST_IMG_DIM + (MNIST_IMG_DIM / 2)] > 0.4);
    assert!(rot[center_row * MNIST_IMG_DIM + 6] < 0.1);
}

#[test]
fn test_hidden_lesion_10_percent_kills_without_reset() {
    let mut p = MnistPipeline::new(
        MnistArch::Stage3B { shared_weights: true },
        MnistAblation::None,
    );
    let hidden_total = p.l1_range().1 + p.p1_range().unwrap().1 + p.l2_range().unwrap().1;
    let out_start = p.output_range().0;
    let marker_idx = p
        .graph
        .synapses
        .iter()
        .position(|s| s.target_id as usize == out_start)
        .unwrap();
    p.graph.synapses[marker_idx].weight = 0.19;

    let killed = p.apply_hidden_lesion(PERTURB_LESION_FRACTION, PERTURB_LESION_SEED);
    let expected = ((hidden_total as f32) * PERTURB_LESION_FRACTION).round() as usize;
    assert_eq!(killed, expected);
    assert!((p.graph.synapses[marker_idx].weight - 0.19).abs() < 1e-6);

    let dead_id = p
        .graph
        .neurons
        .iter()
        .position(|n| n.is_alive == 0)
        .unwrap();
    let env = clean_env(WAKEFULNESS_BASELINE, 0.0);
    for t in 1..=1_050 {
        unsafe {
            tick_neuron_prepare_cpu(&mut p.graph.neurons[dead_id], env, t);
            tick_neuron_spike_cpu(&mut p.graph.neurons[dead_id], env, t);
        }
    }
    assert_eq!(
        p.graph.neurons[dead_id].is_alive, 0,
        "Lesioned neuron must not Phoenix-resurrect"
    );
    assert!((p.graph.neurons[dead_id].resting_voltage - RESTING_VOLTAGE).abs() < 10.0);
}

#[test]
fn test_ltp_selective_malkin_and_reconsolidation() {
    let mut p = MnistPipeline::new(
        MnistArch::Stage3B { shared_weights: true },
        MnistAblation::None,
    );
    let (out_s, _) = p.output_range();
    // Mark a synaptic spine on class 0+ as LTP-tagged, leave class 5+ untagged, then run sleep consolidation.
    let c0_syn = p
        .graph
        .synapses
        .iter()
        .position(|s| s.target_id as usize == out_s)
        .unwrap();
    let c5_syn = p
        .graph
        .synapses
        .iter()
        .position(|s| s.target_id as usize == out_s + 10)
        .unwrap();

    p.graph.synapses[c0_syn].energy_budget_q8 = 900; // > NREM_CONSOLIDATION_TAG_THRESH
    p.graph.synapses[c5_syn].energy_budget_q8 = MNIST_MATURE_ENERGY_BUDGET_Q8;

    let _stats = p.run_nrem_sleep_consolidation(40);
    assert!(p.graph.synapses[c0_syn].energy_budget_q8 > 4000);
    assert_eq!(
        p.graph.synapses[c5_syn].energy_budget_q8,
        MNIST_MATURE_ENERGY_BUDGET_Q8
    );
}

#[test]
fn test_mnist_pipeline_restore_from_snapshot_rebuilds_indices() {
    let mut src = MnistPipeline::new(
        MnistArch::Stage3B { shared_weights: true },
        MnistAblation::None,
    );
    let _stats = src.run_nrem_sleep_consolidation(40);
    assert!(src.post_sleep_sparse);
    src.current_tick = src.trial_ticks() * 12;

    let mut dst = MnistPipeline::new(
        MnistArch::Stage3B { shared_weights: true },
        MnistAblation::None,
    );
    dst.restore_from_snapshot(src.graph.clone(), src.current_tick)
        .expect("matching Stage3B snapshot should restore cleanly");
    assert_eq!(dst.current_tick, src.current_tick);
    assert_eq!(dst.images_seen, 12);
    assert!(dst.post_sleep_sparse);

    let blank_img = vec![0.0f32; MNIST_IMG_PIXELS];
    let _res = dst.present_image(&blank_img, 0, true, false, |_, _, _, _, _| {});

    let mut mismatch = MnistPipeline::new(MnistArch::Stage3A, MnistAblation::None);
    let err = mismatch.restore_from_snapshot(src.graph, 0);
    assert!(err.is_err(), "Stage3B graph must fail validation on Stage3A pipeline");
}

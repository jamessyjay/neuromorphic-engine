pub mod anti_cheat;
pub mod scorecard;

use crate::engine::ffi::{
    BaseNeuron, Compartment, Environment, NeuronType, Synapse,
};
use crate::eval::anti_cheat::{
    audit_environment_and_layouts, env_bounds_valid, layouts_valid, EvalProtocolFlags,
};
use crate::eval::scorecard::{AxisScore, EvalScorecard, MetricCheck};
use crate::mnist::MnistDataset;
use crate::network::graph::NetworkGraph;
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
        neurotransmitter_buffer: 0.0,
        last_activation_tick: 0,
        ticks_below_threshold: 0,
        ticks_until_delivery: 0,
        flags: 0,
        _padding: [0; 2],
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
            let passed = ds.train.images.len() == 60_000 && ds.test.images.len() == 10_000;
            MetricCheck {
                name: "MNIST Train/Unseen Test Dataset Integrity".to_string(),
                value: format!("{} train / {} test", ds.train.images.len(), ds.test.images.len()),
                target: "60000 train / 10000 test".to_string(),
                passed,
            }
        }
        Err(e) => MetricCheck {
            name: "MNIST Train/Unseen Test Dataset Integrity".to_string(),
            value: format!("Error: {}", e),
            target: "60000 train / 10000 test".to_string(),
            passed: false,
        },
    }
}

pub fn run_eval_tier(
    tier: u8,
    default_env: &Environment,
    data_dir: &str,
    out_path: Option<&str>,
) -> Result<EvalScorecard, Box<dyn std::error::Error>> {
    if tier > 2 {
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
        id: 1,
        name: "Biophysical & Metabolic Fidelity".to_string(),
        max_points: 15.0,
        earned_points: if axis1_passed { 15.0 } else { 0.0 },
        passed: axis1_passed,
        status: if axis1_passed { "PASS" } else { "FAIL" }.to_string(),
        metrics: vec![leak_check, nmda_check, stdp_check, env_check],
    };

    let axis2 = AxisScore {
        id: 2,
        name: "Autonomous Stability & E/I Criticality".to_string(),
        max_points: 15.0,
        earned_points: 0.0,
        passed: false,
        status: "Pending (Phase 2)".to_string(),
        metrics: vec![],
    };

    let mnist_check = probe_mnist_dataset(data_dir);
    let axis3 = AxisScore {
        id: 3,
        name: "Online Few-Shot Acquisition".to_string(),
        max_points: 20.0,
        earned_points: 0.0,
        passed: false,
        status: "Pending (Phase 3)".to_string(),
        metrics: vec![mnist_check],
    };

    let axis4 = AxisScore {
        id: 4,
        name: "Continual Learning & Retention".to_string(),
        max_points: 15.0,
        earned_points: 0.0,
        passed: false,
        status: "Pending (Phase 4)".to_string(),
        metrics: vec![],
    };

    let axis5 = AxisScore {
        id: 5,
        name: "On-the-Fly Perturbation Adaptation".to_string(),
        max_points: 15.0,
        earned_points: 0.0,
        passed: false,
        status: "Pending (Phase 4)".to_string(),
        metrics: vec![],
    };

    let axis6 = AxisScore {
        id: 6,
        name: "Metabolic & Spike Efficiency".to_string(),
        max_points: 10.0,
        earned_points: 0.0,
        passed: false,
        status: "Pending (Phase 2/4)".to_string(),
        metrics: vec![],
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
        id: 7,
        name: "Edge Real-Time Execution & Parity".to_string(),
        max_points: 10.0,
        earned_points: if layout_ok { 2.0 } else { 0.0 },
        passed: false,
        status: if layout_ok {
            "Partial (Layout OK; CUDA parity & TPS pending Phase 1/5)"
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

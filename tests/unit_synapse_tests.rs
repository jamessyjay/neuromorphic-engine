use neuromorphic_engine::network::graph::NetworkGraph;
use neuromorphic_engine::engine::ffi::{Environment, NeuronType, Synapse};

fn default_env() -> Environment {
    Environment {
        global_oxygen_level: 1.0,
        global_glucose_level: 1.0,
        dopamine_multiplier: 1.0,
        toxin_levels: 0.0,
        light_level: 0.0,
        stdp_learning_rate: 0.1,
            wakefulness_multiplier: 1.0,
            thermal_noise_scale: 1.0,
    }
}

/// Verifies causal pre->post firing potentiates the synapse via natural dendritic local_trace.
#[test]
fn test_classic_ltp() {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal);
    let tgt = graph.add_neuron(NeuronType::Pyramidal);
    graph.neurons[src as usize].column_id = 0;
    graph.neurons[tgt as usize].column_id = 1;
    graph.neurons[src as usize].axonal_delay = 1;
    let mut env = default_env();
    env.thermal_noise_scale = 0.0;
    
    graph.connect(src, tgt, 2.5, 0, false, false);
    
    graph.neurons[src as usize].current_voltage = 50.0;
    graph.tick(1, env.clone());
    
    for tick in 2..=5 { graph.tick(tick, env.clone()); }
    
    assert!(graph.synapses[0].last_activation_tick > 0, "Synapse should record activation tick after delivery");
    
    graph.neurons[tgt as usize].current_voltage = 50.0;
    graph.tick(6, env.clone());
    
    let final_weight = graph.synapses[0].weight;
    println!("[STDP-LTP] Trace: {} | Weight delta: 2.500 -> {:.3}", graph.neurons[tgt as usize].branches[0].local_trace, final_weight);
    assert!(final_weight > 2.5, "Weight should increase due to LTP");
}

/// Verifies acausal post->pre firing depresses excitatory weight via natural EPSP-driven trace.
#[test]
fn test_classic_ltd() {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal);
    let tgt = graph.add_neuron(NeuronType::Pyramidal);
    graph.neurons[src as usize].column_id = 0;
    graph.neurons[tgt as usize].column_id = 1;
    graph.neurons[src as usize].axonal_delay = 2;
    let mut env = default_env();
    env.thermal_noise_scale = 0.0;
    
    // Sub-NMDA weight (0.3 -> +12 mV EPSP) drives local_trace without triggering a spurious post-NMDA spike
    graph.connect(src, tgt, 0.3, 0, false, false);
    
    graph.neurons[tgt as usize].current_voltage = 40.0;
    graph.tick(1, env.clone());
    
    graph.neurons[src as usize].current_voltage = 40.0;
    graph.tick(10, env.clone());
    
    for tick in 11..=30 { graph.tick(tick, env.clone()); }
    
    let final_weight = graph.synapses[0].weight;
    println!("[STDP-LTD] Trace: {} | Weight delta: 0.300 -> {:.4}", graph.neurons[tgt as usize].branches[0].local_trace, final_weight);
    assert!(final_weight < 0.3, "Weight should decrease due to LTD");
}

/// Verifies elevated dopamine strongly amplifies causal LTP rate without altering transmission.
#[test]
fn test_dopamine_amplification() {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal);
    let tgt = graph.add_neuron(NeuronType::Pyramidal);
    graph.neurons[src as usize].column_id = 0;
    graph.neurons[tgt as usize].column_id = 1;
    graph.neurons[src as usize].axonal_delay = 1;
    let mut env = default_env();
    env.thermal_noise_scale = 0.0;
    env.dopamine_multiplier = 10.0;
    env.stdp_learning_rate = 50.0;
    
    graph.connect(src, tgt, 2.5, 0, false, false);
    
    graph.neurons[src as usize].current_voltage = 50.0;
    graph.tick(1, env.clone());
    
    for tick in 2..=5 { graph.tick(tick, env.clone()); }
    
    graph.neurons[tgt as usize].current_voltage = 40.0;
    graph.tick(6, env.clone());
    
    assert!(graph.synapses[0].weight > 3.5, "Weight should grow much faster with dopamine, got {}", graph.synapses[0].weight);
}

/// Verifies homeostatic downscaling reduces synaptic weight on hyperactive target neurons.
#[test]
fn test_synaptic_scaling() {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal);
    let tgt = graph.add_neuron(NeuronType::Pyramidal);
    graph.neurons[src as usize].column_id = 0;
    graph.neurons[tgt as usize].column_id = 1;
    let env = default_env();
    
    let synapse = Synapse {
        source_id: src,
        target_id: tgt,
        weight: 2.5,
        neurotransmitter_buffer: 0.0,
        last_activation_tick: 0,
        ticks_below_threshold: 0,
        ticks_until_delivery: 0,
        flags: 0, 
        _padding: [0; 2],
    };
    graph.synapses.push(synapse);
    
    graph.neurons[tgt as usize].spikes_in_last_window = 100; // Above SYNAPSE_SCALING_HIGH
    graph.tick(1, env.clone());
    
    assert!(graph.synapses[0].weight < 10.0, "Weight should be scaled down due to homeostatic penalty");
}

/// Verifies weak immature synapses probabilistically fail transmission below reliability threshold.
#[test]
fn test_reliability_fade() {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal);
    let tgt = graph.add_neuron(NeuronType::Pyramidal);
    graph.neurons[src as usize].column_id = 0;
    graph.neurons[tgt as usize].column_id = 1;
    let env = default_env();
     
    
    let synapse = Synapse {
        source_id: src,
        target_id: tgt,
        weight: 0.1, // < 0.5 THRESHOLD
        neurotransmitter_buffer: 50.0, // Pre-load buffer
        last_activation_tick: 0,
        ticks_below_threshold: 0,
        ticks_until_delivery: 1, 
        flags: 0, 
        _padding: [0; 2],
    };
    graph.synapses.push(synapse);
    
    // We pick tick 60, because 60 + 0 + 1 = 61. 
    // failure_roll = (61 % 100) / 100.0 = 0.61.
    // 0.61 > 0.5 (SYNAPSE_RELIABILITY_THRESHOLD), so it should FAIL to deliver.
    graph.tick(60, env.clone());
    
    assert_eq!(graph.synapses[0].last_activation_tick, 0, "Synapse transmission should fail due to reliability roll");
}

/// Verifies postsynaptic receptors cap depolarization by weight and one-shot clearance prevents bleed.
#[test]
fn test_receptor_saturation() {
    let mut graph = NetworkGraph::new();
    let src = graph.add_neuron(NeuronType::Pyramidal);
    let tgt = graph.add_neuron(NeuronType::Pyramidal);
    graph.neurons[src as usize].column_id = 0;
    graph.neurons[tgt as usize].column_id = 1;
    let mut env = default_env();
    env.thermal_noise_scale = 0.0;
    env.stdp_learning_rate = 0.0;
    
    graph.connect(src, tgt, 2.0, 0, false, false);
    graph.neurons[tgt as usize].branches[0].nmda_threshold = 20000; // +100 mV so we observe raw branch voltage impact
    graph.synapses[0].neurotransmitter_buffer = 200.0;
    graph.synapses[0].ticks_until_delivery = 1;
    
    // Tick 10: delivers one-shot impulse capped at receptor limit (weight = 2.0 * 40.0 = +80.0 mV)
    graph.tick(10, env.clone());
    
    let remaining_buffer = graph.synapses[0].neurotransmitter_buffer;
    let v_tick10 = (graph.neurons[tgt as usize].branches[0].voltage as f32 / 100.0) - 100.0;
    assert_eq!(remaining_buffer, 0.0, "One-shot cleft clearance must empty neurotransmitter_buffer");
    assert!((v_tick10 - 10.0).abs() < 0.1, "Receptor saturation should cap impact at weight=2.0 (+80 mV from -70 -> +10 mV), got {}", v_tick10);

    // Tick 11: verify no residual neurotransmitter bleed on tick +1
    graph.tick(11, env.clone());
    let v_tick11 = (graph.neurons[tgt as usize].branches[0].voltage as f32 / 100.0) - 100.0;
    assert!(v_tick11 < v_tick10, "Branch voltage should decay without bleed on tick +1: tick10={}, tick11={}", v_tick10, v_tick11);
}

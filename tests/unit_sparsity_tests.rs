use neuromorphic_engine::network::graph::NetworkGraph;
use neuromorphic_engine::engine::ffi::{Environment, NeuronType};

#[test]
fn test_sdr_activity_limit() {
    let mut graph = NetworkGraph::new();
    
    // Create 1000 neurons, grouped into minicolumns of 10
    for i in 0..1000 {
        graph.add_neuron(NeuronType::Pyramidal);
        let id = graph.neurons.len() - 1;
        graph.neurons[id].column_id = (i / 100) as u16;
        graph.neurons[id].minicolumn_id = ((i % 100) / 10) as u8;
        graph.neurons[id].layer_id = 4;
        
         
    }
    
    graph.force_sync_gpu();
    
    // Blast them all with massive excitation (noise)
    for i in 0..1000 {
        graph.neurons[i].current_voltage = 50.0 + (i % 20) as f32;
        if i % 10 == 0 {
            // Make one neuron per minicolumn predictive so we trigger WTA instead of Bursting
            graph.neurons[i].status_flags |= 2; // FLAG_IS_PREDICTIVE
        }
    }
    
    let env = Environment {
        global_oxygen_level: 1.0,
        global_glucose_level: 1.0,
        dopamine_multiplier: 1.0,
        toxin_levels: 0.0,
        light_level: 0.0,
        stdp_learning_rate: 0.1,
        wakefulness_multiplier: 1.0,
            thermal_noise_scale: 1.0,
    };
    
    // Process tick (WTA + Physics)
    graph.tick(1, env);
    
    let active_neurons = graph.neurons.iter().filter(|n| n.last_spike_tick == 1).count();
    let sparsity_percent = (active_neurons as f32 / 1000.0) * 100.0;
    
    println!("Sparsity: {:.2}% ({} active out of 1000)", sparsity_percent, active_neurons);
    
    // SDR target: 2-10% sparsity
    assert!(sparsity_percent > 1.0 && sparsity_percent <= 15.0, "Sparsity should be highly regulated via WTA. Got {}%", sparsity_percent);
}

#[test]
fn test_wta_phase_inhibition_suppresses_non_winners() {
    let env = Environment {
        global_oxygen_level: 1.0,
        global_glucose_level: 1.0,
        dopamine_multiplier: 1.0,
        toxin_levels: 0.0,
        light_level: 0.0,
        stdp_learning_rate: 0.0,
        wakefulness_multiplier: 1.0,
        thermal_noise_scale: 0.0,
    };

    // (a) When a predictive neuron wins minicolumn WTA, non-predictive competitors are inhibited before spiking.
    let mut graph = NetworkGraph::new();
    let loser = graph.add_neuron(NeuronType::Pyramidal) as usize;
    let winner = graph.add_neuron(NeuronType::Pyramidal) as usize;
    for &idx in &[loser, winner] {
        graph.neurons[idx].column_id = 0;
        graph.neurons[idx].minicolumn_id = 0;
        graph.neurons[idx].layer_id = 4;
        graph.neurons[idx].current_voltage = 50.0;
    }
    graph.neurons[winner].status_flags |= neuromorphic_engine::engine::constants::FLAG_IS_PREDICTIVE;

    graph.tick(1, env);

    assert_eq!(graph.neurons[winner].last_spike_tick, 1, "Predictive WTA winner must spike");
    assert_eq!(graph.neurons[loser].last_spike_tick, 0, "Suppressed competitor must not spike");
    assert_ne!(
        graph.neurons[loser].status_flags & neuromorphic_engine::engine::constants::FLAG_IS_INHIBITED,
        0,
        "Suppressed competitor must receive FLAG_IS_INHIBITED during WTA phase"
    );

    // (b) When no competitor is predictive, surprise bursting omits lateral inhibition so both fire.
    let mut surprise_graph = NetworkGraph::new();
    let n0 = surprise_graph.add_neuron(NeuronType::Pyramidal) as usize;
    let n1 = surprise_graph.add_neuron(NeuronType::Pyramidal) as usize;
    for &idx in &[n0, n1] {
        surprise_graph.neurons[idx].column_id = 0;
        surprise_graph.neurons[idx].minicolumn_id = 0;
        surprise_graph.neurons[idx].layer_id = 4;
        surprise_graph.neurons[idx].current_voltage = 50.0;
        surprise_graph.neurons[idx].status_flags = 0;
    }

    surprise_graph.tick(1, env);

    assert_eq!(surprise_graph.neurons[n0].last_spike_tick, 1, "Non-predictive neuron 0 should burst");
    assert_eq!(surprise_graph.neurons[n1].last_spike_tick, 1, "Non-predictive neuron 1 should burst");
}

#[test]
fn test_l4_to_l23_feedforward_propagation() {
    let mut graph = NetworkGraph::new();
    let l4 = graph.add_neuron(NeuronType::Pyramidal);
    let l23 = graph.add_neuron(NeuronType::Pyramidal);

    graph.neurons[l4 as usize].column_id = 0;
    graph.neurons[l4 as usize].minicolumn_id = 0;
    graph.neurons[l4 as usize].layer_id = 4;
    graph.neurons[l4 as usize].axonal_delay = 1;

    graph.neurons[l23 as usize].column_id = 0;
    graph.neurons[l23 as usize].minicolumn_id = 1;
    graph.neurons[l23 as usize].layer_id = 2;

    // Proximal branch 0 feedforward excitatory projection L4 -> L2/3.
    graph.connect(l4, l23, 2.5, 0, false, true);
    assert_eq!(
        graph.neurons[l23 as usize].branches[0].branch_type,
        neuromorphic_engine::engine::constants::BRANCH_TYPE_BASAL
    );

    let env = Environment {
        global_oxygen_level: 1.0,
        global_glucose_level: 1.0,
        dopamine_multiplier: 1.0,
        toxin_levels: 0.0,
        light_level: 0.0,
        stdp_learning_rate: 0.0,
        wakefulness_multiplier: 1.0,
        thermal_noise_scale: 0.0,
    };

    graph.neurons[l4 as usize].current_voltage = 50.0;
    for tick in 1..=4 {
        graph.tick(tick, env);
    }

    assert_eq!(graph.neurons[l4 as usize].last_spike_tick, 1, "L4 neuron should fire on tick 1");
    assert!(
        graph.neurons[l23 as usize].last_spike_tick >= 2,
        "L2/3 target should fire after L4 proximal feedforward delivery, got last_spike_tick={}",
        graph.neurons[l23 as usize].last_spike_tick
    );
}

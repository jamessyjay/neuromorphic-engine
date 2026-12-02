

use neuromorphic_engine::engine::constants::*;
use neuromorphic_engine::runner::modes::*;
use neuromorphic_engine::monitor::visualization::*;

use neuromorphic_engine::engine::snapshot::BrainSnapshot;
use tokio::sync::broadcast;
use std::env;
use std::sync::{Arc, Mutex};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("Initializing neuromorphic-engine Hybrid Engine...");

    let args: Vec<String> = env::args().collect();
    let is_ui_enabled = args.contains(&String::from("--ui"));
    let is_benchmark = args.contains(&String::from("--benchmark"));
    let is_stress_test = args.contains(&String::from("--stress-test"));
    let is_dopamine_rush = args.contains(&String::from("--dopamine-rush"));
    let is_reflex_arc = args.contains(&String::from("--reflex-arc"));
    let is_inhibition_loop = args.contains(&String::from("--inhibition-loop"));
    let is_scaling_test = args.contains(&String::from("--scaling-test"));
    let is_frequency_test = args.contains(&String::from("--frequency-test"));
    let is_emergence_test = args.contains(&String::from("--emergence-test"));
    let is_morphology_audit = args.contains(&String::from("--morphology-audit"));
    let is_spatial_test = args.contains(&String::from("--spatial-test"));
    let is_passive_leak_test = args.contains(&String::from("--passive-leak-test"));
    let is_sleep_test = args.contains(&String::from("--sleep-test"));
    let is_bench_scaling = args.contains(&String::from("--bench-scaling"));
    let is_bench_io = args.contains(&String::from("--bench-io"));
    let is_ui_test = args.contains(&String::from("--ui-test"));
    let is_mnist = args.contains(&String::from("--mnist"));
    let is_inference = args.contains(&String::from("--inference"));
    let is_mnist_unshared = args.contains(&String::from("--mnist-unshared"));

    let mut parsed_neurons = DEFAULT_BENCHMARK_NEURONS;
    let mut parsed_synapses = DEFAULT_BENCHMARK_SYNAPSES;
    let mut parsed_ticks = DEFAULT_SIMULATION_TICKS;
    let mut save_path: Option<String> = None;
    let mut load_path: Option<String> = None;
    let mut eval_tier: Option<u8> = None;
    let mut eval_out = String::from("reports/eval_latest.json");
    let mut mnist_arch_str = String::from("3a");
    let mut mnist_ablation_str = String::from("none");
    let mut sleep_every: Option<usize> = None;
    
    if is_ui_test {
        parsed_ticks = 50_000;
    }

    for i in 1..args.len() {
        if args[i] == "--neurons" && i + 1 < args.len() {
            parsed_neurons = args[i+1].parse().unwrap_or(parsed_neurons);
        }
        if args[i] == "--synapses" && i + 1 < args.len() {
            parsed_synapses = args[i+1].parse().unwrap_or(parsed_synapses);
        }
        if args[i] == "--ticks" && i + 1 < args.len() {
            parsed_ticks = args[i+1].parse().unwrap_or(parsed_ticks);
        }
        if args[i] == "--save-path" && i + 1 < args.len() {
            save_path = Some(args[i+1].clone());
        }
        if args[i] == "--load-path" && i + 1 < args.len() {
            load_path = Some(args[i+1].clone());
        }
        if args[i] == "--eval-tier" {
            if i + 1 >= args.len() {
                return Err("Missing value for --eval-tier (expected 0, 1, 2, or all)".into());
            }
            let raw = args[i + 1].as_str();
            let parsed = if raw == "all" {
                2
            } else {
                raw.parse::<u8>().map_err(|_| {
                    format!("Invalid --eval-tier value '{}' (expected 0, 1, 2, or all)", raw)
                })?
            };
            if parsed > 2 {
                return Err(format!("Unsupported --eval-tier value '{}' (expected 0, 1, 2, or all)", raw).into());
            }
            eval_tier = Some(parsed);
        }
        if args[i] == "--eval-out" {
            if i + 1 >= args.len() {
                return Err("Missing value for --eval-out".into());
            }
            eval_out = args[i + 1].clone();
        }
        if args[i] == "--arch" {
            if i + 1 >= args.len() {
                return Err("Missing value for --arch (expected 3a or 3b)".into());
            }
            mnist_arch_str = args[i + 1].to_lowercase();
        }
        if args[i] == "--ablation" {
            if i + 1 >= args.len() {
                return Err("Missing value for --ablation (expected none, stdp-off, atp-off, istdp-off, or sleep-off)".into());
            }
            mnist_ablation_str = args[i + 1].to_lowercase();
        }
        if args[i] == "--sleep-every" {
            if i + 1 >= args.len() {
                return Err("Missing value for --sleep-every (expected positive integer image interval)".into());
            }
            let parsed = args[i + 1].parse::<usize>().map_err(|_| {
                format!("Invalid --sleep-every value '{}' (expected positive integer)", args[i + 1])
            })?;
            if parsed == 0 {
                return Err("--sleep-every must be > 0".into());
            }
            sleep_every = Some(parsed);
        }
    }

    let mnist_arch = match mnist_arch_str.as_str() {
        "3a" => neuromorphic_engine::mnist::pipeline::MnistArch::Stage3A,
        "3b" => neuromorphic_engine::mnist::pipeline::MnistArch::Stage3B {
            shared_weights: !is_mnist_unshared,
        },
        other => {
            return Err(format!("Unsupported --arch '{}' (expected 3a or 3b)", other).into());
        }
    };
    let mnist_ablation = match mnist_ablation_str.as_str() {
        "none" => neuromorphic_engine::mnist::pipeline::MnistAblation::None,
        "stdp-off" => neuromorphic_engine::mnist::pipeline::MnistAblation::StdpOff,
        "atp-off" => neuromorphic_engine::mnist::pipeline::MnistAblation::AtpOff,
        "istdp-off" => neuromorphic_engine::mnist::pipeline::MnistAblation::IstdpOff,
        "sleep-off" => neuromorphic_engine::mnist::pipeline::MnistAblation::SleepMetaOff,
        other => {
            return Err(format!(
                "Unsupported --ablation '{}' (expected none, stdp-off, atp-off, istdp-off, or sleep-off)",
                other
            )
            .into());
        }
    };

    let (tx, _rx) = broadcast::channel(100);

    // Shared Environment for UI updates
    let default_env = neuromorphic_engine::engine::ffi::Environment {
        global_oxygen_level: DEFAULT_OXYGEN,
        global_glucose_level: DEFAULT_GLUCOSE,
        dopamine_multiplier: 1.0,
        toxin_levels: 0.0,
        light_level: 0.0,
        stdp_learning_rate: 0.01,
            wakefulness_multiplier: 1.0,
            thermal_noise_scale: 1.0,
    };

    if let Some(tier) = eval_tier {
        let scorecard = neuromorphic_engine::eval::run_eval_tier(
            tier,
            &default_env,
            "data",
            Some(&eval_out),
        )?;
        scorecard.print_summary();
        println!("Saved evaluation scorecard to {}", eval_out);
        return Ok(());
    }

    let shared_env = Arc::new(Mutex::new(default_env));

    
    let tx_option = if is_ui_enabled || is_ui_test {
        println!("Spawning WebSocket server on port 3030...");
        let tx_clone = tx.clone();
        let env_clone = shared_env.clone();
        tokio::spawn(async move {
            neuromorphic_engine::monitor::streamer::start_server(tx_clone, env_clone).await;
        });
        tokio::time::sleep(tokio::time::Duration::from_millis(200)).await;
        Some(tx)
    } else {
        println!("UI Mode disabled. Running in headless high-performance mode (use --ui to enable visualizer).");
        None
    };

    if is_bench_scaling {
        run_bench_scaling().await?;
    } else if is_bench_io {
        run_bench_io().await?;
    } else if is_mnist {
        if tx_option.is_some() {
            println!("\n=======================================================");
            println!("🚀 UI MODE ACTIVE: Open http://127.0.0.1:3030/index.html");
            println!("⏳ Waiting 5 seconds for WebSocket connection before starting ticks...");
            println!("=======================================================\n");
            tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
        }
        neuromorphic_engine::runner::modes::run_mnist_mode(
            parsed_ticks,
            tx_option.clone(),
            shared_env.clone(),
            true,
            is_ui_enabled,
            is_inference,
            save_path.clone(),
            load_path.clone(),
            mnist_arch,
            mnist_ablation,
            sleep_every,
        ).await?;
        println!("✅ MNIST Simulation finished.");
        return Ok(());
    } else if is_ui_test {

        run_ui_test(tx_option.clone(), shared_env.clone()).await?;
        println!("UI test simulation finished.");
    } else if is_sleep_test {
        run_sleep_test()?;
        return Ok(());
    }

    if is_benchmark {
        // Force fresh start for benchmark if requested
        if args.contains(&String::from("--fresh"))
            && std::path::Path::new("brain_save.bin").exists() {
                println!("Deleting old brain_save.bin for a fresh start...");
                let _ = std::fs::remove_file("brain_save.bin");
            }

        if tx_option.is_some() {
            println!("\n=======================================================");
            println!("🚀 UI MODE ACTIVE: Open http://127.0.0.1:3030/index.html");
            println!("⏳ Waiting 5 seconds for WebSocket connection before starting ticks...");
            println!("=======================================================\n");
            tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
        }

        let data = run_benchmark_mode(parsed_neurons, parsed_synapses, parsed_ticks, tx_option, shared_env.clone(), true).await?;
        render_benchmark_chart(&data, "graphs/benchmark_load.png")?;
        return Ok(());
    }

    if is_scaling_test {
        run_scaling_benchmarks().await?;
        return Ok(());
    }

    if is_emergence_test {
        run_emergence_test_mode()?;
        return Ok(());
    }

    if is_morphology_audit {
        run_morphology_audit()?;
        return Ok(());
    }

    if is_spatial_test {
        run_spatial_summation_test()?;
        return Ok(());
    }

    if is_passive_leak_test {
        run_passive_leak_test()?;
        return Ok(());
    }

    if is_frequency_test {
        run_frequency_test_mode()?;
        return Ok(());
    }

    if is_stress_test {
        run_stress_test_mode()?;
        return Ok(());
    }

    if is_dopamine_rush {
        run_dopamine_rush_mode()?;
        return Ok(());
    }

    if is_reflex_arc {
        run_reflex_arc_mode()?;
        return Ok(());
    }

    if is_inhibition_loop {
        run_inhibition_loop_mode()?;
        return Ok(());
    }

    let is_fresh = args.contains(&String::from("--fresh"));
    if is_fresh && std::path::Path::new("brain_save.bin").exists() {
        println!("Deleting old brain_save.bin for a fresh start...");
        let _ = std::fs::remove_file("brain_save.bin");
    }

    let (graph, start_tick, env) = if let Some(snapshot) = BrainSnapshot::load_from_disk("brain_save.bin") {
        println!("Awakening network from brain_save.bin for simulation (Tick {})...", snapshot.current_tick);
        (snapshot.graph, snapshot.current_tick, Some(snapshot.environment))
    } else {
        (setup_benchmark(parsed_neurons, parsed_synapses), 0, None)
    };
    
    // Diagnostic output (Spec #26)
    graph.print_synaptic_diagnostics();
    
    if tx_option.is_some() {
        println!("\n=======================================================");
        println!("🚀 UI MODE ACTIVE: Open http://127.0.0.1:3030/index.html");
        println!("⏳ Waiting 5 seconds for WebSocket connection before starting ticks...");
        println!("=======================================================\n");
        tokio::time::sleep(tokio::time::Duration::from_secs(5)).await;
    }

    let data = run_simulation(graph, start_tick, env, parsed_ticks, tx_option.clone(), true).await;
    render_chart(&data, "graphs/phase8_sensors.png")?;

    if is_ui_enabled || is_ui_test {
        println!("Simulation finished. Keeping WebSocket server alive for UI. Press Ctrl+C to exit.");
        loop {
            tokio::time::sleep(tokio::time::Duration::from_secs(60)).await;
        }
    }

    Ok(())
}

use neuromorphic_engine::engine::constants::*;
use neuromorphic_engine::engine::ffi::{Environment, NeuronType};
use neuromorphic_engine::mnist::pipeline::{MnistAblation, MnistArch, MnistPipeline};
use neuromorphic_engine::mnist::retina::DoGRetina;
use neuromorphic_engine::network::graph::NetworkGraph;

fn clean_env(stdp_lr: f32, dopamine: f32) -> Environment {
    Environment {
        global_oxygen_level: DEFAULT_OXYGEN,
        global_glucose_level: DEFAULT_GLUCOSE,
        dopamine_multiplier: dopamine,
        toxin_levels: DEFAULT_TOXINS,
        light_level: DEFAULT_LIGHT,
        stdp_learning_rate: stdp_lr,
        wakefulness_multiplier: WAKEFULNESS_BASELINE,
        thermal_noise_scale: EVAL_ZERO_POINTS,
    }
}

#[test]
fn test_dog_retina_on_off_and_latency_ordering() {
    let retina = DoGRetina::new(false);
    assert_eq!(retina.num_channels(), MNIST_3B_RETINA_CELLS);

    let pooled = DoGRetina::new(true);
    assert_eq!(pooled.num_channels(), MNIST_3A_RETINA_CELLS);

    let mut img = vec![0.0f32; MNIST_IMG_PIXELS];
    // Strong bright 3x3 patch (ON edge) at (8, 8) and fainter 3x3 patch at (20, 20).
    for dy in 0..3 {
        for dx in 0..3 {
            img[(7 + dy) * MNIST_IMG_DIM + (7 + dx)] = 1.0;
            img[(19 + dy) * MNIST_IMG_DIM + (19 + dx)] = 0.4;
        }
    }

    let lat = retina.encode_latencies(&img);
    let strong_on = lat[7 * MNIST_IMG_DIM + 7];
    let weak_on = lat[19 * MNIST_IMG_DIM + 19];
    let empty_on = lat[0];

    assert!(strong_on >= 1 && strong_on <= MNIST_STIM_TICKS as u8);
    assert!(weak_on >= 1 && weak_on <= MNIST_STIM_TICKS as u8);
    assert!(
        strong_on <= weak_on,
        "Higher contrast must fire no later than weaker contrast (strong={}, weak={})",
        strong_on,
        weak_on
    );
    assert_eq!(empty_on, 0, "Flat zero region must produce zero DoG response");

    // Neighbor pixel outside bright 3x3 block edge (x=11) must generate an OFF-center surround spike.
    let off_offset = MNIST_IMG_PIXELS;
    let off_surround = lat[off_offset + 8 * MNIST_IMG_DIM + 11];
    assert!(off_surround >= 1, "Dark surround outside bright patch edge must activate OFF channel");
}

#[test]
fn test_bipolar_spiking_and_unsupervised_stdp_isolation() {
    let mut graph = NetworkGraph::new();
    let pre = graph.add_neuron(NeuronType::Bipolar);
    let tgt_unsup = graph.add_neuron(NeuronType::Pyramidal);
    let tgt_rstdp = graph.add_neuron(NeuronType::Pyramidal);
    graph.grow_dendritic_tree(tgt_unsup);
    graph.grow_dendritic_tree(tgt_rstdp);

    graph.neurons[pre as usize].axonal_delay = 1;
    graph.neurons[pre as usize].column_id = 0;
    graph.neurons[tgt_unsup as usize].column_id = 1;
    graph.neurons[tgt_rstdp as usize].column_id = 2;

    graph.connect_unsupervised(pre, tgt_unsup, 1.0, 0, true);
    graph.connect(pre, tgt_rstdp, 1.0, 0, false, true);

    let mut env = clean_env(MNIST_STDP_LR, EVAL_ZERO_POINTS);
    let initial_atp = graph.neurons[pre as usize].energy_atp;

    // Baseline target spike at tick 1 sets spike window >= 1 without poking counters, then let post trace decay 60 ms.
    graph.neurons[tgt_unsup as usize].current_voltage += 120.0;
    graph.neurons[tgt_rstdp as usize].current_voltage += 120.0;
    graph.tick(1, env);
    for tick in 2..=60 {
        graph.tick(tick, env);
    }

    // Trigger genuine Bipolar spike at tick 62 via external_input only, then fire targets causally at tick 64.
    for tick in 61..=68 {
        graph.neurons[pre as usize].external_input = if tick == 62 { RETINA_SPIKE_DRIVE_MV } else { 0.0 };
        if tick == 64 {
            graph.neurons[tgt_unsup as usize].current_voltage += 120.0;
            graph.neurons[tgt_rstdp as usize].current_voltage += 120.0;
        }
        graph.tick(tick, env);
        graph.neurons[pre as usize].external_input = 0.0;
    }

    assert_eq!(graph.neurons[pre as usize].last_spike_tick, 62, "Bipolar neuron must spike via external_input");
    assert!(graph.neurons[pre as usize].energy_atp < initial_atp, "Bipolar spike must consume real ATP");
    assert!(
        graph.synapses[0].weight > 1.0,
        "Unsupervised synapse must consolidate even at dopamine=0.0, got {}",
        graph.synapses[0].weight
    );
    assert!(
        (graph.synapses[1].weight - 1.0).abs() < 1e-6,
        "R-STDP synapse must hold weight until dopamine arrives, got {}",
        graph.synapses[1].weight
    );
    assert!(
        graph.synapses[1].eligibility_q12 > 0,
        "R-STDP synapse must accumulate positive eligibility_q12 while dopamine=0.0"
    );

    // Deliver positive dopamine pulse -> R-STDP consolidates queued eligibility trace.
    env.dopamine_multiplier = MNIST_REWARD_DA_GAIN;
    graph.tick(69, env);
    assert!(
        graph.synapses[1].weight > 1.0,
        "R-STDP synapse must potentiate after dopamine feedback pulse, got {}",
        graph.synapses[1].weight
    );
}

#[test]
fn test_sync_shared_synapse_spans_preserves_dales_law_and_total_weight() {
    let mut graph = NetworkGraph::new();
    let s0 = graph.add_neuron(NeuronType::Bipolar);
    let s1 = graph.add_neuron(NeuronType::Bipolar);
    let c0 = graph.add_neuron(NeuronType::Pyramidal);
    let c1 = graph.add_neuron(NeuronType::Pyramidal);

    graph.connect_unsupervised(s0, c0, 0.2, 0, true);
    graph.connect_unsupervised(s1, c0, 0.4, 1, true);
    graph.connect_unsupervised(s0, c1, 0.1, 0, true);
    graph.connect_unsupervised(s1, c1, 0.1, 1, true);
    graph.optimize_memory_layout();

    let w_start = graph.synapses.iter().position(|s| s.target_id == c0).unwrap();
    let s_start = graph.synapses.iter().position(|s| s.target_id == c1).unwrap();
    graph.sync_shared_synapse_spans(w_start, 2, &[w_start, s_start]);

    assert!((graph.synapses[s_start].weight - 0.2).abs() < 1e-6);
    assert!((graph.synapses[s_start + 1].weight - 0.4).abs() < 1e-6);
    assert!((graph.neurons[c1 as usize].total_in_weight - 0.6).abs() < 1e-5);
}

#[test]
fn test_stdp_off_ablation_keeps_weights_frozen() {
    let mut pipeline = MnistPipeline::new(MnistArch::Stage3A, MnistAblation::StdpOff);
    let init_weights: Vec<f32> = pipeline.graph.synapses.iter().take(200).map(|s| s.weight).collect();

    let mut img = vec![0.0f32; MNIST_IMG_PIXELS];
    for y in 6..22 {
        img[y * MNIST_IMG_DIM + 14] = 1.0;
    }

    for _ in 0..3 {
        pipeline.present_image(&img, 1, true, false, |_, _, _, _, _| {});
    }

    let after_weights: Vec<f32> = pipeline.graph.synapses.iter().take(200).map(|s| s.weight).collect();
    assert_eq!(init_weights, after_weights, "STDP-OFF ablation must leave weights frozen");
}

#[test]
fn test_synthetic_two_pattern_online_convergence() {
    let mut pipeline = MnistPipeline::new(MnistArch::Stage3A, MnistAblation::None);

    let mut vert = vec![0.0f32; MNIST_IMG_PIXELS];
    let mut horiz = vec![0.0f32; MNIST_IMG_PIXELS];
    for i in 5..23 {
        vert[i * MNIST_IMG_DIM + 14] = 1.0;
        vert[i * MNIST_IMG_DIM + 13] = 0.8;
        horiz[14 * MNIST_IMG_DIM + i] = 1.0;
        horiz[13 * MNIST_IMG_DIM + i] = 0.8;
    }

    for step in 0..50 {
        if step % 2 == 0 {
            pipeline.present_image(&vert, 1, true, false, |_, _, _, _, _| {});
        } else {
            pipeline.present_image(&horiz, 0, true, false, |_, _, _, _, _| {});
        }
    }

    let r1 = pipeline.present_image(&vert, 1, false, false, |_, _, _, _, _| {});
    let r0 = pipeline.present_image(&horiz, 0, false, false, |_, _, _, _, _| {});
    assert_ne!(
        r1.predicted, r0.predicted,
        "Online STDP + R-STDP must separate distinct orthogonal patterns cleanly (r1={}, r0={})",
        r1.predicted, r0.predicted
    );
}

fn linear_softmax_probe(
    train: &[(u8, Vec<f32>)],
    test: &[(u8, Vec<f32>)],
    nonneg: bool,
    with_bias: bool,
) -> f32 {
    if train.is_empty() || test.is_empty() {
        return 0.0;
    }
    let dim = train[0].1.len();
    if dim == 0 {
        return 0.0;
    }
    let normalize_vec = |v: &[f32]| -> Vec<f32> {
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 1e-6 {
            v.iter().map(|x| x / norm).collect()
        } else {
            vec![0.0; v.len()]
        }
    };
    let train_norm: Vec<(u8, Vec<f32>)> = train.iter().map(|(y, v)| (*y, normalize_vec(v))).collect();
    let test_norm: Vec<(u8, Vec<f32>)> = test.iter().map(|(y, v)| (*y, normalize_vec(v))).collect();

    let mut w = vec![vec![0.0f32; dim]; MNIST_NUM_CLASSES];
    let mut b = [0.0f32; MNIST_NUM_CLASSES];
    let lr = 0.05f32;
    let l2 = 1e-4f32;
    let epochs = 25usize;

    for _ in 0..epochs {
        for (lbl, x) in &train_norm {
            let target = (*lbl as usize).min(MNIST_NUM_CLASSES - 1);
            let mut logits = [0.0f32; MNIST_NUM_CLASSES];
            let mut max_l = f32::NEG_INFINITY;
            for c in 0..MNIST_NUM_CLASSES {
                let mut dot = if with_bias { b[c] } else { 0.0 };
                for (wi, xi) in w[c].iter().zip(x.iter()) {
                    dot += wi * xi;
                }
                logits[c] = dot;
                max_l = max_l.max(dot);
            }
            let mut probs = [0.0f32; MNIST_NUM_CLASSES];
            let mut exp_sum = 0.0f32;
            for c in 0..MNIST_NUM_CLASSES {
                let e = (logits[c] - max_l).exp();
                probs[c] = e;
                exp_sum += e;
            }
            let inv = 1.0 / exp_sum.max(1e-12);
            for c in 0..MNIST_NUM_CLASSES {
                let grad_err = (probs[c] * inv) - if c == target { 1.0 } else { 0.0 };
                if with_bias {
                    b[c] -= lr * grad_err;
                }
                for (wi, xi) in w[c].iter_mut().zip(x.iter()) {
                    let next = *wi - lr * (grad_err * (*xi) + l2 * (*wi));
                    *wi = if nonneg { next.max(0.0) } else { next };
                }
            }
        }
    }

    let mut hits = 0usize;
    for (lbl, x) in &test_norm {
        let mut best_c = 0usize;
        let mut best_l = f32::NEG_INFINITY;
        for c in 0..MNIST_NUM_CLASSES {
            let mut dot = if with_bias { b[c] } else { 0.0 };
            for (wi, xi) in w[c].iter().zip(x.iter()) {
                dot += wi * xi;
            }
            if dot > best_l {
                best_l = dot;
                best_c = c;
            }
        }
        if best_c as u8 == *lbl {
            hits += 1;
        }
    }
    (hits as f32 / test_norm.len() as f32) * 100.0
}

fn template_diversity(
    pipeline: &MnistPipeline,
    layer_start: usize,
    num_maps: usize,
    is_stage3a: bool,
) -> (f32, f32) {
    let count = if is_stage3a { num_maps.min(64) } else { num_maps };
    if count < 2 {
        return (0.0, 0.0);
    }
    let mut vecs: Vec<Vec<f32>> = vec![Vec::new(); count];
    for s in &pipeline.graph.synapses {
        if (s.flags & SYNAPSE_FLAG_INHIBITORY) != 0 || s.weight < SYNAPSE_TOMBSTONE_THRESHOLD {
            continue;
        }
        let tid = s.target_id as usize;
        if tid >= layer_start && tid < layer_start + count {
            vecs[tid - layer_start].push(s.weight);
        }
    }
    let mut cos_sum = 0.0f32;
    let mut cos_max = f32::NEG_INFINITY;
    let mut pairs = 0usize;
    for i in 0..count {
        let ni = vecs[i].iter().map(|x| x * x).sum::<f32>().sqrt();
        if ni <= 1e-6 {
            continue;
        }
        for j in (i + 1)..count {
            let nj = vecs[j].iter().map(|x| x * x).sum::<f32>().sqrt();
            if nj <= 1e-6 {
                continue;
            }
            let dot: f32 = vecs[i].iter().zip(vecs[j].iter()).map(|(a, b)| a * b).sum();
            let cos = dot / (ni * nj);
            cos_sum += cos;
            cos_max = cos_max.max(cos);
            pairs += 1;
        }
    }
    if pairs == 0 {
        (0.0, 0.0)
    } else {
        (cos_sum / pairs as f32, cos_max)
    }
}

fn collect_layer_pair(
    pipeline: &MnistPipeline,
    start: usize,
    len: usize,
    trial_start: u32,
    trial_readout_end: u32,
    readout_ticks: u32,
) -> (Vec<f32>, Vec<f32>) {
    let mut bin = Vec::with_capacity(len);
    let mut lat = Vec::with_capacity(len);
    let denom = readout_ticks.max(1) as f32;
    for k in 0..len {
        let t = pipeline.graph.neurons[start + k].last_spike_tick;
        if t >= trial_start && t <= trial_readout_end {
            bin.push(1.0);
            lat.push((trial_readout_end - t + 1) as f32 / denom);
        } else {
            bin.push(0.0);
            lat.push(0.0);
        }
    }
    (bin, lat)
}

struct LayerProbeData {
    name: &'static str,
    dim: usize,
    ever: Vec<bool>,
    nnz_sum: f32,
    train_bin: Vec<(u8, Vec<f32>)>,
    train_lat: Vec<(u8, Vec<f32>)>,
    test_bin: Vec<(u8, Vec<f32>)>,
    test_lat: Vec<(u8, Vec<f32>)>,
}

impl LayerProbeData {
    fn new(name: &'static str, dim: usize) -> Self {
        Self {
            name,
            dim,
            ever: vec![false; dim],
            nnz_sum: 0.0,
            train_bin: Vec::new(),
            train_lat: Vec::new(),
            test_bin: Vec::new(),
            test_lat: Vec::new(),
        }
    }

    fn record(
        &mut self,
        pipeline: &MnistPipeline,
        start: usize,
        lbl: u8,
        trial_start: u32,
        trial_readout_end: u32,
        readout_ticks: u32,
        is_test: bool,
    ) {
        let (bin, lat) = collect_layer_pair(pipeline, start, self.dim, trial_start, trial_readout_end, readout_ticks);
        let nnz: f32 = bin.iter().sum();
        self.nnz_sum += nnz;
        for (k, &v) in bin.iter().enumerate() {
            if v > 0.0 {
                self.ever[k] = true;
            }
        }
        if is_test {
            self.test_bin.push((lbl, bin));
            self.test_lat.push((lbl, lat));
        } else {
            self.train_bin.push((lbl, bin));
            self.train_lat.push((lbl, lat));
        }
    }

    fn report(&self, tmpl_div: Option<(f32, f32)>) {
        let n_trials = (self.train_bin.len() + self.test_bin.len()).max(1) as f32;
        let mean_nnz = self.nnz_sum / n_trials;
        let ever_cnt = self.ever.iter().filter(|&&b| b).count();
        let s_bin = linear_softmax_probe(&self.train_bin, &self.test_bin, false, true);
        let s_lat = linear_softmax_probe(&self.train_lat, &self.test_lat, false, true);
        let nn_nobias = linear_softmax_probe(&self.train_bin, &self.test_bin, true, false);
        let nn_bias = linear_softmax_probe(&self.train_bin, &self.test_bin, true, true);
        let tmpl_str = match tmpl_div {
            Some((mean_c, max_c)) => format!(" | tmpl_cos(mean={:.4}, max={:.4})", mean_c, max_c),
            None => String::new(),
        };
        println!(
            "{:<6} | nnz={:6.1}/{:<4} (ever={:<4}/{:<4}){} | signed_bin={:5.2}% | signed_lat={:5.2}% | nonneg_nobias={:5.2}% | nonneg_bias={:5.2}%",
            self.name, mean_nnz, self.dim, ever_cnt, self.dim, tmpl_str, s_bin, s_lat, nn_nobias, nn_bias
        );
    }
}

fn run_xray_for(
    name: &str,
    arch: MnistArch,
    warmup_end: usize,
    probe_train_imgs: usize,
    probe_test_imgs: usize,
) {
    use neuromorphic_engine::mnist::MnistDataset;
    let ds = MnistDataset::load_from_dir("data").expect("MNIST data/ required for X-ray");
    let mut pipeline = MnistPipeline::new(arch, MnistAblation::None);
    let readout_ticks = match arch {
        MnistArch::Stage3A => MNIST_3A_READOUT_TICKS,
        MnistArch::Stage3B { .. } => MNIST_READOUT_TICKS,
    };

    let (ret_s, ret_n) = pipeline.retina_range();
    let (l1_s, l1_n) = pipeline.l1_range();
    let p1_r = pipeline.p1_range();
    let l2_r = pipeline.l2_range();

    let mut layers = vec![LayerProbeData::new("Retina", ret_n)];
    match arch {
        MnistArch::Stage3A => {
            layers.push(LayerProbeData::new("L1", l1_n));
        }
        MnistArch::Stage3B { .. } => {
            layers.push(LayerProbeData::new("S1", l1_n));
            if let Some((_, p1_n)) = p1_r {
                layers.push(LayerProbeData::new("P1", p1_n));
            }
            if let Some((_, l2_n)) = l2_r {
                layers.push(LayerProbeData::new("S2", l2_n));
            }
        }
    }

    for idx in 0..warmup_end {
        let img = &ds.train.images[idx];
        let lbl = ds.train.labels[idx];
        let _ = pipeline.present_image(img, lbl, true, false, |_, _, _, _, _| {});
    }

    for offset in 0..probe_train_imgs {
        let idx = warmup_end + offset;
        let img = &ds.train.images[idx];
        let lbl = ds.train.labels[idx];
        let trial_start = pipeline.current_tick + 1;
        let trial_readout_end = trial_start + readout_ticks - 1;
        let _ = pipeline.present_image(img, lbl, true, false, |_, _, _, _, _| {});

        layers[0].record(&pipeline, ret_s, lbl, trial_start, trial_readout_end, readout_ticks, false);
        layers[1].record(&pipeline, l1_s, lbl, trial_start, trial_readout_end, readout_ticks, false);
        if matches!(arch, MnistArch::Stage3B { .. }) {
            let mut next_idx = 2usize;
            if let Some((p1_s, _)) = p1_r {
                layers[next_idx].record(&pipeline, p1_s, lbl, trial_start, trial_readout_end, readout_ticks, false);
                next_idx += 1;
            }
            if let Some((l2_s, _)) = l2_r {
                layers[next_idx].record(&pipeline, l2_s, lbl, trial_start, trial_readout_end, readout_ticks, false);
            }
        }
    }

    let mut snn_hits = 0usize;
    let mut out_spikes_sum = 0u64;
    let mut silent_out_cnt = 0usize;
    let mut target_atp_sum = 0.0f32;
    for idx in 0..probe_test_imgs {
        let img = &ds.test.images[idx];
        let lbl = ds.test.labels[idx];
        let trial_start = pipeline.current_tick + 1;
        let trial_readout_end = trial_start + readout_ticks - 1;
        let res = pipeline.present_image(img, lbl, false, false, |_, _, _, _, _| {});
        if res.predicted == lbl {
            snn_hits += 1;
        }
        out_spikes_sum += res.output_spikes as u64;
        if res.output_spikes == 0 {
            silent_out_cnt += 1;
        }
        target_atp_sum += res.target_atp;
        layers[0].record(&pipeline, ret_s, lbl, trial_start, trial_readout_end, readout_ticks, true);
        layers[1].record(&pipeline, l1_s, lbl, trial_start, trial_readout_end, readout_ticks, true);
        if matches!(arch, MnistArch::Stage3B { .. }) {
            let mut next_idx = 2usize;
            if let Some((p1_s, _)) = p1_r {
                layers[next_idx].record(&pipeline, p1_s, lbl, trial_start, trial_readout_end, readout_ticks, true);
                next_idx += 1;
            }
            if let Some((l2_s, _)) = l2_r {
                layers[next_idx].record(&pipeline, l2_s, lbl, trial_start, trial_readout_end, readout_ticks, true);
            }
        }
    }

    println!(
        "\n================ X-RAY: {} (warmup={}, train_probe={}, test_probe={}) ================",
        name, warmup_end, probe_train_imgs, probe_test_imgs
    );
    for layer in &layers {
        let div = match (arch, layer.name) {
            (MnistArch::Stage3A, "L1") => {
                let center_col = 12 * MNIST_3A_L1_MAPS;
                Some(template_diversity(&pipeline, l1_s + center_col, MNIST_3A_L1_MAPS, false))
            }
            (MnistArch::Stage3B { .. }, "S1") => Some(template_diversity(&pipeline, l1_s, MNIST_3B_S1_MAPS, false)),
            (MnistArch::Stage3B { .. }, "S2") => l2_r.map(|(l2_s, _)| template_diversity(&pipeline, l2_s, MNIST_3B_S2_MAPS, false)),
            _ => None,
        };
        layer.report(div);
    }
    let test_denom = probe_test_imgs.max(1) as f32;
    let snn_acc = (snn_hits as f32 / test_denom) * 100.0;
    let out_mean_spikes = out_spikes_sum as f32 / test_denom;
    let silent_out_pct = (silent_out_cnt as f32 / test_denom) * 100.0;
    let mean_target_atp = target_atp_sum / test_denom;
    println!(
        "Actual SNN t10k[0..{}] accuracy: {:.2}% ({}/{}) | Out={:.2} spk/img | SilentOut={:.2}% | Target ATP={:.2}",
        probe_test_imgs, snn_acc, snn_hits, probe_test_imgs, out_mean_spikes, silent_out_pct, mean_target_atp
    );
}

#[test]
#[ignore]
fn diag_mnist_xray() {
    run_xray_for(
        "Stage3A",
        MnistArch::Stage3A,
        MNIST_3A_L1_WARMUP_IMAGES,
        2_000,
        500,
    );
    run_xray_for(
        "Stage3B_shared",
        MnistArch::Stage3B { shared_weights: true },
        MNIST_L2_WARMUP_END_IMAGES,
        1_500,
        500,
    );
}

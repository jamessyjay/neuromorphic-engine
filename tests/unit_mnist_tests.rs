use neuromorphic_engine::engine::constants::MNIST_3B_RETINA_CELLS;
use neuromorphic_engine::engine::ffi::{Environment, NeuronType};
use neuromorphic_engine::mnist::pipeline::{MnistAblation, MnistArch, MnistPipeline};
use neuromorphic_engine::network::graph::NetworkGraph;
use std::io::Write;

// --- Test 1: Parser Logic ---
// We write a fake MNIST binary file to temp storage and test the loader.
#[test]
fn test_mnist_parser_logic() {
    let mut temp_path = std::env::temp_dir();
    temp_path.push("fake_mnist.idx3");
    
    let mut f = std::fs::File::create(&temp_path).unwrap();
    
    // Header
    let magic: u32 = 2051;
    let num_images: u32 = 1;
    let rows: u32 = 2;
    let cols: u32 = 2;
    
    f.write_all(&magic.to_be_bytes()).unwrap();
    f.write_all(&num_images.to_be_bytes()).unwrap();
    f.write_all(&rows.to_be_bytes()).unwrap();
    f.write_all(&cols.to_be_bytes()).unwrap();
    
    // Pixels (2x2)
    let pixels: [u8; 4] = [0, 127, 255, 64];
    f.write_all(&pixels).unwrap();
    f.flush().unwrap();
    
    // Test parser
    let images = neuromorphic_engine::mnist::load_mnist_images(temp_path.to_str().unwrap()).unwrap();
    
    assert_eq!(images.len(), 1);
    let img = &images[0];
    assert_eq!(img.len(), 4);
    
    assert_eq!(img[0], 0.0);
    assert!((img[1] - (127.0 / 255.0)).abs() < 0.01);
    assert_eq!(img[2], 1.0);
    assert!((img[3] - (64.0 / 255.0)).abs() < 0.01);
    
    let _ = std::fs::remove_file(temp_path);
}

// --- Test 2: Retina Topology ---
#[test]
fn test_retina_topology() {
    let pipeline = MnistPipeline::new(
        MnistArch::Stage3B { shared_weights: true },
        MnistAblation::None,
    );

    let bipolar_cells: Vec<_> = pipeline
        .graph
        .neurons
        .iter()
        .filter(|n| n.type_ == NeuronType::Bipolar as u8)
        .collect();

    assert_eq!(
        bipolar_cells.len(),
        MNIST_3B_RETINA_CELLS,
        "Should be exactly 28x28x2 ({}) Bipolar ON/OFF retinal cells",
        MNIST_3B_RETINA_CELLS
    );

    let has_synapses = pipeline
        .graph
        .synapses
        .iter()
        .any(|s| s.source_id < MNIST_3B_RETINA_CELLS as u32);

    assert!(has_synapses, "Retinal cells must have outgoing synapses to S1");
}

// --- Test 3: Phototransduction ---
#[test]
fn test_retina_stimulation() {
    let mut graph = NetworkGraph::new();
    for _ in 0..20 {
        let id = graph.add_neuron(NeuronType::Photoreceptor);
        graph.grow_dendritic_tree(id);
    }
    graph.rebuild_voxel_grid();

    // Set 10 white, 10 dark
    for i in 0..10 {
        graph.neurons[i].external_input = 1.0;
        graph.neurons[i + 10].external_input = 0.0;
    }

    let env = Environment {
        global_oxygen_level: 1.0,
        global_glucose_level: 1.0,
        dopamine_multiplier: 1.0,
        toxin_levels: 0.0,
        light_level: 1.0,
        stdp_learning_rate: 0.1,
        wakefulness_multiplier: 1.0,
        thermal_noise_scale: 1.0,
    };

    for tick in 1..=10 {
        graph.tick(tick, env);
    }

    let white_v = graph.neurons[0].current_voltage;
    let dark_v = graph.neurons[10].current_voltage;

    println!("White pixel v: {}, Dark pixel v: {}", white_v, dark_v);

    assert!(white_v < dark_v, "White pixels should be more hyperpolarized than dark pixels");
}

#[test]
fn test_mnist_filename_variants_and_nested_dir_resolution() {
    let base = std::env::temp_dir().join(format!("mnist_variant_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    // 1. Dot-separated labels file queried via hyphenated path
    let dot_labels = base.join("train-labels.idx1-ubyte");
    let mut f = std::fs::File::create(&dot_labels).unwrap();
    f.write_all(&2049u32.to_be_bytes()).unwrap();
    f.write_all(&2u32.to_be_bytes()).unwrap();
    f.write_all(&[3u8, 7u8]).unwrap();
    f.flush().unwrap();

    let labels = neuromorphic_engine::mnist::load_mnist_labels(
        base.join("train-labels-idx1-ubyte").to_str().unwrap(),
    )
    .unwrap();
    assert_eq!(labels, vec![3, 7]);

    // 2. Nested directory (e.g., t10k-images-idx3-ubyte/t10k-images-idx3-ubyte) queried via dot-separated path
    let nested_dir = base.join("t10k-images-idx3-ubyte");
    std::fs::create_dir_all(&nested_dir).unwrap();
    let nested_file = nested_dir.join("t10k-images-idx3-ubyte");
    let mut img_f = std::fs::File::create(&nested_file).unwrap();
    img_f.write_all(&2051u32.to_be_bytes()).unwrap();
    img_f.write_all(&1u32.to_be_bytes()).unwrap();
    img_f.write_all(&1u32.to_be_bytes()).unwrap();
    img_f.write_all(&2u32.to_be_bytes()).unwrap();
    img_f.write_all(&[0u8, 255u8]).unwrap();
    img_f.flush().unwrap();

    let imgs = neuromorphic_engine::mnist::load_mnist_images(
        base.join("t10k-images.idx3-ubyte").to_str().unwrap(),
    )
    .unwrap();
    assert_eq!(imgs, vec![vec![0.0, 1.0]]);

    // 3. Missing file returns NotFound
    let err = neuromorphic_engine::mnist::load_mnist_labels(
        base.join("missing-labels-idx1-ubyte").to_str().unwrap(),
    )
    .unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::NotFound);

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn test_mnist_root_data_loads_and_validates() {
    // Matches paths called in src/runner/modes.rs (hyphenated) and dot-separated equivalents
    let train_images_hyphen = neuromorphic_engine::mnist::load_mnist_images("data/train-images-idx3-ubyte").unwrap();
    let train_labels_hyphen = neuromorphic_engine::mnist::load_mnist_labels("data/train-labels-idx1-ubyte").unwrap();
    let train_images_dot = neuromorphic_engine::mnist::load_mnist_images("data/train-images.idx3-ubyte").unwrap();
    let train_labels_dot = neuromorphic_engine::mnist::load_mnist_labels("data/train-labels.idx1-ubyte").unwrap();

    assert_eq!(train_images_hyphen.len(), 60_000);
    assert_eq!(train_labels_hyphen.len(), 60_000);
    assert_eq!(train_images_dot.len(), 60_000);
    assert_eq!(train_labels_dot.len(), 60_000);
    assert!(train_images_hyphen.iter().all(|img| img.len() == 784));
    assert!(train_labels_hyphen.iter().all(|&lbl| lbl < 10));

    let test_images = neuromorphic_engine::mnist::load_mnist_images("data/t10k-images.idx3-ubyte").unwrap();
    let test_labels = neuromorphic_engine::mnist::load_mnist_labels("data/t10k-labels.idx1-ubyte").unwrap();

    assert_eq!(test_images.len(), 10_000);
    assert_eq!(test_labels.len(), 10_000);
    assert!(test_images.iter().all(|img| img.len() == 784));
    assert!(test_labels.iter().all(|&lbl| lbl < 10));
}

fn write_synthetic_idx(dir: &std::path::Path, prefix: &str, count: u32, labels: &[u8]) {
    let mut img_f = std::fs::File::create(dir.join(format!("{}-images-idx3-ubyte", prefix))).unwrap();
    img_f.write_all(&2051u32.to_be_bytes()).unwrap();
    img_f.write_all(&count.to_be_bytes()).unwrap();
    img_f.write_all(&28u32.to_be_bytes()).unwrap();
    img_f.write_all(&28u32.to_be_bytes()).unwrap();
    for idx in 0..count {
        let pixel = if idx == 0 { 0u8 } else { 255u8 };
        img_f.write_all(&vec![pixel; 784]).unwrap();
    }

    let mut lbl_f = std::fs::File::create(dir.join(format!("{}-labels-idx1-ubyte", prefix))).unwrap();
    lbl_f.write_all(&2049u32.to_be_bytes()).unwrap();
    lbl_f.write_all(&(labels.len() as u32).to_be_bytes()).unwrap();
    lbl_f.write_all(labels).unwrap();
}

#[test]
fn test_mnist_dataset_train_and_test_split() {
    let base = std::env::temp_dir().join(format!("mnist_dataset_split_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(&base).unwrap();

    write_synthetic_idx(&base, "train", 2, &[4u8, 9u8]);
    write_synthetic_idx(&base, "t10k", 1, &[2u8]);

    let ds = neuromorphic_engine::mnist::MnistDataset::load_from_dir(base.to_str().unwrap()).unwrap();
    assert_eq!(ds.train.images.len(), 2);
    assert_eq!(ds.train.labels, vec![4, 9]);
    assert_eq!(ds.train.images[0][0], 0.0);
    assert_eq!(ds.train.images[1][783], 1.0);
    assert_eq!(ds.test.images.len(), 1);
    assert_eq!(ds.test.labels, vec![2]);

    // Mismatched image/label length returns InvalidData
    write_synthetic_idx(&base, "t10k", 1, &[2u8, 3u8]);
    let err = neuromorphic_engine::mnist::MnistDataset::load_from_dir(base.to_str().unwrap())
        .err()
        .expect("Expected mismatched length to error");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

    let _ = std::fs::remove_dir_all(&base);
}

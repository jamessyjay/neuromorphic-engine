use crate::engine::constants::*;
use crate::engine::environment::RewardCritic;
use crate::engine::ffi::{Environment, NeuronType};
use crate::mnist::retina::DoGRetina;
use crate::network::graph::{KwtaGroup, NetworkGraph, NremSleepStats};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{RngExt, SeedableRng};
use std::collections::VecDeque;

/// Phase 3 MNIST SNN architecture selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MnistArch {
    /// Stage 3A: 2-layer diagnostic SNN (DoG Retina -> L1 Unsupervised/k-WTA -> R-STDP Output).
    Stage3A,
    /// Stage 3B: 3-layer retinotopic cortical columns (S1->P1 -> S2->P2 -> L3 R-STDP).
    Stage3B { shared_weights: bool },
}

/// Phase 3 & 4 ablation switches verifying causal biological contributions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MnistAblation {
    None,
    StdpOff,
    AtpOff,
    IstdpOff,
    SleepMetaOff,
}

/// Live mid-stream visual/structural perturbation modes evaluated in Phase 4 Axis 5.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MnistPerturbation {
    None,
    ContrastInvert,
    Rotate45,
    NeuronLesion10,
}

/// Full evaluation snapshot including unseen accuracy, firing rate, and 4-term physical ATP power.
#[derive(Debug, Clone, Copy, Default)]
pub struct EvalSnapshot {
    pub accuracy_pct: f32,
    pub silent_out_pct: f32,
    pub mean_target_atp: f32,
    pub mean_four_term_power_per_tick: f32,
    pub mean_spikes_per_img: f32,
    pub active_firing_frac_per_tick: f32,
}

#[derive(Debug, Clone)]
struct ColMapSpans {
    num_cols: usize,
    slot_len: usize,
    /// Flattened `[map * num_cols + col]` starting index in `graph.synapses` after memory sorting.
    starts: Vec<usize>,
}

/// Outcome metrics returned from presenting one MNIST image across a continuous stimulus+relaxation wave.
#[derive(Debug, Clone, Copy)]
pub struct TrialResult {
    pub predicted: u8,
    pub target_label: u8,
    pub correct: bool,
    pub l1_spikes: u32,
    pub l2_spikes: u32,
    pub output_spikes: u32,
    pub out_phase: u32,
    pub target_atp: f32,
    pub dopamine_pulse: f32,
}

/// Streaming spiking MNIST trainer & evaluator built on `NetworkGraph` + `RewardCritic`.
#[derive(Clone)]
pub struct MnistPipeline {
    pub arch: MnistArch,
    pub ablation: MnistAblation,
    pub retina: DoGRetina,
    pub graph: NetworkGraph,
    pub critic: RewardCritic,
    pub current_tick: u32,
    pub images_seen: usize,
    pub post_sleep_sparse: bool,
    pub rolling_hits: VecDeque<bool>,

    retina_range: (usize, usize),
    l1_range: (usize, usize),
    p1_range: Option<(usize, usize)>,
    l2_range: Option<(usize, usize)>,
    p2_range: Option<(usize, usize)>,
    out_range: (usize, usize),

    s1_spans: Option<ColMapSpans>,
    s2_spans: Option<ColMapSpans>,
    /// Contiguous `[start, len)` incoming synapse slice per neuron after `optimize_memory_layout()`.
    target_syn_ranges: Vec<(usize, usize)>,
}

struct BuiltLayers {
    retina: DoGRetina,
    retina_range: (usize, usize),
    l1_range: (usize, usize),
    p1_range: Option<(usize, usize)>,
    l2_range: Option<(usize, usize)>,
    p2_range: Option<(usize, usize)>,
    out_range: (usize, usize),
    s1_slots: usize,
    s2_slots: usize,
}

impl MnistPipeline {
    /// Builds a clean Stage 3A or Stage 3B spiking network initialized for continuous streaming.
    pub fn new(arch: MnistArch, ablation: MnistAblation) -> Self {
        let mut rng = StdRng::seed_from_u64(MNIST_PIPELINE_SEED);
        let mut graph = NetworkGraph::new();

        let built = match arch {
            MnistArch::Stage3A => Self::build_stage_3a(&mut graph, ablation, &mut rng),
            MnistArch::Stage3B { .. } => Self::build_stage_3b(&mut graph, ablation, &mut rng),
        };

        // Keep legacy 10-neuron classifier WTA disabled; pipeline coordinates class population WTA.
        graph.output_layer_start = None;
        graph.output_layer_end = None;
        graph.optimize_memory_layout();
        graph.rebuild_voxel_grid();

        // Keep feature and readout proximal branches in smooth linear sub-NMDA regime (0 mV gate)
        // while P1 relays keep default -50 mV NMDA gate for fast single-spike transmission.
        Self::set_linear_proximal_branches(&mut graph, built.l1_range.0, built.l1_range.1);
        if let Some((l2_s, l2_n)) = built.l2_range {
            Self::set_linear_proximal_branches(&mut graph, l2_s, l2_n);
        }
        Self::set_linear_proximal_branches(&mut graph, built.out_range.0, built.out_range.1);

        let target_syn_ranges = Self::build_target_syn_ranges(&graph);
        let (s1_spans, s2_spans) = match arch {
            MnistArch::Stage3A => (None, None),
            MnistArch::Stage3B { .. } => {
                let s1 = Self::index_column_spans(
                    &graph,
                    built.l1_range.0,
                    MNIST_3B_S1_MAPS,
                    MNIST_3B_S1_GRID * MNIST_3B_S1_GRID,
                    built.s1_slots,
                );
                let l2_r = built.l2_range.expect("Stage 3B always constructs L2");
                let s2 = Self::index_column_spans(
                    &graph,
                    l2_r.0,
                    MNIST_3B_S2_MAPS,
                    MNIST_3B_S2_GRID * MNIST_3B_S2_GRID,
                    built.s2_slots,
                );
                (Some(s1), Some(s2))
            }
        };

        Self {
            arch,
            ablation,
            retina: built.retina,
            graph,
            critic: RewardCritic::with_params(
                CRITIC_DEFAULT_GAMMA,
                CRITIC_DEFAULT_VALUE_LR,
                MNIST_CRITIC_WINDOW,
            ),
            current_tick: 0,
            images_seen: 0,
            post_sleep_sparse: false,
            rolling_hits: VecDeque::with_capacity(MNIST_CRITIC_WINDOW),
            retina_range: built.retina_range,
            l1_range: built.l1_range,
            p1_range: built.p1_range,
            l2_range: built.l2_range,
            p2_range: built.p2_range,
            out_range: built.out_range,
            s1_spans,
            s2_spans,
            target_syn_ranges,
        }
    }

    /// Restores trained network state from a disk snapshot while preserving MNIST layer ranges and rebuilding indices.
    pub fn restore_from_snapshot(
        &mut self,
        mut graph: NetworkGraph,
        current_tick: u32,
    ) -> Result<(), String> {
        let expected = self.graph.neurons.len();
        let actual = graph.neurons.len();
        if actual != expected {
            return Err(format!(
                "Snapshot neuron count {} does not match {:?} network size {}",
                actual, self.arch, expected
            ));
        }

        graph.output_layer_start = None;
        graph.output_layer_end = None;
        graph.sync_total_in_weights();
        graph.rebuild_voxel_grid();
        graph.rebuild_event_index();

        self.target_syn_ranges = Self::build_target_syn_ranges(&graph);
        if let MnistArch::Stage3B { .. } = self.arch {
            if let Some(prev_s1) = self.s1_spans.as_ref() {
                self.s1_spans = Some(Self::index_column_spans(
                    &graph,
                    self.l1_range.0,
                    MNIST_3B_S1_MAPS,
                    MNIST_3B_S1_GRID * MNIST_3B_S1_GRID,
                    prev_s1.slot_len,
                ));
            }
            if let (Some(prev_s2), Some((l2_s, _))) = (self.s2_spans.as_ref(), self.l2_range) {
                self.s2_spans = Some(Self::index_column_spans(
                    &graph,
                    l2_s,
                    MNIST_3B_S2_MAPS,
                    MNIST_3B_S2_GRID * MNIST_3B_S2_GRID,
                    prev_s2.slot_len,
                ));
            }
        }

        let (ret_s, ret_n) = self.retina_range;
        let ret_end = (ret_s + ret_n).min(actual);
        let thresh_half = NREM_POST_SLEEP_RETINA_THETA_MV * EPROP_PRE_ELIG_BASE;
        self.post_sleep_sparse = graph.neurons[ret_s..ret_end]
            .iter()
            .any(|n| n.threshold_offset >= thresh_half);

        self.graph = graph;
        self.current_tick = current_tick;
        self.images_seen = (current_tick / self.trial_ticks().max(1)) as usize;
        Ok(())
    }

    /// Output neuron range `(start, len)` used by visualizers and diagnostics.
    pub fn output_range(&self) -> (usize, usize) {
        self.out_range
    }

    /// Retina neuron range `(start, len)`.
    pub fn retina_range(&self) -> (usize, usize) {
        self.retina_range
    }

    /// L1 / S1 neuron range `(start, len)`.
    pub fn l1_range(&self) -> (usize, usize) {
        self.l1_range
    }

    /// P1 pooling relay neuron range `(start, len)` in Stage 3B.
    pub fn p1_range(&self) -> Option<(usize, usize)> {
        self.p1_range
    }

    /// L2 / S2 neuron range `(start, len)` in Stage 3B.
    pub fn l2_range(&self) -> Option<(usize, usize)> {
        self.l2_range
    }

    /// P2 pooling relay neuron range `(start, len)` in Stage 3B.
    pub fn p2_range(&self) -> Option<(usize, usize)> {
        self.p2_range
    }

    /// Ticks spent per single image wave (`readout + feedback + 20 ms relax`).
    pub fn trial_ticks(&self) -> u32 {
        self.feedback_tick() + MNIST_RELAX_TICKS
    }

    fn readout_ticks(&self) -> u32 {
        match self.arch {
            MnistArch::Stage3A => MNIST_3A_READOUT_TICKS,
            MnistArch::Stage3B { .. } => MNIST_READOUT_TICKS,
        }
    }

    fn feedback_tick(&self) -> u32 {
        match self.arch {
            MnistArch::Stage3A => MNIST_3A_FEEDBACK_TICK,
            MnistArch::Stage3B { .. } => MNIST_FEEDBACK_TICK,
        }
    }

    /// Base physical environment snapshot (`O2 = 1.0`, `Glucose = 1.0`).
    pub fn base_environment(&self) -> Environment {
        Environment {
            global_oxygen_level: DEFAULT_OXYGEN,
            global_glucose_level: DEFAULT_GLUCOSE,
            dopamine_multiplier: EVAL_ZERO_POINTS,
            toxin_levels: DEFAULT_TOXINS,
            light_level: DEFAULT_LIGHT,
            stdp_learning_rate: if self.ablation == MnistAblation::StdpOff {
                EVAL_ZERO_POINTS
            } else {
                MNIST_STDP_LR
            },
            wakefulness_multiplier: WAKEFULNESS_BASELINE,
            thermal_noise_scale: EVAL_ZERO_POINTS,
        }
    }

    fn grid_coord(pos: usize, grid_dim: usize) -> u16 {
        let span = MAX_COORD * COORD_SCALE;
        let frac = ((pos as f32) + 0.5) / (grid_dim as f32);
        (frac * span).clamp(0.0, u16::MAX as f32) as u16
    }

    fn column_sub_pos(
        cx: u16,
        cy: u16,
        cz: u16,
        m: usize,
        num_maps: usize,
        radius: f32,
        z_span: f32,
    ) -> (u16, u16, u16) {
        let frac = ((m as f32) + 0.5) / (num_maps.max(1) as f32);
        let r = radius * frac.sqrt();
        let theta = (m as f32) * MNIST_VIS_GOLDEN_ANGLE_RAD;
        let x = ((cx as f32) + r * theta.cos()).clamp(0.0, u16::MAX as f32) as u16;
        let y = ((cy as f32) + r * theta.sin()).clamp(0.0, u16::MAX as f32) as u16;
        let z = ((cz as f32) + frac * z_span).clamp(0.0, u16::MAX as f32) as u16;
        (x, y, z)
    }

    fn add_placed_neuron(
        graph: &mut NetworkGraph,
        n_type: NeuronType,
        col_id: u16,
        minicol_id: u8,
        layer_id: u8,
        x: u16,
        y: u16,
        z: u16,
    ) -> usize {
        let id = graph.add_neuron(n_type) as usize;
        graph.grow_dendritic_tree(id as u32);
        let n = &mut graph.neurons[id];
        n.column_id = col_id;
        n.minicolumn_id = minicol_id;
        n.layer_id = layer_id;
        n.x = x;
        n.y = y;
        n.z = z;
        n.axonal_delay = MNIST_FEEDFORWARD_DELAY;
        n.internal_phase = 0;
        match n_type {
            NeuronType::Pyramidal => {
                n.activation_threshold = PYRAMIDAL_THRESHOLD;
                n.resting_voltage = RESTING_VOLTAGE;
                n.max_atp = MAX_ATP;
            }
            NeuronType::Interneuron => {
                n.activation_threshold = INTERNEURON_THRESHOLD;
                n.resting_voltage = RESTING_VOLTAGE;
                n.max_atp = MAX_ATP;
            }
            _ => {}
        }
        n.energy_atp = n.max_atp;
        n.current_voltage = n.resting_voltage;
        n.astrocyte_id = NetworkGraph::astrocyte_id_for_coords(x, y, z);
        id
    }

    #[inline]
    fn set_last_synapse_budget(graph: &mut NetworkGraph, budget_q8: u16) {
        if let Some(s) = graph.synapses.last_mut() {
            s.energy_budget_q8 = budget_q8;
        }
    }

    #[inline]
    fn set_last_synapse_unsupervised_budget(graph: &mut NetworkGraph, budget_q8: u16) {
        if let Some(s) = graph.synapses.last_mut() {
            s.flags |= SYNAPSE_FLAG_UNSUPERVISED;
            s.energy_budget_q8 = budget_q8;
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn connect_opponent_readout(
        graph: &mut NetworkGraph,
        feat_start: usize,
        feat_len: usize,
        out_start: usize,
        out_count: usize,
        w_min: f32,
        w_max: f32,
        rng: &mut StdRng,
    ) {
        for o in 0..out_count {
            let tgt = (out_start + o) as u32;
            for j in 0..feat_len {
                let w = rng.random_range(w_min..=w_max);
                let branch = (j % MNIST_OUT_BRANCH_COUNT) as u8;
                graph.connect((feat_start + j) as u32, tgt, w, branch, false, true);
                Self::set_last_synapse_budget(graph, MNIST_MATURE_ENERGY_BUDGET_Q8);
            }
        }
    }

    fn set_linear_proximal_branches(graph: &mut NetworkGraph, start: usize, len: usize) {
        let end = (start + len).min(graph.neurons.len());
        for n in &mut graph.neurons[start..end] {
            for b in 0..(PROXIMAL_BRANCH_COUNT as usize) {
                n.branches[b].nmda_threshold = MNIST_LINEAR_BRANCH_NMDA_PACKED;
            }
        }
    }

    fn build_target_syn_ranges(graph: &NetworkGraph) -> Vec<(usize, usize)> {
        let mut ranges = vec![(0usize, 0usize); graph.neurons.len()];
        let mut i = 0usize;
        let total = graph.synapses.len();
        while i < total {
            let tid = graph.synapses[i].target_id as usize;
            let start = i;
            while i < total && graph.synapses[i].target_id as usize == tid {
                i += 1;
            }
            if tid < ranges.len() {
                ranges[tid] = (start, i - start);
            }
        }
        ranges
    }

    fn place_retina_neurons(graph: &mut NetworkGraph, rw: usize, rh: usize) -> usize {
        let ret_start = graph.neurons.len();
        for ch in 0..2 {
            let rz = MNIST_Z_RETINA + (ch as u16) * 500;
            for y in 0..rh {
                let phys_y = Self::grid_coord(y, rh);
                let vis_y = Self::grid_coord(rh - 1 - y, rh);
                for x in 0..rw {
                    let rx = Self::grid_coord(x, rw);
                    let id = Self::add_placed_neuron(
                        graph,
                        NeuronType::Bipolar,
                        0,
                        ch as u8,
                        MNIST_RETINA_LAYER_ID,
                        rx,
                        vis_y,
                        rz,
                    );
                    graph.neurons[id].astrocyte_id =
                        NetworkGraph::astrocyte_id_for_coords(rx, phys_y, rz);
                }
            }
        }
        ret_start
    }

    fn build_stage_3a(
        graph: &mut NetworkGraph,
        ablation: MnistAblation,
        rng: &mut StdRng,
    ) -> BuiltLayers {
        let retina = DoGRetina::new(true);
        let rw = retina.width();
        let rh = retina.height();
        let ret_start = Self::place_retina_neurons(graph, rw, rh);
        let ret_len = retina.num_channels();
        debug_assert_eq!(ret_len, MNIST_3A_RETINA_CELLS);

        // L1 excitatory feature columns: 5x5 retinotopic columns x 24 feature maps (col-major).
        let l1_start = graph.neurons.len();
        for ry in 0..MNIST_3A_L1_GRID {
            for rx in 0..MNIST_3A_L1_GRID {
                let col_idx = ry * MNIST_3A_L1_GRID + rx;
                let cx = Self::grid_coord(rx, MNIST_3A_L1_GRID);
                let cy = Self::grid_coord(ry, MNIST_3A_L1_GRID);
                for m in 0..MNIST_3A_L1_MAPS {
                    let (vx, vy, vz) = Self::column_sub_pos(
                        cx,
                        cy,
                        MNIST_Z_L1,
                        m,
                        MNIST_3A_L1_MAPS,
                        MNIST_VIS_3A_COL_RADIUS,
                        MNIST_VIS_3A_COL_Z_SPAN,
                    );
                    let id = Self::add_placed_neuron(
                        graph,
                        NeuronType::Pyramidal,
                        (10 + col_idx) as u16,
                        m as u8,
                        2,
                        vx,
                        vy,
                        vz,
                    );
                    graph.neurons[id].astrocyte_id =
                        NetworkGraph::astrocyte_id_for_coords(cx, cy, MNIST_Z_L1 + (m as u16) * 100);
                }
            }
        }

        // Output opponent class population (20 neurons: Out_c^+, Out_c^- per digit).
        let out_start = graph.neurons.len();
        let out_count = MNIST_NUM_CLASSES * MNIST_3A_OUT_PER_CLASS;
        for c in 0..MNIST_NUM_CLASSES {
            let cx = Self::grid_coord(c, MNIST_NUM_CLASSES);
            for rep in 0..MNIST_3A_OUT_PER_CLASS {
                let vy = if rep == 0 { MNIST_VIS_OUT_Y_POS } else { MNIST_VIS_OUT_Y_NEG };
                let id = Self::add_placed_neuron(
                    graph,
                    NeuronType::Pyramidal,
                    MNIST_OUTPUT_COLUMN_ID,
                    c as u8,
                    5,
                    cx,
                    vy,
                    MNIST_Z_OUTPUT,
                );
                let phys_y = Self::grid_coord(rep, MNIST_3A_OUT_PER_CLASS);
                graph.neurons[id].astrocyte_id =
                    NetworkGraph::astrocyte_id_for_coords(cx, phys_y, MNIST_Z_OUTPUT);
            }
        }

        // Connect each L1 column (ry, rx) via unsupervised STDP to its local 6x6 ON+OFF patch.
        let chan_stride = rw * rh;
        for ry in 0..MNIST_3A_L1_GRID {
            for rx in 0..MNIST_3A_L1_GRID {
                let col_idx = ry * MNIST_3A_L1_GRID + rx;
                let y0 = ry * MNIST_3A_L1_STRIDE;
                let x0 = rx * MNIST_3A_L1_STRIDE;
                for m in 0..MNIST_3A_L1_MAPS {
                    let tgt = (l1_start + col_idx * MNIST_3A_L1_MAPS + m) as u32;
                    let mut slot = 0usize;
                    for c in 0..2 {
                        for dy in 0..MNIST_3A_L1_KERNEL {
                            for dx in 0..MNIST_3A_L1_KERNEL {
                                let src = ret_start + c * chan_stride + (y0 + dy) * rw + (x0 + dx);
                                let w = rng.random_range(MNIST_3A_W_RET_MIN..=MNIST_3A_W_RET_MAX);
                                let branch = (slot % PROXIMAL_BRANCH_COUNT as usize) as u8;
                                graph.connect_unsupervised(src as u32, tgt, w, branch, true);
                                Self::set_last_synapse_budget(graph, MNIST_MATURE_ENERGY_BUDGET_Q8);
                                slot += 1;
                            }
                        }
                    }
                }
            }
        }

        // Connect 1 local PV Interneuron per 5x5 column for E/I iSTDP stabilization unless IstdpOff.
        if ablation != MnistAblation::IstdpOff {
            for col in 0..MNIST_3A_INH_COUNT {
                let gx = col % MNIST_3A_L1_GRID;
                let gy = col / MNIST_3A_L1_GRID;
                let cx = Self::grid_coord(gx, MNIST_3A_L1_GRID);
                let cy = Self::grid_coord(gy, MNIST_3A_L1_GRID);
                let vz = MNIST_Z_L1 + (MNIST_VIS_3A_COL_Z_SPAN as u16) + 1500;
                let inh_id = Self::add_placed_neuron(
                    graph,
                    NeuronType::Interneuron,
                    (10 + col) as u16,
                    0,
                    1,
                    cx,
                    cy,
                    vz,
                );
                graph.neurons[inh_id].astrocyte_id =
                    NetworkGraph::astrocyte_id_for_coords(cx, cy, MNIST_Z_P1);
                let inh_id = inh_id as u32;
                for m in 0..MNIST_3A_L1_MAPS {
                    let e_id = (l1_start + col * MNIST_3A_L1_MAPS + m) as u32;
                    graph.connect(e_id, inh_id, MNIST_3A_W_EI, 0, false, true);
                    Self::set_last_synapse_budget(graph, MNIST_MATURE_ENERGY_BUDGET_Q8);
                    graph.connect(inh_id, e_id, MNIST_3A_W_IE, 0, true, true);
                    Self::set_last_synapse_unsupervised_budget(graph, MNIST_MATURE_ENERGY_BUDGET_Q8);
                }
            }
        }

        // Connect L1 -> Opponent Output (Out_c^+, Out_c^-) purely excitatory Dale's-law readout.
        Self::connect_opponent_readout(
            graph,
            l1_start,
            MNIST_3A_L1_COUNT,
            out_start,
            out_count,
            MNIST_3A_W_OUT_MIN,
            MNIST_3A_W_OUT_MAX,
            rng,
        );

        BuiltLayers {
            retina,
            retina_range: (ret_start, ret_len),
            l1_range: (l1_start, MNIST_3A_L1_COUNT),
            p1_range: None,
            l2_range: None,
            p2_range: None,
            out_range: (out_start, out_count),
            s1_slots: 0,
            s2_slots: 0,
        }
    }

    fn build_stage_3b(
        graph: &mut NetworkGraph,
        ablation: MnistAblation,
        rng: &mut StdRng,
    ) -> BuiltLayers {
        let retina = DoGRetina::new(false);
        let rw = retina.width();
        let rh = retina.height();
        let ret_start = Self::place_retina_neurons(graph, rw, rh);
        let ret_len = retina.num_channels();
        debug_assert_eq!(ret_len, MNIST_3B_RETINA_CELLS);

        // S1: 12x12 retinotopic columns x 16 feature maps (col-major layout: col * maps + m).
        let s1_cols = MNIST_3B_S1_GRID * MNIST_3B_S1_GRID;
        let l1_start = graph.neurons.len();
        for ry in 0..MNIST_3B_S1_GRID {
            for rx in 0..MNIST_3B_S1_GRID {
                let col_idx = ry * MNIST_3B_S1_GRID + rx;
                let cx = Self::grid_coord(rx, MNIST_3B_S1_GRID);
                let cy = Self::grid_coord(ry, MNIST_3B_S1_GRID);
                for m in 0..MNIST_3B_S1_MAPS {
                    let (vx, vy, vz) = Self::column_sub_pos(
                        cx,
                        cy,
                        MNIST_Z_L1,
                        m,
                        MNIST_3B_S1_MAPS,
                        MNIST_VIS_3B_S1_COL_RADIUS,
                        MNIST_VIS_3B_S1_Z_SPAN,
                    );
                    let id = Self::add_placed_neuron(
                        graph,
                        NeuronType::Pyramidal,
                        (100 + col_idx) as u16,
                        m as u8,
                        2,
                        vx,
                        vy,
                        vz,
                    );
                    graph.neurons[id].astrocyte_id =
                        NetworkGraph::astrocyte_id_for_coords(cx, cy, MNIST_Z_L1 + (m as u16) * 200);
                }
            }
        }
        let l1_len = s1_cols * MNIST_3B_S1_MAPS;

        let s1_slots = 2 * MNIST_3B_S1_KERNEL * MNIST_3B_S1_KERNEL;
        let mut s1_templates = vec![vec![0.0f32; s1_slots]; MNIST_3B_S1_MAPS];
        for tmpl in &mut s1_templates {
            for w in tmpl.iter_mut() {
                *w = rng.random_range(MNIST_3B_S1_W_INIT_MIN..=MNIST_3B_S1_W_INIT_MAX);
            }
        }
        let chan_stride = rw * rh;
        for ry in 0..MNIST_3B_S1_GRID {
            for rx in 0..MNIST_3B_S1_GRID {
                let col_idx = ry * MNIST_3B_S1_GRID + rx;
                let y0 = ry * MNIST_3B_S1_STRIDE;
                let x0 = rx * MNIST_3B_S1_STRIDE;
                for m in 0..MNIST_3B_S1_MAPS {
                    let tgt = (l1_start + col_idx * MNIST_3B_S1_MAPS + m) as u32;
                    let mut slot = 0usize;
                    for c in 0..2 {
                        for dy in 0..MNIST_3B_S1_KERNEL {
                            for dx in 0..MNIST_3B_S1_KERNEL {
                                let src = ret_start + c * chan_stride + (y0 + dy) * rw + (x0 + dx);
                                let branch = (slot % PROXIMAL_BRANCH_COUNT as usize) as u8;
                                graph.connect_unsupervised(src as u32, tgt, s1_templates[m][slot], branch, true);
                                Self::set_last_synapse_budget(graph, MNIST_MATURE_ENERGY_BUDGET_Q8);
                                slot += 1;
                            }
                        }
                    }
                }
            }
        }

        // P1: 6x6x16 pooling relays (each pools a 2x2 S1 block).
        let p1_start = graph.neurons.len();
        let p1_cols = MNIST_3B_P1_GRID * MNIST_3B_P1_GRID;
        for py in 0..MNIST_3B_P1_GRID {
            for px in 0..MNIST_3B_P1_GRID {
                let cx = Self::grid_coord(px, MNIST_3B_P1_GRID);
                let cy = Self::grid_coord(py, MNIST_3B_P1_GRID);
                for m in 0..MNIST_3B_S1_MAPS {
                    let (vx, vy, vz) = Self::column_sub_pos(
                        cx,
                        cy,
                        MNIST_Z_P1,
                        m,
                        MNIST_3B_S1_MAPS,
                        MNIST_VIS_3B_P1_COL_RADIUS,
                        MNIST_VIS_3B_P1_Z_SPAN,
                    );
                    let id = Self::add_placed_neuron(
                        graph,
                        NeuronType::Pyramidal,
                        2,
                        m as u8,
                        2,
                        vx,
                        vy,
                        vz,
                    );
                    graph.neurons[id].astrocyte_id =
                        NetworkGraph::astrocyte_id_for_coords(cx, cy, MNIST_Z_P1 + (m as u16) * 150);
                }
            }
        }
        let p1_len = p1_cols * MNIST_3B_S1_MAPS;
        for py in 0..MNIST_3B_P1_GRID {
            for px in 0..MNIST_3B_P1_GRID {
                let p_col = py * MNIST_3B_P1_GRID + px;
                for m in 0..MNIST_3B_S1_MAPS {
                    let tgt = (p1_start + p_col * MNIST_3B_S1_MAPS + m) as u32;
                    for dy in 0..2 {
                        for dx in 0..2 {
                            let sy = py * 2 + dy;
                            let sx = px * 2 + dx;
                            let s_col = sy * MNIST_3B_S1_GRID + sx;
                            let src = (l1_start + s_col * MNIST_3B_S1_MAPS + m) as u32;
                            graph.connect(src, tgt, MNIST_3B_W_POOL_RELAY, 0, false, true);
                            Self::set_last_synapse_budget(graph, MNIST_RELAY_ENERGY_BUDGET_Q8);
                        }
                    }
                }
            }
        }

        // S2: 5x5 retinotopic columns x 64 higher-order feature maps over 2x2x16 P1 patches.
        let s2_cols = MNIST_3B_S2_GRID * MNIST_3B_S2_GRID;
        let l2_start = graph.neurons.len();
        for ry in 0..MNIST_3B_S2_GRID {
            for rx in 0..MNIST_3B_S2_GRID {
                let col_idx = ry * MNIST_3B_S2_GRID + rx;
                let cx = Self::grid_coord(rx, MNIST_3B_S2_GRID);
                let cy = Self::grid_coord(ry, MNIST_3B_S2_GRID);
                for m in 0..MNIST_3B_S2_MAPS {
                    let (vx, vy, vz) = Self::column_sub_pos(
                        cx,
                        cy,
                        MNIST_Z_L2,
                        m,
                        MNIST_3B_S2_MAPS,
                        MNIST_VIS_3B_S2_COL_RADIUS,
                        MNIST_VIS_3B_S2_Z_SPAN,
                    );
                    let id = Self::add_placed_neuron(
                        graph,
                        NeuronType::Pyramidal,
                        (300 + col_idx) as u16,
                        (m % 40) as u8,
                        2,
                        vx,
                        vy,
                        vz,
                    );
                    graph.neurons[id].astrocyte_id =
                        NetworkGraph::astrocyte_id_for_coords(cx, cy, MNIST_Z_L2 + (m as u16) * 120);
                }
            }
        }
        let l2_len = s2_cols * MNIST_3B_S2_MAPS;

        let s2_slots = MNIST_3B_S1_MAPS * MNIST_3B_S2_KERNEL * MNIST_3B_S2_KERNEL;
        let mut s2_templates = vec![vec![0.0f32; s2_slots]; MNIST_3B_S2_MAPS];
        for tmpl in &mut s2_templates {
            for w in tmpl.iter_mut() {
                *w = rng.random_range(MNIST_3B_S2_W_INIT_MIN..=MNIST_3B_S2_W_INIT_MAX);
            }
        }
        for ry in 0..MNIST_3B_S2_GRID {
            for rx in 0..MNIST_3B_S2_GRID {
                let s2_col = ry * MNIST_3B_S2_GRID + rx;
                for m in 0..MNIST_3B_S2_MAPS {
                    let tgt = (l2_start + s2_col * MNIST_3B_S2_MAPS + m) as u32;
                    let mut slot = 0usize;
                    for dy in 0..MNIST_3B_S2_KERNEL {
                        for dx in 0..MNIST_3B_S2_KERNEL {
                            let p_col = (ry + dy) * MNIST_3B_P1_GRID + (rx + dx);
                            for c in 0..MNIST_3B_S1_MAPS {
                                let src = (p1_start + p_col * MNIST_3B_S1_MAPS + c) as u32;
                                let branch = (slot % PROXIMAL_BRANCH_COUNT as usize) as u8;
                                graph.connect_unsupervised(src, tgt, s2_templates[m][slot], branch, true);
                                Self::set_last_synapse_budget(graph, MNIST_RELAY_ENERGY_BUDGET_Q8);
                                slot += 1;
                            }
                        }
                    }
                }
            }
        }

        // Local inhibitory Interneurons over S2 columns unless IstdpOff.
        let inh_count = if ablation == MnistAblation::IstdpOff { 0 } else { s2_cols };
        for c in 0..inh_count {
            let inh_id = Self::add_placed_neuron(
                graph,
                NeuronType::Interneuron,
                (300 + c) as u16,
                0,
                1,
                Self::grid_coord(c % MNIST_3B_S2_GRID, MNIST_3B_S2_GRID),
                Self::grid_coord(c / MNIST_3B_S2_GRID, MNIST_3B_S2_GRID),
                MNIST_Z_P1,
            ) as u32;
            for m in 0..MNIST_3B_S2_MAPS {
                let e_id = (l2_start + c * MNIST_3B_S2_MAPS + m) as u32;
                graph.connect(e_id, inh_id, MNIST_3A_W_EI, 0, false, true);
                Self::set_last_synapse_budget(graph, MNIST_MATURE_ENERGY_BUDGET_Q8);
                graph.connect(inh_id, e_id, MNIST_3A_W_IE, 0, true, true);
                Self::set_last_synapse_unsupervised_budget(graph, MNIST_MATURE_ENERGY_BUDGET_Q8);
            }
        }

        // L3 Output opponent population (20 neurons: Out_c^+, Out_c^- per digit) over 5x5x64 S2.
        let out_start = graph.neurons.len();
        let out_count = MNIST_NUM_CLASSES * MNIST_3B_OUT_PER_CLASS;
        for c in 0..MNIST_NUM_CLASSES {
            let cx = Self::grid_coord(c, MNIST_NUM_CLASSES);
            for rep in 0..MNIST_3B_OUT_PER_CLASS {
                let vy = if rep == 0 { MNIST_VIS_OUT_Y_POS } else { MNIST_VIS_OUT_Y_NEG };
                let id = Self::add_placed_neuron(
                    graph,
                    NeuronType::Pyramidal,
                    MNIST_OUTPUT_COLUMN_ID,
                    c as u8,
                    5,
                    cx,
                    vy,
                    MNIST_Z_OUTPUT,
                );
                let phys_y = Self::grid_coord(rep, MNIST_3B_OUT_PER_CLASS);
                graph.neurons[id].astrocyte_id =
                    NetworkGraph::astrocyte_id_for_coords(cx, phys_y, MNIST_Z_OUTPUT);
            }
        }
        Self::connect_opponent_readout(
            graph,
            l2_start,
            l2_len,
            out_start,
            out_count,
            MNIST_3B_W_OUT_MIN,
            MNIST_3B_W_OUT_MAX,
            rng,
        );

        BuiltLayers {
            retina,
            retina_range: (ret_start, ret_len),
            l1_range: (l1_start, l1_len),
            p1_range: Some((p1_start, p1_len)),
            l2_range: Some((l2_start, l2_len)),
            p2_range: None,
            out_range: (out_start, out_count),
            s1_slots,
            s2_slots,
        }
    }

    fn index_column_spans(
        graph: &NetworkGraph,
        layer_start: usize,
        num_maps: usize,
        num_cols: usize,
        slot_len: usize,
    ) -> ColMapSpans {
        let mut starts = vec![usize::MAX; num_maps * num_cols];
        let total = num_maps * num_cols;
        for (syn_idx, s) in graph.synapses.iter().enumerate() {
            if (s.flags & SYNAPSE_FLAG_UNSUPERVISED) == 0 {
                continue;
            }
            let tid = s.target_id as usize;
            if tid >= layer_start && tid < layer_start + total {
                let rel = tid - layer_start;
                let col = rel / num_maps;
                let m = rel % num_maps;
                let entry = &mut starts[m * num_cols + col];
                if *entry == usize::MAX {
                    *entry = syn_idx;
                }
            }
        }
        ColMapSpans {
            num_cols,
            slot_len,
            starts,
        }
    }

    fn sync_map_templates(&mut self, map_winners: &[Option<usize>], is_l2: bool) {
        let spans_opt = if is_l2 { &self.s2_spans } else { &self.s1_spans };
        let Some(spans) = spans_opt.clone() else { return; };
        for (m, winner_col_opt) in map_winners.iter().enumerate() {
            let Some(w_col) = *winner_col_opt else { continue; };
            let row_start = m * spans.num_cols;
            let row = &spans.starts[row_start..row_start + spans.num_cols];
            let w_start = row[w_col];
            if w_start != usize::MAX {
                self.graph.sync_shared_synapse_spans(w_start, spans.slot_len, row);
            }
        }
    }

    /// Streams one MNIST image across `trial_ticks()` with continuous physics (zero state resets).
    pub fn present_image<F>(
        &mut self,
        image: &[f32],
        label: u8,
        is_training: bool,
        emit_ui: bool,
        on_tick: F,
    ) -> TrialResult
    where
        F: FnMut(&NetworkGraph, &Environment, u32, u32, &[f32]),
    {
        self.present_image_inner(image, label, is_training, emit_ui, false, on_tick).0
    }

    fn present_image_inner<F>(
        &mut self,
        image: &[f32],
        label: u8,
        is_training: bool,
        emit_ui: bool,
        track_power: bool,
        mut on_tick: F,
    ) -> (TrialResult, u32, f32)
    where
        F: FnMut(&NetworkGraph, &Environment, u32, u32, &[f32]),
    {
        let latencies = self.retina.encode_latencies(image);
        let readout_ticks = self.readout_ticks();
        let feedback_tick = self.feedback_tick();
        let total_trial_ticks = self.trial_ticks();
        let wave_start_tick = self.current_tick + 1;

        let mut env = self.base_environment();
        if !is_training || self.ablation == MnistAblation::StdpOff {
            env.stdp_learning_rate = EVAL_ZERO_POINTS;
        }

        let (ret_s, ret_n) = self.retina_range;
        let (l1_s, l1_n) = self.l1_range;
        let (out_s, out_n) = self.out_range;
        let per_class = out_n / MNIST_NUM_CLASSES;
        let mut wave_total_spikes = 0u32;
        let mut wave_power_sum = EVAL_ZERO_POINTS;

        let mut l1_fired_flag = vec![false; l1_n];
        let mut l1_col_wins = match self.arch {
            MnistArch::Stage3A => vec![0usize; MNIST_3A_L1_GRID * MNIST_3A_L1_GRID],
            MnistArch::Stage3B { .. } => Vec::new(),
        };
        let mut p1_fired = vec![false; self.p1_range.map_or(0, |r| r.1)];
        let mut p2_fired = vec![false; self.p2_range.map_or(0, |r| r.1)];
        let mut l2_fired_flag = vec![false; self.l2_range.map_or(0, |r| r.1)];

        let mut s1_col_won = match self.arch {
            MnistArch::Stage3A => Vec::new(),
            MnistArch::Stage3B { .. } => vec![false; MNIST_3B_S1_GRID * MNIST_3B_S1_GRID],
        };
        let mut s1_map_winner: Vec<Option<usize>> = match self.arch {
            MnistArch::Stage3A => Vec::new(),
            MnistArch::Stage3B { .. } => vec![None; MNIST_3B_S1_MAPS],
        };
        let mut s1_map_best_drive = match self.arch {
            MnistArch::Stage3A => Vec::new(),
            MnistArch::Stage3B { .. } => vec![f32::NEG_INFINITY; MNIST_3B_S1_MAPS],
        };
        let mut s2_col_wins = match self.arch {
            MnistArch::Stage3A => Vec::new(),
            MnistArch::Stage3B { .. } => vec![0usize; MNIST_3B_S2_GRID * MNIST_3B_S2_GRID],
        };
        let mut s2_map_winner: Vec<Option<usize>> = match self.arch {
            MnistArch::Stage3A => Vec::new(),
            MnistArch::Stage3B { .. } => vec![None; MNIST_3B_S2_MAPS],
        };
        let mut s2_map_best_drive = match self.arch {
            MnistArch::Stage3A => Vec::new(),
            MnistArch::Stage3B { .. } => vec![f32::NEG_INFINITY; MNIST_3B_S2_MAPS],
        };

        let mut out_first_tick = [u32::MAX; MNIST_NUM_CLASSES];
        let mut out_class_spikes = [0u32; MNIST_NUM_CLASSES];
        let mut out_wave_score = vec![0.0f32; out_n];
        let mut predicted: u8 = 0;
        let mut dopamine_pulse = EVAL_ZERO_POINTS;

        for phase in 1..=total_trial_ticks {
            self.current_tick += 1;
            let tick = self.current_tick;

            if phase <= MNIST_STIM_TICKS {
                let stim_span = (MNIST_STIM_TICKS.saturating_sub(1)).max(1) as f32;
                let drive_span = RETINA_SPIKE_DRIVE_MV - RETINA_DRIVE_MIN_MV;
                for r in 0..ret_n {
                    let lat = latencies[r] as u32;
                    self.graph.neurons[ret_s + r].external_input = if lat == phase {
                        let earliness = ((MNIST_STIM_TICKS.saturating_sub(lat)) as f32 / stim_span)
                            .clamp(EVAL_ZERO_POINTS, CRITIC_PARAM_MAX);
                        RETINA_DRIVE_MIN_MV + earliness * drive_span
                    } else {
                        EVAL_ZERO_POINTS
                    };
                }
            }

            if self.ablation != MnistAblation::IstdpOff {
                self.configure_kwta_groups(
                    phase > readout_ticks,
                    &l1_col_wins,
                    &s1_col_won,
                    &s2_col_wins,
                );
            } else {
                self.graph.kwta_groups.clear();
            }

            env.dopamine_multiplier = EVAL_ZERO_POINTS;
            let mut allow_rstdp = false;
            if phase == feedback_tick {
                predicted = Self::decode_output_prediction(per_class, &out_wave_score);
                let hit = predicted == label;
                if is_training && self.ablation != MnistAblation::StdpOff {
                    allow_rstdp = !matches!(self.arch, MnistArch::Stage3B { .. })
                        || self.images_seen >= MNIST_L2_WARMUP_END_IMAGES;
                    if allow_rstdp {
                        let reward = if hit { MNIST_CRITIC_HIT_REWARD } else { MNIST_CRITIC_MISS_REWARD };
                        let _ = self.critic.step(reward, Some(hit));
                        let (phi_r, phi_p) = self.critic.scaling_factors();
                        dopamine_pulse = if hit {
                            phi_r * MNIST_REWARD_DA_GAIN
                        } else {
                            -(phi_p.max(MNIST_MIN_PHI_P) * MNIST_PUNISH_DA_GAIN)
                        };
                    }
                }
            }

            self.graph.tick(tick, env);

            if phase <= MNIST_STIM_TICKS {
                for r in 0..ret_n {
                    self.graph.neurons[ret_s + r].external_input = EVAL_ZERO_POINTS;
                }
            }

            if self.ablation == MnistAblation::AtpOff {
                for n in &mut self.graph.neurons {
                    n.energy_atp = n.max_atp;
                }
            }

            if phase <= readout_ticks {
                self.record_wave_spikes(
                    tick,
                    readout_ticks.saturating_sub(phase) + 1,
                    &mut l1_fired_flag,
                    &mut l1_col_wins,
                    &mut p1_fired,
                    &mut p2_fired,
                    &mut l2_fired_flag,
                    &mut s1_col_won,
                    &mut s1_map_winner,
                    &mut s1_map_best_drive,
                    &mut s2_col_wins,
                    &mut s2_map_winner,
                    &mut s2_map_best_drive,
                    &mut out_first_tick,
                    &mut out_class_spikes,
                    &mut out_wave_score,
                );
                if track_power {
                    let mut tick_spikes = 0u32;
                    for n in &self.graph.neurons {
                        if n.is_alive == 1 && n.last_spike_tick == tick {
                            tick_spikes += 1;
                        }
                    }
                    let tx_w = self.graph.estimate_spiking_tx_weight_sum(tick);
                    let pwr = self.graph.measure_four_term_atp_power(tick_spikes, tx_w);
                    wave_total_spikes += tick_spikes;
                    wave_power_sum += pwr.total;
                }
            }

            if phase == feedback_tick && is_training && self.ablation != MnistAblation::StdpOff {
                match self.arch {
                    MnistArch::Stage3A => {
                        if self.images_seen < MNIST_3A_L1_WARMUP_IMAGES {
                            self.apply_unsupervised_competition(
                                l1_s,
                                &l1_fired_flag,
                                wave_start_tick,
                                MNIST_3A_L1_WEIGHT_BUDGET,
                                MNIST_3A_L1_W_MAX,
                            );
                            Self::update_feature_thresholds(&mut self.graph, l1_s, &l1_fired_flag);
                        } else {
                            Self::decay_layer_thresholds(&mut self.graph, l1_s, l1_n);
                        }
                        if self.images_seen + 1 == MNIST_3A_L1_WARMUP_IMAGES {
                            self.set_layer_unsupervised_budget(l1_s, l1_n, MNIST_RELAY_ENERGY_BUDGET_Q8);
                        }
                    }
                    MnistArch::Stage3B { shared_weights } => {
                        let s1_cols = MNIST_3B_S1_GRID * MNIST_3B_S1_GRID;
                        let s2_cols = MNIST_3B_S2_GRID * MNIST_3B_S2_GRID;
                        if self.images_seen < MNIST_L1_WARMUP_IMAGES {
                            if shared_weights {
                                self.apply_shared_map_competition(
                                    l1_s,
                                    MNIST_3B_S1_MAPS,
                                    &s1_map_winner,
                                    wave_start_tick,
                                    MNIST_3B_S1_WEIGHT_BUDGET,
                                    MNIST_3B_S1_W_MAX,
                                );
                                self.sync_map_templates(&s1_map_winner, false);
                                Self::sync_map_thresholds(
                                    &mut self.graph,
                                    l1_s,
                                    MNIST_3B_S1_MAPS,
                                    s1_cols,
                                    &s1_map_winner,
                                );
                            } else {
                                self.apply_unsupervised_competition(
                                    l1_s,
                                    &l1_fired_flag,
                                    wave_start_tick,
                                    MNIST_3B_S1_WEIGHT_BUDGET,
                                    MNIST_3B_S1_W_MAX,
                                );
                                Self::update_feature_thresholds(&mut self.graph, l1_s, &l1_fired_flag);
                            }
                        } else {
                            Self::decay_layer_thresholds(&mut self.graph, l1_s, l1_n);
                            if self.images_seen < MNIST_L2_WARMUP_END_IMAGES {
                                if let Some((l2_s, _)) = self.l2_range {
                                    if shared_weights {
                                        self.apply_shared_map_competition(
                                            l2_s,
                                            MNIST_3B_S2_MAPS,
                                            &s2_map_winner,
                                            wave_start_tick,
                                            MNIST_3B_S2_WEIGHT_BUDGET,
                                            MNIST_3B_S2_W_MAX,
                                        );
                                        self.sync_map_templates(&s2_map_winner, true);
                                        Self::sync_map_thresholds(
                                            &mut self.graph,
                                            l2_s,
                                            MNIST_3B_S2_MAPS,
                                            s2_cols,
                                            &s2_map_winner,
                                        );
                                    } else {
                                        self.apply_unsupervised_competition(
                                            l2_s,
                                            &l2_fired_flag,
                                            wave_start_tick,
                                            MNIST_3B_S2_WEIGHT_BUDGET,
                                            MNIST_3B_S2_W_MAX,
                                        );
                                        Self::update_feature_thresholds(&mut self.graph, l2_s, &l2_fired_flag);
                                    }
                                }
                            } else if let Some((l2_s, l2_n)) = self.l2_range {
                                Self::decay_layer_thresholds(&mut self.graph, l2_s, l2_n);
                            }
                        }

                        if self.images_seen + 1 == MNIST_L1_WARMUP_IMAGES {
                            self.set_layer_unsupervised_budget(l1_s, l1_n, MNIST_RELAY_ENERGY_BUDGET_Q8);
                            if let Some((l2_s, l2_n)) = self.l2_range {
                                self.set_layer_unsupervised_budget(l2_s, l2_n, MNIST_MATURE_ENERGY_BUDGET_Q8);
                            }
                        } else if self.images_seen + 1 == MNIST_L2_WARMUP_END_IMAGES {
                            if let Some((l2_s, l2_n)) = self.l2_range {
                                self.set_layer_unsupervised_budget(l2_s, l2_n, MNIST_RELAY_ENERGY_BUDGET_Q8);
                            }
                        }
                    }
                }
                if allow_rstdp {
                    let (out_w_mid, out_w_max, eprop_lr) = match self.arch {
                        MnistArch::Stage3A => (
                            0.5 * (MNIST_3A_W_OUT_MIN + MNIST_3A_W_OUT_MAX),
                            MNIST_3A_OUT_W_MAX,
                            MNIST_EPROP_3A_LR,
                        ),
                        MnistArch::Stage3B { .. } => (
                            0.5 * (MNIST_3B_W_OUT_MIN + MNIST_3B_W_OUT_MAX),
                            MNIST_3B_OUT_W_MAX,
                            MNIST_EPROP_3B_LR,
                        ),
                    };
                    let wave_readout_end = wave_start_tick + readout_ticks - 1;
                    self.apply_eprop_broadcast_plasticity(
                        label,
                        wave_start_tick,
                        wave_readout_end,
                        readout_ticks,
                        &out_wave_score,
                        out_w_mid,
                        out_w_max,
                        eprop_lr,
                    );
                }
            }

            if emit_ui && phase == readout_ticks {
                let mut tick_spikes = 0u32;
                for n in &self.graph.neurons {
                    if n.last_spike_tick == tick {
                        tick_spikes += 1;
                    }
                }
                let mut preds = Vec::with_capacity(MNIST_NUM_CLASSES + 1);
                for cls in 0..MNIST_NUM_CLASSES {
                    let base = cls * per_class;
                    let diff = out_wave_score[base] - out_wave_score[base + 1];
                    preds.push(
                        (MNIST_VIS_PRED_BASE_MV + diff * MNIST_VIS_PRED_GAIN)
                            .clamp(VOLTAGE_MIN_F32, VOLTAGE_MAX_F32),
                    );
                }
                preds.push(label as f32);
                on_tick(&self.graph, &env, tick, tick_spikes, &preds);
            }
        }

        let correct = predicted == label;
        self.images_seen += 1;
        if self.rolling_hits.len() >= MNIST_CRITIC_WINDOW {
            self.rolling_hits.pop_front();
        }
        self.rolling_hits.push_back(correct);

        let target_atp = self.graph.neurons[out_s + (label as usize).min(MNIST_NUM_CLASSES - 1) * per_class].energy_atp;
        let total_l1_spikes = l1_fired_flag.iter().filter(|&&f| f).count() as u32;
        let total_l2_spikes = l2_fired_flag.iter().filter(|&&f| f).count() as u32;
        let total_out_spikes: u32 = out_class_spikes.iter().sum();
        let best_out_tick = out_first_tick.iter().copied().min().unwrap_or(u32::MAX);
        let out_phase = if best_out_tick < u32::MAX && best_out_tick >= wave_start_tick {
            best_out_tick - wave_start_tick + 1
        } else {
            0
        };

        let trial = TrialResult {
            predicted,
            target_label: label,
            correct,
            l1_spikes: total_l1_spikes,
            l2_spikes: total_l2_spikes,
            output_spikes: total_out_spikes,
            out_phase,
            target_atp,
            dopamine_pulse,
        };
        (trial, wave_total_spikes, wave_power_sum)
    }

    /// Rolling window accuracy (%) over last 100 images.
    pub fn rolling_accuracy(&self) -> f32 {
        if self.rolling_hits.is_empty() {
            return EVAL_ZERO_POINTS;
        }
        let hits = self.rolling_hits.iter().filter(|&&h| h).count();
        (hits as f32 / self.rolling_hits.len() as f32) * METRIC_MAX_F32
    }

    /// Evaluates unseen test images on a cloned snapshot so the live continuous stream stays unbroken.
    /// Returns `(accuracy_pct, silent_out_pct, mean_target_atp)`.
    pub fn evaluate_t10k_snapshot(&self, images: &[Vec<f32>], labels: &[u8]) -> (f32, f32, f32) {
        if images.is_empty() || images.len() != labels.len() {
            return (EVAL_ZERO_POINTS, EVAL_ZERO_POINTS, EVAL_ZERO_POINTS);
        }
        let mut snap = self.clone();
        let mut hits = 0usize;
        let mut silent = 0usize;
        let mut atp_sum = 0.0f32;
        for (img, &lbl) in images.iter().zip(labels.iter()) {
            let res = snap.present_image(img, lbl, false, false, |_, _, _, _, _| {});
            if res.correct {
                hits += 1;
            }
            if res.output_spikes == 0 {
                silent += 1;
            }
            atp_sum += res.target_atp;
        }
        let n = images.len() as f32;
        (
            (hits as f32 / n) * METRIC_MAX_F32,
            (silent as f32 / n) * METRIC_MAX_F32,
            atp_sum / n,
        )
    }

    /// Evaluates unseen test images under optional perturbation with 4-term physical ATP & rate metering.
    pub fn evaluate_t10k_with_power(
        &self,
        images: &[Vec<f32>],
        labels: &[u8],
        pert: MnistPerturbation,
    ) -> EvalSnapshot {
        if images.is_empty() || images.len() != labels.len() {
            return EvalSnapshot::default();
        }
        let mut snap = self.clone();
        let readout_ticks = snap.readout_ticks();
        let alive_neurons = snap
            .graph
            .neurons
            .iter()
            .filter(|n| n.is_alive == 1)
            .count()
            .max(1);
        let mut hits = 0usize;
        let mut silent = 0usize;
        let mut atp_sum = 0.0f32;
        let mut total_spikes = 0u64;
        let mut total_power = 0.0f32;

        for (img, &lbl) in images.iter().zip(labels.iter()) {
            let xformed = Self::transform_mnist_image(img, pert);
            let (res, wave_spikes, wave_power) =
                snap.present_image_inner(&xformed, lbl, false, false, true, |_, _, _, _, _| {});
            if res.correct {
                hits += 1;
            }
            if res.output_spikes == 0 {
                silent += 1;
            }
            atp_sum += res.target_atp;
            total_spikes += wave_spikes as u64;
            total_power += wave_power;
        }

        let n = images.len() as f32;
        let total_wave_ticks = n * (readout_ticks as f32);
        EvalSnapshot {
            accuracy_pct: (hits as f32 / n) * METRIC_MAX_F32,
            silent_out_pct: (silent as f32 / n) * METRIC_MAX_F32,
            mean_target_atp: atp_sum / n,
            mean_four_term_power_per_tick: total_power / total_wave_ticks,
            mean_spikes_per_img: (total_spikes as f32) / n,
            active_firing_frac_per_tick: (total_spikes as f32) / (total_wave_ticks * (alive_neurons as f32)),
        }
    }

    /// Applies deterministic visual perturbation (`ContrastInvert` or bilinear `Rotate45`) to a 28x28 image.
    pub fn transform_mnist_image(image: &[f32], pert: MnistPerturbation) -> Vec<f32> {
        match pert {
            MnistPerturbation::None | MnistPerturbation::NeuronLesion10 => image.to_vec(),
            MnistPerturbation::ContrastInvert => image
                .iter()
                .map(|&p| (CRITIC_PARAM_MAX - p).clamp(CRITIC_PARAM_MIN, CRITIC_PARAM_MAX))
                .collect(),
            MnistPerturbation::Rotate45 => {
                if image.len() != MNIST_IMG_PIXELS {
                    return image.to_vec();
                }
                let mut out = vec![EVAL_ZERO_POINTS; MNIST_IMG_PIXELS];
                let center = ((MNIST_IMG_DIM - 1) as f32) * EPROP_PRE_ELIG_BASE;
                let rad = PERTURB_ROTATE_45_DEG * DEG_TO_RAD;
                let cos_a = rad.cos();
                let sin_a = rad.sin();
                for y in 0..MNIST_IMG_DIM {
                    let dy = (y as f32) - center;
                    for x in 0..MNIST_IMG_DIM {
                        let dx = (x as f32) - center;
                        let sx = dx * cos_a + dy * sin_a + center;
                        let sy = -dx * sin_a + dy * cos_a + center;
                        if sx >= EVAL_ZERO_POINTS
                            && sx <= (MNIST_IMG_DIM - 1) as f32
                            && sy >= EVAL_ZERO_POINTS
                            && sy <= (MNIST_IMG_DIM - 1) as f32
                        {
                            let x0 = sx.floor() as usize;
                            let y0 = sy.floor() as usize;
                            let x1 = (x0 + 1).min(MNIST_IMG_DIM - 1);
                            let y1 = (y0 + 1).min(MNIST_IMG_DIM - 1);
                            let fx = sx - (x0 as f32);
                            let fy = sy - (y0 as f32);
                            let v00 = image[y0 * MNIST_IMG_DIM + x0];
                            let v10 = image[y0 * MNIST_IMG_DIM + x1];
                            let v01 = image[y1 * MNIST_IMG_DIM + x0];
                            let v11 = image[y1 * MNIST_IMG_DIM + x1];
                            let top = v00 * (CRITIC_PARAM_MAX - fx) + v10 * fx;
                            let bot = v01 * (CRITIC_PARAM_MAX - fx) + v11 * fx;
                            out[y * MNIST_IMG_DIM + x] = top * (CRITIC_PARAM_MAX - fy) + bot * fy;
                        }
                    }
                }
                out
            }
        }
    }

    /// Permanently lesions a deterministic fraction of living hidden neurons (`S1/P1/S2`) mid-stream with zero state reset.
    pub fn apply_hidden_lesion(&mut self, fraction: f32, seed: u64) -> usize {
        let mut hidden_ids = Vec::new();
        for (start, len) in [Some(self.l1_range), self.p1_range, self.l2_range].into_iter().flatten() {
            let end = (start + len).min(self.graph.neurons.len());
            for id in start..end {
                if self.graph.neurons[id].is_alive == 1 {
                    hidden_ids.push(id);
                }
            }
        }
        if hidden_ids.is_empty() {
            return 0;
        }
        let target_kill = ((hidden_ids.len() as f32) * fraction.clamp(CRITIC_PARAM_MIN, CRITIC_PARAM_MAX))
            .round() as usize;
        let kill_cnt = target_kill.min(hidden_ids.len());
        let mut rng = StdRng::seed_from_u64(seed);
        hidden_ids.shuffle(&mut rng);

        for &id in &hidden_ids[..kill_cnt] {
            let n = &mut self.graph.neurons[id];
            n.is_alive = 0;
            n.death_reason = DEATH_REASON_LESION;
            n.current_voltage = n.resting_voltage;
            n.energy_atp = EVAL_ZERO_POINTS;
            n.dead_ticks = 0;
            n.spike_trace = EVAL_ZERO_POINTS;
            n.predictive_ticks = 0;
        }
        self.graph.sync_total_in_weights();
        self.graph.rebuild_event_index();
        kill_cnt
    }

    /// Promotes tagged spines, runs biophysical NREM sleep ticks + Massey decay + microglia pruning, and tightens quiet thresholds.
    pub fn run_nrem_sleep_consolidation(&mut self, sleep_ticks: u32) -> NremSleepStats {
        if self.ablation == MnistAblation::SleepMetaOff {
            return NremSleepStats::default();
        }

        let total_before: f32 = self
            .graph
            .neurons
            .iter()
            .filter(|n| n.is_alive == 1)
            .map(|n| n.total_in_weight.max(EVAL_ZERO_POINTS))
            .sum();

        let (out_s, out_n) = self.out_range;
        let per_class = (out_n / MNIST_NUM_CLASSES).max(1);
        let out_end = (out_s + out_n).min(self.target_syn_ranges.len());
        let mut class_trained = [false; MNIST_NUM_CLASSES];
        for out_id in out_s..out_end {
            let cls = (out_id - out_s) / per_class;
            let (s0, s_len) = self.target_syn_ranges[out_id];
            let mut tagged_cnt = 0usize;
            let mut live_cnt = 0usize;
            for idx in s0..(s0 + s_len) {
                let s = &self.graph.synapses[idx];
                if s.weight >= SYNAPSE_TOMBSTONE_THRESHOLD {
                    live_cnt += 1;
                    let e = (s.energy_budget_q8 as f32) / ENERGY_BUDGET_Q8_SCALE;
                    if e >= NREM_CONSOLIDATION_TAG_THRESH {
                        tagged_cnt += 1;
                    }
                }
            }
            if live_cnt > 0 && (tagged_cnt as f32 / live_cnt as f32) >= NREM_CONSOL_TAGGED_FRAC {
                class_trained[cls] = true;
            }
        }
        let mut out_trained = vec![false; out_n];
        for out_id in out_s..out_end {
            let cls = (out_id - out_s) / per_class;
            let neuron_consolidated = class_trained[cls];
            out_trained[out_id - out_s] = neuron_consolidated;
            let (s0, s_len) = self.target_syn_ranges[out_id];
            for idx in s0..(s0 + s_len) {
                let s = &mut self.graph.synapses[idx];
                if s.weight < SYNAPSE_TOMBSTONE_THRESHOLD {
                    continue;
                }
                let e = (s.energy_budget_q8 as f32) / ENERGY_BUDGET_Q8_SCALE;
                if neuron_consolidated || e >= NREM_CONSOLIDATION_TAG_THRESH {
                    let e_next = (e + NREM_CONSOLIDATION_ENERGY_BOOST).min(MNIST_EPROP_MAX_CONSOL_BUDGET);
                    s.energy_budget_q8 = (e_next * ENERGY_BUDGET_Q8_SCALE).round() as u16;
                }
            }
        }

        let base_env = self.base_environment();
        let protect_start = out_s;
        let mut stats = self.graph.run_nrem_sleep_block(
            self.current_tick,
            sleep_ticks,
            base_env,
            NREM_SLEEP_NOISE_SCALE,
            MASSEY_TARGET_WEIGHT,
            NREM_PRUNE_WEIGHT_THRESH,
            NREM_PRUNE_ENERGY_BUDGET_Q8,
            |_, s| {
                let tid = s.target_id as usize;
                tid < protect_start || !out_trained.get(tid - protect_start).copied().unwrap_or(false)
            },
        );
        self.current_tick += sleep_ticks;

        // Synchronously prune weak background weights inside shared S1/S2 maps without breaking weight sharing.
        let spans_list = [self.s1_spans.clone(), self.s2_spans.clone()];
        for spans_opt in spans_list {
            let Some(spans) = spans_opt else { continue; };
            let num_maps = spans.starts.len() / spans.num_cols.max(1);
            for m in 0..num_maps {
                let row = &spans.starts[m * spans.num_cols..(m + 1) * spans.num_cols];
                let template_start = row[0];
                if template_start == usize::MAX || template_start + spans.slot_len > self.graph.synapses.len() {
                    continue;
                }
                let mut live_slots = (0..spans.slot_len)
                    .filter(|&k| self.graph.synapses[template_start + k].weight >= SYNAPSE_TOMBSTONE_THRESHOLD)
                    .count();
                for k in 0..spans.slot_len {
                    if live_slots <= MIN_SYNAPSES_PER_NEURON {
                        break;
                    }
                    let w = self.graph.synapses[template_start + k].weight;
                    if w >= SYNAPSE_TOMBSTONE_THRESHOLD && w < NREM_PRUNE_FEATURE_WEIGHT_THRESH {
                        for &sib_start in row {
                            if sib_start != usize::MAX && sib_start + k < self.graph.synapses.len() {
                                let syn = &mut self.graph.synapses[sib_start + k];
                                syn.weight = SYNAPSE_TOMBSTONE_WEIGHT;
                                syn.eligibility_q12 = 0;
                                syn.synaptic_cache_q11 = 0;
                            }
                        }
                        live_slots -= 1;
                        stats.pruned_synapses += spans.num_cols;
                    }
                }
            }
        }

        // Bounded post-sleep sensory & cortical excitability tightening trims weak noise spikes while preserving winner drive.
        let (ret_s, ret_n) = self.retina_range;
        let ret_end = (ret_s + ret_n).min(self.graph.neurons.len());
        for n in &mut self.graph.neurons[ret_s..ret_end] {
            n.threshold_offset = (n.threshold_offset + NREM_POST_SLEEP_RETINA_THETA_MV)
                .clamp(-MNIST_THETA_CLAMP_MV, NREM_POST_SLEEP_RETINA_THETA_MV);
        }
        let s1_end = (self.l1_range.0 + self.l1_range.1).min(self.graph.neurons.len());
        for n in &mut self.graph.neurons[self.l1_range.0..s1_end] {
            n.threshold_offset = (n.threshold_offset + NREM_POST_SLEEP_S1_THETA_MV)
                .clamp(-MNIST_THETA_CLAMP_MV, NREM_POST_SLEEP_S1_THETA_MV);
        }
        if let Some((l2_s, l2_n)) = self.l2_range {
            let l2_end = (l2_s + l2_n).min(self.graph.neurons.len());
            for n in &mut self.graph.neurons[l2_s..l2_end] {
                n.threshold_offset = (n.threshold_offset + NREM_POST_SLEEP_THETA_BOOST_MV)
                    .clamp(-MNIST_THETA_CLAMP_MV, NREM_POST_SLEEP_THETA_CAP_MV);
            }
        }
        self.post_sleep_sparse = true;

        self.graph.sync_total_in_weights();
        self.graph.rebuild_event_index();
        stats.total_in_weight_before = total_before;
        stats.total_in_weight_after = self
            .graph
            .neurons
            .iter()
            .filter(|n| n.is_alive == 1)
            .map(|n| n.total_in_weight.max(EVAL_ZERO_POINTS))
            .sum();
        stats
    }

    fn normalize_neuron_weights(&mut self, tgt_id: usize, target_budget: f32, only_unsupervised: bool, w_max: f32) {
        if tgt_id >= self.target_syn_ranges.len() || target_budget <= 0.0 {
            return;
        }
        let (s_start, s_len) = self.target_syn_ranges[tgt_id];
        let mut current_sum = 0.0f32;
        for idx in s_start..(s_start + s_len) {
            let s = &self.graph.synapses[idx];
            if s.weight < SYNAPSE_TOMBSTONE_THRESHOLD || (s.flags & SYNAPSE_FLAG_INHIBITORY) != 0 {
                continue;
            }
            if only_unsupervised && (s.flags & SYNAPSE_FLAG_UNSUPERVISED) == 0 {
                continue;
            }
            current_sum += s.weight;
        }
        if current_sum <= 1e-6 {
            return;
        }
        let scale = target_budget / current_sum;
        let mut new_total_in = 0.0f32;
        for idx in s_start..(s_start + s_len) {
            let s = &mut self.graph.synapses[idx];
            if s.weight < SYNAPSE_TOMBSTONE_THRESHOLD {
                continue;
            }
            let matches_role = (s.flags & SYNAPSE_FLAG_INHIBITORY) == 0
                && (!only_unsupervised || (s.flags & SYNAPSE_FLAG_UNSUPERVISED) != 0);
            if matches_role {
                s.weight = (s.weight * scale).clamp(MIN_SYNAPSE_WEIGHT, w_max);
            }
            new_total_in += s.weight;
        }
        self.graph.neurons[tgt_id].total_in_weight = new_total_in;
    }

    fn set_layer_unsupervised_budget(&mut self, layer_start: usize, layer_len: usize, budget_q8: u16) {
        let end = (layer_start + layer_len).min(self.target_syn_ranges.len());
        for tgt_id in layer_start..end {
            let (s_start, s_len) = self.target_syn_ranges[tgt_id];
            for idx in s_start..(s_start + s_len) {
                let s = &mut self.graph.synapses[idx];
                if (s.flags & SYNAPSE_FLAG_UNSUPERVISED) != 0 && s.weight >= SYNAPSE_TOMBSTONE_THRESHOLD {
                    s.energy_budget_q8 = budget_q8;
                }
            }
        }
    }

    fn apply_shared_map_competition(
        &mut self,
        layer_start: usize,
        num_maps: usize,
        map_winners: &[Option<usize>],
        wave_start_tick: u32,
        target_budget: f32,
        w_max: f32,
    ) {
        for (m, winner_col_opt) in map_winners.iter().enumerate() {
            let Some(w_col) = *winner_col_opt else { continue; };
            let tgt_id = layer_start + w_col * num_maps + m;
            self.apply_unsupervised_competition_to_neuron(tgt_id, wave_start_tick, target_budget, w_max);
        }
    }

    fn apply_unsupervised_competition(
        &mut self,
        layer_start: usize,
        fired: &[bool],
        wave_start_tick: u32,
        target_budget: f32,
        w_max: f32,
    ) {
        for (rel_idx, &did_fire) in fired.iter().enumerate() {
            if did_fire {
                self.apply_unsupervised_competition_to_neuron(layer_start + rel_idx, wave_start_tick, target_budget, w_max);
            }
        }
    }

    fn apply_unsupervised_competition_to_neuron(
        &mut self,
        tgt_id: usize,
        wave_start_tick: u32,
        target_budget: f32,
        w_max: f32,
    ) {
        let neurons_len = self.graph.neurons.len();
        let (post_tick, atp, max_atp) = {
            let n = &self.graph.neurons[tgt_id];
            (n.last_spike_tick, n.energy_atp, n.max_atp)
        };
        if atp <= AMPK_ATP_GATE_RATIO * max_atp || tgt_id >= self.target_syn_ranges.len() {
            return;
        }
        let (s_start, s_len) = self.target_syn_ranges[tgt_id];
        let mut delta_w_total = 0.0f32;
        let mut lltp_cost = 0.0f32;
        for idx in s_start..(s_start + s_len) {
            let (src_id, flags, old_w) = {
                let s = &self.graph.synapses[idx];
                (s.source_id as usize, s.flags, s.weight)
            };
            if old_w < SYNAPSE_TOMBSTONE_THRESHOLD || (flags & SYNAPSE_FLAG_UNSUPERVISED) == 0 || src_id >= neurons_len {
                continue;
            }
            let src_tick = self.graph.neurons[src_id].last_spike_tick;
            let was_causal = src_tick >= wave_start_tick && src_tick < post_tick;
            let mut new_w = old_w.min(w_max);
            if !was_causal {
                let w_norm = (old_w / w_max).clamp(0.0, 1.0);
                new_w = (old_w - MNIST_UNSUP_SILENT_LTD_LR * w_norm * (1.0 - w_norm))
                    .clamp(MIN_SYNAPSE_WEIGHT, w_max);
            }
            let dw = new_w - old_w;
            if dw.abs() > 0.0 {
                self.graph.synapses[idx].weight = new_w;
                delta_w_total += dw;
                lltp_cost += ATP_LLTP_COST_COEFF * dw.abs();
            }
        }
        {
            let n = &mut self.graph.neurons[tgt_id];
            n.total_in_weight = (n.total_in_weight + delta_w_total).max(0.0);
            n.sub_atp(lltp_cost);
        }
        self.normalize_neuron_weights(tgt_id, target_budget, true, w_max);
    }

    #[inline]
    fn proximal_branch_depol(n: &crate::engine::ffi::BaseNeuron) -> f32 {
        let mut depol = 0.0f32;
        for b in 0..(PROXIMAL_BRANCH_COUNT as usize) {
            depol += ((n.branches[b].voltage as f32 - RESTING_VOLTAGE_PACKED as f32) / VOLTAGE_PACK_SCALE).max(0.0);
        }
        depol
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_eprop_broadcast_plasticity(
        &mut self,
        label: u8,
        wave_start_tick: u32,
        wave_readout_end: u32,
        readout_ticks: u32,
        out_wave_score: &[f32],
        w_mid: f32,
        out_w_max: f32,
        eprop_lr: f32,
    ) {
        let (out_s, out_n) = self.out_range;
        let per_class = (out_n / MNIST_NUM_CLASSES).max(1);
        let mut probs = [EVAL_ZERO_POINTS; MNIST_NUM_CLASSES];
        for cls in 0..MNIST_NUM_CLASSES {
            let base = cls * per_class;
            let score = out_wave_score[base] - out_wave_score[base + 1];
            let clamped = (-score / MNIST_EPROP_SIGMOID_TEMP).clamp(-MNIST_THETA_CLAMP_MV, MNIST_THETA_CLAMP_MV);
            probs[cls] = CRITIC_PARAM_MAX / (CRITIC_PARAM_MAX + clamped.exp());
        }

        let neurons_len = self.graph.neurons.len();
        let target_cls = (label as usize).min(MNIST_NUM_CLASSES - 1);
        let denom = readout_ticks.max(1) as f32;
        let sleep_meta_off = self.ablation == MnistAblation::SleepMetaOff;
        for o in 0..out_n {
            let cls = o / per_class;
            let is_target_cls = cls == target_cls;
            let polarity = if o % per_class == 0 { CRITIC_PARAM_MAX } else { -CRITIC_PARAM_MAX };
            let target_indicator = if is_target_cls { CRITIC_PARAM_MAX } else { CRITIC_PARAM_MIN };
            let pos_scale = if is_target_cls {
                MNIST_EPROP_SIGMOID_POS_WEIGHT
            } else {
                CRITIC_PARAM_MAX
            };
            let third_factor = polarity * pos_scale * (target_indicator - probs[cls]);
            if third_factor.abs() < EPROP_THIRD_FACTOR_EPS {
                continue;
            }
            let reconsolidate = !sleep_meta_off
                && is_target_cls
                && (CRITIC_PARAM_MAX - probs[cls]) > MALKIN_RECONSOL_SURPRISE_THRESH;
            let out_id = out_s + o;
            let (atp, max_atp) = {
                let n = &self.graph.neurons[out_id];
                (n.energy_atp, n.max_atp)
            };
            if atp <= AMPK_ATP_GATE_RATIO * max_atp || out_id >= self.target_syn_ranges.len() {
                continue;
            }
            let (s_start, s_len) = self.target_syn_ranges[out_id];
            let mut delta_w_total = EVAL_ZERO_POINTS;
            let mut lltp_cost = EVAL_ZERO_POINTS;
            for idx in s_start..(s_start + s_len) {
                let (src_id, old_w, budget_q8) = {
                    let s = &self.graph.synapses[idx];
                    (s.source_id as usize, s.weight, s.energy_budget_q8)
                };
                if old_w < SYNAPSE_TOMBSTONE_THRESHOLD || src_id >= neurons_len {
                    continue;
                }
                let src = &self.graph.neurons[src_id];
                if src.last_spike_tick < wave_start_tick || src.last_spike_tick > wave_readout_end {
                    continue;
                }
                let pre_e = EPROP_PRE_ELIG_BASE
                    + EPROP_PRE_ELIG_BASE * ((wave_readout_end - src.last_spike_tick + 1) as f32 / denom);
                let mut e_old = (budget_q8 as f32) / ENERGY_BUDGET_Q8_SCALE;
                if reconsolidate && e_old > MNIST_MATURE_ENERGY_BUDGET {
                    e_old -= MALKIN_RECONSOL_RELAX_RATE * (e_old - MNIST_MATURE_ENERGY_BUDGET);
                }
                let eta_meta = if sleep_meta_off {
                    CRITIC_PARAM_MAX
                } else {
                    let excess = (e_old - DEFAULT_ENERGY_BUDGET).max(EVAL_ZERO_POINTS);
                    let consol_excess = (e_old - MALKIN_CONSOL_THRESHOLD).max(EVAL_ZERO_POINTS);
                    CRITIC_PARAM_MAX
                        / (CRITIC_PARAM_MAX
                            + MALKIN_ALPHA_META * excess
                            + MALKIN_CONSOL_STIFF_GAIN * consol_excess.powf(MALKIN_CONSOL_STIFF_POWER))
                };
                let dw = eprop_lr * eta_meta * third_factor * pre_e
                    - (MNIST_EPROP_WEIGHT_DECAY * eta_meta) * (old_w - w_mid);
                let new_w = (old_w + dw).clamp(MIN_SYNAPSE_WEIGHT, out_w_max);
                let realized_dw = new_w - old_w;
                if realized_dw.abs() > EVAL_ZERO_POINTS {
                    let syn = &mut self.graph.synapses[idx];
                    syn.weight = new_w;
                    if !sleep_meta_off && is_target_cls {
                        let e_pow = e_old.powf(MALKIN_POWER_EXP)
                            + MNIST_EPROP_MALKIN_GAIN * (realized_dw * realized_dw) / (old_w + MALKIN_WEIGHT_EPS);
                        let cap = if e_old > MALKIN_CONSOL_THRESHOLD {
                            MNIST_EPROP_MAX_CONSOL_BUDGET
                        } else {
                            MNIST_EPROP_MAX_META_BUDGET
                        };
                        let e_new = e_pow.powf(MALKIN_INV_EXP).clamp(MNIST_MATURE_ENERGY_BUDGET, cap);
                        syn.energy_budget_q8 = ((e_new * ENERGY_BUDGET_Q8_SCALE).round() as u16)
                            .max(MNIST_MATURE_ENERGY_BUDGET_Q8);
                    } else if reconsolidate {
                        syn.energy_budget_q8 = ((e_old * ENERGY_BUDGET_Q8_SCALE).round() as u16)
                            .max(MNIST_MATURE_ENERGY_BUDGET_Q8);
                    }
                    delta_w_total += realized_dw;
                    lltp_cost += ATP_LLTP_COST_COEFF * realized_dw.abs();
                } else if reconsolidate {
                    let syn = &mut self.graph.synapses[idx];
                    syn.energy_budget_q8 = ((e_old * ENERGY_BUDGET_Q8_SCALE).round() as u16)
                        .max(MNIST_MATURE_ENERGY_BUDGET_Q8);
                }
            }
            let n = &mut self.graph.neurons[out_id];
            n.total_in_weight = (n.total_in_weight + delta_w_total).max(EVAL_ZERO_POINTS);
            n.sub_atp(lltp_cost);
        }
    }

    fn decode_output_prediction(per_class: usize, out_wave_score: &[f32]) -> u8 {
        debug_assert_eq!(per_class, 2);
        let mut best_cls = 0usize;
        let mut best_diff = f32::NEG_INFINITY;
        for cls in 0..MNIST_NUM_CLASSES {
            let base = cls * per_class;
            let diff = out_wave_score[base] - out_wave_score[base + 1];
            if diff > best_diff {
                best_diff = diff;
                best_cls = cls;
            }
        }
        best_cls as u8
    }

    fn configure_kwta_groups(
        &mut self,
        in_relax_gap: bool,
        l1_col_wins: &[usize],
        s1_col_won: &[bool],
        s2_col_wins: &[usize],
    ) {
        self.graph.kwta_groups.clear();
        let (l1_s, _) = self.l1_range;
        match self.arch {
            MnistArch::Stage3A => {
                let k_target = if self.images_seen < MNIST_3A_L1_WARMUP_IMAGES {
                    MNIST_3A_L1_WARMUP_KWTA_K
                } else {
                    MNIST_3A_L1_KWTA_K
                };
                for (col, &wins) in l1_col_wins.iter().enumerate() {
                    self.graph.kwta_groups.push(KwtaGroup {
                        start: l1_s + col * MNIST_3A_L1_MAPS,
                        len: MNIST_3A_L1_MAPS,
                        k: if in_relax_gap { 0 } else { k_target.saturating_sub(wins) },
                    });
                }
            }
            MnistArch::Stage3B { .. } => {
                for (col, &won) in s1_col_won.iter().enumerate() {
                    self.graph.kwta_groups.push(KwtaGroup {
                        start: l1_s + col * MNIST_3B_S1_MAPS,
                        len: MNIST_3B_S1_MAPS,
                        k: if in_relax_gap || won { 0 } else { 1 },
                    });
                }
                if let Some((s2_s, _)) = self.l2_range {
                    let s2_k = if self.images_seen < MNIST_L2_WARMUP_END_IMAGES {
                        MNIST_3B_S2_WARMUP_KWTA_K
                    } else if self.post_sleep_sparse {
                        MNIST_3B_S2_POST_SLEEP_KWTA_K
                    } else {
                        MNIST_3B_S2_KWTA_K
                    };
                    for (col, &wins) in s2_col_wins.iter().enumerate() {
                        self.graph.kwta_groups.push(KwtaGroup {
                            start: s2_s + col * MNIST_3B_S2_MAPS,
                            len: MNIST_3B_S2_MAPS,
                            k: if in_relax_gap { 0 } else { s2_k.saturating_sub(wins) },
                        });
                    }
                }
            }
        }
        if in_relax_gap {
            let (out_s, out_n) = self.out_range;
            self.graph.kwta_groups.push(KwtaGroup {
                start: out_s,
                len: out_n,
                k: 0,
            });
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn record_wave_spikes(
        &mut self,
        tick: u32,
        remaining_wave_ticks: u32,
        l1_fired: &mut [bool],
        l1_col_wins: &mut [usize],
        p1_fired: &mut [bool],
        p2_fired: &mut [bool],
        l2_fired: &mut [bool],
        s1_col_won: &mut [bool],
        s1_map_winner: &mut [Option<usize>],
        s1_map_best_drive: &mut [f32],
        s2_col_wins: &mut [usize],
        s2_map_winner: &mut [Option<usize>],
        s2_map_best_drive: &mut [f32],
        out_first_tick: &mut [u32; MNIST_NUM_CLASSES],
        out_class_spikes: &mut [u32; MNIST_NUM_CLASSES],
        out_wave_score: &mut [f32],
    ) {
        let wave_refractory = remaining_wave_ticks as f32;
        let suppress = self.ablation != MnistAblation::IstdpOff;
        match self.arch {
            MnistArch::Stage3A => {
                let (l1_s, _) = self.l1_range;
                for (col, wins) in l1_col_wins.iter_mut().enumerate() {
                    for m in 0..MNIST_3A_L1_MAPS {
                        let j = col * MNIST_3A_L1_MAPS + m;
                        let n = &mut self.graph.neurons[l1_s + j];
                        if n.last_spike_tick == tick && !l1_fired[j] {
                            l1_fired[j] = true;
                            *wins += 1;
                            n.refractory_time_left = n.refractory_time_left.max(wave_refractory);
                        }
                    }
                }
            }
            MnistArch::Stage3B { .. } => {
                let (s1_s, _) = self.l1_range;
                for (col, won_flag) in s1_col_won.iter_mut().enumerate() {
                    let mut col_won_now = false;
                    for m in 0..MNIST_3B_S1_MAPS {
                        let idx = col * MNIST_3B_S1_MAPS + m;
                        let n = &mut self.graph.neurons[s1_s + idx];
                        if n.last_spike_tick == tick {
                            l1_fired[idx] = true;
                            let drive = (remaining_wave_ticks as f32) * MNIST_MAP_WINNER_TICK_WEIGHT
                                + Self::proximal_branch_depol(n);
                            n.refractory_time_left = n.refractory_time_left.max(wave_refractory);
                            if drive > s1_map_best_drive[m] {
                                s1_map_best_drive[m] = drive;
                                s1_map_winner[m] = Some(col);
                            }
                            col_won_now = true;
                        }
                    }
                    if suppress && col_won_now {
                        *won_flag = true;
                    }
                }

                // Single-spike-per-wave guard on P1 & P2 relays prevents downstream ATP starvation.
                if let Some((p1_s, p1_n)) = self.p1_range {
                    for i in 0..p1_n {
                        let n = &mut self.graph.neurons[p1_s + i];
                        if n.last_spike_tick == tick && !p1_fired[i] {
                            p1_fired[i] = true;
                            n.refractory_time_left = n.refractory_time_left.max(wave_refractory);
                        }
                    }
                }
                if let Some((p2_s, p2_n)) = self.p2_range {
                    for i in 0..p2_n {
                        let n = &mut self.graph.neurons[p2_s + i];
                        if n.last_spike_tick == tick && !p2_fired[i] {
                            p2_fired[i] = true;
                            n.refractory_time_left = n.refractory_time_left.max(wave_refractory);
                        }
                    }
                }

                if let Some((s2_s, _)) = self.l2_range {
                    for (col, wins) in s2_col_wins.iter_mut().enumerate() {
                        for m in 0..MNIST_3B_S2_MAPS {
                            let idx = col * MNIST_3B_S2_MAPS + m;
                            let n = &mut self.graph.neurons[s2_s + idx];
                            if n.last_spike_tick == tick && !l2_fired[idx] {
                                l2_fired[idx] = true;
                                *wins += 1;
                                let drive = (remaining_wave_ticks as f32) * MNIST_MAP_WINNER_TICK_WEIGHT
                                    + Self::proximal_branch_depol(n);
                                n.refractory_time_left = n.refractory_time_left.max(wave_refractory);
                                if drive > s2_map_best_drive[m] {
                                    s2_map_best_drive[m] = drive;
                                    s2_map_winner[m] = Some(col);
                                }
                            }
                        }
                    }
                }
            }
        }

        let (out_s, out_n) = self.out_range;
        let per_class = (out_n / MNIST_NUM_CLASSES).max(1);
        for o in 0..out_n {
            let n = &self.graph.neurons[out_s + o];
            if n.last_spike_tick == tick {
                let cls = o / per_class;
                out_class_spikes[cls] += 1;
                if tick < out_first_tick[cls] {
                    out_first_tick[cls] = tick;
                }
                out_wave_score[o] += MNIST_EPROP_SPIKE_SCORE_BASE
                    + (remaining_wave_ticks as f32) * MNIST_EPROP_SPIKE_PHASE_BONUS;
            }
            out_wave_score[o] += Self::proximal_branch_depol(n) * MNIST_EPROP_BRANCH_INTEGRAL_SCALE;
        }
    }

    fn sync_map_thresholds(
        graph: &mut NetworkGraph,
        layer_start: usize,
        num_maps: usize,
        num_cols: usize,
        map_winners: &[Option<usize>],
    ) {
        for (m, winner) in map_winners.iter().enumerate() {
            let delta = if winner.is_some() {
                MNIST_3B_MAP_THETA_PLUS_MV
            } else {
                -MNIST_3B_MAP_THETA_RELIEF_MV
            };
            for col in 0..num_cols {
                let n = &mut graph.neurons[layer_start + col * num_maps + m];
                n.threshold_offset = (n.threshold_offset * MNIST_THETA_DECAY + delta)
                    .clamp(-MNIST_THETA_CLAMP_MV, MNIST_THETA_CLAMP_MV);
            }
        }
    }

    fn decay_layer_thresholds(graph: &mut NetworkGraph, start: usize, len: usize) {
        for i in 0..len {
            let n = &mut graph.neurons[start + i];
            n.threshold_offset = (n.threshold_offset * MNIST_THETA_DECAY)
                .clamp(-MNIST_THETA_CLAMP_MV, MNIST_THETA_CLAMP_MV);
        }
    }

    fn update_feature_thresholds(graph: &mut NetworkGraph, start: usize, fired: &[bool]) {
        for (i, &did_fire) in fired.iter().enumerate() {
            let n = &mut graph.neurons[start + i];
            let next = if did_fire {
                n.threshold_offset + MNIST_THETA_PLUS_MV
            } else {
                n.threshold_offset * MNIST_THETA_DECAY - MNIST_THETA_RELIEF_MV
            };
            n.threshold_offset = next.clamp(-MNIST_THETA_CLAMP_MV, MNIST_THETA_CLAMP_MV);
        }
    }
}

trait AtpSubExt {
    fn sub_atp(&mut self, cost: f32);
}

impl AtpSubExt for crate::engine::ffi::BaseNeuron {
    #[inline]
    fn sub_atp(&mut self, cost: f32) {
        self.energy_atp = (self.energy_atp - cost).max(EVAL_ZERO_POINTS);
    }
}

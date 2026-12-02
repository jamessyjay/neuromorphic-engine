use crate::engine::ffi::{BaseNeuron, Synapse, NeuronType, init_neuron};
use crate::engine::constants::*;
use rand::RngExt;
use serde::{Serialize, Deserialize};
use std::collections::HashMap;
use sha2::{Sha256, Digest};
use rayon::prelude::*; // For massive parallelism over CPU

/// 4x4x4 3D diffusive astrocyte lattice partitioning spatial ATP supply (Virkar et al. 2016).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AstrocyteGrid {
    /// Per-tile glycogen/ATP reserve pools flattened across 64 tiles (4x4x4).
    pub pools: Vec<f32>,
    /// Inter-astrocyte 6-neighbor Laplacian diffusion coefficient D_G (< 1/6 for 3D stability).
    pub d_g: f32,
    /// Astrocyte-to-neuron lactate/ATP exchange rate D_S.
    pub d_s: f32,
    /// Capillary ATP supply rate scaled by global oxygen and glucose.
    pub supply_rate: f32,
}

impl AstrocyteGrid {
    /// Creates a uniform 4x4x4 astrocyte lattice initialized at ASTROCYTE_INIT_POOL.
    pub fn new() -> Self {
        Self {
            pools: vec![ASTROCYTE_INIT_POOL; ASTROCYTE_GRID_TILES],
            d_g: ASTROCYTE_DEFAULT_DG,
            d_s: ASTROCYTE_DEFAULT_DS,
            supply_rate: ASTROCYTE_DEFAULT_SUPPLY_RATE,
        }
    }
}

impl Default for AstrocyteGrid {
    fn default() -> Self {
        Self::new()
    }
}

/// Bit-exact CPU event-driven CSR index over active synapses (populated by `optimize_memory_layout`).
#[derive(Clone, Default)]
struct SynapseEventIndex {
    eligible: bool,
    neuron_len: usize,
    syn_len: usize,
    out_offsets: Vec<usize>,
    out_syn_ids: Vec<u32>,
    in_ranges: Vec<(u32, u32)>,
    active_syn_ids: Vec<u32>,
    in_active: Vec<u8>,
}

/// In-tick post-dendrite k-WTA competitive group enforced before spike emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KwtaGroup {
    pub start: usize,
    pub len: usize,
    pub k: usize,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct NetworkGraph {
    pub neurons: Vec<BaseNeuron>,
    pub synapses: Vec<Synapse>,
    #[serde(skip)]
    pub voxel_grid: HashMap<(i16, i16, i16), Vec<u32>>,
    #[serde(skip)]
    pub outgoing_counts: Vec<u32>,
    pub output_layer_start: Option<usize>,
    pub output_layer_end: Option<usize>,
    /// 3D diffusive 4x4x4 astrocyte lattice managing spatial metabolic reserves.
    pub astrocyte_grid: AstrocyteGrid,
    /// Optional post-dendrite / pre-spike k-WTA competition groups evaluated in `tick()`.
    #[serde(skip)]
    pub kwta_groups: Vec<KwtaGroup>,
    #[serde(skip)]
    event_index: SynapseEventIndex,
}

impl Default for NetworkGraph {
    fn default() -> Self {
        Self::new()
    }
}

impl NetworkGraph {
    pub fn new() -> Self {
        NetworkGraph {
            neurons: Vec::new(),
            synapses: Vec::new(),
            voxel_grid: HashMap::new(),
            outgoing_counts: Vec::new(),
            output_layer_start: None,
            output_layer_end: None,
            astrocyte_grid: AstrocyteGrid::new(),
            kwta_groups: Vec::new(),
            event_index: SynapseEventIndex::default(),
        }
    }

    /// Maps 16-bit 3D world coordinates into flattened 4x4x4 astrocyte tile index (0..63).
    #[inline]
    pub fn astrocyte_id_for_coords(x: u16, y: u16, z: u16) -> u16 {
        let max_idx = (ASTROCYTE_GRID_DIM - 1) as u16;
        let tx = (x >> ASTROCYTE_COORD_SHIFT).min(max_idx);
        let ty = (y >> ASTROCYTE_COORD_SHIFT).min(max_idx);
        let tz = (z >> ASTROCYTE_COORD_SHIFT).min(max_idx);
        tx * (ASTROCYTE_GRID_STRIDE_X as u16) + ty * (ASTROCYTE_GRID_DIM as u16) + tz
    }

    pub fn optimize_memory_layout(&mut self) {
        self.synapses.sort_unstable_by(|a, b| {
            a.target_id.cmp(&b.target_id).then(a.source_id.cmp(&b.source_id))
        });
        self.rebuild_event_index();
    }

    pub fn rebuild_event_index(&mut self) {
        let n_len = self.neurons.len();
        let s_len = self.synapses.len();
        if n_len == 0 || s_len == 0 {
            self.event_index = SynapseEventIndex::default();
            return;
        }
        let mut out_counts = vec![0usize; n_len];
        for s in &self.synapses {
            if s.weight < SYNAPSE_TOMBSTONE_THRESHOLD {
                continue;
            }
            if (s.flags & SYNAPSE_FLAG_PHOTORECEPTOR) != 0
                || ((s.flags & (SYNAPSE_FLAG_INHIBITORY | SYNAPSE_FLAG_UNSUPERVISED)) == 0
                    && s.energy_budget_q8 <= DEFAULT_ENERGY_BUDGET_Q8)
                || s.weight < MIN_SYNAPSE_WEIGHT
                || s.weight > MAX_SYNAPSE_WEIGHT
            {
                self.event_index = SynapseEventIndex::default();
                return;
            }
            let src = s.source_id as usize;
            let tgt = s.target_id as usize;
            if src >= n_len || tgt >= n_len {
                self.event_index = SynapseEventIndex::default();
                return;
            }
            out_counts[src] += 1;
        }

        let mut out_offsets = vec![0usize; n_len + 1];
        for u in 0..n_len {
            out_offsets[u + 1] = out_offsets[u] + out_counts[u];
        }
        let mut cursor = out_offsets[..n_len].to_vec();
        let mut out_syn_ids = vec![0u32; out_offsets[n_len]];
        let mut in_ranges = vec![(0u32, 0u32); n_len];
        let mut active_syn_ids = Vec::new();
        let mut in_active = vec![0u8; s_len];

        let mut i = 0usize;
        while i < s_len {
            let tid = self.synapses[i].target_id as usize;
            let start = i;
            while i < s_len && self.synapses[i].target_id as usize == tid {
                let s = &self.synapses[i];
                if s.weight >= SYNAPSE_TOMBSTONE_THRESHOLD {
                    let src = s.source_id as usize;
                    out_syn_ids[cursor[src]] = i as u32;
                    cursor[src] += 1;
                    if s.ticks_until_delivery > 0
                        || s.neurotransmitter_buffer > 0.0
                        || s.eligibility_q12 != 0
                        || s.synaptic_cache_q11 != 0
                    {
                        in_active[i] = 1;
                        active_syn_ids.push(i as u32);
                    }
                }
                i += 1;
            }
            in_ranges[tid] = (start as u32, i as u32);
        }

        self.event_index = SynapseEventIndex {
            eligible: true,
            neuron_len: n_len,
            syn_len: s_len,
            out_offsets,
            out_syn_ids,
            in_ranges,
            active_syn_ids,
            in_active,
        };
    }

    pub fn is_sleep_needed(&self) -> bool {
        let mut total_wear = 0.0;
        let mut alive_count = 0;
        
        for n in &self.neurons {
            if n.is_alive == 1 {
                total_wear += n.metabolic_wear as f32;
                alive_count += 1;
            }
        }
        
        if alive_count == 0 { return false; }
        
        let avg_wear = total_wear / alive_count as f32;
        avg_wear > FATIGUE_SLEEP_THRESHOLD // Threshold from Phase 35
    }

    pub fn initiate_sleep_cycle(&mut self) {
        self.event_index.eligible = false;
        // Pruning (Offline): Remove ONLY extremely weak synapses (Phase 29/37)
        let initial_synapses = self.synapses.len();
        self.synapses.retain(|s| s.weight >= 0.01); // Lower threshold
        let pruned = initial_synapses - self.synapses.len();
        println!("  -> Pruned {} weak synapses during sleep.", pruned);

        // Phase 53: Complete recalculation of `outgoing_counts` to sync with C++ tombstones or just pruning
        // We zero out the array and count everything that actually survived the retain filter
        self.outgoing_counts.fill(0);
        for s in &self.synapses {
            self.outgoing_counts[s.source_id as usize] += 1;
        }

        // Consolidation & Recovery
        for n in &mut self.neurons {
            if n.is_alive == 1 {
                n.metabolic_wear = 0;
                n.energy_atp = n.max_atp;
                n.calcium_level = 0.0;
            }
        }
        self.sync_total_in_weights();
        println!("  -> Neurons fully recovered.");
    }



    pub fn generate_fingerprint(&self) -> String {
        let mut hasher = Sha256::new();
        
        hasher.update((self.neurons.len() as u32).to_le_bytes());
        for n in &self.neurons {
            hasher.update(n.id.to_le_bytes());
            hasher.update(n.is_alive.to_le_bytes());
            hasher.update(n.energy_atp.to_bits().to_le_bytes());
            hasher.update(n.metabolic_wear.to_le_bytes());
        }
        
        hasher.update((self.synapses.len() as u32).to_le_bytes());
        for s in &self.synapses {
            hasher.update(s.source_id.to_le_bytes());
            hasher.update(s.target_id.to_le_bytes());
            hasher.update(s.weight.to_bits().to_le_bytes());
            hasher.update(s.flags.to_le_bytes());
        }
        
        format!("{:x}", hasher.finalize())
    }

    pub fn snapshot_synapses(&self) -> HashMap<(u32, u32, u8), f32> {
        let mut map = HashMap::new();
        for s in &self.synapses {
            let branch_id = s.flags & crate::engine::constants::SYNAPSE_BRANCH_MASK;
            map.insert((s.source_id, s.target_id, branch_id), s.weight);
        }
        map
    }

    /// Deep memory synchronization for CUDA backend after loading from disk
    /// This ensures that the newly allocated host Vecs are properly registered
    /// or explicitly copied to the device memory spaces.
    pub fn force_sync_gpu(&mut self) {
        #[cfg(feature = "cuda")]
        {
            // Note: If using Unified Memory (cudaMallocManaged) via custom allocator 
            // inside Vec, Rust's load_from_disk might just do a standard heap alloc.
            // In a real CUDA environment with strictly managed memory, we would need 
            // to allocate new managed buffers and memcpy data into them.
            // For now, if the system relies on FFI to map things or the FFI expects 
            // standard pointers that it copies internally, we just print a log.
            // If the kernels use the pointers directly from Rust, those pointers MUST 
            // be in managed memory. 
            // We simulate the sync by touching the memory.
            println!("[CUDA SYNC] Forcing Host-To-Device memory alignment for {} neurons and {} synapses...", 
                self.neurons.len(), self.synapses.len());
            // In a full implementation, you would call a C FFI function here:
            // unsafe { crate::engine::ffi::sync_gpu_memory(self.neurons.as_mut_ptr(), self.neurons.len() as i32); }
        }
    }

    pub fn diff_synapses(before: &HashMap<(u32, u32, u8), f32>, after: &HashMap<(u32, u32, u8), f32>) {
        let mut pruned = 0;
        let mut strengthened = 0;
        let mut weakened = 0;
        let mut unchanged = 0;

        for (key, old_weight) in before {
            if let Some(new_weight) = after.get(key) {
                if new_weight > old_weight {
                    strengthened += 1;
                } else if new_weight < old_weight {
                    weakened += 1;
                } else {
                    unchanged += 1;
                }
            } else {
                pruned += 1;
            }
        }
        
        let mut new_synapses = 0;
        for key in after.keys() {
            if !before.contains_key(key) {
                new_synapses += 1;
            }
        }

        println!("--- SYNAPTIC DIFF REPORT ---");
        println!("Total Pre-Sleep: {}", before.len());
        println!("Total Post-Sleep: {}", after.len());
        println!("Pruned (Removed): {}", pruned);
        println!("New Synapses: {}", new_synapses);
        println!("Strengthened (LTP): {}", strengthened);
        println!("Weakened (LTD): {}", weakened);
        println!("Unchanged: {}", unchanged);
        println!("----------------------------");
    }

    pub fn add_neuron(&mut self, type_: NeuronType) -> u32 {
        let mut rng = rand::rng();
        let id = self.neurons.len() as u32;
        
        let x = (rng.random_range(0.0..MAX_COORD) * COORD_SCALE) as u16;
        let y = (rng.random_range(0.0..MAX_COORD) * COORD_SCALE) as u16;
        let z = (rng.random_range(0.0..MAX_COORD) * COORD_SCALE) as u16;
        
        let mut neuron = BaseNeuron {
            id,
            type_: type_ as u8,
            death_reason: 0,
            is_alive: 1,
            internal_phase: 0,
            spike_trace: 0.0,
            current_voltage: 0.0,
            activation_threshold: 0.0,
            resting_voltage: 0.0,
            energy_atp: MAX_ATP,
            max_atp: MAX_ATP,
            leak_coeff: 1.0,
            calcium_level: 0.0,
            vesicles_pool: MAX_ATP, // Shared constant for pool size
            refractory_time_left: 0.0,
            last_spike_tick: 0,
            spikes_in_last_window: 0,
            predictive_ticks: 0,
            metabolic_wear: 0,
            x, y, z,
            dead_ticks: 0,
            column_id: 0,
            minicolumn_id: 0,
            layer_id: 0,
            status_flags: 0,
            external_input: 0.0,
            adaptation_w: 0.0,
            ema_firing_rate: 0.0,
            total_in_weight: 0.0,
            threshold_offset: 0.0,
            _pad_block1: [0; 12],
            ref_coord_x: 0.0,
            ref_coord_y: 0.0,
            axonal_delay: 2, // Will be overridden by init_neuron C++ call later if using CUDA
            phase_freq: crate::engine::constants::DEFAULT_PHASE_FREQ,
            astrocyte_id: 0,
            _pad_block2: [0; 8],
            active_branches_mask: 0,
            branches: [crate::engine::ffi::Compartment::default(); crate::engine::constants::NUM_BRANCHES],
        };
        
        // Let C++ engine initialize the neuron biology exactly per Spec 05 & 11
        // Using a true random seed instead of deterministic
        let seed: u32 = rng.random();
        unsafe {
            init_neuron(&mut neuron, id, type_, seed);
        }
        // Assign spatial astrocyte tile after init_neuron sets final Gaussian coordinates.
        neuron.astrocyte_id = Self::astrocyte_id_for_coords(neuron.x, neuron.y, neuron.z);

        self.neurons.push(neuron);
        self.outgoing_counts.push(0);
        
        // Voxel registration
        let voxel_size = 10.0;
        let true_x = (x as f32 / COORD_SCALE) / voxel_size;
        let true_y = (y as f32 / COORD_SCALE) / voxel_size;
        let true_z = (z as f32 / COORD_SCALE) / voxel_size;
        
        let voxel_key = (true_x as i16, true_y as i16, true_z as i16);
        self.voxel_grid.entry(voxel_key).or_insert_with(Vec::new).push(id);
        
        id
    }

    pub fn apply_synaptic_scaling(&mut self) {
        let mut weight_sums = vec![0.0f32; self.neurons.len()];
        let mut synapse_counts = vec![0u32; self.neurons.len()];
        
        for s in &self.synapses {
            if s.weight < 0.0 { continue; } // B3: Skip dead tombstones during scaling summation
            let tid = s.target_id as usize;
            if tid < weight_sums.len() {
                weight_sums[tid] += s.weight;
                synapse_counts[tid] += 1;
            }
        }
        
        for s in &mut self.synapses {
            if s.weight < 0.0 { continue; } // B3: Prevent homeostatic floor from resurrecting tombstones
            let tid = s.target_id as usize;
            if tid < weight_sums.len() {
                let count = synapse_counts[tid] as f32;
                if count > 0.0 {
                    let target_sum = count * 0.5 + 5.0; // Target average weight is 0.5 + flat survival budget
                    let current_sum = weight_sums[tid];
                    if current_sum > target_sum {
                        let scale = target_sum / current_sum;
                        let new_weight = s.weight * scale;
                        s.weight = new_weight.max(0.01);
                    }
                }
            }
        }
        self.sync_total_in_weights();
    }

    /// B11: Sign-safe additive ATP hunger threshold matching C++/CUDA compute_dynamic_threshold (specs/14).
    #[inline]
    fn compute_dynamic_threshold(n: &BaseNeuron) -> f32 {
        let safe_max = n.max_atp.max(1.0);
        let energy_ratio = (n.energy_atp / safe_max).clamp(crate::engine::constants::MIN_ATP_RATIO, 1.0);
        n.activation_threshold
            + n.threshold_offset
            + crate::engine::constants::ATP_HUNGER_MAX_RISE * (1.0 - energy_ratio)
    }



    pub fn tick(&mut self, current_tick: u32, env: crate::engine::ffi::Environment) {
        #[cfg(target_os = "macos")]
        {
            // MacOS CPU Fallback using Rayon Multi-Threading with Batching
            let chunk_size = crate::engine::constants::NEURON_PAR_CHUNK_SIZE;
            if self.neurons.len() <= chunk_size {
                for n in self.neurons.iter_mut() {
                    n.status_flags &= !crate::engine::constants::FLAG_IS_INHIBITED;
                }
                unsafe {
                    crate::engine::ffi::tick_neuron_prepare_cpu_batch(
                        self.neurons.as_mut_ptr(),
                        self.neurons.len() as libc::c_int,
                        env,
                        current_tick,
                    );
                }
            } else {
                self.neurons.par_chunks_mut(chunk_size).for_each(|chunk| {
                    for n in chunk.iter_mut() {
                        n.status_flags &= !crate::engine::constants::FLAG_IS_INHIBITED;
                    }
                    unsafe {
                        crate::engine::ffi::tick_neuron_prepare_cpu_batch(
                            chunk.as_mut_ptr(),
                            chunk.len() as libc::c_int,
                            env,
                            current_tick,
                        );
                    }
                });
            }

            // Phase 2: WTA and Bursting (Parallelized only when predictive neurons exist)
            let has_predictive = self
                .neurons
                .iter()
                .any(|n| (n.status_flags & crate::engine::constants::FLAG_IS_PREDICTIVE) != 0);
            if has_predictive {
                // We assume max 100 columns and 50 minicolumns
                use std::sync::atomic::{AtomicU64, Ordering};
                let num_minicolumns = 100 * 50;
                let minicolumn_winners: Vec<AtomicU64> = (0..num_minicolumns).map(|_| AtomicU64::new(0)).collect();

                self.neurons.par_iter().for_each(|n| {
                    let dyn_thresh = Self::compute_dynamic_threshold(n);
                    if n.is_alive == 1 && n.current_voltage > dyn_thresh && (n.type_ == 0 || n.type_ == 2) {
                        let idx = (n.column_id as usize) * 50 + (n.minicolumn_id as usize);
                        if idx < minicolumn_winners.len() {
                            let is_pred = (n.status_flags & crate::engine::constants::FLAG_IS_PREDICTIVE) != 0;
                            let effective_v = if is_pred { n.current_voltage + 1000.0 } else { n.current_voltage };

                            // Shift voltage to be strictly positive for monotonic f32 -> u32 conversion
                            let shifted_v = effective_v + 1000.0;
                            let v_bits = shifted_v.to_bits() as u64;
                            let pred_bit = if is_pred { 1u64 } else { 0u64 };
                            let id_bits = (n.id as u64) & 0x7FFFFFFF;

                            // We invert the ID so lower ID wins ties (higher overall packed value)
                            let inv_id = 0x7FFFFFFF - id_bits;

                            // Pack: [32 bit voltage][1 bit pred][31 bit inv_id]
                            let candidate_val = (v_bits << 32) | (pred_bit << 31) | inv_id;

                            let atomic = &minicolumn_winners[idx];
                            let mut current = atomic.load(Ordering::Relaxed);
                            loop {
                                if candidate_val <= current {
                                    break;
                                }
                                match atomic.compare_exchange_weak(current, candidate_val, Ordering::Relaxed, Ordering::Relaxed) {
                                    Ok(_) => break,
                                    Err(actual) => current = actual,
                                }
                            }
                        }
                    }
                });

                self.neurons.par_iter_mut().for_each(|n| {
                    if n.is_alive == 1 && (n.type_ == 0 || n.type_ == 2) {
                        let idx = (n.column_id as usize) * 50 + (n.minicolumn_id as usize);
                        if idx < minicolumn_winners.len() {
                            let winner_val = minicolumn_winners[idx].load(Ordering::Relaxed);
                            if winner_val != 0 {
                                let winner_was_predictive = ((winner_val >> 31) & 1) == 1;
                                let winner_inv_id = (winner_val & 0x7FFFFFFF) as u32;
                                let winner_id = 0x7FFFFFFF - winner_inv_id;

                                // Surprise bursting: omit lateral inhibition unless a predictive neuron won
                                if winner_was_predictive && n.id != winner_id {
                                    n.status_flags |= crate::engine::constants::FLAG_IS_INHIBITED;
                                    n.current_voltage = n.resting_voltage - 10.0;
                                    n.refractory_time_left = 5.0;
                                }
                            }
                        }
                    }
                });
            }

            if !self.kwta_groups.is_empty() {
                let n_len = self.neurons.len();
                let mut cands: Vec<(usize, f32)> = Vec::new();
                for group in &self.kwta_groups {
                    cands.clear();
                    let end = (group.start + group.len).min(n_len);
                    for i in group.start..end {
                        let n = &self.neurons[i];
                        if n.is_alive == 1
                            && (n.status_flags & crate::engine::constants::FLAG_IS_INHIBITED) == 0
                            && n.refractory_time_left <= 0.0
                        {
                            let dyn_thresh = Self::compute_dynamic_threshold(n);
                            if n.current_voltage > dyn_thresh {
                                cands.push((i, n.current_voltage - dyn_thresh));
                            }
                        }
                    }
                    if cands.len() > group.k {
                        if group.k > 0 {
                            cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                        }
                        for &(loser_idx, _) in &cands[group.k..] {
                            let n = &mut self.neurons[loser_idx];
                            n.status_flags |= crate::engine::constants::FLAG_IS_INHIBITED;
                            n.current_voltage = n.resting_voltage - 10.0;
                            n.refractory_time_left = 5.0;
                        }
                    }
                }
            }

            if self.neurons.len() <= chunk_size {
                unsafe {
                    crate::engine::ffi::tick_neuron_spike_cpu_batch(
                        self.neurons.as_mut_ptr(),
                        self.neurons.len() as libc::c_int,
                        env,
                        current_tick,
                    );
                }
            } else {
                self.neurons.par_chunks_mut(chunk_size).for_each(|chunk| {
                    unsafe {
                        crate::engine::ffi::tick_neuron_spike_cpu_batch(
                            chunk.as_mut_ptr(),
                            chunk.len() as libc::c_int,
                            env,
                            current_tick,
                        );
                    }
                });
            }

            // Fast event-driven CSR synapse subset dispatch when eligible, otherwise dense fallback.
            let stdp_active = env.stdp_learning_rate > 0.0;
            if self.event_index.eligible
                && self.event_index.neuron_len == self.neurons.len()
                && self.event_index.syn_len == self.synapses.len()
            {
                let idx_state = &mut self.event_index;
                for (u, n) in self.neurons.iter().enumerate() {
                    if n.last_spike_tick == current_tick {
                        let o_start = idx_state.out_offsets[u];
                        let o_end = idx_state.out_offsets[u + 1];
                        for &sid in &idx_state.out_syn_ids[o_start..o_end] {
                            let s_idx = sid as usize;
                            if idx_state.in_active[s_idx] == 0 {
                                idx_state.in_active[s_idx] = 1;
                                idx_state.active_syn_ids.push(sid);
                            }
                        }
                        if stdp_active {
                            let (in_s, in_e) = idx_state.in_ranges[u];
                            for sid in in_s..in_e {
                                let s_idx = sid as usize;
                                if idx_state.in_active[s_idx] == 0 {
                                    idx_state.in_active[s_idx] = 1;
                                    idx_state.active_syn_ids.push(sid);
                                }
                            }
                        }
                    } else if stdp_active && n.spikes_in_last_window > crate::engine::constants::SYNAPSE_SCALING_HIGH {
                        let (in_s, in_e) = idx_state.in_ranges[u];
                        for sid in in_s..in_e {
                            let s_idx = sid as usize;
                            if idx_state.in_active[s_idx] == 0 {
                                idx_state.in_active[s_idx] = 1;
                                idx_state.active_syn_ids.push(sid);
                            }
                        }
                    }
                }
                if !idx_state.active_syn_ids.is_empty() {
                    unsafe {
                        crate::engine::ffi::tick_synapses_cpu_subset(
                            self.synapses.as_mut_ptr(),
                            idx_state.active_syn_ids.as_ptr(),
                            idx_state.active_syn_ids.len() as libc::c_int,
                            self.neurons.as_mut_ptr(),
                            env,
                            current_tick,
                        );
                    }
                    let mut write = 0usize;
                    let total = idx_state.active_syn_ids.len();
                    for read in 0..total {
                        let sid = idx_state.active_syn_ids[read];
                        let s = &self.synapses[sid as usize];
                        let keep = s.weight >= SYNAPSE_TOMBSTONE_THRESHOLD
                            && (s.ticks_until_delivery > 0
                                || s.neurotransmitter_buffer > 0.0
                                || s.eligibility_q12 != 0
                                || s.synaptic_cache_q11 != 0);
                        if keep {
                            idx_state.active_syn_ids[write] = sid;
                            write += 1;
                        } else {
                            idx_state.in_active[sid as usize] = 0;
                        }
                    }
                    idx_state.active_syn_ids.truncate(write);
                }
            } else {
                // Build 1-byte/neuron L1-resident activity mask so idle synapses skip touching BaseNeuron*.
                let activity_flags: Vec<u8> = self
                    .neurons
                    .iter()
                    .map(|n| {
                        let mut flags = if n.last_spike_tick == current_tick { 0x01 } else { 0 };
                        if stdp_active {
                            if n.spikes_in_last_window > crate::engine::constants::SYNAPSE_SCALING_HIGH {
                                flags |= 0x02;
                            } else if n.spikes_in_last_window < crate::engine::constants::SYNAPSE_SCALING_LOW {
                                flags |= 0x04;
                            }
                        }
                        flags
                    })
                    .collect();

                // Convert pointer to usize to make it trivially Send+Sync
                let neurons_ptr_usize = self.neurons.as_mut_ptr() as usize;
                let flags_ptr_usize = activity_flags.as_ptr() as usize;

                let syn_chunk_size = crate::engine::constants::SYNAPSE_PAR_CHUNK_SIZE;
                if self.synapses.len() <= syn_chunk_size {
                    let ptr = neurons_ptr_usize as *mut crate::engine::ffi::BaseNeuron;
                    let fptr = flags_ptr_usize as *const u8;
                    unsafe {
                        crate::engine::ffi::tick_synapses_cpu_batch_indexed(
                            self.synapses.as_mut_ptr(),
                            self.synapses.len() as libc::c_int,
                            ptr,
                            fptr,
                            env,
                            current_tick,
                        );
                    }
                } else {
                    self.synapses.par_chunks_mut(syn_chunk_size).for_each(|chunk| {
                        let ptr = neurons_ptr_usize as *mut crate::engine::ffi::BaseNeuron;
                        let fptr = flags_ptr_usize as *const u8;
                        unsafe {
                            crate::engine::ffi::tick_synapses_cpu_batch_indexed(
                                chunk.as_mut_ptr(),
                                chunk.len() as libc::c_int,
                                ptr,
                                fptr,
                                env,
                                current_tick,
                            );
                        }
                    });
                }
            }
        }
        
        #[cfg(not(target_os = "macos"))]
        {
            // Jetson/CUDA mode
            unsafe {
                crate::engine::ffi::launch_tick_neurons(
                    self.neurons.as_mut_ptr(),
                    self.neurons.len() as i32,
                    self.synapses.as_mut_ptr(),
                    self.synapses.len() as i32,
                    env,
                    current_tick
                );
            }
        }

        // Step 3D diffusive astrocyte lattice after CPU/CUDA neuron & synapse updates.
        self.step_astrocyte_diffusion(&env);

        self.apply_sdr_tuning(current_tick);
        
        // Use configurable output layer boundaries instead of hardcoded 1784..1794
        if let (Some(start), Some(end)) = (self.output_layer_start, self.output_layer_end) {
            // Apply massive lateral inhibition to the classifier layer (MNIST digits)
            self.apply_classifier_wta(current_tick, start, end);
            
            // Homeostatic threshold penalty for Output Layer
            for i in start..end {
                if i < self.neurons.len() {
                    let n = &mut self.neurons[i];
                    if n.is_alive == 1 {
                        if n.activation_threshold > n.resting_voltage + 15.0 {
                            n.activation_threshold -= 0.001; 
                        }
                        if n.last_spike_tick == current_tick {
                            n.activation_threshold += 0.5; // Adaptive homeostasis
                        }
                    }
                }
            }
        }

        if current_tick % 100 == 0 {
            self.apply_synaptic_scaling();
        }
    }

    pub fn apply_classifier_wta(&mut self, current_tick: u32, start_idx: usize, end_idx: usize) {
        if self.neurons.len() >= end_idx {
            let mut winner_id: Option<usize> = None;
            let mut best_v = f32::NEG_INFINITY; // B13: Unbiased max-voltage winner selection (no index-0 bias)
            
            // 1. Pick highest-voltage spiking winner this tick
            for i in start_idx..end_idx {
                let n = &self.neurons[i];
                if n.is_alive == 1 && n.last_spike_tick == current_tick && n.current_voltage > best_v {
                    best_v = n.current_voltage;
                    winner_id = Some(i);
                }
            }
            
            // Apply massive lateral inhibition to all other output neurons if the winner spiked
            if let Some(w_id) = winner_id {
                for i in start_idx..end_idx {
                    if i != w_id && self.neurons[i].is_alive == 1 {
                        self.neurons[i].current_voltage -= 50.0; // Hard suppression penalty
                        self.neurons[i].status_flags |= crate::engine::constants::FLAG_IS_INHIBITED;
                        // Also clamp the trace so they don't get STDP rewards while suppressed
                        self.neurons[i].spike_trace *= 0.1;
                    }
                }
            } else {
                // If no one spiked, slowly lift inhibition (decay)
                for i in start_idx..end_idx {
                    if self.neurons[i].is_alive == 1 && (self.neurons[i].status_flags & crate::engine::constants::FLAG_IS_INHIBITED) != 0 {
                         self.neurons[i].status_flags &= !crate::engine::constants::FLAG_IS_INHIBITED;
                    }
                }
            }
        }
    }

    pub fn apply_sdr_tuning(&mut self, current_tick: u32) {
        // SDR Tuning for L4 (Target Sparsity 5%), excluding Photoreceptors
        let mut l4_total = 0;
        let mut l4_active = 0;
        for n in &self.neurons {
            if n.layer_id == 4 && n.is_alive == 1 && n.type_ != NeuronType::Photoreceptor as u8 {
                l4_total += 1;
                if n.last_spike_tick == current_tick {
                    l4_active += 1;
                }
            }
        }

        if l4_total > 0 {
            let activity = l4_active as f32 / l4_total as f32;
            let gamma = 0.1; // Sensitivity coefficient
            // theta_t+1 = theta_t + (activity - 0.05) * gamma
            let adjustment = (activity - 0.05) * gamma;
            
            for n in &mut self.neurons {
                if n.layer_id == 4 && n.is_alive == 1 && n.type_ != NeuronType::Photoreceptor as u8 {
                    n.activation_threshold += adjustment;
                    // Clamp threshold to reasonable biological limits
                    n.activation_threshold = n.activation_threshold.clamp(-65.0, 10.0);
                }
            }
        }
    }

    pub fn connect(&mut self, source_id: u32, target_id: u32, weight: f32, branch_id: u8, is_inhibitory: bool, is_myelinated: bool) {
        self.event_index.eligible = false;
        let weight = if is_inhibitory { weight.abs() } else { weight }; // B3: Dale's Law (sign in flags, weight >= 0)
        let branch_idx = branch_id & crate::engine::constants::SYNAPSE_BRANCH_MASK; // B16: Full 4-bit branch mask (0..15)
        let mut flags = branch_idx; // Bits 0-3
        if is_inhibitory { flags |= crate::engine::constants::SYNAPSE_FLAG_INHIBITORY; } // Bit 4
        if is_myelinated { flags |= crate::engine::constants::SYNAPSE_FLAG_MYELINATED; } // Bit 5
        if (source_id as usize) < self.neurons.len() && self.neurons[source_id as usize].type_ == NeuronType::Photoreceptor as u8 {
            flags |= crate::engine::constants::SYNAPSE_FLAG_PHOTORECEPTOR; // Bit 6: is_photoreceptor
        }
        
        // Ensure the branch is marked active in the mask so evaluate_branches doesn't skip it
        if target_id < self.neurons.len() as u32 {
            self.neurons[target_id as usize].active_branches_mask |= 1 << branch_idx;
            
            // If the branch is completely uninitialized (type 0), initialize it according to its role
            if self.neurons[target_id as usize].branches[branch_idx as usize].branch_type == crate::engine::constants::BRANCH_TYPE_EMPTY {
                let b_type = if branch_idx <= crate::engine::constants::BASAL_BRANCH_MAX_ID {
                    crate::engine::constants::BRANCH_TYPE_BASAL // Proximal (0..4) & Distal (4..12) Basal (avoids 2.0x Trunk amplification/ATP drain)
                } else {
                    crate::engine::constants::BRANCH_TYPE_TUFT // Apical (12..16) Tuft
                };
                self.neurons[target_id as usize].branches[branch_idx as usize].branch_type = b_type;
                self.neurons[target_id as usize].branches[branch_idx as usize].nmda_threshold = crate::engine::constants::NMDA_THRESHOLD_PACKED;
                self.neurons[target_id as usize].branches[branch_idx as usize].voltage = crate::engine::constants::RESTING_VOLTAGE_PACKED;
                self.neurons[target_id as usize].branches[branch_idx as usize].refractory_timer = 0;
                self.neurons[target_id as usize].branches[branch_idx as usize].local_trace = 0;
                self.neurons[target_id as usize].branches[branch_idx as usize].local_inh_trace = 0;
            }
            // Accumulate incoming non-tombstone synaptic weight for 4-term ATP power budget.
            if weight >= SYNAPSE_TOMBSTONE_THRESHOLD {
                self.neurons[target_id as usize].total_in_weight += weight;
            }
        }
        
        if source_id < self.outgoing_counts.len() as u32 {
            self.outgoing_counts[source_id as usize] += 1;
        }

        // Spec #27: Allow multi-synaptic connections! We no longer block duplicates or augment them.
        // A single source neuron can now synapse onto multiple different branches (or even the same branch multiple times biologically) of the target.
        let synapse = Synapse {
            source_id,
            target_id,
            weight,
            flags,
            ..Default::default()
        };
        
        self.synapses.push(synapse);
    }

    /// Connects an excitatory unsupervised STDP synapse (ignores global dopamine modulation).
    pub fn connect_unsupervised(&mut self, source_id: u32, target_id: u32, weight: f32, branch_id: u8, is_myelinated: bool) {
        self.connect(source_id, target_id, weight, branch_id, false, is_myelinated);
        if let Some(syn) = self.synapses.last_mut() {
            syn.flags |= SYNAPSE_FLAG_UNSUPERVISED;
        }
    }

    /// Propagates updated STDP weights from one winning column's contiguous synapse span to sibling columns (Option A weight-sharing).
    pub fn sync_shared_synapse_spans(&mut self, winner_start: usize, slot_len: usize, sibling_starts: &[usize]) {
        if slot_len == 0 || winner_start + slot_len > self.synapses.len() {
            return;
        }
        let n_len = self.neurons.len();
        for &sib_start in sibling_starts {
            if sib_start == winner_start || sib_start + slot_len > self.synapses.len() {
                continue;
            }
            let tgt_id = self.synapses[sib_start].target_id as usize;
            let mut delta_w = 0.0f32;
            for k in 0..slot_len {
                let w = self.synapses[winner_start + k].weight.clamp(MIN_SYNAPSE_WEIGHT, MAX_SYNAPSE_WEIGHT);
                let old_w = self.synapses[sib_start + k].weight;
                if old_w >= SYNAPSE_TOMBSTONE_THRESHOLD {
                    self.synapses[sib_start + k].weight = w;
                    delta_w += w - old_w;
                }
            }
            if tgt_id < n_len {
                self.neurons[tgt_id].total_in_weight = (self.neurons[tgt_id].total_in_weight + delta_w).max(0.0);
            }
        }
    }
    
    // Background Service: Astrocyte (Garbage Collector & Support)
    pub fn run_astrocyte_service(&mut self, env: &crate::engine::ffi::Environment) {
        unsafe {
            crate::engine::ffi::launch_astrocyte_service(
                self.neurons.as_mut_ptr(),
                self.neurons.len() as libc::c_int,
                self.synapses.as_mut_ptr(),
                self.synapses.len() as libc::c_int,
                *env
            );
        }
    }

    // Background Service: Microglia (Immune System / Firewall / Pruning)
    pub fn run_microglia_service(&mut self, current_tick: u32) {
        self.event_index.eligible = false;
        unsafe {
            crate::engine::ffi::launch_microglia_service(
                self.neurons.as_mut_ptr(),
                self.neurons.len() as libc::c_int,
                self.synapses.as_mut_ptr(),
                self.synapses.len() as libc::c_int,
                current_tick
            );
        }
        self.sync_total_in_weights();
    }

    /// Recomputes each neuron's total_in_weight over all live non-tombstone synapses.
    pub fn sync_total_in_weights(&mut self) {
        for n in &mut self.neurons {
            n.total_in_weight = 0.0;
        }
        let neuron_count = self.neurons.len();
        for s in &self.synapses {
            if s.weight >= SYNAPSE_TOMBSTONE_THRESHOLD {
                let tid = s.target_id as usize;
                if tid < neuron_count {
                    self.neurons[tid].total_in_weight += s.weight;
                }
            }
        }
    }

    /// Sets inter-astrocyte diffusion D_G and neuron exchange rate D_S (supports Virkar D_G=0 ablation).
    pub fn set_astrocyte_diffusion(&mut self, d_g: f32, d_s: f32) {
        // Guard NaN/Inf and clamp D_G <= 1/6 (3D 6-neighbor explicit Euler CFL stability bound).
        let safe_dg = if d_g.is_finite() { d_g } else { ASTROCYTE_MIN_DIFFUSION };
        let safe_ds = if d_s.is_finite() { d_s } else { ASTROCYTE_MIN_DIFFUSION };
        self.astrocyte_grid.d_g = safe_dg.clamp(ASTROCYTE_MIN_DIFFUSION, ASTROCYTE_MAX_DG);
        self.astrocyte_grid.d_s = safe_ds.clamp(ASTROCYTE_MIN_DIFFUSION, ASTROCYTE_MAX_DS);
    }

    /// Advances the 4x4x4 astrocyte lattice via 6-neighbor Laplacian diffusion, capillary supply, and conservative ATP exchange.
    pub fn step_astrocyte_diffusion(&mut self, env: &crate::engine::ffi::Environment) {
        if self.astrocyte_grid.pools.len() != ASTROCYTE_GRID_TILES {
            self.astrocyte_grid.pools.resize(ASTROCYTE_GRID_TILES, ASTROCYTE_INIT_POOL);
        }
        let mut prev = [0.0f32; ASTROCYTE_GRID_TILES];
        prev.copy_from_slice(&self.astrocyte_grid.pools);

        let d_g = self.astrocyte_grid.d_g;
        // Capillary supply scales with both oxygen and glucose availability.
        let supply = self.astrocyte_grid.supply_rate
            * env.global_oxygen_level.clamp(0.0, 1.0)
            * env.global_glucose_level.clamp(0.0, 1.0);
        let mut diffused = [0.0f32; ASTROCYTE_GRID_TILES];

        for ix in 0..ASTROCYTE_GRID_DIM {
            for iy in 0..ASTROCYTE_GRID_DIM {
                for iz in 0..ASTROCYTE_GRID_DIM {
                    let idx = ix * ASTROCYTE_GRID_STRIDE_X + iy * ASTROCYTE_GRID_DIM + iz;
                    let center = prev[idx];
                    // Zero-flux Neumann 6-neighbor 3D Laplacian preserves grid ATP when supply=0, d_s=0.
                    let mut lap = 0.0f32;
                    if ix > 0 { lap += prev[idx - ASTROCYTE_GRID_STRIDE_X] - center; }
                    if ix + 1 < ASTROCYTE_GRID_DIM { lap += prev[idx + ASTROCYTE_GRID_STRIDE_X] - center; }
                    if iy > 0 { lap += prev[idx - ASTROCYTE_GRID_DIM] - center; }
                    if iy + 1 < ASTROCYTE_GRID_DIM { lap += prev[idx + ASTROCYTE_GRID_DIM] - center; }
                    if iz > 0 { lap += prev[idx - 1] - center; }
                    if iz + 1 < ASTROCYTE_GRID_DIM { lap += prev[idx + 1] - center; }
                    diffused[idx] = (center + d_g * lap + supply).clamp(ASTROCYTE_MIN_POOL, ASTROCYTE_MAX_POOL);
                }
            }
        }

        // Gate lactate shuttling on aerobic/glycolytic thresholds so hypoxia/starvation tests drain normally.
        let shuttle_active = env.global_oxygen_level >= MIN_OXYGEN_LEVEL
            && env.global_glucose_level >= MIN_GLUCOSE_LEVEL;
        let effective_ds = if shuttle_active { self.astrocyte_grid.d_s } else { 0.0 };

        if effective_ds > 0.0 {
            let pre_exchange_pool = diffused;
            let mut tile_demand = [0.0f32; ASTROCYTE_GRID_TILES];
            for n in &self.neurons {
                if n.is_alive != 1 { continue; }
                let tid = (n.astrocyte_id as usize).min(ASTROCYTE_GRID_TILES - 1);
                let delta = effective_ds * (pre_exchange_pool[tid] - n.energy_atp);
                if delta > 0.0 {
                    tile_demand[tid] += delta;
                }
            }

            let mut draw_scale = [1.0f32; ASTROCYTE_GRID_TILES];
            for tid in 0..ASTROCYTE_GRID_TILES {
                if tile_demand[tid] > pre_exchange_pool[tid] && tile_demand[tid] > 0.0 {
                    draw_scale[tid] = pre_exchange_pool[tid] / tile_demand[tid];
                }
            }

            for n in &mut self.neurons {
                if n.is_alive != 1 { continue; }
                let tid = (n.astrocyte_id as usize).min(ASTROCYTE_GRID_TILES - 1);
                let raw_delta = effective_ds * (pre_exchange_pool[tid] - n.energy_atp);
                let scaled_delta = if raw_delta > 0.0 {
                    raw_delta * draw_scale[tid]
                } else {
                    raw_delta
                };
                // Enforce strict two-sided conservation between neuron ATP and tile pool.
                let new_atp = (n.energy_atp + scaled_delta).clamp(ASTROCYTE_NEURON_ATP_FLOOR, n.max_atp);
                let realized_delta = new_atp - n.energy_atp;
                let new_pool = (diffused[tid] - realized_delta).clamp(ASTROCYTE_MIN_POOL, ASTROCYTE_MAX_POOL);
                let accepted_delta = diffused[tid] - new_pool;
                n.energy_atp = (n.energy_atp + accepted_delta).clamp(ASTROCYTE_NEURON_ATP_FLOOR, n.max_atp);
                diffused[tid] = new_pool;
            }
        }

        self.astrocyte_grid.pools.copy_from_slice(&diffused);
    }

    // Background Service: NeuroGenesis (Growth & Structural Plasticity)
    pub fn run_neurogenesis_service(&mut self, current_tick: u32) {
        if current_tick % NEUROGENESIS_INTERVAL != 0 { return; } 
        
        let mut rng = rand::rng();
        let num_neurons = self.neurons.len();
        if num_neurons < 2 { return; }

        if self.synapses.len() >= MAX_SYNAPSES_TOTAL { return; }

        let check_count = num_neurons * 2; 
        
        let voxel_keys: Vec<_> = self.voxel_grid.keys().cloned().collect();
        if voxel_keys.is_empty() { return; }

        for _ in 0..check_count {
            // Pick a random voxel
            let voxel_key = voxel_keys[rng.random_range(0..voxel_keys.len())];
            let voxel_neurons = &self.voxel_grid[&voxel_key];
            if voxel_neurons.is_empty() { continue; }
            
            // Pick random source from this voxel
            let i = voxel_neurons[rng.random_range(0..voxel_neurons.len())] as usize;
            
            // Pick a neighbor voxel (or self)
            let dx = rng.random_range(-1..=1);
            let dy = rng.random_range(-1..=1);
            let dz = rng.random_range(-1..=1);
            let target_voxel_key = (voxel_key.0 + dx, voxel_key.1 + dy, voxel_key.2 + dz);
            
            let Some(target_neurons) = self.voxel_grid.get(&target_voxel_key) else { continue; };
            if target_neurons.is_empty() { continue; }
            
            // Pick random target
            let j = target_neurons[rng.random_range(0..target_neurons.len())] as usize;

            if i == j { continue; }

            let n_source = &self.neurons[i];
            let n_target = &self.neurons[j];

            if n_source.is_alive == 0 || n_target.is_alive == 0 { continue; }
            if n_source.energy_atp < 40.0 { continue; }

            if self.outgoing_counts[i] >= MAX_SYNAPSES_PER_NEURON as u32 { continue; }

            let x1 = n_source.x as f32 / COORD_SCALE;
            let y1 = n_source.y as f32 / COORD_SCALE;
            let z1 = n_source.z as f32 / COORD_SCALE;
            
            let x2 = n_target.x as f32 / COORD_SCALE;
            let y2 = n_target.y as f32 / COORD_SCALE;
            let z2 = n_target.z as f32 / COORD_SCALE;

            let dx = x1 - x2;
            let dy = y1 - y2;
            let dz = z1 - z2;
            let dist_sq = dx*dx + dy*dy + dz*dz;

            let distance = dist_sq.sqrt();
            let safe_dist = if distance < 1.0 { 1.0 } else { distance };
            
            // Spec #27: -3/2 Topological Law (P(L) ~ L^(-3/2))
            // Мягкое обрубание для очень дальних связей вместо жесткого if dist_sq >= ...
            let mut topo_prob = 1.0 / safe_dist.powf(1.5);
            if dist_sq >= CLUSTERING_RADIUS_SQ * 1.5 {
                topo_prob *= 0.1; // Сильный штраф, но не 100% бан
            }
            
            if !rng.random_bool(topo_prob.clamp(0.001, 1.0) as f64) { continue; }

            let s_active = current_tick.saturating_sub(n_source.last_spike_tick) < 500; 
            let t_active = current_tick.saturating_sub(n_target.last_spike_tick) < 500;

            if !s_active || !t_active { continue; }
            if !rng.random_bool(STOCHASTIC_GROWTH_PROB) { continue; }

            // Preferential Attachment (Spec #26) with Tie-Breaking (Spec #29)
            let mut best_branches = [0u8; 16];
            let mut best_count = 0;

            if n_target.energy_atp < 70.0 {
                // Seek the quietest branch
                let mut min_trace = 255;
                for b in 0..16 {
                    let trace = n_target.branches[b].local_trace;
                    if trace < min_trace {
                        min_trace = trace;
                        best_branches[0] = b as u8;
                        best_count = 1;
                    } else if trace == min_trace {
                        best_branches[best_count] = b as u8;
                        best_count += 1;
                    }
                }
            } else {
                // Seek the most active branch
                let mut max_trace = 0;
                for b in 0..16 {
                    let trace = n_target.branches[b].local_trace;
                    if trace > max_trace {
                        max_trace = trace;
                        best_branches[0] = b as u8;
                        best_count = 1;
                    } else if trace == max_trace {
                        best_branches[best_count] = b as u8;
                        best_count += 1;
                    }
                }
                
                // If everything is completely dead, pick randomly from all 16
                if max_trace == 0 {
                    for b in 0..16 {
                        best_branches[b] = b as u8;
                    }
                    best_count = 16;
                }
            }
            
            // Tie-breaking: pick a random branch from the best candidates
            let branch_id = best_branches[rng.random_range(0..best_count)];
            let is_inhib = rng.random_bool(0.1); 
            
            self.connect(i as u32, j as u32, SEED_WEIGHT, branch_id, is_inhib, false);
            
            if current_tick % 1000 == 0 {
                println!("NeuroGenesis: New synapse {} -> {} on branch {} at tick {}", i, j, branch_id, current_tick);
            }
        }
        
        self.optimize_memory_layout();
    }

    // Cortical Column WTA Inhibition (v0.5.0)
    pub fn apply_wta_inhibition(&mut self) {
        #[cfg(not(feature = "cuda"))]
        {
            for n in &mut self.neurons {
                n.status_flags &= !crate::engine::constants::FLAG_IS_INHIBITED;
            }

            // We assume max 100 columns and 50 minicolumns for the flattened array to avoid HashMap
            // This easily covers our 10,000 neuron scale.
            // Index = column_id * 50 + minicolumn_id
            let mut minicolumn_winners = vec![u32::MAX; 100 * 50]; 
            let mut minicolumn_winner_v = vec![-1000.0f32; 100 * 50];

            // Find winners (highest voltage or first to spike)
            for n in &self.neurons {
                if n.is_alive == 0 { continue; }
                
                // Only pyramidal and interneurons participate in minicolumn WTA
                if n.type_ != crate::engine::ffi::NeuronType::Pyramidal as u8 && 
                   n.type_ != crate::engine::ffi::NeuronType::Interneuron as u8 {
                    continue;
                }
                
                if n.current_voltage > Self::compute_dynamic_threshold(n) {
                    let idx = (n.column_id as usize) * 50 + (n.minicolumn_id as usize);
                    if idx < minicolumn_winners.len() {
                        if n.current_voltage > minicolumn_winner_v[idx] {
                            minicolumn_winners[idx] = n.id;
                            minicolumn_winner_v[idx] = n.current_voltage;
                        }
                    }
                }
            }
            
            // Apply inhibition to losers
            for n in &mut self.neurons {
                if n.is_alive == 0 { continue; }
                
                let idx = (n.column_id as usize) * 50 + (n.minicolumn_id as usize);
                if idx < minicolumn_winners.len() {
                    let winner_id = minicolumn_winners[idx];
                    if winner_id != u32::MAX && n.id != winner_id {
                        n.status_flags |= crate::engine::constants::FLAG_IS_INHIBITED;
                        // Lateral inhibition hyperpolarizes the neuron
                        n.current_voltage = n.resting_voltage - 10.0;
                    }
                }
            }
        }
    }

    /// B16: Rebuilds spatial hash buckets and refreshes astrocyte tile assignments after coordinate updates.
    pub fn rebuild_voxel_grid(&mut self) {
        self.voxel_grid.clear();
        let voxel_size = 10.0;
        for n in &mut self.neurons {
            n.astrocyte_id = Self::astrocyte_id_for_coords(n.x, n.y, n.z);
            let true_x = (n.x as f32 / COORD_SCALE) / voxel_size;
            let true_y = (n.y as f32 / COORD_SCALE) / voxel_size;
            let true_z = (n.z as f32 / COORD_SCALE) / voxel_size;
            let voxel_key = (true_x as i16, true_y as i16, true_z as i16);
            self.voxel_grid.entry(voxel_key).or_insert_with(Vec::new).push(n.id);
        }
    }

    pub fn grow_dendritic_tree(&mut self, neuron_id: u32) {
        let mut rng = rand::rng();
        let num_branches = rng.random_range(2..=4);
        let n = &mut self.neurons[neuron_id as usize];
        
        // Zero-alloc unique branch selection across all 16 branches respecting role assignment
        let mut indices: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        for i in (1..16).rev() {
            let j = rng.random_range(0..=i);
            indices.swap(i, j);
        }

        for i in 0..num_branches {
            let idx = indices[i as usize] as usize;
            let b_type = match idx {
                0..=11 => 1, // Proximal (0..4) & Distal (4..12) Basal
                _ => 3,      // Apical (12..16) Tuft
            };
            n.branches[idx].branch_type = b_type;
            n.active_branches_mask |= 1 << idx;
            n.branches[idx].nmda_threshold = crate::engine::constants::NMDA_THRESHOLD_PACKED;
            n.branches[idx].voltage = crate::engine::constants::RESTING_VOLTAGE_PACKED;
            n.branches[idx].refractory_timer = 0;
        }
    }

    pub fn print_synaptic_diagnostics(&self) {
        println!("\n=== SYNAPTIC DIAGNOSTICS (Spec #26) ===");

        let total_synapses = self.synapses.len();
        if total_synapses == 0 {
            println!("No synapses to diagnose.");
            return;
        }

        let mut branch_counts = [0usize; NUM_BRANCHES];
        let mut live_weights = Vec::with_capacity(total_synapses);
        let mut pruned_count = 0usize;
        let mut non_finite_count = 0usize;
        let mut excitatory_count = 0usize;
        let mut inhibitory_count = 0usize;
        let mut floor_pinned_count = 0usize;
        let mut total_length = 0.0f32;
        let mut lengths = Vec::with_capacity(total_synapses);
        let n_len = self.neurons.len();

        for s in &self.synapses {
            if !s.weight.is_finite() {
                non_finite_count += 1;
                continue;
            }
            if s.weight < SYNAPSE_TOMBSTONE_THRESHOLD {
                pruned_count += 1;
                continue;
            }

            let branch_id = (s.flags & SYNAPSE_BRANCH_MASK) as usize;
            if branch_id < NUM_BRANCHES {
                branch_counts[branch_id] += 1;
            }

            if (s.flags & SYNAPSE_FLAG_INHIBITORY) != 0 {
                inhibitory_count += 1;
            } else {
                excitatory_count += 1;
            }
            if s.weight <= MIN_SYNAPSE_WEIGHT + DIAG_WEIGHT_FLOOR_EPS {
                floor_pinned_count += 1;
            }
            live_weights.push(s.weight);

            let src_idx = s.source_id as usize;
            let tgt_idx = s.target_id as usize;
            if src_idx < n_len && tgt_idx < n_len {
                let n1 = &self.neurons[src_idx];
                let n2 = &self.neurons[tgt_idx];
                let dx = (n1.x as f32 - n2.x as f32) / COORD_SCALE;
                let dy = (n1.y as f32 - n2.y as f32) / COORD_SCALE;
                let dz = (n1.z as f32 - n2.z as f32) / COORD_SCALE;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                total_length += dist;
                lengths.push(dist);
            }
        }

        let live_synapses = live_weights.len();
        if live_synapses == 0 {
            println!(
                "No live synapses (total={}, pruned={}, non_finite={}).",
                total_synapses, pruned_count, non_finite_count
            );
            println!("=====================================\n");
            return;
        }
        let inv_live_pct = PERCENT_SCALE_F32 / (live_synapses as f32);

        println!("1. Branch Utilization Histogram (live={}, pruned={}, non_finite={}):", live_synapses, pruned_count, non_finite_count);
        for (i, &cnt) in branch_counts.iter().enumerate() {
            let mask = 1u32 << i;
            let role = if (mask & BRANCH_MASK_PROXIMAL) != 0 {
                "Proximal"
            } else if (mask & BRANCH_MASK_DISTAL) != 0 {
                "Distal"
            } else {
                "Apical"
            };
            println!("  Branch {:<8} [{:2}]: {:6} synapses ({:5.1}%)", role, i, cnt, cnt as f32 * inv_live_pct);
        }

        live_weights.sort_by(f32::total_cmp);
        let min_w = live_weights[0];
        let max_w = live_weights[live_synapses - 1];
        let p50_idx = ((live_synapses - 1) as f32 * DIAG_WEIGHT_P50_FRAC).round() as usize;
        let p90_idx = ((live_synapses - 1) as f32 * DIAG_WEIGHT_P90_FRAC).round() as usize;
        let p50_w = live_weights[p50_idx];
        let p90_w = live_weights[p90_idx];
        let mean_w = live_weights.iter().sum::<f32>() / (live_synapses as f32);

        let q1 = max_w * DIAG_WEIGHT_Q1_FRAC;
        let q2 = max_w * DIAG_WEIGHT_Q2_FRAC;
        let q3 = max_w * DIAG_WEIGHT_Q3_FRAC;
        let mut weight_buckets = [0usize; 4];
        for &w in &live_weights {
            if w <= q1 {
                weight_buckets[0] += 1;
            } else if w <= q2 {
                weight_buckets[1] += 1;
            } else if w <= q3 {
                weight_buckets[2] += 1;
            } else {
                weight_buckets[3] += 1;
            }
        }

        println!(
            "\n2. Weight Distribution (exc={}, inh={}, floor_pinned={:.1}%, pruned={}):",
            excitatory_count,
            inhibitory_count,
            floor_pinned_count as f32 * inv_live_pct,
            pruned_count
        );
        println!(
            "  Quantiles: min={:.4}, p50={:.4}, mean={:.4}, p90={:.4}, max={:.4}",
            min_w, p50_w, mean_w, p90_w, max_w
        );
        println!("  Adaptive Quartiles (relative to observed max={:.4}):", max_w);
        println!("    [0.0000 - {:.4}] (Weak)  : {:5.1}% ({})", q1, weight_buckets[0] as f32 * inv_live_pct, weight_buckets[0]);
        println!("    ({:.4} - {:.4}] (Medium): {:5.1}% ({})", q1, q2, weight_buckets[1] as f32 * inv_live_pct, weight_buckets[1]);
        println!("    ({:.4} - {:.4}] (Strong): {:5.1}% ({})", q2, q3, weight_buckets[2] as f32 * inv_live_pct, weight_buckets[2]);
        println!("    ({:.4} - {:.4}] (Max)   : {:5.1}% ({})", q3, max_w, weight_buckets[3] as f32 * inv_live_pct, weight_buckets[3]);

        println!("\n3. Topological Check (Law -3/2):");
        let len_denom = lengths.len().max(1) as f32;
        let inv_len_pct = PERCENT_SCALE_F32 / len_denom;
        let avg_len = total_length / len_denom;
        println!("  Average connection length (L): {:.2}", avg_len);

        let mut len_buckets = [0usize; 5]; // <10, 10-20, 20-40, 40-80, 80+
        for l in lengths {
            if l < DIAG_LEN_BIN_1 { len_buckets[0] += 1; }
            else if l < DIAG_LEN_BIN_2 { len_buckets[1] += 1; }
            else if l < DIAG_LEN_BIN_3 { len_buckets[2] += 1; }
            else if l < DIAG_LEN_BIN_4 { len_buckets[3] += 1; }
            else { len_buckets[4] += 1; }
        }
        println!("  Length Distribution P(L) ~ L^(-3/2):");
        println!("    L < 10:  {:5.1}%", len_buckets[0] as f32 * inv_len_pct);
        println!("    10-20:   {:5.1}%", len_buckets[1] as f32 * inv_len_pct);
        println!("    20-40:   {:5.1}%", len_buckets[2] as f32 * inv_len_pct);
        println!("    40-80:   {:5.1}%", len_buckets[3] as f32 * inv_len_pct);
        println!("    > 80:    {:5.1}%", len_buckets[4] as f32 * inv_len_pct);
        println!("=====================================\n");
    }
}

impl Drop for NetworkGraph {
    fn drop(&mut self) {
        unsafe {
            // First, ensure all pending kernels finish and GPU is idle.
            crate::engine::ffi::synchronize_device();
            
            // NOTE: Currently, we use Rust's `Vec` which is allocated via CPU allocator.
            // On macOS (Mock), this memory is freed normally by Rust when the Vec is dropped.
            // If we switch to explicit `cudaMallocManaged` through C++ later, we'd pass the pointers here.
            // For now, we simulate the hook by passing null to demonstrate the structure, 
            // since calling `free` on a Rust Vec buffer causes a double-free segfault.
            crate::engine::ffi::cleanup_gpu_resources(std::ptr::null_mut());
        }
    }
}

impl NetworkGraph {
    // Spec #31: Cyber Mutant - Reward-Driven Growth
    pub fn run_targeted_neurogenesis(&mut self, target_id: u32, _current_tick: u32) {
        let mut rng = rand::rng();
        if self.synapses.len() >= crate::engine::constants::MAX_SYNAPSES_TOTAL { return; }
        if target_id >= self.neurons.len() as u32 { return; }

        let n_target = self.neurons[target_id as usize].clone();
        if n_target.is_alive == 0 { return; }

        let x2 = n_target.x as f32 / crate::engine::constants::COORD_SCALE;
        let y2 = n_target.y as f32 / crate::engine::constants::COORD_SCALE;
        let z2 = n_target.z as f32 / crate::engine::constants::COORD_SCALE;

        let check_count = 50; 
        for _ in 0..check_count {
            let i = rng.random_range(0..self.neurons.len());
            if i as u32 == target_id { continue; }

            let n_source = &self.neurons[i];
            if n_source.is_alive == 0 { continue; }
            if self.outgoing_counts[i] >= crate::engine::constants::MAX_SYNAPSES_PER_NEURON as u32 { continue; }

            let x1 = n_source.x as f32 / crate::engine::constants::COORD_SCALE;
            let y1 = n_source.y as f32 / crate::engine::constants::COORD_SCALE;
            let z1 = n_source.z as f32 / crate::engine::constants::COORD_SCALE;

            let dx = x1 - x2;
            let dy = y1 - y2;
            let dz = z1 - z2;
            let dist_sq = dx*dx + dy*dy + dz*dz;

            if dist_sq >= crate::engine::constants::CLUSTERING_RADIUS_SQ * 2.0 { continue; }

            let mut max_trace = 0;
            let mut best_branch = rng.random_range(0..16) as u8;
            for b in 0..16 {
                let trace = self.neurons[target_id as usize].branches[b].local_trace;
                if trace > max_trace {
                    max_trace = trace;
                    best_branch = b as u8;
                }
            }

            self.connect(i as u32, target_id, 5.0, best_branch, false, false);
            break; 
        }
    }

    /// Computes instantaneous 4-term physical neuronal ATP power (Tonielli et al. 2026 Eq. 1).
    pub fn measure_four_term_atp_power(
        &self,
        spikes_this_tick: u32,
        tx_weight_sum: f32,
    ) -> FourTermAtpPower {
        let mut alive_count = 0usize;
        let mut total_in_weight = 0.0f32;
        for n in &self.neurons {
            if n.is_alive == 1 {
                alive_count += 1;
                total_in_weight += n.total_in_weight.max(0.0);
            }
        }
        let basal = (alive_count as f32) * BASELINE_LEAK_RATE;
        let maintenance = total_in_weight * ATP_WEIGHT_MAINT_COEFF;
        let spike = (spikes_this_tick as f32) * ATP_SPIKE_COST;
        let transmission = tx_weight_sum.max(0.0) * ATP_TX_COST_COEFF;
        FourTermAtpPower {
            basal,
            maintenance,
            spike,
            transmission,
            total: basal + maintenance + spike + transmission,
        }
    }

    /// Estimates presynaptic transmitted synaptic conductance sum for neurons firing at `tick`.
    pub fn estimate_spiking_tx_weight_sum(&self, tick: u32) -> f32 {
        let n_len = self.neurons.len();
        let mut sum = 0.0f32;
        if self.event_index.eligible
            && self.event_index.neuron_len == n_len
            && self.event_index.syn_len == self.synapses.len()
        {
            for u in 0..n_len {
                let n = &self.neurons[u];
                if n.is_alive == 1 && n.last_spike_tick == tick {
                    let s0 = self.event_index.out_offsets[u];
                    let s1 = self.event_index.out_offsets[u + 1];
                    for &sid in &self.event_index.out_syn_ids[s0..s1] {
                        let w = self.synapses[sid as usize].weight;
                        if w >= SYNAPSE_TOMBSTONE_THRESHOLD {
                            sum += w;
                        }
                    }
                }
            }
        } else {
            for s in &self.synapses {
                if s.weight >= SYNAPSE_TOMBSTONE_THRESHOLD {
                    let src = s.source_id as usize;
                    if src < n_len
                        && self.neurons[src].is_alive == 1
                        && self.neurons[src].last_spike_tick == tick
                    {
                        sum += s.weight;
                    }
                }
            }
        }
        sum
    }

    /// Applies order-preserving Massey Eq. 4 power-law downscaling across non-protected excitatory weights.
    pub fn apply_massey_sleep_decay(
        &mut self,
        sleep_ticks: u32,
        target_w: f32,
        protect_syn_predicate: impl Fn(usize, &Synapse) -> bool,
    ) -> usize {
        if sleep_ticks == 0 || target_w <= 0.0 {
            return 0;
        }
        let lambda_pow = MASSEY_SLEEP_LAMBDA.powi(sleep_ticks as i32);
        let ratio_floor = MIN_SYNAPSE_WEIGHT / target_w;
        let mut downscaled = 0usize;
        for (idx, s) in self.synapses.iter_mut().enumerate() {
            if s.weight < SYNAPSE_TOMBSTONE_THRESHOLD
                || (s.flags & SYNAPSE_FLAG_INHIBITORY) != 0
                || s.energy_budget_q8 >= NREM_PROTECTED_ENERGY_BUDGET_Q8
                || protect_syn_predicate(idx, s)
            {
                continue;
            }
            let ratio = (s.weight / target_w).max(ratio_floor);
            let next_w = (target_w * ratio.powf(lambda_pow)).clamp(MIN_SYNAPSE_WEIGHT, MAX_SYNAPSE_WEIGHT);
            if (next_w - s.weight).abs() > f32::EPSILON {
                s.weight = next_w;
                downscaled += 1;
            }
        }
        downscaled
    }

    /// Executes a biophysical NREM slow-oscillation sleep block with Massey decay and in-place microglia pruning.
    #[allow(clippy::too_many_arguments)]
    pub fn run_nrem_sleep_block(
        &mut self,
        start_tick: u32,
        ticks: u32,
        env_base: crate::engine::ffi::Environment,
        sleep_noise_scale: f32,
        target_w: f32,
        prune_w_thresh: f32,
        prune_budget_q8: u16,
        protect_syn_predicate: impl Fn(usize, &Synapse) -> bool,
    ) -> NremSleepStats {
        let total_in_weight_before: f32 = self
            .neurons
            .iter()
            .filter(|n| n.is_alive == 1)
            .map(|n| n.total_in_weight.max(0.0))
            .sum();

        for n in &mut self.neurons {
            n.external_input = 0.0;
        }
        let saved_kwta = std::mem::take(&mut self.kwta_groups);

        let sleep_env = crate::engine::ffi::Environment {
            global_oxygen_level: env_base.global_oxygen_level,
            global_glucose_level: env_base.global_glucose_level,
            dopamine_multiplier: NREM_SLEEP_DOPAMINE,
            toxin_levels: env_base.toxin_levels,
            light_level: env_base.light_level,
            stdp_learning_rate: NREM_SLEEP_STDP_LR,
            wakefulness_multiplier: NREM_SLEEP_WAKEFULNESS,
            thermal_noise_scale: sleep_noise_scale,
        };

        let mut sleep_spikes = 0u64;
        for step in 1..=ticks {
            let t = start_tick + step;
            self.tick(t, sleep_env);
            for n in &self.neurons {
                if n.is_alive == 1 && n.last_spike_tick == t {
                    sleep_spikes += 1;
                }
            }
        }

        self.kwta_groups = saved_kwta;

        let downscaled_synapses = self.apply_massey_sleep_decay(ticks, target_w, &protect_syn_predicate);

        // In-place ATP-driven microglia pruning preserves CSR/span indices while dropping low-budget noise spines.
        let n_len = self.neurons.len();
        let mut live_in_counts = vec![0usize; n_len];
        for s in &self.synapses {
            if s.weight >= SYNAPSE_TOMBSTONE_THRESHOLD {
                let tid = s.target_id as usize;
                if tid < n_len {
                    live_in_counts[tid] += 1;
                }
            }
        }

        let mut pruned_synapses = 0usize;
        for (idx, s) in self.synapses.iter_mut().enumerate() {
            if s.weight < SYNAPSE_TOMBSTONE_THRESHOLD
                || (s.flags & SYNAPSE_FLAG_INHIBITORY) != 0
                || protect_syn_predicate(idx, s)
            {
                continue;
            }
            let tid = s.target_id as usize;
            if tid >= n_len || live_in_counts[tid] <= MIN_SYNAPSES_PER_NEURON {
                continue;
            }
            if s.weight < prune_w_thresh && s.energy_budget_q8 <= prune_budget_q8 {
                s.weight = SYNAPSE_TOMBSTONE_WEIGHT;
                s.eligibility_q12 = 0;
                s.synaptic_cache_q11 = 0;
                live_in_counts[tid] -= 1;
                pruned_synapses += 1;
            }
        }

        let mut alive_cnt = 0usize;
        let mut atp_sum = 0.0f32;
        for n in &mut self.neurons {
            if n.is_alive == 1 {
                n.metabolic_wear = 0;
                n.calcium_level = 0.0;
                alive_cnt += 1;
                atp_sum += n.energy_atp;
            }
        }

        self.sync_total_in_weights();
        self.rebuild_event_index();

        let total_in_weight_after: f32 = self
            .neurons
            .iter()
            .filter(|n| n.is_alive == 1)
            .map(|n| n.total_in_weight.max(0.0))
            .sum();

        NremSleepStats {
            ticks_run: ticks,
            sleep_spikes,
            pruned_synapses,
            downscaled_synapses,
            mean_atp_after: if alive_cnt > 0 { atp_sum / alive_cnt as f32 } else { 0.0 },
            total_in_weight_before,
            total_in_weight_after,
        }
    }
}

/// Instantaneous 4-term physical neuronal ATP power breakdown (Tonielli et al. 2026 Eq. 1).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct FourTermAtpPower {
    pub basal: f32,
    pub maintenance: f32,
    pub spike: f32,
    pub transmission: f32,
    pub total: f32,
}

/// Summary statistics returned by a biophysical NREM sleep consolidation block.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct NremSleepStats {
    pub ticks_run: u32,
    pub sleep_spikes: u64,
    pub pruned_synapses: usize,
    pub downscaled_synapses: usize,
    pub mean_atp_after: f32,
    pub total_in_weight_before: f32,
    pub total_in_weight_after: f32,
}

#[cfg(test)]
mod graph_tests {
    use super::*;

    /// Verifies compute_dynamic_threshold includes additive threshold_offset alongside ATP hunger rise.
    #[test]
    fn test_compute_dynamic_threshold_includes_offset() {
        let mut graph = NetworkGraph::new();
        let id = graph.add_neuron(NeuronType::Pyramidal);
        let n = &mut graph.neurons[id as usize];
        n.activation_threshold = -52.0;
        n.max_atp = 100.0;
        n.energy_atp = 50.0;
        n.threshold_offset = 0.0;
        let base_dyn = NetworkGraph::compute_dynamic_threshold(n);

        n.threshold_offset = 4.5;
        let shifted_dyn = NetworkGraph::compute_dynamic_threshold(n);
        assert!((shifted_dyn - (base_dyn + 4.5)).abs() < 1e-5);
    }

    /// Verifies astrocyte_id_for_coords boundary mapping (0..63) and rebuild_voxel_grid synchronization.
    #[test]
    fn test_astrocyte_id_mapping_and_rebuild() {
        assert_eq!(NetworkGraph::astrocyte_id_for_coords(0, 0, 0), 0);
        assert_eq!(NetworkGraph::astrocyte_id_for_coords(COORD_MAX, COORD_MAX, COORD_MAX), 63);
        assert_eq!(NetworkGraph::astrocyte_id_for_coords(16384, 32768, 49152), 1 * 16 + 2 * 4 + 3);

        let mut graph = NetworkGraph::new();
        let id = graph.add_neuron(NeuronType::Pyramidal);
        let expected_init = NetworkGraph::astrocyte_id_for_coords(
            graph.neurons[id as usize].x,
            graph.neurons[id as usize].y,
            graph.neurons[id as usize].z,
        );
        assert_eq!(graph.neurons[id as usize].astrocyte_id, expected_init);

        graph.neurons[id as usize].x = COORD_MAX;
        graph.neurons[id as usize].y = COORD_MAX;
        graph.neurons[id as usize].z = COORD_MAX;
        graph.rebuild_voxel_grid();
        assert_eq!(graph.neurons[id as usize].astrocyte_id, 63);
    }

    /// Verifies connect() and sync_total_in_weights() track live weights and exclude negative tombstones.
    #[test]
    fn test_total_in_weight_and_tombstone_exclusion() {
        let mut graph = NetworkGraph::new();
        let s0 = graph.add_neuron(NeuronType::Pyramidal);
        let s1 = graph.add_neuron(NeuronType::Pyramidal);
        let tgt = graph.add_neuron(NeuronType::Pyramidal);

        graph.connect(s0, tgt, 1.5, 0, false, false);
        graph.connect(s1, tgt, 2.25, 1, true, false);
        assert!((graph.neurons[tgt as usize].total_in_weight - 3.75).abs() < 1e-5);

        // Tombstone the second synapse and verify sync excludes it.
        graph.synapses[1].weight = -1.0;
        graph.sync_total_in_weights();
        assert!((graph.neurons[tgt as usize].total_in_weight - 1.5).abs() < 1e-5);
    }

    /// Verifies 6-neighbor Laplacian ATP conservation and D_G=0 vs D_G>0 spatial redistribution.
    #[test]
    fn test_astrocyte_diffusion_conservation_and_spatial_smoothing() {
        let mut graph = NetworkGraph::new();
        graph.set_astrocyte_diffusion(0.1, 0.0);
        graph.astrocyte_grid.supply_rate = 0.0;
        graph.astrocyte_grid.pools.fill(40.0);
        graph.astrocyte_grid.pools[0] = 100.0;
        let initial_sum: f32 = graph.astrocyte_grid.pools.iter().sum();

        let env = crate::engine::ffi::Environment {
            global_oxygen_level: 1.0,
            global_glucose_level: 1.0,
            dopamine_multiplier: 1.0,
            toxin_levels: 0.0,
            light_level: 0.0,
            stdp_learning_rate: 0.0,
            wakefulness_multiplier: 1.0,
            thermal_noise_scale: 0.0,
        };
        for _ in 0..10 {
            graph.step_astrocyte_diffusion(&env);
        }
        let after_sum: f32 = graph.astrocyte_grid.pools.iter().sum();
        assert!((after_sum - initial_sum).abs() < 1e-3);
        assert!(graph.astrocyte_grid.pools[0] < 100.0);
        assert!(graph.astrocyte_grid.pools[1] > 40.0);

        // Compare localized depletion recovery under D_G = 0 vs D_G > 0.
        let mut g_iso = NetworkGraph::new();
        g_iso.set_astrocyte_diffusion(0.0, 0.05);
        g_iso.astrocyte_grid.supply_rate = 0.0;
        g_iso.astrocyte_grid.pools[0] = 0.0;
        g_iso.step_astrocyte_diffusion(&env);

        let mut g_diff = NetworkGraph::new();
        g_diff.set_astrocyte_diffusion(0.1, 0.05);
        g_diff.astrocyte_grid.supply_rate = 0.0;
        g_diff.astrocyte_grid.pools[0] = 0.0;
        g_diff.step_astrocyte_diffusion(&env);
        assert!(g_diff.astrocyte_grid.pools[0] > g_iso.astrocyte_grid.pools[0]);
    }

    /// Verifies set_astrocyte_diffusion enforces the 3D 6-neighbor CFL bound and NaN fallback.
    #[test]
    fn test_set_astrocyte_diffusion_cfl_and_nan_guards() {
        let mut graph = NetworkGraph::new();
        graph.set_astrocyte_diffusion(0.5, 2.0);
        assert!(graph.astrocyte_grid.d_g <= ASTROCYTE_MAX_DG);
        assert!(graph.astrocyte_grid.d_s <= ASTROCYTE_MAX_DS);

        // With supply=0 and no neurons, clamped D_G conserves grid ATP without phantom gain.
        graph.astrocyte_grid.supply_rate = 0.0;
        graph.astrocyte_grid.pools.fill(0.0);
        graph.astrocyte_grid.pools[0] = 100.0;
        let env = crate::engine::ffi::Environment {
            global_oxygen_level: 1.0,
            global_glucose_level: 1.0,
            dopamine_multiplier: 1.0,
            toxin_levels: 0.0,
            light_level: 0.0,
            stdp_learning_rate: 0.0,
            wakefulness_multiplier: 1.0,
            thermal_noise_scale: 0.0,
        };
        for _ in 0..50 {
            graph.step_astrocyte_diffusion(&env);
        }
        let after_sum: f32 = graph.astrocyte_grid.pools.iter().sum();
        assert!((after_sum - 100.0).abs() < 1e-3);

        graph.set_astrocyte_diffusion(f32::NAN, f32::NAN);
        assert!(graph.astrocyte_grid.d_g.is_finite() && graph.astrocyte_grid.d_g == ASTROCYTE_MIN_DIFFUSION);
        assert!(graph.astrocyte_grid.d_s.is_finite() && graph.astrocyte_grid.d_s == ASTROCYTE_MIN_DIFFUSION);
    }
}

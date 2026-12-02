// src/ffi.rs

use libc::c_int;
use serde::{Serialize, Deserialize};

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NeuronType {
    Pyramidal = 0,
    Bipolar = 1,
    Interneuron = 2,
    Pacemaker = 3,
    Purkinje = 4,
    Photoreceptor = 5,
    Nociceptor = 6,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Compartment {
    pub branch_type: u8,
    pub refractory_timer: u8,
    pub voltage: u16,         // Fixed-point
    pub nmda_threshold: u16,  // Fixed-point
    pub local_trace: u8,
    pub local_inh_trace: u8,  // Branch-local GABA inhibition trace (0..255)
}

impl Default for Compartment {
    fn default() -> Self {
        Self {
            branch_type: crate::engine::constants::BRANCH_TYPE_EMPTY,
            refractory_timer: 0,
            voltage: crate::engine::constants::RESTING_VOLTAGE_PACKED,
            nmda_threshold: crate::engine::constants::NMDA_THRESHOLD_PACKED,
            local_trace: 0,
            local_inh_trace: 0,
        }
    }
}

#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BaseNeuron {
    // --- Block 1 (0-63 bytes): Identification and Physics ---
    pub id: u32,
    pub type_: u8,
    pub death_reason: u8,
    pub is_alive: u8,
    pub internal_phase: u8,
    
    pub column_id: u16,
    pub minicolumn_id: u8,
    pub layer_id: u8,
    pub status_flags: u32,
    
    pub current_voltage: f32,
    pub activation_threshold: f32,
    pub resting_voltage: f32,
    pub spike_trace: f32,
    pub external_input: f32,
    
    pub adaptation_w: f32,       // Spike-frequency adaptation (SFA) hyperpolarizing current
    pub ema_firing_rate: f32,    // Exponential moving average firing rate (tau = 500 ms)
    pub total_in_weight: f32,    // Sum of incoming non-tombstone synaptic weights
    pub threshold_offset: f32,   // Additive homeostatic/metabolic threshold offset (mV)
    pub _pad_block1: [u8; 12],
    
    // --- Block 2 (64-127 bytes): Biochemistry and Reference Frames ---
    pub energy_atp: f32,
    pub max_atp: f32,
    pub leak_coeff: f32,
    pub calcium_level: f32,
    
    pub vesicles_pool: f32,
    pub refractory_time_left: f32,
    pub ref_coord_x: f32,
    pub ref_coord_y: f32,
    
    pub x: u16,
    pub y: u16,
    pub z: u16,
    pub dead_ticks: u16,
    
    pub metabolic_wear: u16,
    pub spikes_in_last_window: u8,
    pub predictive_ticks: u8,
    pub last_spike_tick: u32,
    
    pub axonal_delay: u8,
    pub phase_freq: u8,          // Internal phase oscillator stride per tick (must precede astrocyte_id for alignment)
    pub astrocyte_id: u16,       // 3D astrocyte lattice tile index (0..63)
    pub _pad_block2: [u8; 8],
    pub active_branches_mask: u32,

    // --- Blocks 3-4 (128-255 bytes): Expanded Dendritic Array ---
    pub branches: [Compartment; 16],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Synapse {
    pub source_id: u32,
    pub target_id: u32,
    pub weight: f32,
    pub neurotransmitter_buffer: f32,
    pub last_activation_tick: u32,
    pub eligibility_q12: i16,    // Three-factor eligibility trace e_ij in Q3.12 (scale 4096)
    pub synaptic_cache_q11: i16, // Transient E-LTP synaptic cache w_trans in Q4.11 (scale 2048)
    pub energy_budget_q8: u16,   // Synaptic ATP energy budget E_ij in Q8.8 (scale 256, default 512)
    pub ticks_until_delivery: u8,
    pub flags: u8, // Bits 0-3: branch_id, Bit 4: is_inhibitory, Bit 5: is_myelinated, Bit 6: is_photoreceptor
}

impl Default for Synapse {
    fn default() -> Self {
        Self {
            source_id: 0,
            target_id: 0,
            weight: 0.0,
            neurotransmitter_buffer: 0.0,
            last_activation_tick: 0,
            eligibility_q12: 0,
            synaptic_cache_q11: 0,
            energy_budget_q8: crate::engine::constants::DEFAULT_ENERGY_BUDGET_Q8,
            ticks_until_delivery: 0,
            flags: 0,
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Environment {
    pub global_oxygen_level: f32,
    pub global_glucose_level: f32,
    pub dopamine_multiplier: f32,
    pub toxin_levels: f32,
    pub light_level: f32,
    pub stdp_learning_rate: f32,
    pub wakefulness_multiplier: f32,
    pub thermal_noise_scale: f32,
}

#[link(name = "neuron_kernels", kind = "static")]
extern "C" {
    pub fn launch_tick_neurons(
        neurons: *mut BaseNeuron, 
        count: c_int,
        synapses: *mut Synapse,
        syn_count: c_int,
        env: Environment,
        current_tick: u32
    );
    
    pub fn launch_astrocyte_service(
        neurons: *mut BaseNeuron, 
        count: c_int,
        synapses: *mut Synapse,
        syn_count: c_int,
        env: Environment
    );

    pub fn launch_microglia_service(
        neurons: *mut BaseNeuron, 
        count: c_int,
        synapses: *mut Synapse,
        syn_count: c_int,
        current_tick: u32
    );
    
    // CPU Fallback multi-threading bindings
    pub fn tick_neuron_prepare_cpu(neuron: *mut BaseNeuron, env: Environment, current_tick: u32);
    pub fn tick_neuron_spike_cpu(neuron: *mut BaseNeuron, env: Environment, current_tick: u32);
    pub fn tick_synapse_cpu(synapse: *mut Synapse, neurons: *mut BaseNeuron, env: Environment, current_tick: u32);
    
    // CPU Fallback Batch bindings (for Rayon chunking)
    pub fn tick_neuron_prepare_cpu_batch(neurons: *mut BaseNeuron, count: libc::c_int, env: Environment, current_tick: u32);
    pub fn tick_neuron_spike_cpu_batch(neurons: *mut BaseNeuron, count: libc::c_int, env: Environment, current_tick: u32);
    pub fn tick_synapses_cpu_batch(synapses: *mut Synapse, count: libc::c_int, neurons: *mut BaseNeuron, env: Environment, current_tick: u32);
    pub fn tick_synapses_cpu_batch_indexed(
        synapses: *mut Synapse,
        count: libc::c_int,
        neurons: *mut BaseNeuron,
        neuron_activity_flags: *const u8,
        env: Environment,
        current_tick: u32,
    );
    pub fn tick_synapses_cpu_subset(
        synapses: *mut Synapse,
        active_ids: *const u32,
        active_count: libc::c_int,
        neurons: *mut BaseNeuron,
        env: Environment,
        current_tick: u32,
    );

    pub fn init_neuron(neuron: *mut BaseNeuron, id: u32, type_: NeuronType, seed: u32);
    pub fn synchronize_device();
    pub fn cleanup_gpu_resources(ptr: *mut std::ffi::c_void);
    pub fn debug_get_minicolumn_winner(column_id: u16, minicolumn_id: u8, out_v: *mut f32, out_id: *mut u32);
}

#[cfg(test)]
mod ffi_tests {
    use super::*;

    /// Verifies exact FFI struct sizes, alignment, field offsets, and Default invariants shared with CUDA kernels (specs/14).
    #[test]
    fn test_memory_alignment() {
        assert_eq!(std::mem::size_of::<Compartment>(), 8, "Compartment must be exactly 8 bytes");
        assert_eq!(std::mem::offset_of!(Compartment, local_inh_trace), 7);
        assert_eq!(std::mem::size_of::<BaseNeuron>(), 256, "BaseNeuron must be exactly 256 bytes");
        assert_eq!(std::mem::align_of::<BaseNeuron>(), 64, "BaseNeuron must be aligned to 64 bytes");
        assert_eq!(std::mem::offset_of!(BaseNeuron, adaptation_w), 36);
        assert_eq!(std::mem::offset_of!(BaseNeuron, ema_firing_rate), 40);
        assert_eq!(std::mem::offset_of!(BaseNeuron, total_in_weight), 44);
        assert_eq!(std::mem::offset_of!(BaseNeuron, threshold_offset), 48);
        assert_eq!(std::mem::offset_of!(BaseNeuron, phase_freq), 113);
        assert_eq!(std::mem::offset_of!(BaseNeuron, astrocyte_id), 114);
        assert_eq!(std::mem::offset_of!(BaseNeuron, active_branches_mask), 124);
        assert_eq!(std::mem::offset_of!(BaseNeuron, branches), 128);
        assert_eq!(std::mem::size_of::<Synapse>(), 28, "Synapse must be exactly 28 bytes");
        assert_eq!(std::mem::offset_of!(Synapse, eligibility_q12), 20);
        assert_eq!(std::mem::offset_of!(Synapse, synaptic_cache_q11), 22);
        assert_eq!(std::mem::offset_of!(Synapse, energy_budget_q8), 24);
        assert_eq!(std::mem::offset_of!(Synapse, ticks_until_delivery), 26);
        assert_eq!(std::mem::offset_of!(Synapse, flags), 27);

        let c = Compartment::default();
        assert_eq!(c.branch_type, crate::engine::constants::BRANCH_TYPE_EMPTY);
        assert_eq!(c.refractory_timer, 0);
        assert_eq!(c.voltage, crate::engine::constants::RESTING_VOLTAGE_PACKED);
        assert_eq!(c.nmda_threshold, crate::engine::constants::NMDA_THRESHOLD_PACKED);
        assert_eq!(c.local_trace, 0);
        assert_eq!(c.local_inh_trace, 0);

        let s = Synapse::default();
        assert_eq!(s.source_id, 0);
        assert_eq!(s.target_id, 0);
        assert_eq!(s.weight, 0.0);
        assert_eq!(s.neurotransmitter_buffer, 0.0);
        assert_eq!(s.last_activation_tick, 0);
        assert_eq!(s.eligibility_q12, 0);
        assert_eq!(s.synaptic_cache_q11, 0);
        assert_eq!(s.energy_budget_q8, crate::engine::constants::DEFAULT_ENERGY_BUDGET_Q8);
        assert_eq!(s.ticks_until_delivery, 0);
        assert_eq!(s.flags, 0);
    }
}

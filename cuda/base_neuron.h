// cuda/base_neuron.h
// C++ / CUDA Definitions for Neuromorphic Single Neuron

#pragma once

#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#ifdef __cplusplus
#include <cstddef>
#endif

// Cross-platform mock macros for CPU execution on macOS
#ifndef USE_CUDA
    #define __global__
    #define __device__
    #define __host__
    #ifdef __cplusplus
    #include <atomic>
    // Thread-safe atomicAdd for CPU testing using C++ std::atomic
    inline void atomicAdd(float* addr, float val) {
        std::atomic<float>* a = reinterpret_cast<std::atomic<float>*>(addr);
        float current = a->load(std::memory_order_relaxed);
        while (!a->compare_exchange_weak(current, current + val, std::memory_order_release, std::memory_order_relaxed));
    }
#else
    #define atomicAdd(addr, val) (*(addr) += (val))
#endif
#endif

extern "C" {

// Physical Constants (From specs/02_neuron_spec.md & 07_network_and_limits.md)
#define MAX_U16_FLOAT 65535.0f
#define MAX_I16_FLOAT 32767.0f // Maximum positive int16_t value for fixed-point Q-format bounds
#define VOLTAGE_SHIFT 100.0f
#define VOLTAGE_SCALE 100.0f
#define PACKED_VOLTAGE_MAX_SHIFTED (MAX_U16_FLOAT / VOLTAGE_SCALE) // Max shifted mV encodable in uint16_t
#define MAX_VESICLES 100.0f

#define NEURON_RESTING_VOLTAGE -70.0f
#define NEURON_THRESHOLD -55.0f
#define ACTION_POTENTIAL_PEAK 40.0f
#define VOLTAGE_MIN_CLAMP -100.0f // Lower voltage saturation clamp (mV)
#define VOLTAGE_MAX_CLAMP 150.0f  // Upper voltage saturation clamp (mV)

// Metabolic parameters (Phase 40 & Phase 2 4-Term ATP Budget)
#define ATP_RECOVERY_RATE 0.75f // Calibrated mitochondrial ATP recovery so >=30 Hz bursts enter K_ATP/AMPK stress
#define ATP_SPIKE_COST 8.0f // Somatic action potential ATP cost (~16% cortical budget at 10 Hz)
#define GLUCOSE_CONVERSION_RATE 0.2f
#define MIN_GLUCOSE_LEVEL 0.1f
#define GLUCOSE_CONVERT_ATP_RATIO 0.5f
#define MIN_ATP_RATIO 0.01f
#define MIN_OXYGEN_LEVEL 0.3f
#define DEFAULT_MAX_ATP 100.0f // Mean initial ATP capacity (Spec 11)
#define ATP_RECOVERY_HALF_SCALE 0.5f // Asymptotic recovery denominator fraction of max_atp
#define HYPOXIA_PENALTY_BASE 0.5f // Baseline oxygen cutoff for hypoxic ATP drain
#define ATP_WEIGHT_MAINT_COEFF 0.004f // Per-tick ATP maintenance drain per unit incoming synaptic weight
#define ATP_TX_COST_COEFF 0.6f // Postsynaptic ATP cost per unit effective synaptic signal delivered
#define ATP_LLTP_COST_COEFF 2.0f // Protein-synthesis ATP cost per unit |w_trans| flushed on L-LTP consolidation
#define ATP_FLOOR_CLAMP 0.0f // Non-negative lower floor for atomic synaptic ATP deductions
#define GRACE_PERIOD_DRAIN_DIVISOR 5.0f // Startup grace-period passive ATP drain divisor
#define METABOLIC_SHUTDOWN_ENTER_ATP 15.0f // ATP floor entering metabolic shutdown hysteresis
#define METABOLIC_SHUTDOWN_EXIT_ATP 40.0f // ATP recovery ceiling exiting metabolic shutdown
#define MAX_U8_SATURATING 255 // Saturation cap for uint8_t spike counters

// Refractory and Recovery
#define ABSOLUTE_REFRACTORY_PERIOD 2.0f
#define VOLTAGE_DECAY_RATE 0.1f // Membrane leak
#define MIN_LEAK_COEFF 0.1f // Minimum per-neuron leak multiplier floor
#define MAX_SOMATIC_LEAK_RATE 0.5f // Upper cap on per-tick subthreshold leak
#define BASELINE_LEAK_RATE 0.015f // Basal Na+/K+ somatic maintenance ATP drain per tick
#define CALCIUM_SPIKE_GAIN 5.0f
#define FATAL_CALCIUM_LEVEL 1000.0f
#define MAX_SYNAPSE_WEIGHT 50.0f

#define DEATH_NONE 0
#define DEATH_ATP_LOW 1
#define DEATH_CALCIUM_HIGH 2
#define DEATH_GLUCOSE_STARVATION 3
#define STATE_METABOLIC_SHUTDOWN 4
#define DEATH_LESION 5 // Permanent cortical lesion (immune to Phoenix metabolic recovery)
#define RESURRECTION_TICK_DELAY 1000
#define NETWORK_GRACE_PERIOD_TICKS 5000

// Dendritic Tree Physics (Phase 33/34)
#define BRANCH_LEAK_COEFF 0.9f
// MMN v1.1: NMDA logical AND gate multiplier. Applied when a branch exceeds its nmda_threshold.
#define NMDA_SPIKE_GAIN 5.0f
#define TRUNK_MULTIPLIER 2.0f
#define TRUNK_ATP_COST 5.0f
#define TUFT_MULTIPLIER 0.5f
#define PREDICTIVE_VOLTAGE_BOOST 15.0f
#define PREDICTIVE_STATE_TICKS 20 // Duration of distal predictive state (ms)
#define PREDICTIVE_THRESHOLD_MARGIN 1.0f // Safety margin below dynamic_threshold for boost
#define PROXIMAL_BRANCH_MAX_ID 3 // Branches 0..3 are proximal feedforward inputs
#define DISTAL_BRANCH_MAX_ID 11 // Branches 4..11 are distal basal; 12..15 are apical trunk/tuft
#define BRANCH_TYPE_EMPTY 0 // Unallocated dendritic compartment slot
#define BRANCH_TYPE_BASAL 1 // Proximal or distal basal compartment
#define BRANCH_TYPE_TRUNK 2 // Primary apical trunk compartment
#define BRANCH_TYPE_TUFT 3 // Apical tuft contextual compartment
#define DEFAULT_NMDA_THRESHOLD -50.0f // Default dendritic NMDA threshold (20 mV above rest)
#define COMPARTMENT_TRACE_BIT_SHIFT 16u // Bit offset of local_trace inside 32-bit word at nmda_threshold
#define COMPARTMENT_INH_TRACE_BIT_SHIFT 24u // Bit offset of local_inh_trace inside 32-bit word at nmda_threshold
#define COMPARTMENT_TRACE_BYTE_MASK 0xFFu // Byte mask for local_trace in 32-bit CAS update

// Metabolic & Homeostatic Constants
#define METABOLIC_FLOOR 0.6f
#define EMERGENCY_ATP_SILENCE 20.0f
#define STDP_LEARNING_RATE 3.3f // Calibrated STDP gain so 1x natural LTP clears Q4.11 cache threshold cleanly
#define VESICLES_PER_SPIKE 1.0f
#define AGING_WEAR_INC 0.0005f // B12: Spike-driven fatigue increment (~2k spikes to sleep threshold)
#define RECEPTOR_SCALE_CONSTANT 40.0f

// Additional Homeostatic Constants
#define HOMEOSTATIC_SPIKE_HIGH 20
#define HOMEOSTATIC_SPIKE_LOW 2
#define HOMEOSTATIC_PENALTY 0.5f
#define HOMEOSTATIC_RECOVERY 0.1f

#define LOW_ATP_LEAK_MULTIPLIER 1.1f
#define ATP_STRESS_THRESHOLD 35.0f // ATP threshold below which K_ATP brake & AMPK stress activate
#define KATP_REVERSAL_MV -80.0f // Potassium reversal potential E_K (mV) for K_ATP hyperpolarizing brake
#define KATP_G_MAX 0.4f // Peak dimensionless K_ATP conductance step (< 1.0 prevents Euler overshoot past E_K)
#define SFA_DECAY 0.9950125f // exp(-1/200) per-tick decay for 200 ms spike-frequency adaptation time constant
#define SFA_SPIKE_JUMP 1.0f // Adaptation current increment (adaptation_w) added on each somatic spike
#define SFA_VOLTAGE_COUPLING 0.1f // Dimensionless somatic step coupling applying -adaptation_w
#define NREM_SLEEP_WAKEFULNESS_THRESHOLD 0.0f // wakefulness_multiplier < 0 signals biophysical NREM sleep
#define NREM_SLEEP_WAKEFULNESS -1.0f // Environment::wakefulness_multiplier sentinel activating NREM sleep
#define NREM_ATP_RECOVERY_MULT 1.5f // Enhanced mitochondrial ATP replenishment rate during NREM sleep
#define NREM_SFA_DECAY 0.9975f // exp(-1/400) slow-oscillation SFA decay during NREM sleep (Tonielli 2026)
#define NREM_SFA_SPIKE_JUMP 12.0f // Elevated SFA jump inducing delta up/down states during NREM sleep
#define NREM_INH_GAIN_SCALE 0.25f // Reduced local GABA inhibition gain during NREM slow-oscillation up-states
#define NREM_SLEEP_LTD_MULT 4.0f // Depression-biased acausal STDP multiplier during NREM sleep replay
#define EMA_RATE_DECAY 0.998002f // exp(-1/500) per-tick decay for 500 ms EMA firing rate (tau = 500 ms)
#define SECONDS_TO_MS_F 1000.0f // Milliseconds per second converting per-tick spike indicator to Hz
// MMN v1.1: Hunger sensitivity. Controls how much the activation threshold increases when ATP is low.
#define ATP_HUNGER_BETA 0.5f
#define ATP_HUNGER_MAX_OFFSET 50.0f // B11: Max additive threshold rise scale under low ATP
#define ATP_HUNGER_MAX_RISE (ATP_HUNGER_MAX_OFFSET * ATP_HUNGER_BETA) // Max hunger threshold shift (+25 mV at 0% ATP)
#define EMERGENCY_ATP_THRESHOLD 0.01f
#define EMERGENCY_SILENCE_THRESHOLD 0.0f // Achievable mV, but high (sleep)
#define CALCIUM_RECOVERY_RATE 1.0f
#define VOLTAGE_DRIFT_RATE 0.4f

// Photoreceptor specific
#define PHOTO_HYPERPOLARIZED -65.0f
#define PHOTO_DARK_CURRENT -40.0f
#define PHOTO_VOLTAGE_SPAN (PHOTO_DARK_CURRENT - PHOTO_HYPERPOLARIZED) // Photoreceptor light-to-dark depolarization span (mV)
#define PHOTO_ACTIVATION_SPEED 0.2f
#define PHOTO_CONSTANT_LEAK_THRESHOLD -41.0f

// Specialized Cells
#define PACEMAKER_DEPOLARIZATION 3.5f
#define NOCICEPTOR_SENSITIZATION -2.0f
#define NOCICEPTOR_MIN_THRESHOLD -60.0f

// Synaptic Dynamics
#define BRANCH_REFRACTORY_TICKS 3
#define BASAL_SOMA_GAIN 0.1f
#define TRUNK_PASSIVE_COST_MULTIPLIER 0.1f
#define PASSIVE_LEAK_PERCENT 0.05f
#define MAX_METABOLIC_WEAR 0.98f
#define HYPERPOLARIZATION_OFFSET 10.0f
#define RELATIVE_REFRACTORY_MULTIPLIER 1.5f

// STDP (Spike-Timing-Dependent Plasticity) Parameters (Phase 45)
#define STDP_TAU_PLUS 20.0f
#define STDP_TAU_MINUS 20.0f
#define STDP_A_PLUS 0.005f
#define STDP_A_MINUS 0.0105f // Calibrated LTD amplitude so sub-NMDA acausal depression clears Q4.11 cache threshold
#define STDP_LTD_TO_LTP_RATIO (STDP_A_MINUS / STDP_A_PLUS) // Ratio scaling LTD eligibility relative to LTP unit eligibility
#define STDP_DECAY 0.99f
#define STDP_TRACE_DECAY 0.9512294f // B8: exp(-1/20) matching STDP_TAU_PLUS = 20 ms
#define BRANCH_TRACE_DECAY 0.92f // B5: Per-tick dendritic local_trace decay (~12 ms window, specs/14)
#define BRANCH_INH_TRACE_DECAY 0.85f // Per-tick decay of branch-local GABA inhibition trace (Mikulasch 2022)
#define BRANCH_GABA_GAMMA_INH 1.0f // Branch-local GABA suppression gain on excitatory STDP (Mikulasch 2022)
#define ISTDP_TARGET_RATE_HZ 10.0f // Homeostatic target firing rate f* (Hz) for Vogels/Massey inhibitory STDP
#define ISTDP_LEARNING_RATE 0.02f // Baseline learning rate for homeostatic inhibitory STDP weight adaptation
#define ISTDP_MAX_RATE_ERROR 5.0f // Upper clamp on normalized rate error preventing burst iSTDP jumps
#define LOCAL_TRACE_MAX 255 // Max quantized dendritic STDP trace (NMDA spike)
#define LOCAL_TRACE_MAX_F 255.0f // Float divisor for normalizing dendritic local_trace
#define SUB_NMDA_TRACE_MAX 128.0f // Cap for sub-NMDA EPSP/depolarization traces
#define SUB_NMDA_DEPOL_SPAN 20.0f // Depolarization window (mV) mapped to 0..128 trace
#define SUB_NMDA_TRACE_PER_MV (SUB_NMDA_TRACE_MAX / SUB_NMDA_DEPOL_SPAN) // Trace units per mV above branch rest
#define EPSP_TRACE_MIN 16.0f // Minimum local_trace floor recorded on EPSP delivery
#define EPSP_TRACE_SCALE 11.0f // Voltage-to-trace scale mapping sub-NMDA EPSPs (~12 mV) to 128 trace ceiling
#define MAX_PERISOMATIC_SHUNT_MV 30.0f // Cap on perisomatic GABA_A shunting step (mV)
#define STDP_BASE_LTP_GAIN (STDP_LEARNING_RATE * STDP_A_PLUS) // Baseline LTP scaling factor before env/dopamine modulation
#define STDP_BASE_LTD_GAIN (STDP_LEARNING_RATE * STDP_A_MINUS) // Baseline LTD scaling factor before env/dopamine modulation
#define MIN_SYNAPSE_WEIGHT 0.01f

#define CONSTANT_PHOTORECEPTOR_LEAK 2.0f
#define PHOTO_DELIVERY_BUFFER_MULT 1.5f // Photoreceptor cleft threshold scheduling axonal delivery
#define PHOTO_DELIVERY_BUFFER_LIMIT (CONSTANT_PHOTORECEPTOR_LEAK * PHOTO_DELIVERY_BUFFER_MULT) // Max cleft buffer before re-scheduling photoreceptor delivery
#define MIN_SYNAPTIC_DELIVERY_ATP 5.0f // Minimum target ATP required to bind neurotransmitters
#define BULK_NEUROTRANSMITTER_RELEASE 25.0f
#define LTP_TIME_WINDOW 20
#define LTD_TIME_WINDOW 10
#define LTD_PENALTY_MULTIPLIER 0.5f
#define STDP_PUNISH_LTP_BASE 2.0f // Base multiplier for anti-Hebbian causal depression
#define STDP_PUNISH_LTP_WEIGHT_GAIN 2.0f // Weight-proportional gain for anti-Hebbian causal depression
#define STDP_LTD_HIGH_WEIGHT_RATIO 0.9f // Fraction of MAX_SYNAPSE_WEIGHT above which LTD damps
#define STDP_LTD_DAMP_THRESHOLD (MAX_SYNAPSE_WEIGHT * STDP_LTD_HIGH_WEIGHT_RATIO) // Weight threshold above which LTD is damped
#define STDP_LTD_HIGH_WEIGHT_DAMP 0.2f // Damping factor on LTD near upper weight bound
#define STDP_PUNISH_LTD_SCALE 0.1f // Scale limiting anti-Hebbian acausal potentiation
#define SYNAPSE_TOMBSTONE_WEIGHT -1.0f // Sentinel weight marking a pruned/deleted synapse

#define SYNAPSE_SCALING_HIGH 25
#define SYNAPSE_SCALING_LOW 1
#define SYNAPSE_PENALTY 0.001f  // B15: Gentle homeostatic downscaling so drift never swamps STDP
#define SYNAPSE_RECOVERY 0.0001f // B15: Gentle homeostatic potentiation on quiet targets
#define SYNAPSE_RECOVERY_MAX_WEIGHT 5.0f
#define SYNAPSE_RELIABILITY_THRESHOLD 0.5f
#define SYNAPSE_RELIABILITY_PENALTY 0.8f

// Background Services Constants
#define ASTROCYTE_CLEAN_THRESHOLD 50.0f
#define ASTROCYTE_CLEAN_AMOUNT 10.0f
#define MIN_SYNAPSES_PER_NEURON 3
#define PRUNING_THRESHOLD 0.25f
#define PRUNING_MIN_INACTIVE_TICKS 100 // Silence ticks required before weak synapse pruning
#define PRUNING_INACTIVITY_SATURATION_TICKS 1000.0f // Silence ticks at which pruning probability saturates
#define SPIKE_WINDOW_RESET_TICKS 1000 // Periodic fallback reset interval for spikes_in_last_window

// Phase Resonance & PRNG Constants
#define THERMAL_NOISE_MAGIC_A 747796405u
#define THERMAL_NOISE_MAGIC_B 2891336453u
#define THERMAL_NOISE_MAGIC_C 277803737u
#define THERMAL_NOISE_SCALE 2.5f
#define PRNG_UNIT_MOD 10000 // Modulus for integer-to-unit PRNG normalization
#define PRNG_UNIT_MOD_F 10000.0f // Float divisor matching PRNG_UNIT_MOD
#define XORSHIFT_SHIFT_A 13 // First Xorshift left-shift bit count
#define XORSHIFT_SHIFT_B 17 // Second Xorshift right-shift bit count
#define XORSHIFT_SHIFT_C 5 // Third Xorshift left-shift bit count
#define GAUSSIAN_EPSILON 0.00001f // Lower clamp preventing log(0) in Box-Muller
#define MATH_PI 3.14159265 // Pi constant for Box-Muller cosine phase
#define PCG_TOP_SHIFT 28u // High-4-bit selector for PCG variable shift
#define PCG_BASE_SHIFT 4u // Minimum right-shift offset in PCG-RXS-M-XS
#define PCG_XSH_SHIFT 22u // Final avalanche XOR-shift in PCG-RXS-M-XS
#define PHASE_CYCLE_PERIOD 256 // 8-bit circular internal phase oscillator period
#define PHASE_HALF_PERIOD 128 // Half-period (anti-phase distance) on [0, 255]
#define PHASE_HALF_PERIOD_F 128.0f // Float divisor normalizing phase_diff to [0, 1]

// Flags
#define FLAG_IS_INHIBITED (1 << 0)
#define FLAG_IS_PREDICTIVE (1 << 1)
#define SYNAPSE_BRANCH_MASK 0x0F // Low 4 bits of Synapse::flags store target branch_id (0..15)
#define SYNAPSE_FLAG_INHIBITORY 0x10 // Synapse::flags bit 4: inhibitory GABAergic synapse
#define SYNAPSE_FLAG_MYELINATED 0x20 // Synapse::flags bit 5: myelinated fast delivery
#define SYNAPSE_FLAG_PHOTORECEPTOR 0x40 // Synapse::flags bit 6: tonic photoreceptor synapse
#define SYNAPSE_FLAG_UNSUPERVISED 0x80 // Synapse::flags bit 7: unsupervised STDP (ignores dopamine gate)

// Phase 2 Fixed-Point, Eligibility, Malkin & Layout Defaults
#define ELIGIBILITY_Q12_SCALE 4096.0f // Q3.12 fixed-point scale for Synapse::eligibility_q12
#define SYNAPTIC_CACHE_Q11_SCALE 2048.0f // Q4.11 fixed-point scale for Synapse::synaptic_cache_q11
#define ENERGY_BUDGET_Q8_SCALE 256.0f // Q8.8 fixed-point scale for Synapse::energy_budget_q8
#define DEFAULT_ENERGY_BUDGET 2.0f // Default per-synapse ATP energy budget E_0 (Malkin et al. 2026)
#define DEFAULT_ENERGY_BUDGET_Q8 512u // Default Q8.8 synaptic energy budget (2.0 * 256)
#define DEFAULT_PHASE_FREQ 1 // Default internal_phase stride per tick
#define ELIGIBILITY_DECAY_250MS 0.996008f // exp(-1/250) per-tick decay for 250 ms three-factor eligibility trace
#define ELIGIBILITY_Q12_MIN_F -8.0f // Minimum Q3.12 representable eligibility trace preventing i16 underflow
#define ELIGIBILITY_Q12_MAX_F (MAX_I16_FLOAT / ELIGIBILITY_Q12_SCALE) // Maximum Q3.12 representable eligibility trace
#define ELIGIBILITY_TAIL_DECAY_TICKS 250u // Tick modulus nudging sub-quantization Q3.12 eligibility tail toward zero
#define CACHE_DECAY 0.999f // Per-tick decay of unconsolidated transient E-LTP synaptic cache (van Rossum 2023)
#define CACHE_CONSOLIDATION_THRESH 0.00095f // Consolidation threshold |w_trans| (>= 2 Q4.11 LSBs) gating L-LTP flush
#define SYNAPTIC_CACHE_Q11_MIN_F -16.0f // Minimum Q4.11 representable synaptic cache preventing i16 underflow
#define SYNAPTIC_CACHE_Q11_MAX_F (MAX_I16_FLOAT / SYNAPTIC_CACHE_Q11_SCALE) // Maximum Q4.11 representable synaptic cache
#define CACHE_TAIL_DECAY_TICKS 1000u // Tick modulus nudging sub-quantization Q4.11 cache tail toward zero
#define AMPK_ATP_GATE_RATIO 0.35f // Minimum ATP/max_atp ratio (> 35%) required by AMPK/mTOR L-LTP consolidation gate
#define MALKIN_BASE_ENERGY DEFAULT_ENERGY_BUDGET // Default energy budget E_0 above which synaptic release is deterministic
#define MALKIN_RELIABILITY_K 1.0f // Quartic odds coefficient k_E in p(E_ij) = b/(1+b) (Malkin 2026 Eq. 13)
#define MALKIN_RELIABILITY_POWER 4.0f // Quartic energy-to-odds exponent in Malkin quantal release law
#define MALKIN_ALPHA_META 0.5f // Metaplasticity stiffness slope protecting high-budget synapses above E_0
#define MALKIN_REALLOC_GAIN 5.0f // Plasticity-driven energy budget reallocation gain m (Malkin 2026 Eq. 29)
#define MALKIN_WEIGHT_EPS 0.1f // Denominator floor epsilon preventing division blow-up in Malkin reallocation
#define MALKIN_POWER_EXP 2.5f // Exponent 5/2 in Malkin energy-budget reallocation law
#define MALKIN_INV_EXP 0.4f // Inverse exponent 2/5 in Malkin energy-budget reallocation law
#define PCG_SYNAPSE_SALT 0x9E3779B9u // Golden-ratio hash salt decorrelating per-synapse stateless PCG32 rolls
#define ENERGY_BUDGET_Q8_MAX_F (MAX_U16_FLOAT / ENERGY_BUDGET_Q8_SCALE) // Upper Q8.8 clamp before u16 pack

// Structural Defaults
#define DEFAULT_VOLTAGE_VAR 2.0f
#define PURKINJE_RESTING -65.0f
#define PURKINJE_THRESHOLD -50.0f
#define NOCICEPTOR_RESTING -70.0f
#define DEFAULT_ATP_VAR 5.0f
#define DEFAULT_LEAK_VAR 0.05f
#define DEFAULT_SIZE_VAR 0.2f
#define DEFAULT_VESICLES_VAR 10.0f
#define DEFAULT_COORD_VAR 20.0f
#define DEFAULT_COORD_CENTER 50.0f
#define MAX_COORD 100.0f
#define COORD_SCALE (MAX_U16_FLOAT / MAX_COORD) // World-to-uint16 coordinate packing scale (matches Rust COORD_SCALE)

// Initialization & Defaults
#define INIT_LEAK_COEFF_MEAN 1.0f
#define INIT_SIZE_MEAN 1.0f

#define PYRAMIDAL_THRESHOLD -52.0f
#define INTERNEURON_RESTING -65.0f
#define INTERNEURON_THRESHOLD -50.0f
#define PACEMAKER_RESTING -60.0f
#define PACEMAKER_THRESHOLD -55.0f
#define PHOTO_THRESHOLD 0.0f
#define NOCICEPTOR_THRESHOLD -45.0f

// Runtime configurations
#define NUM_BRANCHES 16
#define THREADS_PER_BLOCK 256
#define MYELINATED_DELIVERY_TICKS 0
#define UNMYELINATED_DELIVERY_TICKS 2
#define INIT_AXONAL_DELAY_MEAN 2.0f // Mean randomized axonal conduction delay (ticks)
#define INIT_AXONAL_DELAY_STD 1.0f // Std-dev for randomized axonal delay
#define MIN_AXONAL_DELAY 1 // Minimum non-myelinated axonal conduction delay (ticks)
#define RANDOM_MODULO_BASE 100
#define DEBUG_DYING_BREATH_TICK 5001 // One-shot diagnostic tick for post-grace apoptosis log
#define DEBUG_METABOLISM_LOG_TICK 5005 // One-shot diagnostic tick for neuron 0 ATP log

// CUDA WTA Bit-Packing Constants
#define WTA_VOLTAGE_SHIFT 1000.0f // Offset keeping packed float voltages strictly positive
#define WTA_PREDICTIVE_BONUS 1000.0f // Tie-break priority bonus for predictive neurons in WTA
#define WTA_PREDICTIVE_THRESHOLD 500.0f // Threshold distinguishing boosted predictive WTA winners
#define WTA_TICK_MASK_MOD 1024 // Wrap modulus for 10-bit WTA tick mask
#define WTA_TICK_MASK 0x3FF // Bitmask extracting 10-bit tick stamp in packed WTA entry
#define WTA_ID_MASK 0x3FFFFF // Bitmask extracting 22-bit winner neuron ID in WTA entry
#define WTA_ID_SHIFT 10 // Bit offset of inverted neuron ID in packed 64-bit WTA word
#define WTA_VOLTAGE_SHIFT_BITS 32 // Bit offset of monotonic voltage bits in packed WTA word
#define MAX_MINICOLUMNS_PER_COL 50 // Stride for minicolumn_winners lookup table
#define MAX_WTA_COLUMNS 1000 // Static upper bound on cortical columns for GPU WTA table (dynamic in Phase 5)
#define MAX_WTA_SLOTS (MAX_WTA_COLUMNS * MAX_MINICOLUMNS_PER_COL) // Total static GPU WTA table entries
#define WTA_INHIBIT_REFRACTORY_TICKS 5.0f // Inhibition cooldown imposed on WTA losers (ms)
#define CUDA_ARCH_SHUFFLE_MIN 300 // Minimum SM compute capability supporting warp shuffles
#define CUDA_ARCH_LDG_MIN 350 // Minimum SM compute capability supporting __ldg read-only cache
#define CUDA_WARP_SIZE 32 // Threads per CUDA warp
#define CUDA_WARP_HALF_SIZE 16 // Initial butterfly shuffle stride (half warp)

// Base C-struct matching the BaseNeuron specification (specs/05_oop_architecture.md).
// Extended with Biology specs (specs/02_neuron_spec.md)

// Data-Oriented OOP equivalent (Phase 5 & 8)
typedef enum {
    TYPE_PYRAMIDAL = 0,
    TYPE_BIPOLAR = 1,
    TYPE_INTERNEURON = 2,
    TYPE_PACEMAKER = 3,
    TYPE_PURKINJE = 4,
    TYPE_PHOTORECEPTOR = 5,
    TYPE_NOCICEPTOR = 6
} NeuronType;

typedef struct {
    uint8_t branch_type;      // 1 byte: 0=Empty, 1=Basal, 2=Trunk, 3=Tuft
    uint8_t refractory_timer; // 1 byte: Cooldown ticks for the branch
    uint16_t voltage;         // 2 bytes: Fixed-point (-100 to +100 mV)
    uint16_t nmda_threshold;  // 2 bytes: Fixed-point
    uint8_t local_trace;      // 1 byte: Dendritic STDP trace
    uint8_t local_inh_trace;  // 1 byte: Branch-local GABA inhibition trace (0..255)
} Compartment;

typedef struct alignas(64) {
    // --- Block 1 (0-63 bytes): Identification and Physics ---
    uint32_t id;
    uint8_t type;             // NeuronType
    uint8_t death_reason;
    uint8_t is_alive;
    uint8_t internal_phase;
    
    uint16_t column_id;
    uint8_t minicolumn_id;
    uint8_t layer_id;
    uint32_t status_flags;
    
    float current_voltage;
    float activation_threshold;
    float resting_voltage;
    float spike_trace;
    float external_input;
    
    float adaptation_w;       // Spike-frequency adaptation (SFA) hyperpolarizing current
    float ema_firing_rate;    // Exponential moving average firing rate (tau = 500 ms)
    float total_in_weight;    // Sum of incoming non-tombstone synaptic weights
    float threshold_offset;   // Additive homeostatic/metabolic threshold offset (mV)
    uint8_t _pad_block1[12];
    
    // --- Block 2 (64-127 bytes): Biochemistry and Reference Frames ---
    float energy_ATP;
    float max_atp;
    float leak_coeff;
    float calcium_level;
    
    float vesicles_pool;
    float refractory_time_left;
    float ref_coord_x;
    float ref_coord_y;
    
    uint16_t x, y, z;
    uint16_t dead_ticks;
    
    uint16_t metabolic_wear;
    uint8_t spikes_in_last_window;
    uint8_t predictive_ticks;
    uint32_t last_spike_tick;
    
    uint8_t axonal_delay;
    uint8_t phase_freq;       // Internal phase oscillator stride per tick (must precede astrocyte_id for alignment)
    uint16_t astrocyte_id;    // 3D astrocyte lattice tile index (0..63)
    uint8_t _pad_block2[8];
    uint32_t active_branches_mask;
    
    // --- Blocks 3-4 (128-255 bytes): Expanded Dendritic Array ---
    Compartment branches[NUM_BRANCHES];
} BaseNeuron;

// B11: Sign-safe additive ATP hunger threshold shared by spike & WTA (specs/14)
static inline __device__ __host__ float compute_dynamic_threshold(const BaseNeuron* n) {
    float safe_max = fmaxf(1.0f, n->max_atp);
    float energy_ratio = fminf(1.0f, fmaxf(MIN_ATP_RATIO, n->energy_ATP / safe_max));
    return n->activation_threshold + n->threshold_offset + ATP_HUNGER_MAX_RISE * (1.0f - energy_ratio);
}

// Environment Singleton Representation
typedef struct {
    float global_oxygen_level;    // 0.0 to 1.0
    float global_glucose_level;   // 0.0 to 1.0 (Phase 26)
    float dopamine_multiplier;    // > 1.0 boosts signal
    float toxin_levels;           
    float light_level;            
    float stdp_learning_rate;
    float wakefulness_multiplier;
    float thermal_noise_scale;                
} Environment;

// Synaptic buffer representation (Packed: 28 bytes)
typedef struct {
    uint32_t source_id;
    uint32_t target_id;
    float weight;
    float neurotransmitter_buffer;
    uint32_t last_activation_tick;
    int16_t eligibility_q12;  // Three-factor eligibility trace e_ij in Q3.12 (scale 4096)
    int16_t synaptic_cache_q11; // Transient E-LTP synaptic cache w_trans in Q4.11 (scale 2048)
    uint16_t energy_budget_q8; // Synaptic ATP energy budget E_ij in Q8.8 (scale 256, default 512)
    uint8_t ticks_until_delivery;
    uint8_t flags; // Bits 0-3: branch_id, Bit 4: is_inhibitory, Bit 5: is_myelinated, Bit 6: is_photoreceptor, Bit 7: is_unsupervised
} Synapse;

#ifdef __cplusplus
static_assert(sizeof(Compartment) == 8, "Compartment must be exactly 8 bytes");
static_assert(offsetof(Compartment, local_inh_trace) == 7, "Compartment::local_inh_trace must be at offset 7");
static_assert(sizeof(BaseNeuron) == 256, "BaseNeuron must be exactly 256 bytes");
static_assert(alignof(BaseNeuron) == 64, "BaseNeuron must be aligned to 64 bytes");
static_assert(offsetof(BaseNeuron, adaptation_w) == 36, "BaseNeuron::adaptation_w must be at offset 36");
static_assert(offsetof(BaseNeuron, ema_firing_rate) == 40, "BaseNeuron::ema_firing_rate must be at offset 40");
static_assert(offsetof(BaseNeuron, total_in_weight) == 44, "BaseNeuron::total_in_weight must be at offset 44");
static_assert(offsetof(BaseNeuron, threshold_offset) == 48, "BaseNeuron::threshold_offset must be at offset 48");
static_assert(offsetof(BaseNeuron, phase_freq) == 113, "BaseNeuron::phase_freq must be at offset 113");
static_assert(offsetof(BaseNeuron, astrocyte_id) == 114, "BaseNeuron::astrocyte_id must be at offset 114");
static_assert(offsetof(BaseNeuron, active_branches_mask) == 124, "BaseNeuron::active_branches_mask must be at offset 124");
static_assert(offsetof(BaseNeuron, branches) == 128, "BaseNeuron::branches must be at offset 128");
static_assert(sizeof(Synapse) == 28, "Synapse must be exactly 28 bytes");
static_assert(offsetof(Synapse, eligibility_q12) == 20, "Synapse::eligibility_q12 must be at offset 20");
static_assert(offsetof(Synapse, synaptic_cache_q11) == 22, "Synapse::synaptic_cache_q11 must be at offset 22");
static_assert(offsetof(Synapse, energy_budget_q8) == 24, "Synapse::energy_budget_q8 must be at offset 24");
static_assert(offsetof(Synapse, ticks_until_delivery) == 26, "Synapse::ticks_until_delivery must be at offset 26");
static_assert(offsetof(Synapse, flags) == 27, "Synapse::flags must be at offset 27");
#endif

// Orchestrator Function declarations
void launch_tick_neurons(BaseNeuron* neurons, int count, Synapse* synapses, int syn_count, Environment env, uint32_t current_tick);
void launch_astrocyte_service(BaseNeuron* neurons, int count, Synapse* synapses, int syn_count, Environment env);
void launch_microglia_service(BaseNeuron* neurons, int count, Synapse* synapses, int syn_count, uint32_t current_tick);
void init_neuron(BaseNeuron* neuron, uint32_t id, NeuronType type, uint32_t seed);
#ifndef USE_CUDA
void tick_synapses_cpu_batch_indexed(Synapse* synapses, int count, BaseNeuron* neurons, const uint8_t* neuron_activity_flags, Environment env, uint32_t current_tick);
void tick_synapses_cpu_subset(Synapse* synapses, const uint32_t* active_ids, int active_count, BaseNeuron* neurons, Environment env, uint32_t current_tick);
#endif

} // extern "C"

#ifdef __cplusplus
extern "C" {
#endif

void cleanup_gpu_resources(void* ptr);
void synchronize_device();

#ifdef __cplusplus
}
#endif
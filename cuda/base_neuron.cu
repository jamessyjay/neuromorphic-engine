// cuda/base_neuron.cu

#include "base_neuron.h"
#include <vector>
#include <cmath>
#include <cstdint>
#include <stdio.h>

#ifdef USE_CUDA
#include <curand_kernel.h>
#endif

// Simple PRNG for Mock CPU (Xorshift32: Marsaglia 13/17/5 shift triad)
static float get_random_float_01(uint32_t* seed) {
    *seed ^= *seed << XORSHIFT_SHIFT_A;
    *seed ^= *seed >> XORSHIFT_SHIFT_B;
    *seed ^= *seed << XORSHIFT_SHIFT_C;
    return (float)(*seed % PRNG_UNIT_MOD) / PRNG_UNIT_MOD_F;
}

// Gaussian Random Generation
static __device__ __host__ float get_gaussian(uint32_t* seed, float mu, float sigma) {
#ifdef USE_CUDA
    // On GPU: Use NVIDIA's native high-performance RNG
    curandState_t state;
    curand_init(*seed, 0, 0, &state);
    return mu + sigma * curand_normal(&state);
#else
    // On CPU: Box-Muller transform mapping two uniform samples into a normal variate
    float u1 = get_random_float_01(seed);
    float u2 = get_random_float_01(seed);
    if (u1 < GAUSSIAN_EPSILON) u1 = GAUSSIAN_EPSILON;
    float z = (float)sqrt(-2.0 * log(u1)) * (float)cos(2.0 * MATH_PI * u2);
    return mu + sigma * z;
#endif
}

// --- HELPER MACROS FOR FIXED-POINT ---
static inline __device__ __host__ uint16_t pack_voltage(float v) {
    float shifted = v + VOLTAGE_SHIFT;
    if (shifted < 0.0f) shifted = 0.0f;
    if (shifted > PACKED_VOLTAGE_MAX_SHIFTED) shifted = PACKED_VOLTAGE_MAX_SHIFTED;
    return (uint16_t)(shifted * VOLTAGE_SCALE + 0.5f);
}


static inline __device__ __host__ float unpack_voltage(uint16_t v) {
    return ((float)v / VOLTAGE_SCALE) - VOLTAGE_SHIFT;
}

#ifdef USE_CUDA
__device__ float atomic_add_packed_voltage(uint16_t* address, float voltage_impact) {
    uint16_t assumed, old = *address;
    float actual_delta = 0.0f;
    do {
        assumed = old;
        float old_v = unpack_voltage(assumed);
        float new_v = fmaxf(VOLTAGE_MIN_CLAMP, fminf(old_v + voltage_impact, VOLTAGE_MAX_CLAMP)); // Saturation limit (Spec 2.2)
        uint16_t new_val = pack_voltage(new_v);
        actual_delta = unpack_voltage(new_val) - old_v;
        old = atomicCAS(address, assumed, new_val);
    } while (assumed != old);
    return actual_delta;
}

// Lock-free CAS max for branch local_trace on excitatory delivery
__device__ inline void atomic_max_local_trace(Compartment* b, uint8_t new_trace) {
    if (b->local_trace >= new_trace) return;
    // nmda_threshold (2B) + local_trace (1B) + local_inh_trace (1B) form a 4-byte aligned word at offset 4
    unsigned int* word_addr = (unsigned int*)&b->nmda_threshold;
    unsigned int assumed, old = *word_addr;
    do {
        assumed = old;
        uint8_t cur = (uint8_t)((assumed >> COMPARTMENT_TRACE_BIT_SHIFT) & COMPARTMENT_TRACE_BYTE_MASK);
        if (cur >= new_trace) break;
        // Clear byte 2 (local_trace) in the 32-bit word and insert new_trace for lock-free atomicCAS
        unsigned int updated = (assumed & ~(COMPARTMENT_TRACE_BYTE_MASK << COMPARTMENT_TRACE_BIT_SHIFT)) | ((unsigned int)new_trace << COMPARTMENT_TRACE_BIT_SHIFT);
        old = atomicCAS(word_addr, assumed, updated);
    } while (assumed != old);
}

// Lock-free CAS max for branch local_inh_trace on inhibitory delivery
__device__ inline void atomic_max_local_inh_trace(Compartment* b, uint8_t new_trace) {
    if (b->local_inh_trace >= new_trace) return;
    // nmda_threshold (2B) + local_trace (1B) + local_inh_trace (1B) form a 4-byte aligned word at offset 4
    unsigned int* word_addr = (unsigned int*)&b->nmda_threshold;
    unsigned int assumed, old = *word_addr;
    do {
        assumed = old;
        uint8_t cur = (uint8_t)((assumed >> COMPARTMENT_INH_TRACE_BIT_SHIFT) & COMPARTMENT_TRACE_BYTE_MASK);
        if (cur >= new_trace) break;
        unsigned int updated = (assumed & ~(COMPARTMENT_TRACE_BYTE_MASK << COMPARTMENT_INH_TRACE_BIT_SHIFT)) | ((unsigned int)new_trace << COMPARTMENT_INH_TRACE_BIT_SHIFT);
        old = atomicCAS(word_addr, assumed, updated);
    } while (assumed != old);
}

// Thread-safe atomic ATP subtraction clamped at floor_val
__device__ inline void atomic_sub_atp_floor(float* addr, float cost, float floor_val) {
    if (cost <= 0.0f) return;
    int* addr_as_int = (int*)addr;
    int assumed, old = *addr_as_int;
    do {
        assumed = old;
        float cur = __int_as_float(assumed);
        float next = fmaxf(floor_val, cur - cost);
        if (next == cur) break;
        old = atomicCAS(addr_as_int, assumed, __float_as_int(next));
    } while (assumed != old);
}
#else
#include <atomic>
static inline float atomic_add_packed_voltage(uint16_t* address, float voltage_impact) {
    std::atomic<uint16_t>* atomic_addr = reinterpret_cast<std::atomic<uint16_t>*>(address);
    uint16_t old = atomic_addr->load(std::memory_order_relaxed);
    while (true) {
        float old_v = unpack_voltage(old);
        float new_v = old_v + voltage_impact;
        new_v = new_v > VOLTAGE_MAX_CLAMP ? VOLTAGE_MAX_CLAMP : (new_v < VOLTAGE_MIN_CLAMP ? VOLTAGE_MIN_CLAMP : new_v); // Saturation limit (Spec 2.2)
        uint16_t new_val = pack_voltage(new_v);
        if (atomic_addr->compare_exchange_weak(old, new_val, std::memory_order_relaxed)) {
            return unpack_voltage(new_val) - old_v;
        }
    }
}

// Lock-free atomic max for CPU Rayon dendritic local_trace updates
static inline void atomic_max_local_trace(Compartment* b, uint8_t new_trace) {
    std::atomic<uint8_t>* trace_addr = reinterpret_cast<std::atomic<uint8_t>*>(&b->local_trace);
    uint8_t cur = trace_addr->load(std::memory_order_relaxed);
    while (new_trace > cur && !trace_addr->compare_exchange_weak(cur, new_trace, std::memory_order_relaxed)) {}
}

// Lock-free atomic max for CPU Rayon dendritic local_inh_trace updates
static inline void atomic_max_local_inh_trace(Compartment* b, uint8_t new_trace) {
    std::atomic<uint8_t>* trace_addr = reinterpret_cast<std::atomic<uint8_t>*>(&b->local_inh_trace);
    uint8_t cur = trace_addr->load(std::memory_order_relaxed);
    while (new_trace > cur && !trace_addr->compare_exchange_weak(cur, new_trace, std::memory_order_relaxed)) {}
}

// Thread-safe atomic ATP subtraction clamped at floor_val
static inline void atomic_sub_atp_floor(float* addr, float cost, float floor_val) {
    if (cost <= 0.0f) return;
    std::atomic<float>* atomic_addr = reinterpret_cast<std::atomic<float>*>(addr);
    float cur = atomic_addr->load(std::memory_order_relaxed);
    while (true) {
        float next = fmaxf(floor_val, cur - cost);
        if (next == cur) break;
        if (atomic_addr->compare_exchange_weak(cur, next, std::memory_order_release, std::memory_order_relaxed)) {
            break;
        }
    }
}
#endif

// Stateless deterministic PCG32 unit roll in [0.0f, 1.0f) for per-synapse Malkin release probability
static inline __device__ float get_synapse_unit_roll(uint32_t current_tick, uint32_t source_id, uint32_t target_id, int branch_id) {
    uint32_t seed = (current_tick * THERMAL_NOISE_MAGIC_A) ^ (source_id * PCG_SYNAPSE_SALT) ^ target_id ^ (uint32_t)branch_id;
    uint32_t state = seed * THERMAL_NOISE_MAGIC_A + THERMAL_NOISE_MAGIC_B;
    uint32_t word = ((state >> ((state >> PCG_TOP_SHIFT) + PCG_BASE_SHIFT)) ^ state) * THERMAL_NOISE_MAGIC_C;
    uint32_t rand_int = (word >> PCG_XSH_SHIFT) ^ word;
    return (float)(rand_int % PRNG_UNIT_MOD) / PRNG_UNIT_MOD_F;
}


// Fast stateless PRNG (PCG32-RXS-M-XS) for Thermal Noise
static inline __device__ float get_thermal_noise(uint32_t neuron_id, uint32_t current_tick, float noise_scale) {
    uint32_t state = (neuron_id ^ current_tick) * THERMAL_NOISE_MAGIC_A + THERMAL_NOISE_MAGIC_B;
    // PCG-RXS-M-XS output permutation: data-dependent right-shift XOR + odd multiplier for bit mixing
    uint32_t word = ((state >> ((state >> PCG_TOP_SHIFT) + PCG_BASE_SHIFT)) ^ state) * THERMAL_NOISE_MAGIC_C;
    // Avalanche XOR-shift mixing high bits into low bits before unit-interval scaling
    uint32_t rand_int = (word >> PCG_XSH_SHIFT) ^ word;
    // Exact zero-mean uniform noise in [-0.5, +0.5) * THERMAL_NOISE_SCALE * noise_scale
    float normalized = ((float)(rand_int % PRNG_UNIT_MOD) + 0.5f) / PRNG_UNIT_MOD_F;
    return (normalized - 0.5f) * THERMAL_NOISE_SCALE * noise_scale;
}

// Atomic function: Apoptosis / Death Handler
static inline __device__ void die_gracefully(BaseNeuron* n, uint8_t reason, uint32_t current_tick) {
    if (current_tick < NETWORK_GRACE_PERIOD_TICKS) return;
    
    // Phase 18 Fix: The Dying Breath
    if (current_tick == DEBUG_DYING_BREATH_TICK && n->is_alive) {
        printf("[Dying Breath] Tick %d | Neuron %d | Reason: %d | ATP: %.2f | Calcium: %.2f | V: %.2f\n", 
               DEBUG_DYING_BREATH_TICK, n->id, reason, n->energy_ATP, n->calcium_level, n->current_voltage);
    }

    n->is_alive = 0;
    n->death_reason = reason;
    n->current_voltage = 0.0f;
    n->energy_ATP = 0.0f;
    n->calcium_level = 0.0f;
    n->refractory_time_left = 0.0f;
    n->metabolic_wear = 0; // 1.0 packed -> 65535, 0.0 -> 0
    n->adaptation_w = 0.0f; // Reset SFA current on apoptosis
    n->ema_firing_rate = 0.0f; // Reset EMA firing rate on apoptosis
}

// Atomic function: metabolism
static inline __device__ void update_metabolism(BaseNeuron* n, Environment env, uint32_t current_tick) {
    if (current_tick == DEBUG_METABOLISM_LOG_TICK && n->id == 0) {
        printf("Neuron 0 ATP: %f, Leak: %f\n", n->energy_ATP, BASELINE_LEAK_RATE);
    }

    if (!n->is_alive) {
        n->dead_ticks += 1;
        if (n->death_reason != DEATH_LESION && n->dead_ticks >= RESURRECTION_TICK_DELAY) {
            // Phoenix Resurrection (metabolic deaths only; structural lesions remain permanent)
            n->is_alive = 1;
            n->calcium_level = 0.0f;
            n->energy_ATP = n->max_atp; // Phoenix Energy Boost (v0.4.7) - Guaranteed full charge
            n->current_voltage = n->resting_voltage;
            n->dead_ticks = 0;
            n->death_reason = DEATH_NONE;
            n->adaptation_w = 0.0f;
            n->ema_firing_rate = 0.0f;
        }
        return;
    }

    bool is_nrem_sleep = (env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD);

    // Advance 8-bit circular oscillator by phase_freq (minimum 1) for phase-resonance gating
    uint8_t phase_stride = (n->phase_freq > 0) ? n->phase_freq : DEFAULT_PHASE_FREQ;
    n->internal_phase = (uint8_t)(((uint32_t)n->internal_phase + (uint32_t)phase_stride) % PHASE_CYCLE_PERIOD);

    // Continuous decay of spike-frequency adaptation (200 ms wake / 400 ms NREM) and EMA firing rate (500 ms, Hz)
    n->adaptation_w *= is_nrem_sleep ? NREM_SFA_DECAY : SFA_DECAY;
    n->ema_firing_rate *= EMA_RATE_DECAY;

    // Phase 40: Recovery (Asymptotic to max_atp)
    float atp_gap = n->max_atp - n->energy_ATP;
    if (atp_gap > 0.0f) {
        // NREM sleep replenishes ATP robustly while wakefulness == 0.0 preserves starvation tests
        float recovery_wake = is_nrem_sleep
            ? (fabsf(env.wakefulness_multiplier) * NREM_ATP_RECOVERY_MULT)
            : env.wakefulness_multiplier;
        n->energy_ATP += (ATP_RECOVERY_RATE * recovery_wake * env.global_oxygen_level) * (atp_gap / (n->max_atp * ATP_RECOVERY_HALF_SCALE));
    }
    
    if (n->energy_ATP > n->max_atp) {
        n->energy_ATP = n->max_atp;
    }

    // Base passive drain + severe hypoxic penalty
    float hypoxia_penalty = 0.0f;
    if (env.global_oxygen_level < MIN_OXYGEN_LEVEL) {
        // As oxygen drops below 0.5, penalty scales up dramatically (up to 0.5 ATP per tick)
        hypoxia_penalty = (HYPOXIA_PENALTY_BASE - env.global_oxygen_level); 
    }
    
    // 4-term ATP power budget (Terms 1 & 2): basal somatic leak + incoming synaptic weight maintenance
    float maint_cost = fmaxf(0.0f, n->total_in_weight) * ATP_WEIGHT_MAINT_COEFF;
    float passive_drain = BASELINE_LEAK_RATE + maint_cost + hypoxia_penalty;
    
    // Phase 14: Metabolic Calibration (Protocol "Evolution")
    if (current_tick < NETWORK_GRACE_PERIOD_TICKS) {
        passive_drain /= GRACE_PERIOD_DRAIN_DIVISOR;
    }
    
    n->energy_ATP -= passive_drain;

    if (n->predictive_ticks > 0) {
        n->predictive_ticks--;
        if (n->predictive_ticks == 0) {
            n->status_flags &= ~FLAG_IS_PREDICTIVE;
        }
    }

    // Glucose processing
    if (env.global_glucose_level > MIN_GLUCOSE_LEVEL && n->energy_ATP < n->max_atp * GLUCOSE_CONVERT_ATP_RATIO) {
        n->energy_ATP += GLUCOSE_CONVERSION_RATE;
    }

    // Death by starvation/hypoxia
    if (n->energy_ATP <= 0.0f) {
        if (env.global_oxygen_level < MIN_OXYGEN_LEVEL) {
            n->energy_ATP = 0.0f;
            die_gracefully(n, DEATH_ATP_LOW, current_tick);
        } else if (env.global_glucose_level < MIN_GLUCOSE_LEVEL) {
            n->energy_ATP = 0.0f;
            die_gracefully(n, DEATH_GLUCOSE_STARVATION, current_tick);
        } else {
            // Comatose state
            n->energy_ATP = 0.0f;
            n->current_voltage = n->resting_voltage;
        }
    }
}

static inline __device__ void update_calcium(BaseNeuron* n, uint32_t current_tick) {
    if (n->calcium_level > 0.0f) {
        n->calcium_level -= CALCIUM_RECOVERY_RATE; // Slower recovery
        if (n->calcium_level < 0.0f) n->calcium_level = 0.0f;
    }
    if (n->calcium_level >= FATAL_CALCIUM_LEVEL) die_gracefully(n, DEATH_CALCIUM_HIGH, current_tick);
}

static inline __device__ void evaluate_branches(BaseNeuron* n, bool is_nrem_sleep) {
    #pragma unroll
    for (int i = 0; i < NUM_BRANCHES; i++) {
        if (!(n->active_branches_mask & (1 << i))) continue;
        
        Compartment* b = &n->branches[i];
        if (b->branch_type == BRANCH_TYPE_EMPTY) continue;

        b->local_trace = (uint8_t)((float)b->local_trace * BRANCH_TRACE_DECAY);
        b->local_inh_trace = (uint8_t)((float)b->local_inh_trace * BRANCH_INH_TRACE_DECAY); // Decay branch GABA trace before cooldown

        // Refractory period for branch
        if (b->refractory_timer > 0) {
            b->refractory_timer--;
            b->voltage = pack_voltage(VOLTAGE_MIN_CLAMP);
            continue;
        }

        float v = unpack_voltage(b->voltage);
        float threshold = unpack_voltage(b->nmda_threshold);

        // Branch Signal Decay (Phase 33/34)
        // Decay towards resting voltage (-70mV approx), not 0.
        v = NEURON_RESTING_VOLTAGE + (v - NEURON_RESTING_VOLTAGE) * BRANCH_LEAK_COEFF;

        // NREM Sleep Apical Isolation (Tonielli et al. 2026): gate apical branches (12..15) off from soma
        if (is_nrem_sleep && i > DISTAL_BRANCH_MAX_ID) {
            b->voltage = pack_voltage(v);
            continue;
        }
        
        // Passive Leak Gap (Small percentage leak every tick)
        // Only leak the DEPOLARIZATION above resting potential
        float passive_leak = fmaxf(0.0f, v - NEURON_RESTING_VOLTAGE) * PASSIVE_LEAK_PERCENT;
        n->current_voltage += passive_leak;
        v -= passive_leak;
        
        // NMDA Spike Logic (Non-linear Summation)
        float soma_impact = 0.0f;
        if (v > threshold) {
            b->local_trace = LOCAL_TRACE_MAX;
            
            if (i <= PROXIMAL_BRANCH_MAX_ID) {
                // Proximal Branch (Branches 0-3): Massive feedforward depolarization (can trigger spike)
                soma_impact = fminf(VOLTAGE_MAX_CLAMP, fmaxf(0.0f, v - n->resting_voltage) * NMDA_SPIKE_GAIN);
                n->current_voltage += soma_impact;
            } else {
                // Basal/Apical Branch (Branches 4-15): Contextual prediction! No massive somatic spike.
                // Instead, enter Predictive State for 20 ticks.
                n->predictive_ticks = PREDICTIVE_STATE_TICKS;
                n->status_flags |= FLAG_IS_PREDICTIVE; // FLAG_IS_PREDICTIVE

            }
            
            v = VOLTAGE_MIN_CLAMP; // Reset branch after spike
            b->refractory_timer = BRANCH_REFRACTORY_TICKS; // Block for N ticks
        } else {
            // Passive transfer based on type
            // Only transfer depolarization above resting (-70mV)
            float v_above_rest = fmaxf(0.0f, v - NEURON_RESTING_VOLTAGE);
            // B5: Sub-NMDA depolarization trace (0..128) enabling natural STDP without NMDA spikes
            uint8_t depol_trace = (uint8_t)fminf(SUB_NMDA_TRACE_MAX, v_above_rest * SUB_NMDA_TRACE_PER_MV);
            if (depol_trace > b->local_trace) {
                b->local_trace = depol_trace;
            }
            if (b->branch_type == BRANCH_TYPE_BASAL) { // Basal
                soma_impact = v_above_rest * BASAL_SOMA_GAIN;
            } else if (b->branch_type == BRANCH_TYPE_TRUNK) { // Trunk
                soma_impact = v_above_rest * TRUNK_MULTIPLIER;
                n->energy_ATP -= TRUNK_PASSIVE_COST_MULTIPLIER; // Trunk actively costs energy
            } else if (b->branch_type == BRANCH_TYPE_TUFT) { // Tuft
                soma_impact = v_above_rest * TUFT_MULTIPLIER;
            }
            n->current_voltage += soma_impact;
        }

        b->voltage = pack_voltage(v);
    }
}

static inline __device__ void process_spike(BaseNeuron* n, Environment env, uint32_t current_tick) {
    if (n->refractory_time_left > 0.0f) {
        n->refractory_time_left -= 1.0f; 
        n->current_voltage = n->resting_voltage - HYPERPOLARIZATION_OFFSET; // Hyperpolarization

        return; 
    }

    // HTM Predictive State: Temporary depolarization offset (Phase 49)
    if (n->predictive_ticks > 0) {
        // Boost voltage to trigger easier on weak proximal input without exceeding threshold alone
        float max_pred_v = compute_dynamic_threshold(n) - PREDICTIVE_THRESHOLD_MARGIN;
        float pred_target = fminf(n->resting_voltage + PREDICTIVE_VOLTAGE_BOOST, max_pred_v);
        if (n->current_voltage < pred_target) {
            n->current_voltage = pred_target;
        }
    }

    // EMERGENCY GUARD 2.0: Explicit ATP check
    if (n->energy_ATP <= 0.0f) {
        if (env.global_oxygen_level < MIN_OXYGEN_LEVEL) {
            die_gracefully(n, DEATH_ATP_LOW, current_tick);
        } else if (env.global_glucose_level < MIN_GLUCOSE_LEVEL) {
            die_gracefully(n, DEATH_GLUCOSE_STARVATION, current_tick);
        } else {
            n->current_voltage = n->resting_voltage; // Sleep mode
        }
        return;
    }

    // Metabolic Hysteresis (State Sync v0.4.7)
    if (n->energy_ATP < METABOLIC_SHUTDOWN_ENTER_ATP) {
        n->death_reason = STATE_METABOLIC_SHUTDOWN;
    }
    
    if (n->death_reason == STATE_METABOLIC_SHUTDOWN) {
        if (n->energy_ATP >= METABOLIC_SHUTDOWN_EXIT_ATP) {
            n->death_reason = DEATH_NONE;
        } else {
            n->current_voltage = n->resting_voltage; // Go to sleep
            return; // CANNOT fire while in shutdown
        }
    }

    // Specialized cell behaviors in idle state
    if (n->type == TYPE_PACEMAKER) {
        // Automatically depolarize over time until spike
        n->current_voltage += PACEMAKER_DEPOLARIZATION;
    } else if (n->type == TYPE_PHOTORECEPTOR) {
        // Sensory Input Summation (Phase 50.1)
        // Use individual external_input (0.0 = black, 1.0 = white pixel)
        float target_v = PHOTO_HYPERPOLARIZED + (1.0f - n->external_input) * PHOTO_VOLTAGE_SPAN;
        float delta_v = (target_v - n->current_voltage) * PHOTO_ACTIVATION_SPEED;
        
        n->current_voltage += delta_v;
        if (n->current_voltage > VOLTAGE_MAX_CLAMP) n->current_voltage = VOLTAGE_MAX_CLAMP;
        if (n->current_voltage < VOLTAGE_MIN_CLAMP) n->current_voltage = VOLTAGE_MIN_CLAMP;
    } else if (n->type == TYPE_BIPOLAR) {
        // Direct spiking sensory drive for DoG latency retina ganglion cells
        if (n->external_input > 0.0f) {
            n->current_voltage = fmaxf(VOLTAGE_MIN_CLAMP, fminf(VOLTAGE_MAX_CLAMP, n->current_voltage + n->external_input));
        }
    }

    // K_ATP metabolic hyperpolarizing brake + spike-frequency adaptation applied before threshold check
    if (n->type != TYPE_PHOTORECEPTOR) {
        if (n->energy_ATP < ATP_STRESS_THRESHOLD) {
            float deficit = 1.0f - (fmaxf(0.0f, n->energy_ATP) / ATP_STRESS_THRESHOLD);
            float g_katp = KATP_G_MAX * deficit * deficit;
            n->current_voltage -= g_katp * (n->current_voltage - KATP_REVERSAL_MV);
        }
        if (n->adaptation_w > 0.0f) {
            n->current_voltage -= n->adaptation_w * SFA_VOLTAGE_COUPLING;
        }
        n->current_voltage = fmaxf(VOLTAGE_MIN_CLAMP, fminf(VOLTAGE_MAX_CLAMP, n->current_voltage));
    }

    float dynamic_threshold = compute_dynamic_threshold(n);

    if (n->current_voltage > dynamic_threshold) {
        if (n->energy_ATP >= ATP_SPIKE_COST) {
            // Check refractory
            if (current_tick - n->last_spike_tick < (uint32_t)n->refractory_time_left) {
                return;
            }

            // Fire spike
            n->current_voltage = ACTION_POTENTIAL_PEAK;
            n->last_spike_tick = current_tick;
            n->refractory_time_left = ABSOLUTE_REFRACTORY_PERIOD;
            n->spike_trace = 1.0f; // Phase 45: Reset trace on spike
            
            // Metabolic Cost & Phase 2 SFA / Hz EMA Rate
            bool is_nrem_sleep = (env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD);
            n->energy_ATP -= ATP_SPIKE_COST;
            n->calcium_level += CALCIUM_SPIKE_GAIN;
            n->adaptation_w += is_nrem_sleep ? NREM_SFA_SPIKE_JUMP : SFA_SPIKE_JUMP; // Accumulate hyperpolarizing adaptation current
            n->ema_firing_rate += (1.0f - EMA_RATE_DECAY) * SECONDS_TO_MS_F; // Spike impulse in Hz units
            
            // Track spike count for Window (saturating u8)
            if (n->spikes_in_last_window < MAX_U8_SATURATING) {
                n->spikes_in_last_window++;
            }

            // SPIKE-DRIVEN WEAR (The "Aging" effect)
            float wear_f = (float)n->metabolic_wear / MAX_U16_FLOAT;
            wear_f += AGING_WEAR_INC;
            if (wear_f > MAX_METABOLIC_WEAR) wear_f = MAX_METABOLIC_WEAR;
            n->metabolic_wear = (uint16_t)(wear_f * MAX_U16_FLOAT);

            if (n->vesicles_pool >= VESICLES_PER_SPIKE) n->vesicles_pool -= VESICLES_PER_SPIKE;

            if (n->type == TYPE_NOCICEPTOR) {
                n->activation_threshold += NOCICEPTOR_SENSITIZATION; // Rapid sensitization
                if (n->activation_threshold < NOCICEPTOR_MIN_THRESHOLD) n->activation_threshold = NOCICEPTOR_MIN_THRESHOLD;
            }
        } else {
            // Tried to spike but no ATP -> exhaustion collapse and penalty
            n->current_voltage = n->resting_voltage;
            // Still subtract the cost to drive ATP into negative (which triggers coma or death)
            n->energy_ATP -= ATP_SPIKE_COST;
        }
    } else {
        // B2: Subthreshold somatic membrane leak toward resting_voltage (specs/06)
        if (n->type != TYPE_PHOTORECEPTOR && n->type != TYPE_PACEMAKER) {
            float leak_rate = fminf(MAX_SOMATIC_LEAK_RATE, VOLTAGE_DECAY_RATE * fmaxf(MIN_LEAK_COEFF, n->leak_coeff));
            n->current_voltage += (n->resting_voltage - n->current_voltage) * leak_rate;
            n->current_voltage = fmaxf(VOLTAGE_MIN_CLAMP, fminf(VOLTAGE_MAX_CLAMP, n->current_voltage));
        }
    }
}

static inline __device__ void process_synapse(Synapse* s, BaseNeuron* source, BaseNeuron* target, float stdp_lr, float dopamine, uint32_t current_tick, bool is_nrem_sleep) {
    // Tombstone guard MUST precede alive check so pruned synapses are never resurrected
    if (s->weight < 0.0f) return;

    // Phase 40 Performance: Early exit for dead neural pathways
    if (!source->is_alive || !target->is_alive) {
        s->weight = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(s->weight, MAX_SYNAPSE_WEIGHT));
        return;
    }

    uint8_t is_myelinated = (s->flags & SYNAPSE_FLAG_MYELINATED) != 0;
    uint8_t is_photoreceptor = (s->flags & SYNAPSE_FLAG_PHOTORECEPTOR) != 0;
    uint8_t is_inhibitory = (s->flags & SYNAPSE_FLAG_INHIBITORY) != 0;
    uint8_t is_unsupervised = (s->flags & SYNAPSE_FLAG_UNSUPERVISED) != 0;
    
    bool just_fired_this_tick = false;
    bool delivered_this_tick = false; // B8: Gates LTD to fire at most once per presynaptic delivery

    // Smart Branching: Only read deeper memory if there's actual activity
    uint32_t src_last_spike = source->last_spike_tick; // Single read

    // Idle-synapse fast skip for sparse latency-coded waves when no delivery, trace, or window scaling applies
    if (!is_photoreceptor && !is_inhibitory
        && src_last_spike != current_tick
        && s->ticks_until_delivery == 0
        && s->neurotransmitter_buffer == 0.0f
        && s->eligibility_q12 == 0
        && s->synaptic_cache_q11 == 0
        && target->last_spike_tick != current_tick
        && (stdp_lr <= 0.0f
            || ((is_unsupervised || s->energy_budget_q8 > DEFAULT_ENERGY_BUDGET_Q8)
                && target->spikes_in_last_window <= SYNAPSE_SCALING_HIGH)
            || (target->spikes_in_last_window >= SYNAPSE_SCALING_LOW
                && target->spikes_in_last_window <= SYNAPSE_SCALING_HIGH))
        && s->weight >= MIN_SYNAPSE_WEIGHT && s->weight <= MAX_SYNAPSE_WEIGHT) {
        return;
    }
    
    if (src_last_spike == current_tick || is_photoreceptor) {
        if (is_photoreceptor) {
            if (source->current_voltage >= PHOTO_CONSTANT_LEAK_THRESHOLD) {
                s->neurotransmitter_buffer += CONSTANT_PHOTORECEPTOR_LEAK;
                if (s->ticks_until_delivery == 0 && s->neurotransmitter_buffer <= PHOTO_DELIVERY_BUFFER_LIMIT) {
                    s->ticks_until_delivery = is_myelinated ? MYELINATED_DELIVERY_TICKS : source->axonal_delay;
                    just_fired_this_tick = true;
                }
            }
        } else {
            // Bulk release on spike
            s->neurotransmitter_buffer += BULK_NEUROTRANSMITTER_RELEASE; 
            s->ticks_until_delivery = is_myelinated ? MYELINATED_DELIVERY_TICKS : source->axonal_delay;
            just_fired_this_tick = true;
        }
    }

    // AXON DELIVERY & RECEPTOR BINDING (Before STDP so delivery bumps local_trace and gates LTD)
    if (s->ticks_until_delivery > 0 && !just_fired_this_tick) {
        s->ticks_until_delivery -= 1;
    }

    if (s->ticks_until_delivery == 0 && s->neurotransmitter_buffer > 0.0f && !just_fired_this_tick) {
        if (target->energy_ATP < MIN_SYNAPTIC_DELIVERY_ATP) {
            // Synaptic failure: target lacks ATP to process incoming neurotransmitters.
            s->neurotransmitter_buffer = 0.0f;
        } else {
            int branch_id = s->flags & SYNAPSE_BRANCH_MASK;
            bool reliability_failed = false;
            if (s->weight < SYNAPSE_RELIABILITY_THRESHOLD && s->energy_budget_q8 <= DEFAULT_ENERGY_BUDGET_Q8) {
                float failure_roll = (float)((current_tick + s->source_id + s->target_id) % RANDOM_MODULO_BASE) / (float)RANDOM_MODULO_BASE;
                if (failure_roll > SYNAPSE_RELIABILITY_THRESHOLD) {
                    s->neurotransmitter_buffer *= SYNAPSE_RELIABILITY_PENALTY;
                    reliability_failed = true;
                }
            }
            // Malkin Eq. 13 energy-budget release reliability p(E) = b/(1+b), b = k * E^4
            float syn_energy = (float)s->energy_budget_q8 / ENERGY_BUDGET_Q8_SCALE;
            if (!reliability_failed && syn_energy < MALKIN_BASE_ENERGY) {
                float b_odds = MALKIN_RELIABILITY_K * powf(syn_energy, MALKIN_RELIABILITY_POWER);
                float p_rel = b_odds / (1.0f + b_odds);
                if (get_synapse_unit_roll(current_tick, s->source_id, s->target_id, branch_id) >= p_rel) {
                    s->neurotransmitter_buffer *= SYNAPSE_RELIABILITY_PENALTY;
                    reliability_failed = true;
                }
            }

            if (!reliability_failed) {
                if (s->neurotransmitter_buffer > MAX_VESICLES) s->neurotransmitter_buffer = MAX_VESICLES;
                s->weight = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(s->weight, MAX_SYNAPSE_WEIGHT));

                // Receptor saturation includes transient E-LTP synaptic_cache_q11 alongside persistent weight
                float w_trans_delivery = (float)s->synaptic_cache_q11 / SYNAPTIC_CACHE_Q11_SCALE;
                float available_chemical = s->neurotransmitter_buffer;
                float receptor_limit = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(s->weight + w_trans_delivery, MAX_SYNAPSE_WEIGHT));
                float effective_signal = (available_chemical < receptor_limit) ? available_chemical : receptor_limit;

                s->last_activation_tick = current_tick;
                if (!is_photoreceptor) {
                    s->neurotransmitter_buffer = 0.0f;
                } else {
                    s->neurotransmitter_buffer -= effective_signal;
                }
                delivered_this_tick = true;

                // Circular phase resonance on [0, 255]: maps phase distance 0..128 linearly to gain 1.0..0.0
                int phase_diff = abs((int)source->internal_phase - (int)target->internal_phase);
                if (phase_diff > PHASE_HALF_PERIOD) phase_diff = PHASE_CYCLE_PERIOD - phase_diff;
                float phase_multiplier = 1.0f - ((float)phase_diff / PHASE_HALF_PERIOD_F);
                effective_signal *= phase_multiplier;

                float voltage_impact = effective_signal * RECEPTOR_SCALE_CONSTANT;
                float actual_delta_v = 0.0f;

                if (is_inhibitory) {
                    if (is_nrem_sleep) {
                        voltage_impact *= NREM_INH_GAIN_SCALE;
                    }
                    actual_delta_v = atomic_add_packed_voltage(&target->branches[branch_id].voltage, -voltage_impact);
                    if (voltage_impact > 0.0f) {
                        // Branch-local GABA trace (0..255) suppresses excitatory STDP on this compartment
                        uint8_t inh_bump = (uint8_t)fminf(LOCAL_TRACE_MAX_F, fmaxf(EPSP_TRACE_MIN, voltage_impact * EPSP_TRACE_SCALE));
                        atomic_max_local_inh_trace(&target->branches[branch_id], inh_bump);
                    }
                    if (branch_id <= PROXIMAL_BRANCH_MAX_ID) {
                        // B3: Perisomatic GABA_A shunting directly hyperpolarizes soma
                        atomicAdd(&target->current_voltage, -fminf(MAX_PERISOMATIC_SHUNT_MV, voltage_impact * BASAL_SOMA_GAIN));
                    }
                } else {
                    actual_delta_v = atomic_add_packed_voltage(&target->branches[branch_id].voltage, voltage_impact);
                    if (voltage_impact > 0.0f) {
                        // B5: Sub-NMDA EPSP trace (0..128) recorded upon excitatory delivery
                        uint8_t bump = (uint8_t)fminf(SUB_NMDA_TRACE_MAX, fmaxf(EPSP_TRACE_MIN, voltage_impact * EPSP_TRACE_SCALE));
                        atomic_max_local_trace(&target->branches[branch_id], bump);
                    }
                }

                // 4-term ATP power budget (Term 4): postsynaptic ion-pump cost proportional to realized voltage excursion
                float tx_atp_cost = (fabsf(actual_delta_v) / RECEPTOR_SCALE_CONSTANT) * ATP_TX_COST_COEFF;
                atomic_sub_atp_floor(&target->energy_ATP, tx_atp_cost, ATP_FLOOR_CLAMP);
            }
        }
    }

    if (is_inhibitory) {
        // Vogels/Massey homeostatic iSTDP regulating target->ema_firing_rate toward ISTDP_TARGET_RATE_HZ
        if (stdp_lr > 0.0f
            && (is_unsupervised || dopamine != 0.0f || s->energy_budget_q8 <= DEFAULT_ENERGY_BUDGET_Q8)
            && (delivered_this_tick || target->last_spike_tick == current_tick)) {
            float rate_error = (target->ema_firing_rate - ISTDP_TARGET_RATE_HZ) / ISTDP_TARGET_RATE_HZ;
            rate_error = fmaxf(-1.0f, fminf(ISTDP_MAX_RATE_ERROR, rate_error));
            float dw_inh = 0.0f;
            if (delivered_this_tick) {
                dw_inh += stdp_lr * ISTDP_LEARNING_RATE * (1.0f + target->spike_trace) * rate_error;
            }
            if (target->last_spike_tick == current_tick) {
                dw_inh += stdp_lr * ISTDP_LEARNING_RATE * source->spike_trace * rate_error;
            }
            s->weight = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(MAX_SYNAPSE_WEIGHT, s->weight + dw_inh));
        }
    } else {
        // Excitatory 3-factor STDP with fast-path idle skip when eligibility and cache are both zero
        bool has_plasticity_activity = (s->eligibility_q12 != 0)
            || (s->synaptic_cache_q11 != 0)
            || delivered_this_tick
            || (target->last_spike_tick == current_tick);

        if (has_plasticity_activity) {
            float e_ij = (float)s->eligibility_q12 / ELIGIBILITY_Q12_SCALE;
            float w_trans = (float)s->synaptic_cache_q11 / SYNAPTIC_CACHE_Q11_SCALE;
            float weight_factor = s->weight / MAX_SYNAPSE_WEIGHT;
            float head_room = (MAX_SYNAPSE_WEIGHT - s->weight) / MAX_SYNAPSE_WEIGHT;

            // Decay 250 ms eligibility trace and 1000 ms transient E-LTP cache with anti-stall tail nudge
            if (s->eligibility_q12 != 0) {
                int16_t old_eq = s->eligibility_q12;
                float decayed_e = e_ij * ELIGIBILITY_DECAY_250MS;
                int16_t new_eq = (int16_t)llroundf(fmaxf(ELIGIBILITY_Q12_MIN_F, fminf(ELIGIBILITY_Q12_MAX_F, decayed_e)) * ELIGIBILITY_Q12_SCALE);
                if (new_eq == old_eq && (current_tick % ELIGIBILITY_TAIL_DECAY_TICKS) == 0) {
                    new_eq += (old_eq > 0) ? -1 : 1;
                }
                e_ij = (float)new_eq / ELIGIBILITY_Q12_SCALE;
            }
            if (s->synaptic_cache_q11 != 0) {
                int16_t old_cq = s->synaptic_cache_q11;
                float decayed_c = w_trans * CACHE_DECAY;
                int16_t new_cq = (int16_t)llroundf(fmaxf(SYNAPTIC_CACHE_Q11_MIN_F, fminf(SYNAPTIC_CACHE_Q11_MAX_F, decayed_c)) * SYNAPTIC_CACHE_Q11_SCALE);
                if (new_cq == old_cq && (current_tick % CACHE_TAIL_DECAY_TICKS) == 0) {
                    new_cq += (old_cq > 0) ? -1 : 1;
                }
                w_trans = (float)new_cq / SYNAPTIC_CACHE_Q11_SCALE;
            }

            // Stage 1: Dimensionless eligibility update gated by dendritic excitation and branch-local GABA trace
            if (stdp_lr != 0.0f) {
                int branch_id = s->flags & SYNAPSE_BRANCH_MASK;
                float exc_gate = (float)target->branches[branch_id].local_trace / LOCAL_TRACE_MAX_F;
                float inh_gate = fmaxf(0.0f, 1.0f - BRANCH_GABA_GAMMA_INH * ((float)target->branches[branch_id].local_inh_trace / LOCAL_TRACE_MAX_F));
                float branch_gate = exc_gate * inh_gate;

                if (target->last_spike_tick == current_tick && src_last_spike > 0 && src_last_spike < target->last_spike_tick) {
                    // Causal LTP eligibility
                    e_ij += source->spike_trace * branch_gate * head_room;
                }
                if (delivered_this_tick && src_last_spike > 0 && target->last_spike_tick > 0 && target->last_spike_tick < src_last_spike && (src_last_spike - target->last_spike_tick) <= LTP_TIME_WINDOW) {
                    // Acausal LTD eligibility (depression-biased during NREM slow-oscillation replay)
                    float ltd_damp = (s->weight < STDP_LTD_DAMP_THRESHOLD) ? 1.0f : STDP_LTD_HIGH_WEIGHT_DAMP;
                    float sleep_ltd_mult = is_nrem_sleep ? NREM_SLEEP_LTD_MULT : 1.0f;
                    e_ij -= STDP_LTD_TO_LTP_RATIO * sleep_ltd_mult * target->spike_trace * branch_gate * ltd_damp * (1.0f + weight_factor);
                }
            }
            e_ij = fmaxf(ELIGIBILITY_Q12_MIN_F, fminf(ELIGIBILITY_Q12_MAX_F, e_ij));
            int16_t e_q = (int16_t)llroundf(e_ij * ELIGIBILITY_Q12_SCALE);
            e_ij = (float)e_q / ELIGIBILITY_Q12_SCALE;

            // Stage 2: Neuromodulated transfer from eligibility into transient E-LTP cache w_trans (Malkin metaplasticity)
            float effective_dopamine = is_unsupervised ? 1.0f : dopamine;
            if (stdp_lr != 0.0f && effective_dopamine != 0.0f && e_q != 0) {
                float energy_budget = (float)s->energy_budget_q8 / ENERGY_BUDGET_Q8_SCALE;
                float eta_meta = 1.0f / (1.0f + MALKIN_ALPHA_META * fmaxf(0.0f, energy_budget - MALKIN_BASE_ENERGY));
                float dw = 0.0f;
                if (effective_dopamine > 0.0f) {
                    dw = stdp_lr * STDP_BASE_LTP_GAIN * effective_dopamine * e_ij * eta_meta;
                } else {
                    // Anti-Hebbian punishment reversing causal vs acausal polarity
                    if (e_ij > 0.0f) {
                        float base_e = (head_room > 0.0f) ? (e_ij / head_room) : e_ij;
                        dw = stdp_lr * STDP_BASE_LTP_GAIN * effective_dopamine * base_e
                           * (STDP_PUNISH_LTP_BASE + weight_factor * STDP_PUNISH_LTP_WEIGHT_GAIN) * eta_meta;
                    } else {
                        float raw_ltd = -e_ij / STDP_LTD_TO_LTP_RATIO;
                        dw = stdp_lr * STDP_BASE_LTD_GAIN * (-effective_dopamine) * raw_ltd
                           * head_room * STDP_PUNISH_LTD_SCALE * eta_meta;
                    }
                }
                w_trans += dw;
                e_q = 0; // Consumed into transient cache; decays at 250 ms tau when dopamine == 0
            }
            w_trans = fmaxf(SYNAPTIC_CACHE_Q11_MIN_F, fminf(SYNAPTIC_CACHE_Q11_MAX_F, w_trans));
            int16_t c_q = (int16_t)llroundf(w_trans * SYNAPTIC_CACHE_Q11_SCALE);
            w_trans = (float)c_q / SYNAPTIC_CACHE_Q11_SCALE;

            // Stage 3: AMPK/mTOR L-LTP consolidation gate flushing w_trans -> weight with ATP cost & Malkin Eq. 29 reallocation
            if (fabsf(w_trans) >= CACHE_CONSOLIDATION_THRESH && target->energy_ATP > AMPK_ATP_GATE_RATIO * target->max_atp) {
                float w_pers_old = s->weight;
                s->weight = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(MAX_SYNAPSE_WEIGHT, w_pers_old + w_trans));
                float lltp_cost = ATP_LLTP_COST_COEFF * fabsf(w_trans);
                atomic_sub_atp_floor(&target->energy_ATP, lltp_cost, ATP_FLOOR_CLAMP);
                float e_old = (float)s->energy_budget_q8 / ENERGY_BUDGET_Q8_SCALE;
                float e_pow = powf(e_old, MALKIN_POWER_EXP) + MALKIN_REALLOC_GAIN * (w_trans * w_trans) / (w_pers_old + MALKIN_WEIGHT_EPS);
                float e_new = fminf(ENERGY_BUDGET_Q8_MAX_F, powf(e_pow, MALKIN_INV_EXP));
                s->energy_budget_q8 = (uint16_t)llroundf(e_new * ENERGY_BUDGET_Q8_SCALE);
                c_q = 0;
            }

            s->eligibility_q12 = e_q;
            s->synaptic_cache_q11 = c_q;
        }

        // Homeostatic Scaling of Weights (Phase 23) — excitatory only, unsupervised/mature layers keep budget homeostasis instead of silent creep
        if (stdp_lr > 0.0f) {
            if (s->energy_budget_q8 <= DEFAULT_ENERGY_BUDGET_Q8 && target->spikes_in_last_window > SYNAPSE_SCALING_HIGH) {
                s->weight -= SYNAPSE_PENALTY;
            } else if (!is_unsupervised && s->energy_budget_q8 <= DEFAULT_ENERGY_BUDGET_Q8 && target->spikes_in_last_window < SYNAPSE_SCALING_LOW && s->weight < SYNAPSE_RECOVERY_MAX_WEIGHT) {
                s->weight += SYNAPSE_RECOVERY;
            }
        }
    }

    // Limits (Applied globally at the very end of process_synapse to catch LTP, Homeostatic Scaling, and LTD)
    s->weight = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(s->weight, MAX_SYNAPSE_WEIGHT));
}

#ifdef USE_CUDA
// --- WTA BIT-PACKING ---
// Bits 0-9:   uint16_t tick_mask (current_tick % WTA_TICK_MASK_MOD)
// Bits 10-31: uint32_t inverted winner_id (WTA_ID_MASK - id, so lower ID wins ties)
// Bits 32-63: uint32_t shifted float max_v (voltage + WTA_VOLTAGE_SHIFT)

__device__ inline unsigned long long int pack_wta(float v, uint32_t id, uint16_t tick_mask) {
    // Shift by +WTA_VOLTAGE_SHIFT so negative voltages remain strictly positive for monotonic __float_as_uint
    uint32_t v_bits = __float_as_uint(v + WTA_VOLTAGE_SHIFT);
    unsigned long long int packed = 0;
    packed |= ((unsigned long long int)(tick_mask & WTA_TICK_MASK));
    packed |= ((unsigned long long int)(WTA_ID_MASK - (id & WTA_ID_MASK)) << WTA_ID_SHIFT);
    packed |= ((unsigned long long int)v_bits << WTA_VOLTAGE_SHIFT_BITS);
    return packed;
}

__device__ inline void unpack_wta(unsigned long long int packed, float* v, uint32_t* id, uint16_t* tick_mask) {
    uint32_t v_bits = (uint32_t)(packed >> WTA_VOLTAGE_SHIFT_BITS);
    *v = __uint_as_float(v_bits) - WTA_VOLTAGE_SHIFT;
    uint32_t inv_id = (uint32_t)((packed >> WTA_ID_SHIFT) & WTA_ID_MASK);
    *id = WTA_ID_MASK - inv_id;
    *tick_mask = (uint16_t)(packed & WTA_TICK_MASK);
}

__device__ unsigned long long int minicolumn_winners[MAX_WTA_SLOTS]; // Bounded by MAX_WTA_COLUMNS * MAX_MINICOLUMNS_PER_COL; Phase 5 will allocate dynamically

// Phase 1: Neuron Biology (Metabolism, Calcium) and WTA Vote
__global__ void tick_neurons_prep_and_vote_kernel(BaseNeuron* neurons, int count, Environment env, uint32_t current_tick) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;

    BaseNeuron* n = &neurons[idx];

    if (!n->is_alive) {
        n->spike_trace = 0.0f;
        n->predictive_ticks = 0;
        n->dead_ticks += 1;
        if (n->death_reason != DEATH_LESION && n->dead_ticks >= RESURRECTION_TICK_DELAY) {
            n->is_alive = 1;
            n->calcium_level = 0.0f;
            n->energy_ATP = n->max_atp;
            n->current_voltage = n->resting_voltage;
            n->dead_ticks = 0;
            n->death_reason = 0;
            n->adaptation_w = 0.0f;
            n->ema_firing_rate = 0.0f;
        }
        return;
    }

    n->status_flags &= ~FLAG_IS_INHIBITED;
    n->spike_trace *= STDP_TRACE_DECAY;

    update_metabolism(n, env, current_tick);
    update_calcium(n, current_tick);
    evaluate_branches(n, env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD);
    
    // Thermal Noise
    n->current_voltage += get_thermal_noise(n->id, current_tick, env.thermal_noise_scale);
    if (n->spikes_in_last_window > 0 && current_tick % SPIKE_WINDOW_RESET_TICKS == 0) {
        n->spikes_in_last_window = 0;
    }
    
    // WTA Voting Phase
    if (n->type != TYPE_PYRAMIDAL && n->type != TYPE_INTERNEURON) return;

    float dyn_thresh = compute_dynamic_threshold(n);
    if (n->current_voltage > dyn_thresh) {
        int winner_idx = n->column_id * MAX_MINICOLUMNS_PER_COL + n->minicolumn_id;
        if (winner_idx < 0 || winner_idx >= MAX_WTA_SLOTS) return;
        
        bool is_pred = (n->status_flags & FLAG_IS_PREDICTIVE) != 0;
        float effective_v = is_pred ? n->current_voltage + WTA_PREDICTIVE_BONUS : n->current_voltage;
        
        uint16_t current_tick_mask = (uint16_t)(current_tick % WTA_TICK_MASK_MOD);
        unsigned long long int candidate_val = pack_wta(effective_v, n->id, current_tick_mask);

#if __CUDA_ARCH__ >= CUDA_ARCH_SHUFFLE_MIN
        // Warp-level WTA optimization
        uint32_t active = __activemask();
        unsigned long long int best_val = candidate_val;
        
        for (int offset = CUDA_WARP_HALF_SIZE; offset > 0; offset /= 2) {
            unsigned long long int other_val = __shfl_down_sync(active, best_val, offset);
            int other_winner_idx = __shfl_down_sync(active, winner_idx, offset);
            
            if (other_winner_idx == winner_idx) {
                // Direct uint64 comparison works because MSB=voltage, MID=inverted ID, LSB=tick_mask
                if (other_val > best_val) {
                    best_val = other_val;
                }
            }
        }
        
        // Determine the leader (first active thread for this winner_idx)
        int lane_id = threadIdx.x % CUDA_WARP_SIZE;
        int lower_winner_idx = __shfl_up_sync(active, winner_idx, 1);
        bool is_leader = (lane_id == 0) || (lower_winner_idx != winner_idx);
        
        if (is_leader) {
            candidate_val = best_val;
#endif
            unsigned long long int* addr_as_ull = &minicolumn_winners[winner_idx];
            unsigned long long int assumed, old = *addr_as_ull;
            
            do {
                assumed = old;
                
                float old_v;
                uint32_t old_id;
                uint16_t old_tick;
                unpack_wta(assumed, &old_v, &old_id, &old_tick);
                
                unsigned long long int new_val;
                
                if (old_tick != current_tick_mask) {
                    new_val = candidate_val;
                } else {
                    float cv_local;
                    uint32_t cid_local;
                    uint16_t ct_local;
                    unpack_wta(candidate_val, &cv_local, &cid_local, &ct_local);
                    
                    if (cv_local > old_v || (cv_local == old_v && cid_local < old_id)) {
                        new_val = candidate_val;
                    } else {
                        break;
                    }
                }
                
                old = atomicCAS(addr_as_ull, assumed, new_val);
            } while (assumed != old);
#if __CUDA_ARCH__ >= CUDA_ARCH_SHUFFLE_MIN
        }
#endif
    }
}

__global__ void wta_apply_and_spike_kernel(BaseNeuron* neurons, int count, Environment env, uint32_t current_tick) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    
    BaseNeuron* n = &neurons[idx];
    if (!n->is_alive) return;

    if (n->type == TYPE_PYRAMIDAL || n->type == TYPE_INTERNEURON) {
        int winner_idx = n->column_id * MAX_MINICOLUMNS_PER_COL + n->minicolumn_id;
        if (winner_idx >= 0 && winner_idx < MAX_WTA_SLOTS) {
            unsigned long long int winner_entry = minicolumn_winners[winner_idx];
            
            float w_v;
            uint32_t w_id;
            uint16_t w_tick;
            unpack_wta(winner_entry, &w_v, &w_id, &w_tick);
            
            uint16_t current_tick_mask = (uint16_t)(current_tick % WTA_TICK_MASK_MOD);
            
            if (w_tick == current_tick_mask) {
                // The winner's v is > WTA_PREDICTIVE_THRESHOLD if they were predictive
                bool winner_was_predictive = w_v > WTA_PREDICTIVE_THRESHOLD;
                if (winner_was_predictive && n->id != w_id) {
                    n->status_flags |= FLAG_IS_INHIBITED;
                    n->current_voltage = n->resting_voltage - HYPERPOLARIZATION_OFFSET;
                    n->refractory_time_left = WTA_INHIBIT_REFRACTORY_TICKS;
                }
            }
        }
    }

    if ((n->status_flags & FLAG_IS_INHIBITED) == 0) {
        process_spike(n, env, current_tick);
    }
}

// Optimized Kernel 2: Parallel Synapse Processing (Axon delivery & binding)
__global__ void tick_synapses_kernel(Synapse* synapses, int syn_count, BaseNeuron* neurons, Environment env, uint32_t current_tick) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= syn_count) return;
    
    // Cache heavily used environment variables in registers (Phase 28 Optimization)
    float local_dopamine = env.dopamine_multiplier;
    float local_learning_rate = env.stdp_learning_rate;
    
    Synapse* s = &synapses[idx];
    
    // Tombstoned synapses (Soft Delete) are ignored
    if (s->weight < 0.0f) return;
    
#if __CUDA_ARCH__ >= CUDA_ARCH_LDG_MIN
    // Use __ldg() for read-only access to neurons array
    uint8_t src_alive = __ldg((const uint8_t*)&neurons[s->source_id].is_alive);
    uint8_t tgt_alive = __ldg((const uint8_t*)&neurons[s->target_id].is_alive);
#else
    uint8_t src_alive = neurons[s->source_id].is_alive;
    uint8_t tgt_alive = neurons[s->target_id].is_alive;
#endif

    if (!src_alive || !tgt_alive) {
        s->weight = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(s->weight, MAX_SYNAPSE_WEIGHT));
        return;
    }

    process_synapse(
        s,
        &neurons[s->source_id],
        &neurons[s->target_id],
        local_learning_rate,
        local_dopamine,
        current_tick,
        env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD
    );
}

// --- MACRO BIOLOGY SERVICES ---

__global__ void astrocyte_neurons_kernel(BaseNeuron* neurons, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    
    // ATP supply is governed by the conservative 3D diffusive AstrocyteGrid; service only resets window counter.
    neurons[idx].spikes_in_last_window = 0; // Reset homeostatic counter
}

__global__ void astrocyte_synapses_kernel(Synapse* synapses, int syn_count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= syn_count) return;
    
    Synapse* s = &synapses[idx];
    if (s->weight > 0.0f && s->neurotransmitter_buffer > ASTROCYTE_CLEAN_THRESHOLD) {
        s->neurotransmitter_buffer -= ASTROCYTE_CLEAN_AMOUNT;
        if (s->neurotransmitter_buffer < 0.0f) {
            s->neurotransmitter_buffer = 0.0f;
        }
    }
}

#endif

extern "C" {

void launch_tick_neurons(BaseNeuron* neurons, int count, Synapse* synapses, int syn_count, Environment env, uint32_t current_tick) {
    (void)neurons;
    (void)count;
    (void)synapses;
    (void)syn_count;
    (void)env;
    (void)current_tick;
#ifdef USE_CUDA
    int t_per_b = THREADS_PER_BLOCK;
    int n_blocks = (count + t_per_b - 1) / t_per_b;
    
    // Phase 1: Prepare and Vote
    tick_neurons_prep_and_vote_kernel<<<n_blocks, t_per_b>>>(neurons, count, env, current_tick);
    
    // Phase 2: WTA Apply and Spike
    wta_apply_and_spike_kernel<<<n_blocks, t_per_b>>>(neurons, count, env, current_tick);
    
    // Phase 3: Synapses
    int s_blocks = (syn_count + t_per_b - 1) / t_per_b;
    tick_synapses_kernel<<<s_blocks, t_per_b>>>(synapses, syn_count, neurons, env, current_tick);
    
    // SINGLE SYNCHRONIZATION BARRIER FOR THE ENTIRE TICK
    cudaDeviceSynchronize();
#else
    // Removed CPU fallback loop from here. Rust will handle multithreading using Rayon.
    // Use tick_neuron_cpu and tick_synapse_cpu individually instead.
#endif
}

void launch_astrocyte_service(BaseNeuron* neurons, int count, Synapse* synapses, int syn_count, Environment env) {
    (void)env;
#ifdef USE_CUDA
    int t_per_b = THREADS_PER_BLOCK;
    int n_blocks = (count + t_per_b - 1) / t_per_b;
    int s_blocks = (syn_count + t_per_b - 1) / t_per_b;
    
    astrocyte_neurons_kernel<<<n_blocks, t_per_b>>>(neurons, count);
    astrocyte_synapses_kernel<<<s_blocks, t_per_b>>>(synapses, syn_count);
    
    cudaDeviceSynchronize();
#else
    for (int i = 0; i < count; i++) {
        // ATP supply is governed by the conservative 3D diffusive AstrocyteGrid; service only resets window counter.
        neurons[i].spikes_in_last_window = 0;
    }
    for (int i = 0; i < syn_count; i++) {
        Synapse* s = &synapses[i];
        if (s->weight > 0.0f && s->neurotransmitter_buffer > ASTROCYTE_CLEAN_THRESHOLD) {
            s->neurotransmitter_buffer -= ASTROCYTE_CLEAN_AMOUNT;
            if (s->neurotransmitter_buffer < 0.0f) {
                s->neurotransmitter_buffer = 0.0f;
            }
        }
    }
#endif
}

void launch_microglia_service(BaseNeuron* neurons, int count, Synapse* synapses, int syn_count, uint32_t current_tick) {
#ifdef USE_CUDA
    // Microglia logic handled on CPU (Phase 5 will add CUDA microglia kernels)
    (void)neurons;
    (void)count;
    (void)synapses;
    (void)syn_count;
    (void)current_tick;
#else
    // CPU Fallback
    std::vector<int> cpu_outgoing_counts(count, 0);
    
    for (int i = 0; i < syn_count; i++) {
        Synapse* s = &synapses[i];
        if (s->weight > 0.0f) {
            cpu_outgoing_counts[s->source_id]++;
        }
    }
    
    for (int i = 0; i < syn_count; i++) {
        Synapse* s = &synapses[i];
        if (s->weight < 0.0f) continue;
        
        BaseNeuron* src = &neurons[s->source_id];
        BaseNeuron* tgt = &neurons[s->target_id];
        
        bool src_valid = src->is_alive || src->dead_ticks > 0;
        bool tgt_valid = tgt->is_alive || tgt->dead_ticks > 0;
        
        if (!src_valid || !tgt_valid) {
            s->weight = SYNAPSE_TOMBSTONE_WEIGHT; // Tombstone
            continue;
        }
        
        if (cpu_outgoing_counts[s->source_id] <= MIN_SYNAPSES_PER_NEURON) {
            continue;
        }
        
        uint32_t time_since_spike = current_tick > s->last_activation_tick ? current_tick - s->last_activation_tick : 0;
        
        if (s->weight < PRUNING_THRESHOLD && time_since_spike > PRUNING_MIN_INACTIVE_TICKS) {
            // Linear [0, 1] ramp over PRUNING_INACTIVITY_SATURATION_TICKS of silence scaling p_drop
            float inactivity_factor = fminf(1.0f, (float)time_since_spike / PRUNING_INACTIVITY_SATURATION_TICKS);
            float p_drop = (PRUNING_THRESHOLD - s->weight) * inactivity_factor;
            
            uint32_t local_seed = s->source_id ^ s->target_id ^ current_tick;
            float rand_val = get_random_float_01(&local_seed);
            
            if (rand_val < p_drop) {
                cpu_outgoing_counts[s->source_id]--;
                s->weight = SYNAPSE_TOMBSTONE_WEIGHT; // Tombstone
            }
        }
    }
#endif
}

#ifndef USE_CUDA
extern "C" {


    
    void tick_neuron_prepare_cpu(BaseNeuron* neuron, Environment env, uint32_t current_tick) {

        if (!neuron->is_alive) {
            neuron->spike_trace = 0.0f;
            neuron->predictive_ticks = 0;
            neuron->dead_ticks += 1;
            if (neuron->death_reason != DEATH_LESION && neuron->dead_ticks >= RESURRECTION_TICK_DELAY) {
                neuron->is_alive = 1;
                neuron->calcium_level = 0.0f;
                neuron->energy_ATP = neuron->max_atp; 
                neuron->current_voltage = neuron->resting_voltage;
                neuron->dead_ticks = 0;
                neuron->death_reason = 0;
                neuron->adaptation_w = 0.0f;
                neuron->ema_firing_rate = 0.0f;
            }
            return;
        }

        neuron->status_flags &= ~FLAG_IS_INHIBITED;
        neuron->spike_trace *= STDP_TRACE_DECAY;
        update_metabolism(neuron, env, current_tick);
        update_calcium(neuron, current_tick);
        evaluate_branches(neuron, env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD);
        
        neuron->current_voltage += get_thermal_noise(neuron->id, current_tick, env.thermal_noise_scale);
        if (neuron->spikes_in_last_window > 0 && current_tick % SPIKE_WINDOW_RESET_TICKS == 0) {
            neuron->spikes_in_last_window = 0;
        }
    }

    void tick_neuron_spike_cpu(BaseNeuron* neuron, Environment env, uint32_t current_tick) {
        if (!neuron->is_alive) return;
        if ((neuron->status_flags & FLAG_IS_INHIBITED) != 0) return; // FLAG_IS_INHIBITED
        process_spike(neuron, env, current_tick);
    }

    void tick_neuron_prepare_cpu_batch(BaseNeuron* neurons, int count, Environment env, uint32_t current_tick) {
        bool is_nrem_sleep = (env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD);
        for (int i = 0; i < count; i++) {
            if (!neurons[i].is_alive) {
                neurons[i].spike_trace = 0.0f;
                neurons[i].predictive_ticks = 0;
                neurons[i].dead_ticks += 1;
                if (neurons[i].death_reason != DEATH_LESION && neurons[i].dead_ticks >= RESURRECTION_TICK_DELAY) {
                    neurons[i].is_alive = 1;
                    neurons[i].calcium_level = 0.0f;
                    neurons[i].energy_ATP = neurons[i].max_atp; 
                    neurons[i].current_voltage = neurons[i].resting_voltage;
                    neurons[i].dead_ticks = 0;
                    neurons[i].death_reason = 0;
                    neurons[i].adaptation_w = 0.0f;
                    neurons[i].ema_firing_rate = 0.0f;
                }
                continue;
            }

            neurons[i].status_flags &= ~FLAG_IS_INHIBITED;
            neurons[i].spike_trace *= STDP_TRACE_DECAY;
            update_metabolism(&neurons[i], env, current_tick);
            update_calcium(&neurons[i], current_tick);
            evaluate_branches(&neurons[i], is_nrem_sleep);
            
            neurons[i].current_voltage += get_thermal_noise(neurons[i].id, current_tick, env.thermal_noise_scale);
            
            if (neurons[i].spikes_in_last_window > 0 && current_tick % SPIKE_WINDOW_RESET_TICKS == 0) {
                neurons[i].spikes_in_last_window = 0;
            }
        }
    }

    void tick_neuron_spike_cpu_batch(BaseNeuron* neurons, int count, Environment env, uint32_t current_tick) {
        for (int i = 0; i < count; i++) {
            if (!neurons[i].is_alive) continue;
            if ((neurons[i].status_flags & FLAG_IS_INHIBITED) != 0) continue; // FLAG_IS_INHIBITED
            process_spike(&neurons[i], env, current_tick);
        }
    }
    void tick_synapse_cpu(Synapse* synapse, BaseNeuron* neurons, Environment env, uint32_t current_tick) {
        if (synapse->weight < 0.0f) return;
        process_synapse(
            synapse,
            &neurons[synapse->source_id],
            &neurons[synapse->target_id],
            env.stdp_learning_rate,
            env.dopamine_multiplier,
            current_tick,
            env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD
        );
    }

    void tick_synapses_cpu_batch(Synapse* synapses, int count, BaseNeuron* neurons, Environment env, uint32_t current_tick) {
        bool is_nrem_sleep = (env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD);
        for (int i = 0; i < count; i++) {
            Synapse* s = &synapses[i];
            if (s->weight < 0.0f) continue;
            process_synapse(s, &neurons[s->source_id], &neurons[s->target_id], env.stdp_learning_rate, env.dopamine_multiplier, current_tick, is_nrem_sleep);
        }
    }

    void tick_synapses_cpu_batch_indexed(
        Synapse* synapses,
        int count,
        BaseNeuron* neurons,
        const uint8_t* neuron_activity_flags,
        Environment env,
        uint32_t current_tick
    ) {
        bool is_nrem_sleep = (env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD);
        for (int i = 0; i < count; i++) {
            Synapse* s = &synapses[i];
            if (s->weight < 0.0f) continue;
            uint8_t src_flags = neuron_activity_flags[s->source_id];
            uint8_t tgt_flags = neuron_activity_flags[s->target_id];
            if ((s->flags & SYNAPSE_FLAG_PHOTORECEPTOR) == 0
                && s->ticks_until_delivery == 0
                && s->neurotransmitter_buffer == 0.0f
                && s->eligibility_q12 == 0
                && s->synaptic_cache_q11 == 0
                && (src_flags & 0x01) == 0
                && (tgt_flags & 0x03) == 0
                && ((tgt_flags & 0x04) == 0
                    || (s->flags & (SYNAPSE_FLAG_INHIBITORY | SYNAPSE_FLAG_UNSUPERVISED)) != 0
                    || s->energy_budget_q8 > DEFAULT_ENERGY_BUDGET_Q8)
                && s->weight >= MIN_SYNAPSE_WEIGHT && s->weight <= MAX_SYNAPSE_WEIGHT) {
                continue;
            }
            process_synapse(s, &neurons[s->source_id], &neurons[s->target_id], env.stdp_learning_rate, env.dopamine_multiplier, current_tick, is_nrem_sleep);
        }
    }

    void tick_synapses_cpu_subset(
        Synapse* synapses,
        const uint32_t* active_ids,
        int active_count,
        BaseNeuron* neurons,
        Environment env,
        uint32_t current_tick
    ) {
        bool is_nrem_sleep = (env.wakefulness_multiplier < NREM_SLEEP_WAKEFULNESS_THRESHOLD);
        for (int i = 0; i < active_count; i++) {
            Synapse* s = &synapses[active_ids[i]];
            if (s->weight < 0.0f) continue;
            process_synapse(s, &neurons[s->source_id], &neurons[s->target_id], env.stdp_learning_rate, env.dopamine_multiplier, current_tick, is_nrem_sleep);
        }
    }
}
#endif

void init_neuron(BaseNeuron* neuron, uint32_t id, NeuronType type, uint32_t seed) {
    neuron->id = id;
    neuron->type = type;
    neuron->spike_trace = 0.0f;
    neuron->predictive_ticks = 0; 
    neuron->external_input = 0.0f; // Default black pixel
    neuron->adaptation_w = 0.0f;
    neuron->ema_firing_rate = 0.0f;
    neuron->total_in_weight = 0.0f;
    neuron->threshold_offset = 0.0f;
    
    uint32_t local_seed = seed + id;

    // Heterogeneity: Gaussian distributions (Spec 11)
    float base_resting = NEURON_RESTING_VOLTAGE;
    float base_threshold = NEURON_THRESHOLD;
    
    switch(type) {
        case TYPE_PYRAMIDAL:
            base_threshold = PYRAMIDAL_THRESHOLD; // More excitable
            break;
        case TYPE_INTERNEURON:
            base_resting = INTERNEURON_RESTING; // Faster reset
            base_threshold = INTERNEURON_THRESHOLD;
            break;
        case TYPE_PACEMAKER:
            base_resting = PACEMAKER_RESTING;
            base_threshold = PACEMAKER_THRESHOLD; 
            break;
        case TYPE_PHOTORECEPTOR:
            base_resting = PHOTO_HYPERPOLARIZED;
            base_threshold = PHOTO_THRESHOLD; // Doesn't spike
            break;
        case TYPE_PURKINJE:
            base_resting = PURKINJE_RESTING;
            base_threshold = PURKINJE_THRESHOLD;
            break;
        case TYPE_NOCICEPTOR:
            base_resting = NOCICEPTOR_RESTING;
            base_threshold = NOCICEPTOR_THRESHOLD;
            break;
        default: break;
    }

    neuron->resting_voltage = get_gaussian(&local_seed, base_resting, DEFAULT_VOLTAGE_VAR);
    neuron->activation_threshold = get_gaussian(&local_seed, base_threshold, DEFAULT_VOLTAGE_VAR);
    neuron->current_voltage = neuron->resting_voltage;

    // Spec 11: Metabolic Capacity Variation
    neuron->max_atp = get_gaussian(&local_seed, DEFAULT_MAX_ATP, DEFAULT_ATP_VAR);
    neuron->leak_coeff = get_gaussian(&local_seed, INIT_LEAK_COEFF_MEAN, DEFAULT_LEAK_VAR);
    
    // Randomized structural properties
    neuron->spike_trace = 0.0f;
    neuron->predictive_ticks = 0;
    neuron->vesicles_pool = get_gaussian(&local_seed, MAX_VESICLES, DEFAULT_VESICLES_VAR);

    neuron->energy_ATP = neuron->max_atp;
    neuron->current_voltage = neuron->resting_voltage;
    
    neuron->calcium_level = 0.0f;
    neuron->refractory_time_left = 0.0f;
    neuron->last_spike_tick = 0;
    neuron->spikes_in_last_window = 0;
    neuron->metabolic_wear = 0; // 0.0f packed
    neuron->is_alive = 1;
    neuron->death_reason = DEATH_NONE;
    neuron->internal_phase = 0;
    neuron->dead_ticks = 0;
    
    // Axonal delay is randomized slightly to create asynchronous propagation
    neuron->axonal_delay = (uint8_t)(get_gaussian(&local_seed, INIT_AXONAL_DELAY_MEAN, INIT_AXONAL_DELAY_STD));
    if (neuron->axonal_delay < MIN_AXONAL_DELAY) neuron->axonal_delay = MIN_AXONAL_DELAY; // Minimum 1 tick delay
    neuron->phase_freq = DEFAULT_PHASE_FREQ;
    neuron->astrocyte_id = 0;
    
    float x_f = get_gaussian(&local_seed, DEFAULT_COORD_CENTER, DEFAULT_COORD_VAR);
    float y_f = get_gaussian(&local_seed, DEFAULT_COORD_CENTER, DEFAULT_COORD_VAR);
    float z_f = get_gaussian(&local_seed, DEFAULT_COORD_CENTER, DEFAULT_COORD_VAR);
    
    neuron->x = (uint16_t)(x_f * COORD_SCALE);
    neuron->y = (uint16_t)(y_f * COORD_SCALE);
    neuron->z = (uint16_t)(z_f * COORD_SCALE);

    for (int i = 0; i < NUM_BRANCHES; i++) {
        neuron->branches[i].branch_type = BRANCH_TYPE_EMPTY;
        neuron->branches[i].refractory_timer = 0;
        neuron->branches[i].voltage = pack_voltage(NEURON_RESTING_VOLTAGE);
        neuron->branches[i].nmda_threshold = pack_voltage(DEFAULT_NMDA_THRESHOLD); // 20mV above resting
        neuron->branches[i].local_trace = 0;
        neuron->branches[i].local_inh_trace = 0;
    }
}


void synchronize_device() {
#ifdef USE_CUDA
    cudaDeviceSynchronize();
#endif
}

void cleanup_gpu_resources(void* ptr) {
    if (ptr == nullptr) return;
#ifdef USE_CUDA
    cudaDeviceSynchronize();
    cudaFree(ptr);
#else
    // On CPU, we let Rust's Vec manage its own heap memory via its allocator, 
    // but if we explicitly malloc'd something from C/C++, we'd free it here.
    // Since Rust owns the Vec buffer, we don't call free(ptr) here to avoid double-free/segfaults, 
    // UNLESS we allocated it via cudaMallocManaged equivalent on CPU mock.
    // For pure CPU Rust ownership, this is a no-op.
#endif
}

void debug_get_minicolumn_winner(uint16_t column_id, uint8_t minicolumn_id, float* out_v, uint32_t* out_id) {
#ifdef USE_CUDA
    int winner_idx = column_id * MAX_MINICOLUMNS_PER_COL + minicolumn_id;
    if (winner_idx < 0 || winner_idx >= MAX_WTA_SLOTS) {
        *out_v = 0.0f;
        *out_id = 0;
        return;
    }
    unsigned long long int packed;
    cudaMemcpyFromSymbol(&packed, minicolumn_winners, sizeof(unsigned long long int), winner_idx * sizeof(unsigned long long int));
    
    uint32_t v_bits = (uint32_t)(packed >> WTA_VOLTAGE_SHIFT_BITS);
    float tmp_v;
    memcpy(&tmp_v, &v_bits, sizeof(float));
    *out_v = tmp_v - WTA_VOLTAGE_SHIFT;
    
    uint32_t inv_id = (uint32_t)((packed >> WTA_ID_SHIFT) & WTA_ID_MASK);
    *out_id = WTA_ID_MASK - inv_id;
#else
    // CPU fallback is not supported for this global symbol logic right now
    (void)column_id;
    (void)minicolumn_id;
    *out_v = 0.0f;
    *out_id = 0;
#endif
}

} // extern "C"

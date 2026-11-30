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
__device__ void atomic_add_packed_voltage(uint16_t* address, float voltage_impact) {
    uint16_t assumed, old = *address;
    do {
        assumed = old;
        float current_v = unpack_voltage(assumed);
        current_v += voltage_impact;
        current_v = fmaxf(VOLTAGE_MIN_CLAMP, fminf(current_v, VOLTAGE_MAX_CLAMP)); // Saturation limit (Spec 2.2)
        uint16_t new_val = pack_voltage(current_v);
        old = atomicCAS(address, assumed, new_val);
    } while (assumed != old);
}

// Lock-free CAS max for branch local_trace on excitatory delivery
__device__ inline void atomic_max_local_trace(Compartment* b, uint8_t new_trace) {
    if (b->local_trace >= new_trace) return;
    // nmda_threshold (2B) + local_trace (1B) + _pad (1B) form a 4-byte aligned word at offset 4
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
#else
#include <atomic>
static inline void atomic_add_packed_voltage(uint16_t* address, float voltage_impact) {
    std::atomic<uint16_t>* atomic_addr = reinterpret_cast<std::atomic<uint16_t>*>(address);
    uint16_t old = atomic_addr->load(std::memory_order_relaxed);
    while (true) {
        float current_v = unpack_voltage(old);
        current_v += voltage_impact;
        current_v = current_v > VOLTAGE_MAX_CLAMP ? VOLTAGE_MAX_CLAMP : (current_v < VOLTAGE_MIN_CLAMP ? VOLTAGE_MIN_CLAMP : current_v); // Saturation limit (Spec 2.2)
        uint16_t new_val = pack_voltage(current_v);
        if (atomic_addr->compare_exchange_weak(old, new_val, std::memory_order_relaxed)) {
            break;
        }
    }
}

// Lock-free atomic max for CPU Rayon dendritic local_trace updates
static inline void atomic_max_local_trace(Compartment* b, uint8_t new_trace) {
    std::atomic<uint8_t>* trace_addr = reinterpret_cast<std::atomic<uint8_t>*>(&b->local_trace);
    uint8_t cur = trace_addr->load(std::memory_order_relaxed);
    while (new_trace > cur && !trace_addr->compare_exchange_weak(cur, new_trace, std::memory_order_relaxed)) {}
}
#endif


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
}

// Atomic function: metabolism
static inline __device__ void update_metabolism(BaseNeuron* n, Environment env, uint32_t current_tick) {
    if (current_tick == DEBUG_METABOLISM_LOG_TICK && n->id == 0) {
        printf("Neuron 0 ATP: %f, Leak: %f\n", n->energy_ATP, BASELINE_LEAK_RATE);
    }

    if (!n->is_alive) {
        n->dead_ticks += 1;
        if (n->dead_ticks >= RESURRECTION_TICK_DELAY) {
            // Phoenix Resurrection
            n->is_alive = 1;
            n->calcium_level = 0.0f;
            n->energy_ATP = n->max_atp; // Phoenix Energy Boost (v0.4.7) - Guaranteed full charge
            n->current_voltage = n->resting_voltage;
            n->dead_ticks = 0;
            n->death_reason = DEATH_NONE;
        }
        return;
    }

    // Advance 8-bit circular oscillator (0..255) used for phase-resonance synaptic gating
    n->internal_phase = (n->internal_phase + 1) % PHASE_CYCLE_PERIOD;

    // Phase 40: Recovery (Asymptotic to max_atp)
    float atp_gap = n->max_atp - n->energy_ATP;
    if (atp_gap > 0.0f) {
        // Recovery slows down as it reaches max_atp, and is dependent on oxygen
        n->energy_ATP += (ATP_RECOVERY_RATE * env.wakefulness_multiplier * env.global_oxygen_level) * (atp_gap / (n->max_atp * ATP_RECOVERY_HALF_SCALE));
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
    
    // Fast proxy for incoming activity cost (1/10th of spike cost for processing signals)
    // Avoids atomic collisions from thousands of incoming synapses
    float active_processing_cost = (n->spikes_in_last_window * ACTIVE_PROCESSING_ATP_COST);
    
    float passive_drain = BASELINE_LEAK_RATE + hypoxia_penalty + active_processing_cost;
    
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

static inline __device__ void evaluate_branches(BaseNeuron* n) {
    #pragma unroll
    for (int i = 0; i < NUM_BRANCHES; i++) {
        if (!(n->active_branches_mask & (1 << i))) continue;
        
        Compartment* b = &n->branches[i];
        if (b->branch_type == BRANCH_TYPE_EMPTY) continue;

        b->local_trace = (uint8_t)((float)b->local_trace * BRANCH_TRACE_DECAY);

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
#ifndef USE_CUDA
                if (n->id == DEBUG_DISTAL_LOG_NEURON_ID) printf("Distal branch triggered. V before: %.2f\n", n->current_voltage);
#endif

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
            
            // Metabolic Cost
            n->energy_ATP -= ATP_SPIKE_COST;
            n->calcium_level += CALCIUM_SPIKE_GAIN;
            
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

static inline __device__ void process_synapse(Synapse* s, BaseNeuron* source, BaseNeuron* target, float ltp_mult, float ltd_mult, uint32_t current_tick) {
    // Phase 40 Performance: Early exit for dead neural pathways
    if (!source->is_alive || !target->is_alive) {
        s->weight = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(s->weight, MAX_SYNAPSE_WEIGHT));
        return;
    }

    uint8_t is_myelinated = (s->flags & SYNAPSE_FLAG_MYELINATED) != 0;
    uint8_t is_photoreceptor = (s->flags & SYNAPSE_FLAG_PHOTORECEPTOR) != 0;
    uint8_t is_inhibitory = (s->flags & SYNAPSE_FLAG_INHIBITORY) != 0;
    
    bool just_fired_this_tick = false;
    bool delivered_this_tick = false; // B8: Gates LTD to fire at most once per presynaptic delivery

    // Smart Branching: Only read deeper memory if there's actual activity
    uint32_t src_last_spike = source->last_spike_tick; // Single read
    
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
            bool reliability_failed = false;
            if (s->weight < SYNAPSE_RELIABILITY_THRESHOLD) {
                float failure_roll = (float)((current_tick + s->source_id + s->target_id) % RANDOM_MODULO_BASE) / (float)RANDOM_MODULO_BASE;
                if (failure_roll > SYNAPSE_RELIABILITY_THRESHOLD) {
                    s->neurotransmitter_buffer *= SYNAPSE_RELIABILITY_PENALTY;
                    reliability_failed = true;
                }
            }

            if (!reliability_failed) {
                if (s->neurotransmitter_buffer > MAX_VESICLES) s->neurotransmitter_buffer = MAX_VESICLES;
                s->weight = fmaxf(MIN_SYNAPSE_WEIGHT, fminf(s->weight, MAX_SYNAPSE_WEIGHT));

                // Receptor Saturation (decoupled from dopamine) & one-shot cleft clearance
                float available_chemical = s->neurotransmitter_buffer;
                float receptor_limit = s->weight;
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
                int branch_id = s->flags & SYNAPSE_BRANCH_MASK;

                if (is_inhibitory) {
                    atomic_add_packed_voltage(&target->branches[branch_id].voltage, -voltage_impact);
                    if (branch_id <= PROXIMAL_BRANCH_MAX_ID) {
                        // B3: Perisomatic GABA_A shunting directly hyperpolarizes soma
                        atomicAdd(&target->current_voltage, -fminf(MAX_PERISOMATIC_SHUNT_MV, voltage_impact * BASAL_SOMA_GAIN));
                    }
                } else {
                    atomic_add_packed_voltage(&target->branches[branch_id].voltage, voltage_impact);
                    if (voltage_impact > 0.0f) {
                        // B5: Sub-NMDA EPSP trace (0..128) recorded upon excitatory delivery
                        uint8_t bump = (uint8_t)fminf(SUB_NMDA_TRACE_MAX, fmaxf(EPSP_TRACE_MIN, voltage_impact * EPSP_TRACE_SCALE));
                        atomic_max_local_trace(&target->branches[branch_id], bump);
                    }
                }
            }
        }
    }

    // Phase 45: Spike-Timing-Dependent Plasticity (STDP) with Dopamine Modulation
    // Trace-based LTP (Potentiation)
    if (ltp_mult != 0.0f) {
        if (!is_inhibitory && target->last_spike_tick == current_tick) {
            if (src_last_spike > 0 && src_last_spike < target->last_spike_tick) {
                int branch_id = s->flags & SYNAPSE_BRANCH_MASK;
                float branch_activity = (float)target->branches[branch_id].local_trace / LOCAL_TRACE_MAX_F;
                float src_trace = source->spike_trace; 
                
                if (ltp_mult > 0.0f) {
                    // Diminishing returns for LTP near max weight
                    float head_room = (MAX_SYNAPSE_WEIGHT - s->weight) / MAX_SYNAPSE_WEIGHT;
                    s->weight += src_trace * branch_activity * ltp_mult * head_room;
                } else {
                    // Anti-Hebbian (Punishment): Strongly depress causal firing
                    float weight_factor = s->weight / MAX_SYNAPSE_WEIGHT;
                    // ltp_mult is negative during punishment, so adding it decreases weight
                    s->weight += src_trace * branch_activity * ltp_mult * (STDP_PUNISH_LTP_BASE + weight_factor * STDP_PUNISH_LTP_WEIGHT_GAIN);
                }
            }
        }
    }

    // Trace-based LTD (Depression): strictly gated on delivered_this_tick (fires at most once per spike)
    if (ltd_mult != 0.0f && delivered_this_tick && !is_inhibitory) {
        if (src_last_spike > 0 && target->last_spike_tick < src_last_spike) {
            int branch_id = s->flags & SYNAPSE_BRANCH_MASK;
            float branch_activity = (float)target->branches[branch_id].local_trace / LOCAL_TRACE_MAX_F;
            
            if (ltd_mult > 0.0f) {
                // Stronger LTD for heavier weights
                float weight_factor = s->weight / MAX_SYNAPSE_WEIGHT;
                if (s->weight < STDP_LTD_DAMP_THRESHOLD) {
                    s->weight -= target->spike_trace * branch_activity * ltd_mult * (1.0f + weight_factor);
                } else {
                    s->weight -= target->spike_trace * branch_activity * ltd_mult * STDP_LTD_HIGH_WEIGHT_DAMP * (1.0f + weight_factor);
                }
            } else {
                // Anti-Hebbian (Punishment): Potentiate acausal firing
                float head_room = (MAX_SYNAPSE_WEIGHT - s->weight) / MAX_SYNAPSE_WEIGHT;
                // ltd_mult is negative during punishment, so subtracting it increases weight
                // Reduce the potentiation to avoid weight explosion during punishment
                s->weight -= target->spike_trace * branch_activity * ltd_mult * head_room * STDP_PUNISH_LTD_SCALE; 
            }
        }
    }

    // Homeostatic Scaling of Weights (Phase 23)
    if (target->spikes_in_last_window > SYNAPSE_SCALING_HIGH) {
        s->weight -= SYNAPSE_PENALTY;
    } else if (target->spikes_in_last_window < SYNAPSE_SCALING_LOW && s->weight < SYNAPSE_RECOVERY_MAX_WEIGHT) {
        s->weight += SYNAPSE_RECOVERY;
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
        if (n->dead_ticks >= RESURRECTION_TICK_DELAY) {
            n->is_alive = 1;
            n->calcium_level = 0.0f;
            n->energy_ATP = n->max_atp;
            n->current_voltage = n->resting_voltage;
            n->dead_ticks = 0;
            n->death_reason = 0;
        }
        return;
    }

    n->status_flags &= ~FLAG_IS_INHIBITED;
    n->spike_trace *= STDP_TRACE_DECAY;

    update_metabolism(n, env, current_tick);
    update_calcium(n, current_tick);
    evaluate_branches(n);
    
    // Thermal Noise
    n->current_voltage += get_thermal_noise(n->id, current_tick, env.thermal_noise_scale);
    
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

    // Pre-calculate STDP multipliers to save cycles in inner loop
    // Allow negative dopamine (punishment) to reverse STDP (Anti-Hebbian learning)
    float ltp_mult = local_learning_rate * STDP_BASE_LTP_GAIN * local_dopamine;
    float ltd_mult = local_learning_rate * STDP_BASE_LTD_GAIN * local_dopamine;

    process_synapse(s, &neurons[s->source_id], &neurons[s->target_id], ltp_mult, ltd_mult, current_tick);
}

// --- MACRO BIOLOGY SERVICES ---

__global__ void astrocyte_neurons_kernel(BaseNeuron* neurons, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    
    BaseNeuron* n = &neurons[idx];
    if (n->is_alive && n->energy_ATP < ASTROCYTE_CLEAN_THRESHOLD) {
        n->energy_ATP += ASTROCYTE_ATP_SUPPLY;
        if (n->energy_ATP > n->max_atp) {
            n->energy_ATP = n->max_atp;
        }
    }
    n->spikes_in_last_window = 0; // Reset homeostatic counter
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
        BaseNeuron* n = &neurons[i];
        if (n->is_alive && n->energy_ATP < ASTROCYTE_CLEAN_THRESHOLD) {
            n->energy_ATP += ASTROCYTE_ATP_SUPPLY;
            if (n->energy_ATP > n->max_atp) {
                n->energy_ATP = n->max_atp;
            }
        }
        n->spikes_in_last_window = 0;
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
            if (neuron->dead_ticks >= RESURRECTION_TICK_DELAY) {
                neuron->is_alive = 1;
                neuron->calcium_level = 0.0f;
                neuron->energy_ATP = neuron->max_atp; 
                neuron->current_voltage = neuron->resting_voltage;
                neuron->dead_ticks = 0;
                neuron->death_reason = 0;
            }
            return;
        }

        neuron->spike_trace *= STDP_TRACE_DECAY;
        update_metabolism(neuron, env, current_tick);
        update_calcium(neuron, current_tick);
        evaluate_branches(neuron);
        
        neuron->current_voltage += get_thermal_noise(neuron->id, current_tick, env.thermal_noise_scale);
    }

    void tick_neuron_spike_cpu(BaseNeuron* neuron, Environment env, uint32_t current_tick) {
        if (!neuron->is_alive) return;
        if ((neuron->status_flags & FLAG_IS_INHIBITED) != 0) return; // FLAG_IS_INHIBITED
        process_spike(neuron, env, current_tick);
    }

    void tick_neuron_prepare_cpu_batch(BaseNeuron* neurons, int count, Environment env, uint32_t current_tick) {
        for (int i = 0; i < count; i++) {
            if (!neurons[i].is_alive) {
                neurons[i].spike_trace = 0.0f;
                neurons[i].predictive_ticks = 0;
                neurons[i].dead_ticks += 1;
                if (neurons[i].dead_ticks >= RESURRECTION_TICK_DELAY) {
                    neurons[i].is_alive = 1;
                    neurons[i].calcium_level = 0.0f;
                    neurons[i].energy_ATP = neurons[i].max_atp; 
                    neurons[i].current_voltage = neurons[i].resting_voltage;
                    neurons[i].dead_ticks = 0;
                    neurons[i].death_reason = 0;
                }
                continue;
            }

            neurons[i].spike_trace *= STDP_TRACE_DECAY;
            update_metabolism(&neurons[i], env, current_tick);
            update_calcium(&neurons[i], current_tick);
            evaluate_branches(&neurons[i]);
            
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
        
        float ltp_mult = env.stdp_learning_rate * STDP_BASE_LTP_GAIN * env.dopamine_multiplier;
        float ltd_mult = env.stdp_learning_rate * STDP_BASE_LTD_GAIN * env.dopamine_multiplier;
        
        process_synapse(synapse, &neurons[synapse->source_id], &neurons[synapse->target_id], ltp_mult, ltd_mult, current_tick);
    }

    void tick_synapses_cpu_batch(Synapse* synapses, int count, BaseNeuron* neurons, Environment env, uint32_t current_tick) {
        float ltp_mult = env.stdp_learning_rate * STDP_BASE_LTP_GAIN * env.dopamine_multiplier;
        float ltd_mult = env.stdp_learning_rate * STDP_BASE_LTD_GAIN * env.dopamine_multiplier;
        
        for (int i = 0; i < count; i++) {
            Synapse* s = &synapses[i];
            if (s->weight < 0.0f) continue;
            process_synapse(s, &neurons[s->source_id], &neurons[s->target_id], ltp_mult, ltd_mult, current_tick);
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
        neuron->branches[i]._pad = 0;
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

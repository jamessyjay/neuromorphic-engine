use std::collections::VecDeque;
use serde::{Serialize, Deserialize};
use crate::engine::constants::{
    CRITIC_DEFAULT_GAMMA, CRITIC_DEFAULT_VALUE_LR, CRITIC_DEFAULT_WINDOW, CRITIC_PARAM_MAX,
    CRITIC_PARAM_MIN, DEFAULT_DOPAMINE, DEFAULT_GLUCOSE, DEFAULT_OXYGEN, DOPAMINE_WASHOUT_DECAY,
    MOZAFARI_A_P_MINUS, MOZAFARI_A_P_PLUS, MOZAFARI_A_R_MINUS, MOZAFARI_A_R_PLUS,
    MOZAFARI_COLD_START_PHI_P, MOZAFARI_COLD_START_PHI_R, NURSERY_PROTECTION_TICKS,
    WAKEFULNESS_BASELINE, WAKEFULNESS_MAX_MULTIPLIER,
};
use crate::engine::ffi::Environment;

pub struct EnvironmentRegulator {
    current_oxygen: f32,
    current_glucose: f32,
}

impl Default for EnvironmentRegulator {
    fn default() -> Self {
        Self::new()
    }
}

impl EnvironmentRegulator {
    pub fn new() -> Self {
        Self {
            current_oxygen: DEFAULT_OXYGEN,
            current_glucose: DEFAULT_GLUCOSE,
        }
    }

    pub fn update_and_get(&mut self, _last_tick_duration_ms: f32, current_tick: u32, base_env: &Environment) -> Environment {
        // Phase 18 Fix: Emergency Metabolic Equilibrium Fix - Decouple from wall-clock
        self.current_oxygen = DEFAULT_OXYGEN;
        self.current_glucose = DEFAULT_GLUCOSE;

        // Circadian Drive: Wakefulness multiplier decays from max to baseline over nursery window
        let wakefulness_span = WAKEFULNESS_MAX_MULTIPLIER - WAKEFULNESS_BASELINE;
        let wakefulness_multiplier = if current_tick <= NURSERY_PROTECTION_TICKS {
            WAKEFULNESS_MAX_MULTIPLIER
                - ((current_tick as f32) / (NURSERY_PROTECTION_TICKS as f32)) * wakefulness_span
        } else {
            WAKEFULNESS_BASELINE
        };

        // Return new environment state
        Environment {
            global_oxygen_level: self.current_oxygen,
            global_glucose_level: self.current_glucose,
            // Decay dopamine back toward baseline
            dopamine_multiplier: DEFAULT_DOPAMINE
                + (base_env.dopamine_multiplier - DEFAULT_DOPAMINE) * DOPAMINE_WASHOUT_DECAY,
            toxin_levels: base_env.toxin_levels,
            light_level: base_env.light_level,
            stdp_learning_rate: base_env.stdp_learning_rate,
            wakefulness_multiplier,
            thermal_noise_scale: base_env.thermal_noise_scale,
        }
    }
}

/// TD(0) reward-prediction-error critic with Mozafari et al. (2019) adaptive hit/miss scaling.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RewardCritic {
    /// Temporal discount factor gamma in [0, 1]
    gamma: f32,
    /// TD(0) value baseline learning rate alpha_v in [0, 1]
    value_lr: f32,
    /// Previous state value V(t-1) / running baseline estimate
    prev_value: f32,
    /// Most recent TD reward prediction error delta_DA
    last_rpe: f32,
    /// Successful trial count within sliding window
    hits: usize,
    /// Missed trial count within sliding window
    misses: usize,
    /// Maximum capacity N of the sliding outcome window
    window_size: usize,
    /// Sliding ring buffer of recent outcomes (true = hit, false = miss)
    history: VecDeque<bool>,
}

impl Default for RewardCritic {
    fn default() -> Self {
        Self::new()
    }
}

impl RewardCritic {
    /// Creates a critic with default TD(0) and Mozafari sliding-window parameters.
    pub fn new() -> Self {
        Self::with_params(CRITIC_DEFAULT_GAMMA, CRITIC_DEFAULT_VALUE_LR, CRITIC_DEFAULT_WINDOW)
    }

    /// Creates a critic with clamped discount/learning rates and non-zero sliding window.
    pub fn with_params(gamma: f32, value_lr: f32, window_size: usize) -> Self {
        let clamped_window = window_size.max(1);
        let safe_gamma = if gamma.is_finite() { gamma } else { CRITIC_DEFAULT_GAMMA };
        let safe_lr = if value_lr.is_finite() { value_lr } else { CRITIC_DEFAULT_VALUE_LR };
        Self {
            gamma: safe_gamma.clamp(CRITIC_PARAM_MIN, CRITIC_PARAM_MAX),
            value_lr: safe_lr.clamp(CRITIC_PARAM_MIN, CRITIC_PARAM_MAX),
            prev_value: 0.0,
            last_rpe: 0.0,
            hits: 0,
            misses: 0,
            window_size: clamped_window,
            history: VecDeque::with_capacity(clamped_window),
        }
    }

    /// Computes TD reward prediction error delta_DA = r + gamma * V(t) - V(t-1) and advances V(t-1).
    pub fn compute_td_rpe(&mut self, reward: f32, current_value: f32) -> f32 {
        let delta_da = reward + self.gamma * current_value - self.prev_value;
        self.prev_value = current_value;
        self.last_rpe = delta_da;
        delta_da
    }

    /// Records an optional trial outcome, updates internal TD(0) baseline, and returns Mozafari-scaled RPE.
    pub fn step(&mut self, reward: f32, outcome: Option<bool>) -> f32 {
        if let Some(hit) = outcome {
            self.record_outcome(hit);
        }
        let v_est = self.prev_value;
        // TD(0) error against internal value estimate: delta_DA = r + gamma * V - V
        let delta_da = reward + self.gamma * v_est - v_est;
        self.prev_value = v_est + self.value_lr * delta_da;
        self.last_rpe = delta_da;
        let (phi_r, phi_p) = self.scaling_factors();
        if delta_da >= 0.0 {
            delta_da * phi_r
        } else {
            delta_da * phi_p
        }
    }

    /// Appends one outcome to the bounded sliding window, updating hit/miss counts in O(1).
    pub fn record_outcome(&mut self, hit: bool) {
        if self.history.len() == self.window_size {
            if let Some(evicted) = self.history.pop_front() {
                if evicted {
                    self.hits -= 1;
                } else {
                    self.misses -= 1;
                }
            }
        }
        self.history.push_back(hit);
        if hit {
            self.hits += 1;
        } else {
            self.misses += 1;
        }
    }

    /// Records a successful trial outcome in the sliding window.
    pub fn record_hit(&mut self) {
        self.record_outcome(true);
    }

    /// Records a missed trial outcome in the sliding window.
    pub fn record_miss(&mut self) {
        self.record_outcome(false);
    }

    /// Returns Mozafari adaptive factors (phi_r = N_miss / N, phi_p = N_hit / N) with N == 0 guard.
    pub fn scaling_factors(&self) -> (f32, f32) {
        let total = self.hits + self.misses;
        if total == 0 {
            return (MOZAFARI_COLD_START_PHI_R, MOZAFARI_COLD_START_PHI_P);
        }
        let n = total as f32;
        (self.misses as f32 / n, self.hits as f32 / n)
    }

    /// Computes Mozafari asymmetric R-STDP weight delta for reward/punishment and causal/acausal polarity.
    pub fn mozafari_delta(&self, is_reward: bool, is_causal: bool) -> f32 {
        let (phi_r, phi_p) = self.scaling_factors();
        if is_reward {
            phi_r * if is_causal { MOZAFARI_A_R_PLUS } else { MOZAFARI_A_R_MINUS }
        } else {
            phi_p * if is_causal { MOZAFARI_A_P_MINUS } else { MOZAFARI_A_P_PLUS }
        }
    }

    /// Resets value estimate, RPE, and sliding outcome window while preserving hyperparameters.
    pub fn reset(&mut self) {
        self.prev_value = 0.0;
        self.last_rpe = 0.0;
        self.hits = 0;
        self.misses = 0;
        self.history.clear();
    }

    /// Returns temporal discount factor gamma.
    pub fn gamma(&self) -> f32 {
        self.gamma
    }

    /// Returns the stored previous state value V(t-1).
    pub fn prev_value(&self) -> f32 {
        self.prev_value
    }

    /// Returns the most recently computed TD RPE delta_DA.
    pub fn last_rpe(&self) -> f32 {
        self.last_rpe
    }

    /// Returns hit count in the active sliding window.
    pub fn hits(&self) -> usize {
        self.hits
    }

    /// Returns miss count in the active sliding window.
    pub fn misses(&self) -> usize {
        self.misses
    }

    /// Returns total recorded outcomes N = hits + misses in the active sliding window.
    pub fn total_outcomes(&self) -> usize {
        self.hits + self.misses
    }

    /// Returns sliding-window hit accuracy in [0, 1] (0.0 when N == 0).
    pub fn accuracy(&self) -> f32 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f32 / total as f32
        }
    }
}

#[cfg(test)]
mod environment_tests {
    use super::*;

    /// Verifies cold-start zero-division guard when no outcomes have been recorded (N == 0).
    #[test]
    fn test_reward_critic_zero_division_guard() {
        let critic = RewardCritic::new();
        assert_eq!(critic.total_outcomes(), 0);
        assert_eq!(critic.accuracy(), 0.0);
        assert_eq!(
            critic.scaling_factors(),
            (MOZAFARI_COLD_START_PHI_R, MOZAFARI_COLD_START_PHI_P)
        );
    }

    /// Verifies sliding-window eviction maintains N == window_size and exact (phi_r, phi_p) sums to 1.0.
    #[test]
    fn test_reward_critic_sliding_window_scaling() {
        let mut critic = RewardCritic::with_params(CRITIC_DEFAULT_GAMMA, CRITIC_DEFAULT_VALUE_LR, 4);
        critic.record_miss();
        critic.record_miss();
        critic.record_hit();
        critic.record_hit();
        assert_eq!(critic.scaling_factors(), (0.5, 0.5));

        // Evict the two initial misses by recording two more hits -> 4 hits, 0 misses.
        critic.record_hit();
        critic.record_hit();
        assert_eq!(critic.total_outcomes(), 4);
        assert_eq!(critic.hits(), 4);
        assert_eq!(critic.misses(), 0);
        assert_eq!(critic.scaling_factors(), (0.0, 1.0));
        assert!((critic.accuracy() - 1.0).abs() < 1e-6);
    }

    /// Verifies exact TD RPE formula delta_DA = r + gamma * V(t) - V(t-1).
    #[test]
    fn test_reward_critic_td_rpe_exact_math() {
        let mut critic = RewardCritic::with_params(0.9, 0.1, 10);
        let rpe1 = critic.compute_td_rpe(1.0, 2.0);
        assert!((rpe1 - (1.0 + 0.9 * 2.0 - 0.0)).abs() < 1e-6);
        assert!((critic.prev_value() - 2.0).abs() < 1e-6);

        let rpe2 = critic.compute_td_rpe(0.5, 3.0);
        assert!((rpe2 - (0.5 + 0.9 * 3.0 - 2.0)).abs() < 1e-6);
        assert!((critic.last_rpe() - rpe2).abs() < 1e-6);
    }

    /// Verifies internal TD(0) step updates value baseline and scales RPE by adaptive (phi_r, phi_p).
    #[test]
    fn test_reward_critic_step_value_updates() {
        let mut critic = RewardCritic::with_params(0.95, 0.2, 10);
        let scaled1 = critic.step(1.0, Some(false));
        assert!((scaled1 - 1.0).abs() < 1e-6);
        assert!((critic.prev_value() - 0.2).abs() < 1e-6);

        let scaled2 = critic.step(1.0, Some(true));
        // With 1 hit and 1 miss, phi_r = 0.5; delta_da = 1.0 + (0.95 - 1.0) * 0.2 = 0.99.
        assert!((critic.last_rpe() - 0.99).abs() < 1e-5);
        assert!((scaled2 - 0.99 * 0.5).abs() < 1e-5);

        critic.reset();
        assert_eq!(critic.total_outcomes(), 0);
        assert_eq!(critic.prev_value(), 0.0);
        assert_eq!(critic.last_rpe(), 0.0);
    }

    /// Verifies Mozafari asymmetric reward/punishment polarity scaling matches Table 3 constants.
    #[test]
    fn test_reward_critic_mozafari_delta_asymmetry() {
        let mut critic = RewardCritic::with_params(0.95, 0.1, 4);
        critic.record_hit();
        critic.record_miss();
        critic.record_miss();
        critic.record_miss();
        // 3 misses, 1 hit -> phi_r = 0.75, phi_p = 0.25.
        assert!((critic.mozafari_delta(true, true) - 0.75 * MOZAFARI_A_R_PLUS).abs() < 1e-7);
        assert!((critic.mozafari_delta(true, false) - 0.75 * MOZAFARI_A_R_MINUS).abs() < 1e-7);
        assert!((critic.mozafari_delta(false, true) - 0.25 * MOZAFARI_A_P_MINUS).abs() < 1e-7);
        assert!((critic.mozafari_delta(false, false) - 0.25 * MOZAFARI_A_P_PLUS).abs() < 1e-7);
        assert!(MOZAFARI_A_P_PLUS.abs() < MOZAFARI_A_R_PLUS.abs());
    }

    /// Verifies RewardCritic::with_params sanitizes NaN/Inf inputs and zero window size.
    #[test]
    fn test_reward_critic_sanitizes_non_finite_params() {
        let mut critic = RewardCritic::with_params(f32::NAN, f32::NAN, 0);
        assert!((critic.gamma() - CRITIC_DEFAULT_GAMMA).abs() < 1e-6);
        assert!((critic.value_lr - CRITIC_DEFAULT_VALUE_LR).abs() < 1e-6);
        assert_eq!(critic.window_size, 1);

        let scaled = critic.step(1.0, Some(true));
        assert!(scaled.is_finite());
        assert!(critic.prev_value().is_finite());
        assert!(critic.last_rpe().is_finite());

        let inf_critic = RewardCritic::with_params(f32::INFINITY, f32::NEG_INFINITY, 2);
        assert!((inf_critic.gamma() - CRITIC_DEFAULT_GAMMA).abs() < 1e-6);
        assert!((inf_critic.value_lr - CRITIC_DEFAULT_VALUE_LR).abs() < 1e-6);
    }
}

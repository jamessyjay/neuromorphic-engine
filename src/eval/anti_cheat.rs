use crate::engine::ffi::{BaseNeuron, Compartment, Environment, Synapse};
use serde::{Deserialize, Serialize};
use std::mem::{align_of, size_of};

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalProtocolFlags {
    pub manual_trace_injection: bool,
    pub babbling_jolts_enabled: bool,
    pub teacher_forcing_enabled: bool,
    pub external_classifier_used: bool,
    pub trial_state_resets: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AntiCheatViolation {
    pub rule: String,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AntiCheatReport {
    pub passed: bool,
    pub violations: Vec<AntiCheatViolation>,
}

pub fn layouts_valid() -> bool {
    size_of::<BaseNeuron>() == 256
        && align_of::<BaseNeuron>() == 64
        && size_of::<Compartment>() == 8
        && size_of::<Synapse>() == 28
}

pub fn env_bounds_valid(env: &Environment) -> bool {
    env.global_oxygen_level.is_finite()
        && (0.0..=1.0).contains(&env.global_oxygen_level)
        && env.global_glucose_level.is_finite()
        && (0.0..=1.0).contains(&env.global_glucose_level)
}

pub fn audit_environment_and_layouts(
    env: &Environment,
    flags: &EvalProtocolFlags,
) -> AntiCheatReport {
    let mut violations = Vec::new();

    if !layouts_valid() {
        violations.push(AntiCheatViolation {
            rule: "Struct Layout Parity".to_string(),
            detail: format!(
                "BaseNeuron={}B (align {}B), Compartment={}B, Synapse={}B; expected 256B (align 64B), 8B, 28B",
                size_of::<BaseNeuron>(),
                align_of::<BaseNeuron>(),
                size_of::<Compartment>(),
                size_of::<Synapse>(),
            ),
        });
    }

    if !(env.global_oxygen_level.is_finite() && (0.0..=1.0).contains(&env.global_oxygen_level)) {
        violations.push(AntiCheatViolation {
            rule: "Rule 6: Physical Environment Constants".to_string(),
            detail: format!(
                "global_oxygen_level={} is outside [0.0, 1.0]",
                env.global_oxygen_level
            ),
        });
    }

    if !(env.global_glucose_level.is_finite() && (0.0..=1.0).contains(&env.global_glucose_level)) {
        violations.push(AntiCheatViolation {
            rule: "Rule 6: Physical Environment Constants".to_string(),
            detail: format!(
                "global_glucose_level={} is outside [0.0, 1.0]",
                env.global_glucose_level
            ),
        });
    }

    let flag_checks = [
        (
            flags.manual_trace_injection,
            "Rule 1: No Manual Trace/State Injection",
            "manual_trace_injection flag is enabled",
        ),
        (
            flags.babbling_jolts_enabled,
            "Rule 2: No Stochastic Babbling Voltage Jolts",
            "babbling_jolts_enabled flag is enabled",
        ),
        (
            flags.teacher_forcing_enabled,
            "Rule 3: No Teacher-Forcing Current",
            "teacher_forcing_enabled flag is enabled",
        ),
        (
            flags.external_classifier_used,
            "Rule 4: No External Classifiers",
            "external_classifier_used flag is enabled",
        ),
        (
            flags.trial_state_resets,
            "Rule 5: No Trial-Boundary State Resets",
            "trial_state_resets flag is enabled",
        ),
    ];

    for (violated, rule, detail) in flag_checks {
        if violated {
            violations.push(AntiCheatViolation {
                rule: rule.to_string(),
                detail: detail.to_string(),
            });
        }
    }

    AntiCheatReport {
        passed: violations.is_empty(),
        violations,
    }
}

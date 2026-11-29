use crate::eval::anti_cheat::AntiCheatReport;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricCheck {
    pub name: String,
    pub value: String,
    pub target: String,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AxisScore {
    pub id: u8,
    pub name: String,
    pub max_points: f32,
    pub earned_points: f32,
    pub passed: bool,
    pub status: String,
    pub metrics: Vec<MetricCheck>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MaturityBand {
    BrokenPhysics,
    ValidSimulator,
    ContinualLearner,
    HumanLikeEdgeLearner,
}

impl MaturityBand {
    pub fn from_score(score: f32) -> Self {
        if score < 40.0 {
            Self::BrokenPhysics
        } else if score < 65.0 {
            Self::ValidSimulator
        } else if score < 85.0 {
            Self::ContinualLearner
        } else {
            Self::HumanLikeEdgeLearner
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalScorecard {
    pub tier: u8,
    pub generated_unix_secs: u64,
    pub anti_cheat: AntiCheatReport,
    pub axes: Vec<AxisScore>,
    pub total_score: f32,
    pub maturity_band: MaturityBand,
}

impl EvalScorecard {
    pub fn from_results(tier: u8, anti_cheat: AntiCheatReport, axes: Vec<AxisScore>) -> Self {
        let generated_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let raw_total: f32 = axes.iter().map(|a| a.earned_points).sum();
        let total_score = raw_total.clamp(0.0, 100.0);
        let maturity_band = MaturityBand::from_score(total_score);

        Self {
            tier,
            generated_unix_secs,
            anti_cheat,
            axes,
            total_score,
            maturity_band,
        }
    }

    pub fn save_json(&self, path: &str) -> Result<(), Box<dyn std::error::Error>> {
        let p = Path::new(path);
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(p, json)?;
        Ok(())
    }

    pub fn print_summary(&self) {
        println!(
            "\n=== Evaluation Scorecard (Tier {}) ===",
            self.tier
        );
        println!(
            "Anti-Cheat Audit: {} ({} violations)",
            if self.anti_cheat.passed { "PASS" } else { "FAIL" },
            self.anti_cheat.violations.len()
        );
        for v in &self.anti_cheat.violations {
            println!("  - [VIOLATION] {}: {}", v.rule, v.detail);
        }
        for axis in &self.axes {
            println!(
                "Axis {}: {} — {:.1}/{:.1} pts [{}]",
                axis.id, axis.name, axis.earned_points, axis.max_points, axis.status
            );
            for m in &axis.metrics {
                println!(
                    "    [{}] {}: {} (target: {})",
                    if m.passed { "PASS" } else { "FAIL" },
                    m.name,
                    m.value,
                    m.target
                );
            }
        }
        println!(
            "Total Score: {:.1}/100.0 | Maturity Band: {:?}",
            self.total_score, self.maturity_band
        );
    }
}

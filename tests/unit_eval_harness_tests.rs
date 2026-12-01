use neuromorphic_engine::engine::ffi::Environment;
use neuromorphic_engine::eval::anti_cheat::{audit_environment_and_layouts, EvalProtocolFlags};
use neuromorphic_engine::eval::run_eval_tier;
use neuromorphic_engine::eval::scorecard::{AxisScore, EvalScorecard, MaturityBand, MetricCheck};

fn physical_env() -> Environment {
    Environment {
        global_oxygen_level: 1.0,
        global_glucose_level: 1.0,
        dopamine_multiplier: 1.0,
        toxin_levels: 0.0,
        light_level: 0.0,
        stdp_learning_rate: 0.01,
        wakefulness_multiplier: 1.0,
        thermal_noise_scale: 0.0,
    }
}

/// Verifies 7-axis scorecard aggregation, maturity band boundaries, and JSON round-trip serialization.
#[test]
fn test_scorecard_aggregation_bands_and_json_roundtrip() {
    assert_eq!(MaturityBand::from_score(0.0), MaturityBand::BrokenPhysics);
    assert_eq!(MaturityBand::from_score(39.9), MaturityBand::BrokenPhysics);
    assert_eq!(MaturityBand::from_score(40.0), MaturityBand::ValidSimulator);
    assert_eq!(MaturityBand::from_score(64.9), MaturityBand::ValidSimulator);
    assert_eq!(MaturityBand::from_score(65.0), MaturityBand::ContinualLearner);
    assert_eq!(MaturityBand::from_score(84.9), MaturityBand::ContinualLearner);
    assert_eq!(MaturityBand::from_score(85.0), MaturityBand::HumanLikeEdgeLearner);
    assert_eq!(MaturityBand::from_score(100.0), MaturityBand::HumanLikeEdgeLearner);

    let report = audit_environment_and_layouts(&physical_env(), &EvalProtocolFlags::default());
    let axes = vec![
        AxisScore {
            id: 1,
            name: "Axis 1".to_string(),
            max_points: 15.0,
            earned_points: 15.0,
            passed: true,
            status: "PASS".to_string(),
            metrics: vec![MetricCheck {
                name: "Leak".to_string(),
                value: "-69.0 mV".to_string(),
                target: "< -65.0 mV".to_string(),
                passed: true,
            }],
        },
        AxisScore {
            id: 2,
            name: "Axis 2".to_string(),
            max_points: 15.0,
            earned_points: 10.0,
            passed: false,
            status: "Partial".to_string(),
            metrics: vec![],
        },
        AxisScore {
            id: 3,
            name: "Axis 3".to_string(),
            max_points: 20.0,
            earned_points: 20.0,
            passed: true,
            status: "PASS".to_string(),
            metrics: vec![],
        },
    ];

    let scorecard = EvalScorecard::from_results(1, report, axes);
    assert!((scorecard.total_score - 45.0).abs() < 1e-6);
    assert_eq!(scorecard.maturity_band, MaturityBand::ValidSimulator);

    let out_path = std::env::temp_dir().join(format!("eval_scorecard_roundtrip_{}.json", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    scorecard.save_json(out_path.to_str().unwrap()).unwrap();

    let raw = std::fs::read_to_string(&out_path).unwrap();
    let decoded: EvalScorecard = serde_json::from_str(&raw).unwrap();
    assert_eq!(decoded.tier, 1);
    assert_eq!(decoded.axes.len(), 3);
    assert!((decoded.total_score - 45.0).abs() < 1e-6);
    assert_eq!(decoded.maturity_band, MaturityBand::ValidSimulator);
    assert!(decoded.anti_cheat.passed);

    let _ = std::fs::remove_file(&out_path);
}

/// Verifies the anti-cheat auditor flags non-physical O2/glucose levels and all 5 protocol hacks.
#[test]
fn test_anti_cheat_flags_non_physical_env_and_protocol_hacks() {
    let clean = audit_environment_and_layouts(&physical_env(), &EvalProtocolFlags::default());
    assert!(clean.passed);
    assert!(clean.violations.is_empty());

    let mut bad_o2 = physical_env();
    bad_o2.global_oxygen_level = 100.0;
    let r_o2 = audit_environment_and_layouts(&bad_o2, &EvalProtocolFlags::default());
    assert!(!r_o2.passed);
    assert_eq!(r_o2.violations.len(), 1);
    assert!(r_o2.violations[0].detail.contains("global_oxygen_level"));

    let mut bad_glucose = physical_env();
    bad_glucose.global_glucose_level = 100.0;
    let r_gluc = audit_environment_and_layouts(&bad_glucose, &EvalProtocolFlags::default());
    assert!(!r_gluc.passed);
    assert_eq!(r_gluc.violations.len(), 1);
    assert!(r_gluc.violations[0].detail.contains("global_glucose_level"));

    let hack_flags = [
        EvalProtocolFlags {
            manual_trace_injection: true,
            ..Default::default()
        },
        EvalProtocolFlags {
            babbling_jolts_enabled: true,
            ..Default::default()
        },
        EvalProtocolFlags {
            teacher_forcing_enabled: true,
            ..Default::default()
        },
        EvalProtocolFlags {
            external_classifier_used: true,
            ..Default::default()
        },
        EvalProtocolFlags {
            trial_state_resets: true,
            ..Default::default()
        },
    ];

    for flags in &hack_flags {
        let rep = audit_environment_and_layouts(&physical_env(), flags);
        assert!(!rep.passed);
        assert_eq!(rep.violations.len(), 1);
    }
}

/// Verifies Tier 0 flags bad environment bounds and passes Gate 1 Axis 1 + MNIST + layout on a clean env.
#[test]
fn test_tier0_eval_catches_bad_env_and_passes_clean_gate1() {
    let mut main_like_env = physical_env();
    main_like_env.global_oxygen_level = 100.0;
    main_like_env.global_glucose_level = 100.0;

    let bad_scorecard = run_eval_tier(0, &main_like_env, "data", None).unwrap();
    assert!(!bad_scorecard.anti_cheat.passed);
    assert_eq!(bad_scorecard.anti_cheat.violations.len(), 2);
    assert_eq!(bad_scorecard.maturity_band, MaturityBand::BrokenPhysics);
    assert_eq!(bad_scorecard.axes.len(), 7);

    let bad_axis1 = &bad_scorecard.axes[0];
    assert_eq!(bad_axis1.id, 1);
    assert!(!bad_axis1.passed);
    assert_eq!(bad_axis1.earned_points, 0.0);
    assert!(!bad_axis1.metrics[3].passed, "Expected O2/Glucose=100 env bounds check to fail");

    let clean_scorecard = run_eval_tier(0, &physical_env(), "data", None).unwrap();
    assert!(clean_scorecard.anti_cheat.passed, "Expected clean env to pass anti-cheat: {:?}", clean_scorecard.anti_cheat.violations);
    assert_eq!(clean_scorecard.anti_cheat.violations.len(), 0);
    assert!((clean_scorecard.total_score - 32.0).abs() < 1e-6, "Expected Tier 0 Gate 2 score 32.0, got {}", clean_scorecard.total_score);

    let axis1 = &clean_scorecard.axes[0];
    assert_eq!(axis1.id, 1);
    assert!(axis1.passed, "Expected Axis 1 to pass Gate 1: {:?}", axis1.metrics);
    assert!((axis1.earned_points - 15.0).abs() < 1e-6);

    let axis2 = &clean_scorecard.axes[1];
    assert_eq!(axis2.id, 2);
    assert!(axis2.passed, "Expected Axis 2 to pass Gate 2: {:?}", axis2.metrics);
    assert!((axis2.earned_points - 15.0).abs() < 1e-6);

    let axis3 = &clean_scorecard.axes[2];
    assert_eq!(axis3.id, 3);
    assert_eq!(axis3.metrics.len(), 1);
    assert!(axis3.metrics[0].passed, "Expected MNIST 60k/10k dataset check to pass");

    let axis7 = &clean_scorecard.axes[6];
    assert_eq!(axis7.id, 7);
    assert_eq!(axis7.metrics.len(), 1);
    assert!(axis7.metrics[0].passed, "Expected FFI struct layout check to pass");
    assert!((axis7.earned_points - 2.0).abs() < 1e-6);
}

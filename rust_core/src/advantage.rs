//! Advantage computation module
//!
//! High-performance advantage calculations for GRPO and related algorithms.

/// Compute advantages for a single group
///
/// Supports multiple baseline types:
/// - "mean": Group mean baseline (default)
/// - "median": Group median baseline
/// - "min": Minimum reward as baseline
pub fn compute_advantages_for_group(
    rewards: &[f64],
    baseline_type: &str,
    normalize: bool,
) -> Vec<f64> {
    if rewards.is_empty() {
        return vec![];
    }

    // Compute baseline
    let baseline = match baseline_type {
        "median" => {
            let mut sorted = rewards.to_vec();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = sorted.len() / 2;
            if sorted.len().is_multiple_of(2) {
                (sorted[mid - 1] + sorted[mid]) / 2.0
            } else {
                sorted[mid]
            }
        }
        "min" => rewards.iter().cloned().fold(f64::INFINITY, f64::min),
        _ => rewards.iter().sum::<f64>() / rewards.len() as f64, // mean
    };

    // Compute raw advantages
    let mut advantages: Vec<f64> = rewards.iter().map(|r| r - baseline).collect();

    // Normalize if requested
    if normalize && advantages.len() > 1 {
        let mean = advantages.iter().sum::<f64>() / advantages.len() as f64;
        let variance = advantages.iter().map(|a| (a - mean).powi(2)).sum::<f64>()
            / advantages.len() as f64;
        let std = variance.sqrt();

        if std > 1e-8 {
            for adv in &mut advantages {
                *adv = (*adv - mean) / (std + 1e-8);
            }
        }
    }

    advantages
}

/// Compute advantages with a global baseline
pub fn compute_advantages_global_baseline(
    rewards: &[f64],
    global_mean: f64,
    global_std: f64,
    normalize: bool,
) -> Vec<f64> {
    if rewards.is_empty() {
        return vec![];
    }

    let mut advantages: Vec<f64> = rewards.iter().map(|r| r - global_mean).collect();

    if normalize && global_std > 1e-8 {
        for adv in &mut advantages {
            *adv /= global_std + 1e-8;
        }
    }

    advantages
}

/// Compute Dr. GRPO unscaled group-mean advantages (no std division).
///
/// Matches ``stateset_agents.training.objectives`` ``advantage="group_mean"``:
/// single-element groups receive ``0.0``; multi-element groups return ``r_i - mean(r)``.
pub fn compute_dr_grpo_advantages_for_group(rewards: &[f64]) -> Vec<f64> {
    if rewards.is_empty() {
        return vec![];
    }
    if rewards.len() <= 1 {
        return vec![0.0; rewards.len()];
    }
    let mean = rewards.iter().sum::<f64>() / rewards.len() as f64;
    rewards.iter().map(|r| r - mean).collect()
}

/// Compute per-element CISPO surrogate policy loss: ``-min(ratio, is_cap) * adv * logp_cur``.
///
/// Matches ``stateset_agents.training.objectives.surrogate`` when ``objective.clip == "cispo"``.
pub fn compute_cispo_surrogate_slice(
    ratios: &[f64],
    advantages: &[f64],
    logp_cur: &[f64],
    is_cap: f64,
) -> Vec<f64> {
    ratios
        .iter()
        .zip(advantages.iter())
        .zip(logp_cur.iter())
        .map(|((&ratio, &adv), &lp)| -(ratio.min(is_cap)) * adv * lp)
        .collect()
}

/// Compute scalar Dr. GRPO + CISPO policy loss plus ``(clip_fraction, mean_ratio)``
/// across a flattened ``[batch_size, seq_len]`` batch.
#[allow(clippy::too_many_arguments)]
pub fn compute_dr_cispo_batch_loss_internal(
    logp_cur: &[f64],
    logp_old: &[f64],
    advantages: &[f64],
    mask: &[f64],
    batch_size: usize,
    seq_len: usize,
    is_cap: f64,
    ratio_clamp: f64,
    max_completion_length: Option<usize>,
) -> (f64, f64, f64) {
    if batch_size == 0 || seq_len == 0 {
        return (0.0, 0.0, 1.0);
    }
    let mut loss_sum = 0.0;
    let mut mask_sum = 0.0;
    let mut clipped_sum = 0.0;
    let mut ratio_sum = 0.0;

    for b in 0..batch_size {
        let adv = advantages[b];
        let row_offset = b * seq_len;
        for t in 0..seq_len {
            let idx = row_offset + t;
            let m = mask[idx];
            if m <= 0.0 {
                continue;
            }
            let diff = (logp_cur[idx] - logp_old[idx]).clamp(-ratio_clamp, ratio_clamp);
            let ratio = diff.exp();
            let weight = ratio.min(is_cap);
            let per_tok_loss = -weight * adv * logp_cur[idx];
            loss_sum += per_tok_loss * m;
            mask_sum += m;
            if ratio > is_cap {
                clipped_sum += m;
            }
            ratio_sum += ratio * m;
        }
    }

    let denom = match max_completion_length {
        Some(max_len) if max_len > 0 => (batch_size * max_len) as f64,
        _ => mask_sum.max(1.0),
    };
    let safe_mask = mask_sum.max(1.0);
    (loss_sum / denom, clipped_sum / safe_mask, ratio_sum / safe_mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mean_baseline() {
        let rewards = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let advantages = compute_advantages_for_group(&rewards, "mean", false);

        assert_eq!(advantages.len(), 5);
        assert!((advantages[0] - (-2.0)).abs() < 1e-10);
        assert!((advantages[2] - 0.0).abs() < 1e-10);
        assert!((advantages[4] - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_median_baseline() {
        let rewards = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let advantages = compute_advantages_for_group(&rewards, "median", false);

        // Median is 3.0
        assert!((advantages[0] - (-2.0)).abs() < 1e-10);
        assert!((advantages[2] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_normalized_advantages() {
        let rewards = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let advantages = compute_advantages_for_group(&rewards, "mean", true);

        // After normalization, mean should be ~0 and std ~1
        let mean: f64 = advantages.iter().sum::<f64>() / advantages.len() as f64;
        assert!(mean.abs() < 1e-10);
    }

    #[test]
    fn test_empty_rewards() {
        let rewards: Vec<f64> = vec![];
        let advantages = compute_advantages_for_group(&rewards, "mean", false);
        assert!(advantages.is_empty());
    }

    #[test]
    fn test_dr_grpo_unscaled_group_mean() {
        let rewards = vec![0.2, 0.8, 1.0, 0.0];
        let adv = compute_dr_grpo_advantages_for_group(&rewards);
        assert!((adv[0] - (-0.3)).abs() < 1e-10);
        assert!((adv[1] - 0.3).abs() < 1e-10);
        assert!((adv[2] - 0.5).abs() < 1e-10);
        assert!((adv[3] - (-0.5)).abs() < 1e-10);
        // Single-element group returns 0.0
        assert_eq!(compute_dr_grpo_advantages_for_group(&[0.9]), vec![0.0]);
    }

    #[test]
    fn test_cispo_surrogate_caps_is_weight() {
        let ratios = vec![1.0, 12.0];
        let advs = vec![0.5, -0.5];
        let lps = vec![-1.0, -2.0];
        let out = compute_cispo_surrogate_slice(&ratios, &advs, &lps, 5.0);
        assert!((out[0] - 0.5).abs() < 1e-10);
        // Clamped ratio = 5.0 -> -5.0 * (-0.5) * (-2.0) = -5.0
        assert!((out[1] - (-5.0)).abs() < 1e-10);
    }

    #[test]
    fn test_dr_cispo_batch_loss_const_norm() {
        let logp_cur = vec![-1.0, -0.5, -2.0, -1.0];
        let logp_old = vec![-1.0, -0.5, -5.0, -1.0];
        let adv = vec![1.0, -1.0];
        let mask = vec![1.0, 1.0, 1.0, 0.0];
        let (loss, clip_frac, mean_ratio) = compute_dr_cispo_batch_loss_internal(
            &logp_cur,
            &logp_old,
            &adv,
            &mask,
            2,
            2,
            5.0,
            20.0,
            Some(4),
        );
        // Token (0,0): r=1, loss=1.0; (0,1): r=1, loss=0.5; (1,0): r=exp(3)>5 -> w=5, loss=-5*(-1)*(-2)=-10.0; (1,1): masked
        // Total sum = -8.5, denom = 2 * 4 = 8 -> -1.0625
        assert!((loss - (-1.0625)).abs() < 1e-9);
        assert!((clip_frac - (1.0 / 3.0)).abs() < 1e-9);
        assert!(mean_ratio > 1.0);
    }
}

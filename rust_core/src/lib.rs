//! StateSet RL Core - High-performance Rust implementations for RL operations
//!
//! This crate provides optimized implementations of performance-critical
//! operations for the StateSet RL framework, exposed to Python via PyO3.
//!
//! # Features
//! - SIMD-accelerated advantage computation
//! - Parallel trajectory processing
//! - Efficient reward normalization
//! - Fast GAE computation

mod advantage;
mod gae;
mod trajectory;
mod rewards;

// Re-export core functions for Rust usage
pub use advantage::*;
pub use gae::*;
pub use trajectory::*;
pub use rewards::{
    normalize_with_running_stats, batch_normalize, exponential_moving_average,
    shape_rewards, auto_scale_rewards, clip_rewards, score_hierarchical_rubric_internal,
    HierarchicalRubricScore, RewardStatistics,
};

// The PyO3 bindings below are only compiled when the `python` feature is
// enabled (which also pulls in `pyo3/extension-module` via maturin). This
// keeps `cargo check`/`cargo test` working for plain Rust consumers and for
// docs.rs (neither of which have libpython available), while the pure-Rust
// algorithm modules above remain usable on their own.
#[cfg(feature = "python")]
mod python_bindings {
    use pyo3::prelude::*;
    use pyo3::types::PyDict;
    use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray as _};
    use ndarray::{Array1, Array2};
    use rayon::prelude::*;
    use std::collections::HashMap;

    use crate::advantage;
    use crate::gae;
    use crate::rewards;

/// Compute group-relative advantages for GRPO training
///
/// This is a high-performance implementation that uses SIMD where available
/// and parallelizes across groups.
///
/// Args:
///     rewards: 2D array of shape (num_groups, group_size) containing rewards
///     baseline_type: "mean", "median", or "min"
///     normalize: Whether to normalize advantages
///
/// Returns:
///     2D array of advantages with same shape as input
#[pyfunction]
fn compute_group_advantages<'py>(
    py: Python<'py>,
    rewards: PyReadonlyArray2<'py, f64>,
    baseline_type: &str,
    normalize: bool,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rewards = rewards.as_array();
    let (num_groups, group_size) = rewards.dim();

    let mut all_advantages: Vec<f64> = Vec::with_capacity(num_groups * group_size);

    // Process each group in parallel
    let group_advantages: Vec<Vec<f64>> = (0..num_groups)
        .into_par_iter()
        .map(|g| {
            let group_rewards: Vec<f64> = (0..group_size)
                .map(|i| rewards[[g, i]])
                .collect();

            advantage::compute_advantages_for_group(&group_rewards, baseline_type, normalize)
        })
        .collect();

    // Flatten results
    for group in group_advantages {
        all_advantages.extend(group);
    }

    Ok(Array1::from_vec(all_advantages).to_pyarray(py))
}

/// Compute Generalized Advantage Estimation (GAE) for a trajectory
///
/// High-performance GAE computation with configurable gamma and lambda.
///
/// Args:
///     rewards: Array of per-step rewards
///     values: Array of value estimates (one more than rewards for bootstrap)
///     gamma: Discount factor (default 0.99)
///     gae_lambda: GAE lambda parameter (default 0.95)
///
/// Returns:
///     Array of advantage estimates
#[pyfunction]
#[pyo3(signature = (rewards, values, gamma=0.99, gae_lambda=0.95))]
fn compute_gae<'py>(
    py: Python<'py>,
    rewards: PyReadonlyArray1<'py, f64>,
    values: PyReadonlyArray1<'py, f64>,
    gamma: f64,
    gae_lambda: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rewards = rewards.as_slice()?;
    let values = values.as_slice()?;

    let advantages = gae::compute_gae_internal(rewards, values, gamma, gae_lambda);

    Ok(Array1::from_vec(advantages).to_pyarray(py))
}

/// Batch compute GAE for multiple trajectories in parallel
///
/// Args:
///     all_rewards: List of reward arrays
///     all_values: List of value arrays
///     gamma: Discount factor
///     gae_lambda: GAE lambda parameter
///
/// Returns:
///     List of advantage arrays
#[pyfunction]
#[pyo3(signature = (all_rewards, all_values, gamma=0.99, gae_lambda=0.95))]
fn batch_compute_gae<'py>(
    py: Python<'py>,
    all_rewards: Vec<PyReadonlyArray1<'py, f64>>,
    all_values: Vec<PyReadonlyArray1<'py, f64>>,
    gamma: f64,
    gae_lambda: f64,
) -> PyResult<Vec<Bound<'py, PyArray1<f64>>>> {
    let rewards_vecs: Vec<Vec<f64>> = all_rewards
        .iter()
        .map(|r| r.as_slice().map(|s| s.to_vec()).unwrap_or_default())
        .collect();

    let values_vecs: Vec<Vec<f64>> = all_values
        .iter()
        .map(|v| v.as_slice().map(|s| s.to_vec()).unwrap_or_default())
        .collect();

    // Parallel GAE computation
    let results: Vec<Vec<f64>> = rewards_vecs
        .par_iter()
        .zip(values_vecs.par_iter())
        .map(|(rewards, values)| {
            gae::compute_gae_internal(rewards, values, gamma, gae_lambda)
        })
        .collect();

    Ok(results
        .into_iter()
        .map(|v| Array1::from_vec(v).to_pyarray(py))
        .collect())
}

/// Normalize rewards using running statistics
///
/// Efficient online normalization with Welford's algorithm.
///
/// Args:
///     rewards: Array of rewards to normalize
///     running_mean: Current running mean (will be updated)
///     running_var: Current running variance (will be updated)
///     count: Current count (will be updated)
///     epsilon: Small value for numerical stability
///
/// Returns:
///     Tuple of (normalized_rewards, new_mean, new_var, new_count)
#[pyfunction]
#[pyo3(signature = (rewards, running_mean=0.0, running_var=1.0, count=0, epsilon=1e-8))]
fn normalize_rewards<'py>(
    py: Python<'py>,
    rewards: PyReadonlyArray1<'py, f64>,
    running_mean: f64,
    running_var: f64,
    count: i64,
    epsilon: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, f64, f64, i64)> {
    let rewards = rewards.as_slice()?;

    let (normalized, new_mean, new_var, new_count) =
        rewards::normalize_with_running_stats(rewards, running_mean, running_var, count, epsilon);

    Ok((Array1::from_vec(normalized).to_pyarray(py), new_mean, new_var, new_count))
}

/// Clip rewards to a specified range
#[pyfunction]
#[pyo3(name = "clip_rewards")]
fn clip_rewards_py<'py>(
    py: Python<'py>,
    rewards: PyReadonlyArray1<'py, f64>,
    min_val: f64,
    max_val: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rewards = rewards.as_slice()?;

    let clipped: Vec<f64> = rewards
        .iter()
        .map(|&r| r.clamp(min_val, max_val))
        .collect();

    Ok(Array1::from_vec(clipped).to_pyarray(py))
}

/// Compute GSPO sequence-level importance ratios
///
/// Implements the length-normalized sequence importance ratio from GSPO:
/// s_i(θ) = (π_θ(y_i|x) / π_θ_old(y_i|x))^(1/|y_i|)
///
/// Args:
///     log_probs_new: Log probabilities under new policy (sum per sequence)
///     log_probs_old: Log probabilities under old policy (sum per sequence)
///     sequence_lengths: Length of each sequence
///
/// Returns:
///     Array of sequence-level importance ratios
#[pyfunction]
fn compute_gspo_importance_ratios<'py>(
    py: Python<'py>,
    log_probs_new: PyReadonlyArray1<'py, f64>,
    log_probs_old: PyReadonlyArray1<'py, f64>,
    sequence_lengths: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let new_probs = log_probs_new.as_slice()?;
    let old_probs = log_probs_old.as_slice()?;
    let lengths = sequence_lengths.as_slice()?;

    let ratios: Vec<f64> = new_probs
        .par_iter()
        .zip(old_probs.par_iter())
        .zip(lengths.par_iter())
        .map(|((&new, &old), &len)| {
            if len <= 0 {
                return 1.0;
            }
            let log_ratio = new - old;
            let normalized_log_ratio = log_ratio / (len as f64);
            normalized_log_ratio.exp()
        })
        .collect();

    Ok(Array1::from_vec(ratios).to_pyarray(py))
}

/// Apply GSPO clipping to importance ratios
///
/// Args:
///     ratios: Importance ratios
///     advantages: Advantage values
///     clip_left: Left clipping bound (default 3e-4)
///     clip_right: Right clipping bound (default 4e-4)
///
/// Returns:
///     Clipped surrogate objectives
#[pyfunction]
#[pyo3(signature = (ratios, advantages, clip_left=0.0003, clip_right=0.0004))]
fn apply_gspo_clipping<'py>(
    py: Python<'py>,
    ratios: PyReadonlyArray1<'py, f64>,
    advantages: PyReadonlyArray1<'py, f64>,
    clip_left: f64,
    clip_right: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ratios = ratios.as_slice()?;
    let advantages = advantages.as_slice()?;

    let clipped: Vec<f64> = ratios
        .par_iter()
        .zip(advantages.par_iter())
        .map(|(&ratio, &adv)| {
            let unclipped = ratio * adv;
            let clipped_ratio = if adv >= 0.0 {
                ratio.min(1.0 + clip_right)
            } else {
                ratio.max(1.0 - clip_left)
            };
            let clipped_obj = clipped_ratio * adv;
            unclipped.min(clipped_obj)
        })
        .collect();

    Ok(Array1::from_vec(clipped).to_pyarray(py))
}

/// Compute PPO clipped surrogate objective
#[pyfunction]
#[pyo3(signature = (ratios, advantages, clip_epsilon=0.2))]
fn compute_ppo_surrogate<'py>(
    py: Python<'py>,
    ratios: PyReadonlyArray1<'py, f64>,
    advantages: PyReadonlyArray1<'py, f64>,
    clip_epsilon: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ratios = ratios.as_slice()?;
    let advantages = advantages.as_slice()?;

    let objectives: Vec<f64> = ratios
        .par_iter()
        .zip(advantages.par_iter())
        .map(|(&ratio, &adv)| {
            let unclipped = ratio * adv;
            let clipped = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon) * adv;
            unclipped.min(clipped)
        })
        .collect();

    Ok(Array1::from_vec(objectives).to_pyarray(py))
}

/// Compute reward statistics for a batch of trajectories
#[pyfunction]
fn compute_reward_statistics(rewards: Vec<f64>) -> PyResult<HashMap<String, f64>> {
    if rewards.is_empty() {
        return Ok(HashMap::from([
            ("mean".to_string(), 0.0),
            ("std".to_string(), 0.0),
            ("min".to_string(), 0.0),
            ("max".to_string(), 0.0),
            ("median".to_string(), 0.0),
        ]));
    }

    let n = rewards.len() as f64;
    let mean = rewards.iter().sum::<f64>() / n;
    let variance = rewards.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / n;
    let std = variance.sqrt();

    let min = rewards.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = rewards.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    let mut sorted = rewards.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = if sorted.len().is_multiple_of(2) {
        (sorted[sorted.len() / 2 - 1] + sorted[sorted.len() / 2]) / 2.0
    } else {
        sorted[sorted.len() / 2]
    };

    Ok(HashMap::from([
        ("mean".to_string(), mean),
        ("std".to_string(), std),
        ("min".to_string(), min),
        ("max".to_string(), max),
        ("median".to_string(), median),
        ("count".to_string(), n),
    ]))
}

/// Compute Dr. GRPO unscaled group-mean advantages with zero per-group heap allocations.
#[pyfunction]
fn compute_dr_grpo_advantages<'py>(
    py: Python<'py>,
    rewards: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let arr = rewards.as_array();
    let (num_groups, group_size) = arr.dim();
    let total = num_groups * group_size;
    let mut out = vec![0.0_f64; total];

    if group_size <= 1 || total == 0 {
        return Ok(Array1::from_vec(out).to_pyarray(py));
    }

    let inv_k = 1.0 / (group_size as f64);
    if let Some(slice) = arr.as_slice() {
        if total >= 65_536 {
            out.par_chunks_exact_mut(group_size)
                .zip(slice.par_chunks_exact(group_size))
                .for_each(|(dst, src)| {
                    let mean = src.iter().sum::<f64>() * inv_k;
                    for (d, &s) in dst.iter_mut().zip(src.iter()) {
                        *d = s - mean;
                    }
                });
        } else {
            for (dst, src) in out
                .chunks_exact_mut(group_size)
                .zip(slice.chunks_exact(group_size))
            {
                let mean = src.iter().sum::<f64>() * inv_k;
                for (d, &s) in dst.iter_mut().zip(src.iter()) {
                    *d = s - mean;
                }
            }
        }
    } else {
        for g in 0..num_groups {
            let mut sum = 0.0;
            for i in 0..group_size {
                sum += arr[[g, i]];
            }
            let mean = sum * inv_k;
            let base = g * group_size;
            for i in 0..group_size {
                out[base + i] = arr[[g, i]] - mean;
            }
        }
    }

    Ok(Array1::from_vec(out).to_pyarray(py))
}

/// Compute per-element CISPO surrogate policy loss: ``-min(ratio, is_cap) * adv * logp_cur``.
#[pyfunction]
#[pyo3(signature = (ratios, advantages, logp_cur, is_cap=5.0))]
fn compute_cispo_surrogate<'py>(
    py: Python<'py>,
    ratios: PyReadonlyArray1<'py, f64>,
    advantages: PyReadonlyArray1<'py, f64>,
    logp_cur: PyReadonlyArray1<'py, f64>,
    is_cap: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let ratios = ratios.as_slice()?;
    let advantages = advantages.as_slice()?;
    let logp_cur = logp_cur.as_slice()?;

    let losses: Vec<f64> = ratios
        .par_iter()
        .zip(advantages.par_iter())
        .zip(logp_cur.par_iter())
        .map(|((&r, &a), &lp)| -(r.min(is_cap)) * a * lp)
        .collect();

    Ok(Array1::from_vec(losses).to_pyarray(py))
}

/// Compute scalar Dr. GRPO + CISPO batch loss, clip fraction, and mean ratio over ``[B, T]``.
#[pyfunction]
#[pyo3(signature = (logp_cur, logp_old, advantages, mask, is_cap=5.0, ratio_clamp=20.0, max_completion_length=None))]
#[allow(clippy::too_many_arguments)]
fn compute_dr_cispo_batch_loss<'py>(
    logp_cur: PyReadonlyArray2<'py, f64>,
    logp_old: PyReadonlyArray2<'py, f64>,
    advantages: PyReadonlyArray1<'py, f64>,
    mask: PyReadonlyArray2<'py, f64>,
    is_cap: f64,
    ratio_clamp: f64,
    max_completion_length: Option<usize>,
) -> PyResult<(f64, f64, f64)> {
    let cur = logp_cur.as_array();
    let old = logp_old.as_array();
    let adv = advantages.as_slice()?;
    let m = mask.as_array();
    let (batch_size, seq_len) = cur.dim();

    if old.dim() != (batch_size, seq_len) || m.dim() != (batch_size, seq_len) || adv.len() != batch_size {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch between logp_cur, logp_old, mask, and advantages",
        ));
    }

    let row_stats: Vec<(f64, f64, f64, f64)> = (0..batch_size)
        .into_par_iter()
        .map(|b| {
            let a = adv[b];
            let mut l_sum = 0.0;
            let mut m_sum = 0.0;
            let mut c_sum = 0.0;
            let mut r_sum = 0.0;
            for t in 0..seq_len {
                let w_m = m[[b, t]];
                if w_m <= 0.0 {
                    continue;
                }
                let diff = (cur[[b, t]] - old[[b, t]]).clamp(-ratio_clamp, ratio_clamp);
                let ratio = diff.exp();
                let weight = ratio.min(is_cap);
                l_sum += (-weight * a * cur[[b, t]]) * w_m;
                m_sum += w_m;
                if ratio > is_cap {
                    c_sum += w_m;
                }
                r_sum += ratio * w_m;
            }
            (l_sum, m_sum, c_sum, r_sum)
        })
        .collect();

    let mut loss_sum = 0.0;
    let mut mask_sum = 0.0;
    let mut clipped_sum = 0.0;
    let mut ratio_sum = 0.0;
    for (ls, ms, cs, rs) in row_stats {
        loss_sum += ls;
        mask_sum += ms;
        clipped_sum += cs;
        ratio_sum += rs;
    }

    let denom = match max_completion_length {
        Some(max_len) if max_len > 0 => (batch_size * max_len) as f64,
        _ => mask_sum.max(1.0),
    };
    let safe_mask = mask_sum.max(1.0);
    Ok((loss_sum / denom, clipped_sum / safe_mask, ratio_sum / safe_mask))
}

/// Score binary rubric verdicts grouped by issue group (enforces ``length_penalty == 0.0``).
#[pyfunction]
#[pyo3(signature = (passed, issue_groups, criteria_weight=0.50, issue_group_weight=0.35, all_pass_bonus=0.15))]
fn score_hierarchical_rubric<'py>(
    py: Python<'py>,
    passed: Vec<bool>,
    issue_groups: Vec<String>,
    criteria_weight: f64,
    issue_group_weight: f64,
    all_pass_bonus: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let group_refs: Vec<&str> = issue_groups.iter().map(|s| s.as_str()).collect();
    let score = rewards::score_hierarchical_rubric_internal(
        &passed,
        &group_refs,
        criteria_weight,
        issue_group_weight,
        all_pass_bonus,
    );
    let out = PyDict::new(py);
    out.set_item("reward", score.reward)?;
    out.set_item("criteria_passed", score.criteria_passed)?;
    out.set_item("criteria_total", score.criteria_total)?;
    out.set_item("criteria_fraction", score.criteria_fraction)?;
    out.set_item("issue_groups_passed", score.issue_groups_passed)?;
    out.set_item("issue_groups_total", score.issue_groups_total)?;
    out.set_item("issue_group_fraction", score.issue_group_fraction)?;
    out.set_item("all_criteria_passed", score.all_criteria_passed)?;
    out.set_item("all_pass_bonus_awarded", score.all_pass_bonus_awarded)?;
    out.set_item("length_penalty", score.length_penalty)?;
    Ok(out)
}

/// Score a batch of binary rubric verdict matrices with integer group IDs (zero-copy NumPy fast path).
#[pyfunction]
#[pyo3(signature = (passed_matrix, group_ids, criteria_weight=0.50, issue_group_weight=0.35, all_pass_bonus=0.15))]
fn batch_score_hierarchical_rubrics_matrix<'py>(
    py: Python<'py>,
    passed_matrix: PyReadonlyArray2<'py, bool>,
    group_ids: PyReadonlyArray1<'py, i64>,
    criteria_weight: f64,
    issue_group_weight: f64,
    all_pass_bonus: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let mat = passed_matrix.as_array();
    let gids = group_ids.as_slice()?;
    let (num_rows, num_cols) = mat.dim();
    let cols = num_cols.min(gids.len());
    if num_rows == 0 || cols == 0 {
        return Ok(Array1::from_vec(vec![0.0; num_rows]).to_pyarray(py));
    }

    // Compact group IDs into dense 0..num_groups indices once for the entire batch
    let mut unique_gids: Vec<i64> = Vec::with_capacity(8);
    let mut col_to_grp: Vec<usize> = Vec::with_capacity(cols);
    for &gid in &gids[..cols] {
        if let Some(pos) = unique_gids.iter().position(|&x| x == gid) {
            col_to_grp.push(pos);
        } else {
            col_to_grp.push(unique_gids.len());
            unique_gids.push(gid);
        }
    }
    let num_groups = unique_gids.len();
    let mut grp_totals = vec![0usize; num_groups];
    for &g in &col_to_grp {
        grp_totals[g] += 1;
    }

    let inv_cols = 1.0 / (cols as f64);
    let inv_groups = 1.0 / (num_groups as f64);
    let slice_opt = mat.as_slice();

    let rewards: Vec<f64> = (0..num_rows)
        .into_par_iter()
        .map(|row| {
            let mut c_pass = 0usize;
            let mut g_pass = vec![0usize; num_groups];
            if let Some(s) = slice_opt {
                let offset = row * num_cols;
                for c in 0..cols {
                    if s[offset + c] {
                        c_pass += 1;
                        g_pass[col_to_grp[c]] += 1;
                    }
                }
            } else {
                for c in 0..cols {
                    if mat[[row, c]] {
                        c_pass += 1;
                        g_pass[col_to_grp[c]] += 1;
                    }
                }
            }
            let full_groups = g_pass
                .iter()
                .zip(grp_totals.iter())
                .filter(|&(&p, &t)| p == t && t > 0)
                .count();
            let bonus = if c_pass == cols { all_pass_bonus } else { 0.0 };
            let r = criteria_weight * (c_pass as f64 * inv_cols)
                + issue_group_weight * (full_groups as f64 * inv_groups)
                + bonus;
            (r * 1_000_000.0).round() / 1_000_000.0
        })
        .collect();

    Ok(Array1::from_vec(rewards).to_pyarray(py))
}

/// Score a batch of binary rubric verdict sequences in parallel via Rayon.
#[pyfunction]
#[pyo3(signature = (batch_passed, batch_issue_groups, criteria_weight=0.50, issue_group_weight=0.35, all_pass_bonus=0.15))]
fn batch_score_hierarchical_rubrics<'py>(
    py: Python<'py>,
    batch_passed: Vec<Vec<bool>>,
    batch_issue_groups: Vec<Vec<String>>,
    criteria_weight: f64,
    issue_group_weight: f64,
    all_pass_bonus: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let rewards: Vec<f64> = batch_passed
        .par_iter()
        .zip(batch_issue_groups.par_iter())
        .map(|(p, g)| {
            let refs: Vec<&str> = g.iter().map(|s| s.as_str()).collect();
            rewards::score_hierarchical_rubric_internal(
                p,
                &refs,
                criteria_weight,
                issue_group_weight,
                all_pass_bonus,
            )
            .reward
        })
        .collect();

    Ok(Array1::from_vec(rewards).to_pyarray(py))
}

/// Compute masked token-level KL divergence using Schulman's k1, k2, or k3 estimator over ``[B, T]``.
///
/// Returns ``(mean_kl, max_kl, active_tokens)``.
#[pyfunction]
#[pyo3(signature = (logp_cur, logp_ref, mask, estimator="k3", clamp=20.0))]
fn compute_token_kl_divergence<'py>(
    logp_cur: PyReadonlyArray2<'py, f64>,
    logp_ref: PyReadonlyArray2<'py, f64>,
    mask: PyReadonlyArray2<'py, f64>,
    estimator: &str,
    clamp: f64,
) -> PyResult<(f64, f64, usize)> {
    let cur = logp_cur.as_array();
    let r = logp_ref.as_array();
    let m = mask.as_array();
    let (batch_size, seq_len) = cur.dim();
    if r.dim() != (batch_size, seq_len) || m.dim() != (batch_size, seq_len) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch between logp_cur, logp_ref, and mask",
        ));
    }
    if batch_size == 0 || seq_len == 0 {
        return Ok((0.0, 0.0, 0));
    }
    let est_mode: u8 = match estimator {
        "k1" => 1,
        "k2" => 2,
        "k3" => 3,
        other => {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "Unsupported KL estimator '{other}'; expected one of 'k1', 'k2', 'k3'"
            )))
        }
    };

    if let (Some(cs), Some(rs), Some(ms)) = (cur.as_slice(), r.as_slice(), m.as_slice()) {
        if cs.len() >= 16_384 {
            let chunk = 4_096usize;
            let num_chunks = cs.len().div_ceil(chunk);
            let (kl_sum, mask_sum, max_kl, active) = (0..num_chunks)
                .into_par_iter()
                .map(|ci| {
                    let start = ci * chunk;
                    let end = (start + chunk).min(cs.len());
                    let mut ks = 0.0_f64;
                    let mut msum = 0.0_f64;
                    let mut mx = f64::NEG_INFINITY;
                    let mut act = 0usize;
                    for i in start..end {
                        let w = ms[i];
                        if w <= 0.0 {
                            continue;
                        }
                        let d = (rs[i] - cs[i]).clamp(-clamp, clamp);
                        let kl = match est_mode {
                            1 => -d,
                            2 => 0.5 * d * d,
                            _ => d.exp() - d - 1.0,
                        };
                        ks += kl * w;
                        msum += w;
                        if kl > mx {
                            mx = kl;
                        }
                        act += 1;
                    }
                    (ks, msum, mx, act)
                })
                .reduce(
                    || (0.0, 0.0, f64::NEG_INFINITY, 0usize),
                    |a, b| (a.0 + b.0, a.1 + b.1, a.2.max(b.2), a.3 + b.3),
                );
            if active == 0 || mask_sum <= 0.0 {
                return Ok((0.0, 0.0, 0));
            }
            return Ok((kl_sum / mask_sum, max_kl, active));
        }
        return Ok(advantage::compute_token_kl_divergence_internal(
            cs, rs, ms, estimator, clamp,
        ));
    }

    let mut kl_sum = 0.0_f64;
    let mut mask_sum = 0.0_f64;
    let mut max_kl = f64::NEG_INFINITY;
    let mut active = 0usize;
    for b in 0..batch_size {
        for t in 0..seq_len {
            let w = m[[b, t]];
            if w <= 0.0 {
                continue;
            }
            let d = (r[[b, t]] - cur[[b, t]]).clamp(-clamp, clamp);
            let kl = match est_mode {
                1 => -d,
                2 => 0.5 * d * d,
                _ => d.exp() - d - 1.0,
            };
            kl_sum += kl * w;
            mask_sum += w;
            if kl > max_kl {
                max_kl = kl;
            }
            active += 1;
        }
    }
    if active == 0 || mask_sum <= 0.0 {
        return Ok((0.0, 0.0, 0));
    }
    Ok((kl_sum / mask_sum, max_kl, active))
}

/// Fused single-pass computation of importance-ratio stats, Kish ESS, clip/CISPO fractions,
/// and sequence-level GSPO geometric-mean ratio over ``[B, T]``.
#[pyfunction]
#[pyo3(signature = (logp_cur, logp_old, mask, clip_low=0.2, clip_high=0.2, is_cap=5.0, ratio_clamp=20.0))]
#[allow(clippy::too_many_arguments)]
fn compute_sequence_ratio_stats<'py>(
    py: Python<'py>,
    logp_cur: PyReadonlyArray2<'py, f64>,
    logp_old: PyReadonlyArray2<'py, f64>,
    mask: PyReadonlyArray2<'py, f64>,
    clip_low: f64,
    clip_high: f64,
    is_cap: f64,
    ratio_clamp: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let cur = logp_cur.as_array();
    let old = logp_old.as_array();
    let m = mask.as_array();
    let (batch_size, seq_len) = cur.dim();
    if old.dim() != (batch_size, seq_len) || m.dim() != (batch_size, seq_len) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch between logp_cur, logp_old, and mask",
        ));
    }

    let stats = if batch_size == 0 || seq_len == 0 {
        advantage::SequenceRatioStats {
            ratio_mean: 1.0,
            ratio_max: 1.0,
            clip_fraction: 0.0,
            cispo_cap_fraction: 0.0,
            effective_sample_size: 0.0,
            gspo_mean_seq_ratio: 1.0,
            active_tokens: 0,
        }
    } else if let (Some(cs), Some(os), Some(ms)) = (cur.as_slice(), old.as_slice(), m.as_slice()) {
        if batch_size * seq_len >= 16_384 {
            let lo = 1.0 - clip_low;
            let hi = 1.0 + clip_high;
            let (r_sum, r2_sum, m_sum, r_max, c_sum, ci_sum, act_tok, seq_sum, act_seq) =
                (0..batch_size)
                    .into_par_iter()
                    .map(|b| {
                        let base = b * seq_len;
                        let mut rs = 0.0_f64;
                        let mut r2 = 0.0_f64;
                        let mut wm = 0.0_f64;
                        let mut rx = f64::NEG_INFINITY;
                        let mut cs_b = 0.0_f64;
                        let mut cis_b = 0.0_f64;
                        let mut at = 0usize;
                        let mut row_diff = 0.0_f64;
                        let mut row_m = 0.0_f64;
                        for t in 0..seq_len {
                            let idx = base + t;
                            let w = ms[idx];
                            if w <= 0.0 {
                                continue;
                            }
                            let raw_d = cs[idx] - os[idx];
                            let r = raw_d.clamp(-ratio_clamp, ratio_clamp).exp();
                            rs += r * w;
                            r2 += r * r * w;
                            wm += w;
                            if r > rx {
                                rx = r;
                            }
                            if r < lo || r > hi {
                                cs_b += w;
                            }
                            if r > is_cap {
                                cis_b += w;
                            }
                            row_diff += raw_d * w;
                            row_m += w;
                            at += 1;
                        }
                        let (sr, aseq) = if row_m > 0.0 {
                            ((row_diff / row_m).clamp(-ratio_clamp, ratio_clamp).exp(), 1usize)
                        } else {
                            (0.0, 0usize)
                        };
                        (rs, r2, wm, rx, cs_b, cis_b, at, sr, aseq)
                    })
                    .reduce(
                        || (0.0, 0.0, 0.0, f64::NEG_INFINITY, 0.0, 0.0, 0usize, 0.0, 0usize),
                        |a, b| {
                            (
                                a.0 + b.0,
                                a.1 + b.1,
                                a.2 + b.2,
                                a.3.max(b.3),
                                a.4 + b.4,
                                a.5 + b.5,
                                a.6 + b.6,
                                a.7 + b.7,
                                a.8 + b.8,
                            )
                        },
                    );
            if act_tok == 0 || m_sum <= 0.0 {
                advantage::SequenceRatioStats {
                    ratio_mean: 1.0,
                    ratio_max: 1.0,
                    clip_fraction: 0.0,
                    cispo_cap_fraction: 0.0,
                    effective_sample_size: 0.0,
                    gspo_mean_seq_ratio: 1.0,
                    active_tokens: 0,
                }
            } else {
                advantage::SequenceRatioStats {
                    ratio_mean: r_sum / m_sum,
                    ratio_max: r_max,
                    clip_fraction: c_sum / m_sum,
                    cispo_cap_fraction: ci_sum / m_sum,
                    effective_sample_size: if r2_sum > 0.0 {
                        (r_sum * r_sum) / r2_sum
                    } else {
                        0.0
                    },
                    gspo_mean_seq_ratio: if act_seq > 0 {
                        seq_sum / (act_seq as f64)
                    } else {
                        1.0
                    },
                    active_tokens: act_tok,
                }
            }
        } else {
            advantage::compute_sequence_ratio_stats_internal(
                cs, os, ms, batch_size, seq_len, clip_low, clip_high, is_cap, ratio_clamp,
            )
        }
    } else {
        let cs: Vec<f64> = cur.iter().copied().collect();
        let os: Vec<f64> = old.iter().copied().collect();
        let ms: Vec<f64> = m.iter().copied().collect();
        advantage::compute_sequence_ratio_stats_internal(
            &cs, &os, &ms, batch_size, seq_len, clip_low, clip_high, is_cap, ratio_clamp,
        )
    };

    let out = PyDict::new(py);
    out.set_item("ratio_mean", stats.ratio_mean)?;
    out.set_item("ratio_max", stats.ratio_max)?;
    out.set_item("clip_fraction", stats.clip_fraction)?;
    out.set_item("cispo_cap_fraction", stats.cispo_cap_fraction)?;
    out.set_item("effective_sample_size", stats.effective_sample_size)?;
    out.set_item("gspo_mean_seq_ratio", stats.gspo_mean_seq_ratio)?;
    out.set_item("active_tokens", stats.active_tokens)?;
    Ok(out)
}

/// Compute GiGPO (Group-in-Group Policy Optimization) macro episode + micro
/// anchor-state step-group advantages across multi-turn agent trajectories.
#[pyfunction]
#[pyo3(signature = (episode_rewards, step_rewards, anchor_state_ids, episode_weight=1.0, step_weight=0.5, gamma=0.98, normalize_std=false))]
#[allow(clippy::too_many_arguments)]
fn compute_gigpo_step_advantages<'py>(
    py: Python<'py>,
    episode_rewards: Vec<f64>,
    step_rewards: Vec<Vec<f64>>,
    anchor_state_ids: Vec<Vec<u64>>,
    episode_weight: f64,
    step_weight: f64,
    gamma: f64,
    normalize_std: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py.detach(|| {
        advantage::compute_gigpo_step_advantages_internal(
            &episode_rewards,
            &step_rewards,
            &anchor_state_ids,
            episode_weight,
            step_weight,
            gamma,
            normalize_std,
        )
    });
    let out = PyDict::new(py);
    out.set_item("episode_advantages", res.episode_advantages)?;
    out.set_item("step_returns", res.step_returns)?;
    out.set_item("step_advantages", res.step_advantages)?;
    out.set_item("turn_advantages", res.turn_advantages)?;
    out.set_item("anchor_group_count", res.anchor_group_count)?;
    out.set_item("shared_step_fraction", res.shared_step_fraction)?;
    Ok(out)
}

/// Rayon-parallel expansion of ragged per-turn advantages onto a ``[B, seq_len]``
/// float64 NumPy matrix (prompt / observation / pad tokens remain exact ``0.0``).
#[pyfunction]
fn batch_expand_turn_advantages<'py>(
    py: Python<'py>,
    turn_advantages: Vec<Vec<f64>>,
    turn_spans: Vec<Vec<(usize, usize)>>,
    seq_len: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let bsz = turn_advantages.len();
    let flat: Vec<f64> = py.detach(|| {
        if bsz == 0 || seq_len == 0 {
            return vec![];
        }
        if bsz >= 32 {
            let mut out = vec![0.0_f64; bsz * seq_len];
            out.par_chunks_mut(seq_len)
                .enumerate()
                .for_each(|(b, row)| {
                    let advs = &turn_advantages[b];
                    if let Some(spans) = turn_spans.get(b) {
                        for (&adv, &(s, e)) in advs.iter().zip(spans.iter()) {
                            let lo = s.min(seq_len);
                            let hi = e.min(seq_len);
                            if lo < hi {
                                let clean = if adv.is_finite() { adv } else { 0.0 };
                                row[lo..hi].fill(clean);
                            }
                        }
                    }
                });
            out
        } else {
            advantage::batch_expand_turn_advantages_internal(
                &turn_advantages,
                &turn_spans,
                seq_len,
            )
        }
    });
    let arr = Array2::from_shape_vec((bsz, seq_len), flat)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}")))?;
    Ok(arr.to_pyarray(py))
}

/// Compute dense per-token On-Policy Reverse-KL Distillation (OPD) advantages
/// optionally blended with verifiable RL/GiGPO token advantages over ``[B, T]``.
#[pyfunction]
#[pyo3(signature = (student_logprobs, teacher_logprobs, mask, rl_advantages=None, opd_coef=1.0, rl_coef=1.0, adv_clip=5.0, center_per_token=false))]
#[allow(clippy::too_many_arguments)]
fn compute_opd_reverse_kl_advantages<'py>(
    py: Python<'py>,
    student_logprobs: PyReadonlyArray2<'py, f64>,
    teacher_logprobs: PyReadonlyArray2<'py, f64>,
    mask: PyReadonlyArray2<'py, f64>,
    rl_advantages: Option<PyReadonlyArray2<'py, f64>>,
    opd_coef: f64,
    rl_coef: f64,
    adv_clip: f64,
    center_per_token: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let s = student_logprobs.as_array();
    let t = teacher_logprobs.as_array();
    let m = mask.as_array();
    let (bsz, seq_len) = s.dim();
    if t.dim() != (bsz, seq_len) || m.dim() != (bsz, seq_len) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch between student_logprobs, teacher_logprobs, and mask",
        ));
    }
    let rl_vec: Option<Vec<f64>> = match rl_advantages {
        Some(ref r_arr) => {
            let r = r_arr.as_array();
            if r.dim() != (bsz, seq_len) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "Shape mismatch between rl_advantages and student_logprobs",
                ));
            }
            Some(if let Some(sl) = r.as_slice() {
                sl.to_vec()
            } else {
                r.iter().copied().collect()
            })
        }
        None => None,
    };

    let s_vec: Vec<f64> = if let Some(sl) = s.as_slice() {
        sl.to_vec()
    } else {
        s.iter().copied().collect()
    };
    let t_vec: Vec<f64> = if let Some(sl) = t.as_slice() {
        sl.to_vec()
    } else {
        t.iter().copied().collect()
    };
    let m_vec: Vec<f64> = if let Some(sl) = m.as_slice() {
        sl.to_vec()
    } else {
        m.iter().copied().collect()
    };

    let res = py.detach(|| {
        advantage::compute_opd_reverse_kl_advantages_internal(
            &s_vec,
            &t_vec,
            &m_vec,
            rl_vec.as_deref(),
            bsz,
            seq_len,
            opd_coef,
            rl_coef,
            adv_clip,
            center_per_token,
        )
    });

    let arr = Array2::from_shape_vec((bsz, seq_len), res.advantages)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("Shape error: {e}")))?;
    let out = PyDict::new(py);
    out.set_item("advantages", arr.to_pyarray(py))?;
    out.set_item("reverse_kl_mean", res.reverse_kl_mean)?;
    out.set_item("mean_logprob_gap", res.mean_logprob_gap)?;
    out.set_item("clipped_fraction", res.clipped_fraction)?;
    out.set_item("active_tokens", res.active_tokens)?;
    Ok(out)
}

/// Bottom-up TreeRPO / TreePO branching credit assignment over a rollout tree.
#[pyfunction]
#[pyo3(signature = (parent_ids, node_rewards, is_leaf, gamma=1.0, normalize_std=false, leave_one_out=false))]
fn compute_tree_branch_advantages<'py>(
    py: Python<'py>,
    parent_ids: Vec<i64>,
    node_rewards: Vec<f64>,
    is_leaf: Vec<bool>,
    gamma: f64,
    normalize_std: bool,
    leave_one_out: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py
        .detach(|| {
            advantage::compute_tree_branch_advantages_internal(
                &parent_ids,
                &node_rewards,
                &is_leaf,
                gamma,
                normalize_std,
                leave_one_out,
            )
        })
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("node_values", res.node_values)?;
    out.set_item("node_advantages", res.node_advantages)?;
    out.set_item("branch_point_count", res.branch_point_count)?;
    out.set_item("leaf_count", res.leaf_count)?;
    out.set_item("max_depth", res.max_depth)?;
    out.set_item("prefix_sharing_savings", res.prefix_sharing_savings)?;
    Ok(out)
}

/// Select highest-uncertainty decision turns per trajectory for entropy-guided
/// TreeRPO branching while quantifying KV-prefix reuse potential.
#[pyfunction]
#[pyo3(signature = (token_uncertainties, mask, turn_spans, max_forks_per_episode=2, min_uncertainty=0.5))]
fn select_entropy_fork_points<'py>(
    py: Python<'py>,
    token_uncertainties: PyReadonlyArray2<'py, f64>,
    mask: PyReadonlyArray2<'py, f64>,
    turn_spans: Vec<Vec<(usize, usize)>>,
    max_forks_per_episode: usize,
    min_uncertainty: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let u = token_uncertainties.as_array();
    let m = mask.as_array();
    let (bsz, seq_len) = u.dim();
    if m.dim() != (bsz, seq_len) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch between token_uncertainties and mask",
        ));
    }
    let u_vec: Vec<f64> = if let Some(sl) = u.as_slice() {
        sl.to_vec()
    } else {
        u.iter().copied().collect()
    };
    let m_vec: Vec<f64> = if let Some(sl) = m.as_slice() {
        sl.to_vec()
    } else {
        m.iter().copied().collect()
    };

    let res = py.detach(|| {
        advantage::select_entropy_fork_points_internal(
            &u_vec,
            &m_vec,
            &turn_spans,
            bsz,
            seq_len,
            max_forks_per_episode,
            min_uncertainty,
        )
    });

    let out = PyDict::new(py);
    out.set_item("fork_turn_indices", res.fork_turn_indices)?;
    out.set_item("turn_mean_uncertainty", res.turn_mean_uncertainty)?;
    out.set_item("turn_max_uncertainty", res.turn_max_uncertainty)?;
    out.set_item("total_forks_selected", res.total_forks_selected)?;
    out.set_item("mean_prefix_reuse_fraction", res.mean_prefix_reuse_fraction)?;
    Ok(out)
}

/// Compute overflow-free unbiased ``pass@k``, without-replacement ``pass^k``,
/// and τ-bench IID ``pass^k`` across a batch of evaluation tasks.
#[pyfunction]
#[pyo3(signature = (total_samples, correct_samples, ks))]
fn compute_pass_at_k_batch<'py>(
    py: Python<'py>,
    total_samples: Vec<usize>,
    correct_samples: Vec<usize>,
    ks: Vec<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let res = py.detach(|| {
        let num_tasks = total_samples.len().min(correct_samples.len());
        if num_tasks >= 256 && ks.len() >= 2 {
            let per_k: Vec<(f64, f64, f64, usize)> = ks
                .par_iter()
                .map(|&k| {
                    if k == 0 {
                        return (0.0, 0.0, 0.0, 0);
                    }
                    let mut sum_at = 0.0_f64;
                    let mut sum_pow = 0.0_f64;
                    let mut sum_iid = 0.0_f64;
                    let mut elig = 0usize;
                    for i in 0..num_tasks {
                        let n = total_samples[i];
                        if n < k {
                            continue;
                        }
                        let c = correct_samples[i].min(n);
                        sum_at += advantage::single_pass_at_k(n, c, k);
                        sum_pow += advantage::single_pass_pow_k(n, c, k);
                        let p = (c as f64) / (n as f64);
                        sum_iid += p.powi(k.min(i32::MAX as usize) as i32);
                        elig += 1;
                    }
                    if elig > 0 {
                        let d = elig as f64;
                        (sum_at / d, sum_pow / d, sum_iid / d, elig)
                    } else {
                        (0.0, 0.0, 0.0, 0)
                    }
                })
                .collect();
            advantage::PassAtKBatchResult {
                ks: ks.clone(),
                pass_at_k: per_k.iter().map(|t| t.0).collect(),
                pass_pow_k: per_k.iter().map(|t| t.1).collect(),
                pass_pow_k_iid: per_k.iter().map(|t| t.2).collect(),
                eligible_tasks: per_k.iter().map(|t| t.3).collect(),
                num_tasks,
            }
        } else {
            advantage::compute_pass_at_k_batch_internal(&total_samples, &correct_samples, &ks)
        }
    });

    let out = PyDict::new(py);
    out.set_item("ks", res.ks)?;
    out.set_item("pass_at_k", res.pass_at_k)?;
    out.set_item("pass_pow_k", res.pass_pow_k)?;
    out.set_item("pass_pow_k_iid", res.pass_pow_k_iid)?;
    out.set_item("eligible_tasks", res.eligible_tasks)?;
    out.set_item("num_tasks", res.num_tasks)?;
    Ok(out)
}

/// Apply DAPO Soft Overlong Punishment & length-budget shaping across a batch.
#[pyfunction]
#[pyo3(signature = (base_rewards, response_lengths, max_length, cache_length, max_penalty=1.0))]
fn compute_dapo_overlong_shaping<'py>(
    py: Python<'py>,
    base_rewards: PyReadonlyArray1<'py, f64>,
    response_lengths: PyReadonlyArray1<'py, i64>,
    max_length: usize,
    cache_length: usize,
    max_penalty: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let rew_arr = base_rewards.as_array();
    let len_arr = response_lengths.as_array();
    let rew_vec: Vec<f64> = if let Some(sl) = rew_arr.as_slice() {
        sl.to_vec()
    } else {
        rew_arr.iter().copied().collect()
    };
    let len_vec: Vec<usize> = len_arr.iter().map(|&v| v.max(0) as usize).collect();

    let res = py.detach(|| {
        advantage::compute_dapo_overlong_shaping_internal(
            &rew_vec,
            &len_vec,
            max_length,
            cache_length,
            max_penalty,
        )
    });

    let out = PyDict::new(py);
    out.set_item("shaped_rewards", Array1::from(res.shaped_rewards).to_pyarray(py))?;
    out.set_item("penalties", Array1::from(res.penalties).to_pyarray(py))?;
    out.set_item("soft_penalized_fraction", res.soft_penalized_fraction)?;
    out.set_item("truncated_fraction", res.truncated_fraction)?;
    out.set_item("mean_penalty", res.mean_penalty)?;
    out.set_item("mean_length", res.mean_length)?;
    out.set_item("p95_length", res.p95_length)?;
    out.set_item("num_samples", res.num_samples)?;
    Ok(out)
}

/// Compute masked policy entropy statistics, asymmetric clip saturation, and
/// an exploration-collapse watchdog verdict.
#[pyfunction]
#[pyo3(signature = (token_entropies, logp_cur, logp_old, advantages, mask, clip_low=0.2, clip_high=0.28, entropy_floor=0.08, entropy_ceiling=2.5, max_clip_high_pos_frac=0.25))]
#[allow(clippy::too_many_arguments)]
fn compute_entropy_health_stats<'py>(
    py: Python<'py>,
    token_entropies: PyReadonlyArray2<'py, f64>,
    logp_cur: PyReadonlyArray2<'py, f64>,
    logp_old: PyReadonlyArray2<'py, f64>,
    advantages: PyReadonlyArray2<'py, f64>,
    mask: PyReadonlyArray2<'py, f64>,
    clip_low: f64,
    clip_high: f64,
    entropy_floor: f64,
    entropy_ceiling: f64,
    max_clip_high_pos_frac: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let h = token_entropies.as_array();
    let lc = logp_cur.as_array();
    let lo = logp_old.as_array();
    let adv = advantages.as_array();
    let m = mask.as_array();
    let shape = h.dim();
    if lc.dim() != shape || lo.dim() != shape || adv.dim() != shape || m.dim() != shape {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch across token_entropies, logp_cur, logp_old, advantages, and mask",
        ));
    }

    let to_vec = |arr: ndarray::ArrayView2<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let h_vec = to_vec(h);
    let lc_vec = to_vec(lc);
    let lo_vec = to_vec(lo);
    let adv_vec = to_vec(adv);
    let m_vec = to_vec(m);

    let res = py.detach(|| {
        advantage::compute_entropy_health_stats_internal(
            &h_vec,
            &lc_vec,
            &lo_vec,
            &adv_vec,
            &m_vec,
            clip_low,
            clip_high,
            entropy_floor,
            entropy_ceiling,
            max_clip_high_pos_frac,
        )
    });

    let out = PyDict::new(py);
    out.set_item("mean_entropy", res.mean_entropy)?;
    out.set_item("std_entropy", res.std_entropy)?;
    out.set_item("min_entropy", res.min_entropy)?;
    out.set_item("max_entropy", res.max_entropy)?;
    out.set_item("low_entropy_fraction", res.low_entropy_fraction)?;
    out.set_item("clip_high_pos_fraction", res.clip_high_pos_fraction)?;
    out.set_item("clip_low_neg_fraction", res.clip_low_neg_fraction)?;
    out.set_item("active_tokens", res.active_tokens)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item(
        "recommended_entropy_coef_scale",
        res.recommended_entropy_coef_scale,
    )?;
    Ok(out)
}

/// Compute Primal-Dual Lagrangian constrained rewards, violation rates, joint
/// feasibility, and projected dual-ascent multiplier updates.
#[pyfunction]
#[pyo3(signature = (task_rewards, constraint_costs, dual_lambdas, cost_limits, dual_lrs, max_lambdas))]
fn compute_lagrangian_constrained_rewards<'py>(
    py: Python<'py>,
    task_rewards: PyReadonlyArray1<'py, f64>,
    constraint_costs: PyReadonlyArray2<'py, f64>,
    dual_lambdas: PyReadonlyArray1<'py, f64>,
    cost_limits: PyReadonlyArray1<'py, f64>,
    dual_lrs: PyReadonlyArray1<'py, f64>,
    max_lambdas: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let r_arr = task_rewards.as_array();
    let c_arr = constraint_costs.as_array();
    let (n, m) = c_arr.dim();
    if r_arr.len() != n {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Length mismatch between task_rewards and constraint_costs rows",
        ));
    }
    let to_vec1 = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let r_vec = to_vec1(r_arr);
    let c_vec: Vec<f64> = if let Some(sl) = c_arr.as_slice() {
        sl.to_vec()
    } else {
        c_arr.iter().copied().collect()
    };
    let l_vec = to_vec1(dual_lambdas.as_array());
    let lim_vec = to_vec1(cost_limits.as_array());
    let lr_vec = to_vec1(dual_lrs.as_array());
    let cap_vec = to_vec1(max_lambdas.as_array());

    let res = py.detach(|| {
        advantage::compute_lagrangian_constrained_rewards_internal(
            &r_vec, &c_vec, &l_vec, &lim_vec, &lr_vec, &cap_vec, n, m,
        )
    });

    let out = PyDict::new(py);
    out.set_item("penalized_rewards", Array1::from(res.penalized_rewards).to_pyarray(py))?;
    out.set_item(
        "total_cost_penalties",
        Array1::from(res.total_cost_penalties).to_pyarray(py),
    )?;
    out.set_item("mean_costs", res.mean_costs)?;
    out.set_item("violation_rates", res.violation_rates)?;
    out.set_item("updated_lambdas", res.updated_lambdas)?;
    out.set_item("feasible_fraction", res.feasible_fraction)?;
    out.set_item("all_constraints_satisfied", res.all_constraints_satisfied)?;
    out.set_item("num_samples", res.num_samples)?;
    out.set_item("num_constraints", res.num_constraints)?;
    Ok(out)
}

/// Compute exact multi-objective non-dominated Pareto frontier, domination counts,
/// finite NSGA-II crowding distances, and scalarized weighted scores.
#[pyfunction]
#[pyo3(signature = (objectives, weights=None))]
fn compute_pareto_frontier_ranks<'py>(
    py: Python<'py>,
    objectives: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let obj_arr = objectives.as_array();
    let (n, d) = obj_arr.dim();
    let obj_vec: Vec<f64> = if let Some(sl) = obj_arr.as_slice() {
        sl.to_vec()
    } else {
        obj_arr.iter().copied().collect()
    };
    let w_vec: Vec<f64> = match weights {
        Some(w_in) => {
            let wa = w_in.as_array();
            if let Some(sl) = wa.as_slice() {
                sl.to_vec()
            } else {
                wa.iter().copied().collect()
            }
        }
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_pareto_frontier_ranks_internal(&obj_vec, &w_vec, n, d)
    });

    let out = PyDict::new(py);
    out.set_item("pareto_front_indices", res.pareto_front_indices)?;
    out.set_item("dominated_counts", res.dominated_counts)?;
    out.set_item("crowding_distances", res.crowding_distances)?;
    out.set_item("weighted_scores", res.weighted_scores)?;
    out.set_item("pareto_fraction", res.pareto_fraction)?;
    out.set_item("best_pareto_index", res.best_pareto_index)?;
    out.set_item("num_candidates", res.num_candidates)?;
    out.set_item("num_objectives", res.num_objectives)?;
    Ok(out)
}

/// Compute grouped CVaR risk-sensitive zero-sum advantages and lower-tail CVaR diagnostics.
#[pyfunction]
#[pyo3(signature = (rewards, group_sizes=None, alpha=0.25, risk_weight=0.5, normalize_std=false))]
fn compute_cvar_risk_advantages<'py>(
    py: Python<'py>,
    rewards: PyReadonlyArray1<'py, f64>,
    group_sizes: Option<PyReadonlyArray1<'py, i64>>,
    alpha: f64,
    risk_weight: f64,
    normalize_std: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let r_arr = rewards.as_array();
    let r_vec: Vec<f64> = if let Some(sl) = r_arr.as_slice() {
        sl.to_vec()
    } else {
        r_arr.iter().copied().collect()
    };
    let gs_vec: Vec<usize> = match group_sizes {
        Some(g_in) => g_in
            .as_array()
            .iter()
            .map(|&v| if v > 0 { v as usize } else { 0usize })
            .collect(),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_cvar_risk_advantages_internal(
            &r_vec,
            &gs_vec,
            alpha,
            risk_weight,
            normalize_std,
        )
    });

    let out = PyDict::new(py);
    out.set_item("advantages", Array1::from(res.advantages).to_pyarray(py))?;
    out.set_item("group_means", res.group_means)?;
    out.set_item("group_cvars", res.group_cvars)?;
    out.set_item("group_blended_scores", res.group_blended_scores)?;
    out.set_item("mean_reward", res.mean_reward)?;
    out.set_item("mean_cvar", res.mean_cvar)?;
    out.set_item("tail_shortfall", res.tail_shortfall)?;
    out.set_item("num_groups", res.num_groups)?;
    out.set_item("num_samples", res.num_samples)?;
    Ok(out)
}

/// Compute exact closed-form without-replacement Best-of-N test-time scaling curves,
/// oracle upper bounds, reranker lifts, ECE, Brier score, and selective Risk-Coverage AURC.
#[pyfunction]
#[pyo3(signature = (candidate_scores, verifier_labels, ns, num_bins=10))]
fn compute_test_time_scaling_metrics<'py>(
    py: Python<'py>,
    candidate_scores: PyReadonlyArray2<'py, f64>,
    verifier_labels: PyReadonlyArray2<'py, f64>,
    ns: PyReadonlyArray1<'py, i64>,
    num_bins: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let s_arr = candidate_scores.as_array();
    let y_arr = verifier_labels.as_array();
    let (t, k) = s_arr.dim();
    if y_arr.dim() != (t, k) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "Shape mismatch between candidate_scores and verifier_labels",
        ));
    }
    let s_vec: Vec<f64> = if let Some(sl) = s_arr.as_slice() {
        sl.to_vec()
    } else {
        s_arr.iter().copied().collect()
    };
    let y_vec: Vec<f64> = if let Some(sl) = y_arr.as_slice() {
        sl.to_vec()
    } else {
        y_arr.iter().copied().collect()
    };
    let n_vec: Vec<usize> = ns
        .as_array()
        .iter()
        .map(|&v| if v > 0 { v as usize } else { 0usize })
        .collect();

    let res = py.detach(|| {
        advantage::compute_test_time_scaling_metrics_internal(
            &s_vec, &y_vec, &n_vec, t, k, num_bins,
        )
    });

    let out = PyDict::new(py);
    out.set_item("ns", res.ns)?;
    out.set_item("best_of_n_scores", res.best_of_n_scores)?;
    out.set_item("oracle_scores", res.oracle_scores)?;
    out.set_item("reranker_lifts", res.reranker_lifts)?;
    out.set_item("eligible_counts", res.eligible_counts)?;
    out.set_item("mean_pass_at_1", res.mean_pass_at_1)?;
    out.set_item("ece", res.ece)?;
    out.set_item("brier_score", res.brier_score)?;
    out.set_item("aurc", res.aurc)?;
    out.set_item("num_tasks", res.num_tasks)?;
    out.set_item("num_candidates", res.num_candidates)?;
    Ok(out)
}

/// Compute Bradley-Terry MLE strengths, Elo ratings, and analytical Fisher 95% CIs.
#[pyfunction]
#[pyo3(signature = (win_matrix, tie_matrix=None, max_iters=200, tol=1e-9, init_elo=1500.0, prior=1e-3))]
fn compute_bradley_terry_ratings<'py>(
    py: Python<'py>,
    win_matrix: PyReadonlyArray2<'py, f64>,
    tie_matrix: Option<PyReadonlyArray2<'py, f64>>,
    max_iters: usize,
    tol: f64,
    init_elo: f64,
    prior: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let w_arr = win_matrix.as_array();
    let (m, cols) = w_arr.dim();
    if m != cols {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "win_matrix must be square [M, M]",
        ));
    }
    let w_vec: Vec<f64> = if let Some(sl) = w_arr.as_slice() {
        sl.to_vec()
    } else {
        w_arr.iter().copied().collect()
    };
    let t_vec: Vec<f64> = match tie_matrix {
        Some(tm) => {
            let ta = tm.as_array();
            if ta.dim() != (m, m) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "tie_matrix shape must match win_matrix [M, M]",
                ));
            }
            if let Some(sl) = ta.as_slice() {
                sl.to_vec()
            } else {
                ta.iter().copied().collect()
            }
        }
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_bradley_terry_ratings_internal(
            &w_vec, &t_vec, m, max_iters, tol, init_elo, prior,
        )
    });

    let pred_mat = Array2::from_shape_vec((m, m), res.predicted_win_matrix)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("strengths", res.strengths)?;
    out.set_item("elo_ratings", res.elo_ratings)?;
    out.set_item("elo_se", res.elo_se)?;
    out.set_item("elo_ci_low", res.elo_ci_low)?;
    out.set_item("elo_ci_high", res.elo_ci_high)?;
    out.set_item("win_rates", res.win_rates)?;
    out.set_item("total_matches", res.total_matches)?;
    out.set_item("predicted_win_matrix", pred_mat.to_pyarray(py))?;
    out.set_item("ranking_indices", res.ranking_indices)?;
    out.set_item("champion_index", res.champion_index)?;
    out.set_item("iterations", res.iterations)?;
    out.set_item("converged", res.converged)?;
    out.set_item("num_models", res.num_models)?;
    Ok(out)
}

/// Compute exact deterministic SplitMix64 paired bootstrap promotion gate diagnostics.
#[pyfunction]
#[pyo3(signature = (candidate_scores, baseline_scores, num_resamples=2000, alpha=0.05, min_lift=0.0, max_regression_rate=0.10, severe_regression_threshold=0.15, seed=42))]
#[allow(clippy::too_many_arguments)]
fn compute_paired_bootstrap_promotion<'py>(
    py: Python<'py>,
    candidate_scores: PyReadonlyArray1<'py, f64>,
    baseline_scores: PyReadonlyArray1<'py, f64>,
    num_resamples: usize,
    alpha: f64,
    min_lift: f64,
    max_regression_rate: f64,
    severe_regression_threshold: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    let c_arr = candidate_scores.as_array();
    let b_arr = baseline_scores.as_array();
    let c_vec: Vec<f64> = if let Some(sl) = c_arr.as_slice() {
        sl.to_vec()
    } else {
        c_arr.iter().copied().collect()
    };
    let b_vec: Vec<f64> = if let Some(sl) = b_arr.as_slice() {
        sl.to_vec()
    } else {
        b_arr.iter().copied().collect()
    };

    let res = py.detach(|| {
        advantage::compute_paired_bootstrap_promotion_internal(
            &c_vec,
            &b_vec,
            num_resamples,
            alpha,
            min_lift,
            max_regression_rate,
            severe_regression_threshold,
            seed,
        )
    });

    let out = PyDict::new(py);
    out.set_item("mean_lift", res.mean_lift)?;
    out.set_item("std_lift", res.std_lift)?;
    out.set_item("cohens_d", res.cohens_d)?;
    out.set_item("ci_low", res.ci_low)?;
    out.set_item("ci_high", res.ci_high)?;
    out.set_item("p_value_greater", res.p_value_greater)?;
    out.set_item("win_rate", res.win_rate)?;
    out.set_item("tie_rate", res.tie_rate)?;
    out.set_item("loss_rate", res.loss_rate)?;
    out.set_item("severe_regression_rate", res.severe_regression_rate)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_samples", res.num_samples)?;
    out.set_item("num_resamples", res.num_resamples)?;
    Ok(out)
}

/// Compute exact batched offline-to-online preference optimization losses and gradients
/// for DPO / cDPO, reference-free SimPO, ORPO, and IPO.
#[pyfunction]
#[pyo3(signature = (chosen_logps, rejected_logps, ref_chosen_logps=None, ref_rejected_logps=None, chosen_lengths=None, rejected_lengths=None, method="dpo", beta=0.1, gamma=0.5, label_smoothing=0.0))]
#[allow(clippy::too_many_arguments)]
fn compute_preference_losses<'py>(
    py: Python<'py>,
    chosen_logps: PyReadonlyArray1<'py, f64>,
    rejected_logps: PyReadonlyArray1<'py, f64>,
    ref_chosen_logps: Option<PyReadonlyArray1<'py, f64>>,
    ref_rejected_logps: Option<PyReadonlyArray1<'py, f64>>,
    chosen_lengths: Option<PyReadonlyArray1<'py, f64>>,
    rejected_lengths: Option<PyReadonlyArray1<'py, f64>>,
    method: &str,
    beta: f64,
    gamma: f64,
    label_smoothing: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let c_vec = to_vec(chosen_logps.as_array());
    let r_vec = to_vec(rejected_logps.as_array());
    let rc_vec = ref_chosen_logps
        .map(|a| to_vec(a.as_array()))
        .unwrap_or_default();
    let rr_vec = ref_rejected_logps
        .map(|a| to_vec(a.as_array()))
        .unwrap_or_default();
    let lc_vec = chosen_lengths
        .map(|a| to_vec(a.as_array()))
        .unwrap_or_default();
    let lr_vec = rejected_lengths
        .map(|a| to_vec(a.as_array()))
        .unwrap_or_default();
    let method_owned = method.to_string();

    let res = py.detach(|| {
        advantage::compute_preference_losses_internal(
            &c_vec,
            &r_vec,
            &rc_vec,
            &rr_vec,
            &lc_vec,
            &lr_vec,
            &method_owned,
            beta,
            gamma,
            label_smoothing,
        )
    });

    let out = PyDict::new(py);
    out.set_item("losses", Array1::from(res.losses).to_pyarray(py))?;
    out.set_item(
        "chosen_rewards",
        Array1::from(res.chosen_rewards).to_pyarray(py),
    )?;
    out.set_item(
        "rejected_rewards",
        Array1::from(res.rejected_rewards).to_pyarray(py),
    )?;
    out.set_item("margins", Array1::from(res.margins).to_pyarray(py))?;
    out.set_item("grad_chosen", Array1::from(res.grad_chosen).to_pyarray(py))?;
    out.set_item(
        "grad_rejected",
        Array1::from(res.grad_rejected).to_pyarray(py),
    )?;
    out.set_item("mean_loss", res.mean_loss)?;
    out.set_item("mean_margin", res.mean_margin)?;
    out.set_item("accuracy", res.accuracy)?;
    out.set_item("mean_chosen_reward", res.mean_chosen_reward)?;
    out.set_item("mean_rejected_reward", res.mean_rejected_reward)?;
    out.set_item("method", res.method)?;
    out.set_item("num_pairs", res.num_pairs)?;
    Ok(out)
}

/// Compute reliability-weighted Verifier Ensemble Meta-Judge consensus, outlier suppression,
/// pairwise inter-rater agreement, and selective abstention flags.
#[pyfunction]
#[pyo3(signature = (judge_scores, judge_reliabilities=None, abstention_std_threshold=0.25, auto_calibrate=true, pass_threshold=0.5))]
fn compute_verifier_ensemble_scores<'py>(
    py: Python<'py>,
    judge_scores: PyReadonlyArray2<'py, f64>,
    judge_reliabilities: Option<PyReadonlyArray1<'py, f64>>,
    abstention_std_threshold: f64,
    auto_calibrate: bool,
    pass_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let s_arr = judge_scores.as_array();
    let (n, j) = s_arr.dim();
    let s_vec: Vec<f64> = if let Some(sl) = s_arr.as_slice() {
        sl.to_vec()
    } else {
        s_arr.iter().copied().collect()
    };
    let rel_vec: Vec<f64> = match judge_reliabilities {
        Some(r_in) => {
            let ra = r_in.as_array();
            if let Some(sl) = ra.as_slice() {
                sl.to_vec()
            } else {
                ra.iter().copied().collect()
            }
        }
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_verifier_ensemble_scores_internal(
            &s_vec,
            &rel_vec,
            n,
            j,
            abstention_std_threshold,
            auto_calibrate,
            pass_threshold,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "consensus_scores",
        Array1::from(res.consensus_scores).to_pyarray(py),
    )?;
    out.set_item(
        "disagreement_stds",
        Array1::from(res.disagreement_stds).to_pyarray(py),
    )?;
    out.set_item(
        "sample_agreements",
        Array1::from(res.sample_agreements).to_pyarray(py),
    )?;
    out.set_item("abstain_mask", res.abstain_mask)?;
    out.set_item("effective_judge_weights", res.effective_judge_weights)?;
    out.set_item("judge_disagreement_mse", res.judge_disagreement_mse)?;
    out.set_item("mean_consensus_score", res.mean_consensus_score)?;
    out.set_item("mean_agreement", res.mean_agreement)?;
    out.set_item("abstention_rate", res.abstention_rate)?;
    out.set_item("pass_rate", res.pass_rate)?;
    out.set_item("effective_num_judges", res.effective_num_judges)?;
    out.set_item("num_samples", res.num_samples)?;
    out.set_item("num_judges", res.num_judges)?;
    Ok(out)
}

/// Compute multi-step PRM trajectory aggregations (product / min / geomean / last / discounted)
/// and simulate online early beam pruning to quantify step compute savings.
#[pyfunction]
#[pyo3(signature = (step_scores, step_mask=None, aggregation="product", gamma=0.95, prune_threshold=0.25))]
fn compute_prm_beam_scores<'py>(
    py: Python<'py>,
    step_scores: PyReadonlyArray2<'py, f64>,
    step_mask: Option<PyReadonlyArray2<'py, f64>>,
    aggregation: &str,
    gamma: f64,
    prune_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let s_arr = step_scores.as_array();
    let (n, s) = s_arr.dim();
    let s_vec: Vec<f64> = if let Some(sl) = s_arr.as_slice() {
        sl.to_vec()
    } else {
        s_arr.iter().copied().collect()
    };
    let m_vec: Vec<f64> = match step_mask {
        Some(m_in) => {
            let ma = m_in.as_array();
            if ma.dim() != (n, s) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "step_mask shape must match step_scores [N, S]",
                ));
            }
            if let Some(sl) = ma.as_slice() {
                sl.to_vec()
            } else {
                ma.iter().copied().collect()
            }
        }
        None => vec![],
    };
    let agg_owned = aggregation.to_string();

    let res = py.detach(|| {
        advantage::compute_prm_beam_scores_internal(
            &s_vec,
            &m_vec,
            n,
            s,
            &agg_owned,
            gamma,
            prune_threshold,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "trajectory_scores",
        Array1::from(res.trajectory_scores).to_pyarray(py),
    )?;
    out.set_item(
        "min_step_scores",
        Array1::from(res.min_step_scores).to_pyarray(py),
    )?;
    out.set_item(
        "product_scores",
        Array1::from(res.product_scores).to_pyarray(py),
    )?;
    out.set_item(
        "geomean_scores",
        Array1::from(res.geomean_scores).to_pyarray(py),
    )?;
    out.set_item("pruned_at_step", res.pruned_at_step)?;
    out.set_item("active_steps", res.active_steps)?;
    out.set_item("executed_steps", res.executed_steps)?;
    out.set_item("best_trajectory_index", res.best_trajectory_index)?;
    out.set_item("best_trajectory_score", res.best_trajectory_score)?;
    out.set_item("mean_trajectory_score", res.mean_trajectory_score)?;
    out.set_item("pruned_fraction", res.pruned_fraction)?;
    out.set_item("compute_savings_fraction", res.compute_savings_fraction)?;
    out.set_item("total_active_steps", res.total_active_steps)?;
    out.set_item("total_executed_steps", res.total_executed_steps)?;
    out.set_item("aggregation", res.aggregation)?;
    out.set_item("num_trajectories", res.num_trajectories)?;
    out.set_item("max_steps", res.max_steps)?;
    Ok(out)
}

/// Audit inference-vs-trainer log-probability drift (FP8/MXFP4 rollouts vs. BF16 trainer),
/// compute Truncated Importance Sampling (TIS) weights, clipped Kish ESS, and precision verdict.
#[pyfunction]
#[pyo3(signature = (trainer_logps, rollout_logps, mask=None, tis_cap=2.0, warn_p95_gap=0.08, critical_p95_gap=0.20, min_tis_ess_ratio=0.40))]
#[allow(clippy::too_many_arguments)]
fn compute_rollout_mismatch_calibration<'py>(
    py: Python<'py>,
    trainer_logps: PyReadonlyArray2<'py, f64>,
    rollout_logps: PyReadonlyArray2<'py, f64>,
    mask: Option<PyReadonlyArray2<'py, f64>>,
    tis_cap: f64,
    warn_p95_gap: f64,
    critical_p95_gap: f64,
    min_tis_ess_ratio: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let t_arr = trainer_logps.as_array();
    let r_arr = rollout_logps.as_array();
    let (b, seq_len) = t_arr.dim();
    if r_arr.dim() != (b, seq_len) {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "trainer_logps and rollout_logps must have matching shape [B, T]",
        ));
    }
    let to_vec2 = |arr: ndarray::ArrayView2<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let t_vec = to_vec2(t_arr);
    let r_vec = to_vec2(r_arr);
    let m_vec: Vec<f64> = match mask {
        Some(m_in) => {
            let ma = m_in.as_array();
            if ma.dim() != (b, seq_len) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask shape must match trainer_logps [B, T]",
                ));
            }
            to_vec2(ma)
        }
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_rollout_mismatch_calibration_internal(
            &t_vec,
            &r_vec,
            &m_vec,
            b,
            seq_len,
            tis_cap,
            warn_p95_gap,
            critical_p95_gap,
            min_tis_ess_ratio,
        )
    });

    let tis_mat = Array2::from_shape_vec((b, seq_len), res.tis_weights)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;

    let out = PyDict::new(py);
    out.set_item("tis_weights", tis_mat.to_pyarray(py))?;
    out.set_item("seq_mean_abs_gaps", res.seq_mean_abs_gaps)?;
    out.set_item("mean_abs_logp_gap", res.mean_abs_logp_gap)?;
    out.set_item("p95_abs_logp_gap", res.p95_abs_logp_gap)?;
    out.set_item("max_abs_logp_gap", res.max_abs_logp_gap)?;
    out.set_item("tis_clipped_fraction", res.tis_clipped_fraction)?;
    out.set_item("mean_tis_weight", res.mean_tis_weight)?;
    out.set_item("tis_ess_ratio", res.tis_ess_ratio)?;
    out.set_item("kl_forward_k3", res.kl_forward_k3)?;
    out.set_item("kl_reverse_k3", res.kl_reverse_k3)?;
    out.set_item("kl_asymmetry", res.kl_asymmetry)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("active_tokens", res.active_tokens)?;
    out.set_item("batch_size", res.batch_size)?;
    out.set_item("seq_len", res.seq_len)?;
    Ok(out)
}

/// Compute disaggregated async policy-lag staleness decay weights, hard-drop samples beyond
/// ``max_lag``, scale advantages, compute Kish ESS, and return ``FRESH`` / ``STALE_WARN`` / ``SYNC_REQUIRED``.
#[pyfunction]
#[pyo3(signature = (policy_lags, raw_advantages, seq_kls=None, half_life=2.0, max_lag=4.0, kl_decay=1.0, min_weight=0.05))]
#[allow(clippy::too_many_arguments)]
fn compute_async_staleness_weights<'py>(
    py: Python<'py>,
    policy_lags: PyReadonlyArray1<'py, f64>,
    raw_advantages: PyReadonlyArray1<'py, f64>,
    seq_kls: Option<PyReadonlyArray1<'py, f64>>,
    half_life: f64,
    max_lag: f64,
    kl_decay: f64,
    min_weight: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec1 = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let lag_vec = to_vec1(policy_lags.as_array());
    let adv_vec = to_vec1(raw_advantages.as_array());
    let kl_vec = match seq_kls {
        Some(k) => to_vec1(k.as_array()),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_async_staleness_weights_internal(
            &lag_vec, &adv_vec, &kl_vec, half_life, max_lag, kl_decay, min_weight,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "staleness_weights",
        Array1::from(res.staleness_weights).to_pyarray(py),
    )?;
    out.set_item(
        "weighted_advantages",
        Array1::from(res.weighted_advantages).to_pyarray(py),
    )?;
    out.set_item("dropped_mask", res.dropped_mask)?;
    out.set_item("retained_count", res.retained_count)?;
    out.set_item("dropped_count", res.dropped_count)?;
    out.set_item("retained_fraction", res.retained_fraction)?;
    out.set_item("mean_weight", res.mean_weight)?;
    out.set_item("mean_retained_weight", res.mean_retained_weight)?;
    out.set_item("mean_retained_lag", res.mean_retained_lag)?;
    out.set_item("max_observed_lag", res.max_observed_lag)?;
    out.set_item("staleness_ess_ratio", res.staleness_ess_ratio)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_samples", res.num_samples)?;
    Ok(out)
}

/// Compute Switch-Transformer / DeepSeek MoE expert router load-balancing aux loss,
/// load entropy, exact Gini inequality, dead-expert detection, and collapse guard verdict.
#[pyfunction]
#[pyo3(signature = (router_probs, mask=None, top_k=2, aux_loss_coef=0.01, collapse_gini_threshold=0.45, dead_expert_ratio=0.05))]
#[allow(clippy::too_many_arguments)]
fn compute_moe_router_health<'py>(
    py: Python<'py>,
    router_probs: PyReadonlyArray2<'py, f64>,
    mask: Option<PyReadonlyArray1<'py, f64>>,
    top_k: usize,
    aux_loss_coef: f64,
    collapse_gini_threshold: f64,
    dead_expert_ratio: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let p_arr = router_probs.as_array();
    let (num_tokens, num_experts) = p_arr.dim();
    let p_vec: Vec<f64> = if let Some(sl) = p_arr.as_slice() {
        sl.to_vec()
    } else {
        p_arr.iter().copied().collect()
    };
    let m_vec: Vec<f64> = match mask {
        Some(m_in) => {
            let ma = m_in.as_array();
            if ma.len() != num_tokens {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "mask length must match router_probs rows T",
                ));
            }
            if let Some(sl) = ma.as_slice() {
                sl.to_vec()
            } else {
                ma.iter().copied().collect()
            }
        }
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_moe_router_health_internal(
            &p_vec,
            &m_vec,
            num_tokens,
            num_experts,
            top_k,
            aux_loss_coef,
            collapse_gini_threshold,
            dead_expert_ratio,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "expert_load_fractions",
        Array1::from(res.expert_load_fractions).to_pyarray(py),
    )?;
    out.set_item(
        "expert_mean_probs",
        Array1::from(res.expert_mean_probs).to_pyarray(py),
    )?;
    out.set_item("aux_loss_raw", res.aux_loss_raw)?;
    out.set_item("aux_loss_weighted", res.aux_loss_weighted)?;
    out.set_item("normalized_load_entropy", res.normalized_load_entropy)?;
    out.set_item("load_gini", res.load_gini)?;
    out.set_item("max_to_mean_load_ratio", res.max_to_mean_load_ratio)?;
    out.set_item("effective_experts", res.effective_experts)?;
    out.set_item("dead_expert_indices", res.dead_expert_indices)?;
    out.set_item("dead_expert_fraction", res.dead_expert_fraction)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("active_tokens", res.active_tokens)?;
    out.set_item("num_experts", res.num_experts)?;
    out.set_item("top_k", res.top_k)?;
    Ok(out)
}

/// Evaluate reasoning-token budget utilization, overthinking waste, efficiency-calibrated
/// reward deltas, and adaptive next-round thinking budget sizing.
#[pyfunction]
#[pyo3(signature = (thinking_tokens, answer_tokens=None, rewards=None, target_budgets=None, default_budget=1024.0, overthink_ratio_threshold=1.25, efficiency_bonus_weight=0.15, pass_threshold=0.5))]
#[allow(clippy::too_many_arguments)]
fn compute_reasoning_budget_efficiency<'py>(
    py: Python<'py>,
    thinking_tokens: PyReadonlyArray1<'py, f64>,
    answer_tokens: Option<PyReadonlyArray1<'py, f64>>,
    rewards: Option<PyReadonlyArray1<'py, f64>>,
    target_budgets: Option<PyReadonlyArray1<'py, f64>>,
    default_budget: f64,
    overthink_ratio_threshold: f64,
    efficiency_bonus_weight: f64,
    pass_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec1 = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let think_vec = to_vec1(thinking_tokens.as_array());
    let ans_vec = match answer_tokens {
        Some(a) => to_vec1(a.as_array()),
        None => vec![],
    };
    let rew_vec = match rewards {
        Some(r) => to_vec1(r.as_array()),
        None => vec![1.0; think_vec.len()],
    };
    let bud_vec = match target_budgets {
        Some(b) => to_vec1(b.as_array()),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_reasoning_budget_efficiency_internal(
            &think_vec,
            &ans_vec,
            &rew_vec,
            &bud_vec,
            default_budget,
            overthink_ratio_threshold,
            efficiency_bonus_weight,
            pass_threshold,
        )
    });

    let out = PyDict::new(py);
    out.set_item("utilizations", Array1::from(res.utilizations).to_pyarray(py))?;
    out.set_item("think_shares", Array1::from(res.think_shares).to_pyarray(py))?;
    out.set_item(
        "efficiency_deltas",
        Array1::from(res.efficiency_deltas).to_pyarray(py),
    )?;
    out.set_item(
        "shaped_rewards",
        Array1::from(res.shaped_rewards).to_pyarray(py),
    )?;
    out.set_item("overthinking_mask", res.overthinking_mask)?;
    out.set_item("mean_thinking_tokens", res.mean_thinking_tokens)?;
    out.set_item("mean_utilization", res.mean_utilization)?;
    out.set_item("p95_utilization", res.p95_utilization)?;
    out.set_item("overthinking_fraction", res.overthinking_fraction)?;
    out.set_item("wasted_thinking_tokens", res.wasted_thinking_tokens)?;
    out.set_item("wasted_thinking_fraction", res.wasted_thinking_fraction)?;
    out.set_item("pass_rate", res.pass_rate)?;
    out.set_item("mean_pass_thinking_tokens", res.mean_pass_thinking_tokens)?;
    out.set_item("recommended_budget", res.recommended_budget)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_samples", res.num_samples)?;
    Ok(out)
}

/// Evaluate draft-verify speculative rollout acceptance rate, realized wall-clock speedup,
/// draft-target KL drift, adaptive draft horizon, and fail-closed routing gate verdict.
#[pyfunction]
#[pyo3(signature = (accepted_tokens, proposed_tokens, draft_step_ms=None, target_verify_ms=None, draft_kl_divs=None, target_cost_ratio=4.0, min_acceptance_rate=0.45, min_speedup=1.20, max_draft_kl=0.25))]
#[allow(clippy::too_many_arguments)]
fn compute_speculative_rollout_gate<'py>(
    py: Python<'py>,
    accepted_tokens: PyReadonlyArray1<'py, f64>,
    proposed_tokens: PyReadonlyArray1<'py, f64>,
    draft_step_ms: Option<PyReadonlyArray1<'py, f64>>,
    target_verify_ms: Option<PyReadonlyArray1<'py, f64>>,
    draft_kl_divs: Option<PyReadonlyArray1<'py, f64>>,
    target_cost_ratio: f64,
    min_acceptance_rate: f64,
    min_speedup: f64,
    max_draft_kl: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec1 = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let acc_vec = to_vec1(accepted_tokens.as_array());
    let prop_vec = to_vec1(proposed_tokens.as_array());
    let d_ms_vec = match draft_step_ms {
        Some(v) => to_vec1(v.as_array()),
        None => vec![],
    };
    let t_ms_vec = match target_verify_ms {
        Some(v) => to_vec1(v.as_array()),
        None => vec![],
    };
    let kl_vec = match draft_kl_divs {
        Some(v) => to_vec1(v.as_array()),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_speculative_rollout_gate_internal(
            &acc_vec,
            &prop_vec,
            &d_ms_vec,
            &t_ms_vec,
            &kl_vec,
            target_cost_ratio,
            min_acceptance_rate,
            min_speedup,
            max_draft_kl,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "step_acceptance_rates",
        Array1::from(res.step_acceptance_rates).to_pyarray(py),
    )?;
    out.set_item(
        "step_speedups",
        Array1::from(res.step_speedups).to_pyarray(py),
    )?;
    out.set_item("mean_acceptance_rate", res.mean_acceptance_rate)?;
    out.set_item("mean_emitted_tokens", res.mean_emitted_tokens)?;
    out.set_item("realized_speedup", res.realized_speedup)?;
    out.set_item("mean_draft_kl", res.mean_draft_kl)?;
    out.set_item("max_draft_kl_observed", res.max_draft_kl_observed)?;
    out.set_item("recommended_draft_k", res.recommended_draft_k)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_steps", res.num_steps)?;
    Ok(out)
}

/// Compute PagedAttention KV-cache prefix-sharing savings, memory pressure utilization,
/// safe concurrency headroom, and KV_HEALTHY/THROTTLE_CONCURRENCY/EVICT_OR_PREEMPT verdict.
#[pyfunction]
#[pyo3(signature = (prompt_tokens, completion_tokens, prefix_group_ids=None, kv_bytes_per_token=131072.0, kv_budget_gb=32.0, warn_utilization=0.75, critical_utilization=0.90))]
#[allow(clippy::too_many_arguments)]
fn compute_kv_cache_prefix_schedule<'py>(
    py: Python<'py>,
    prompt_tokens: PyReadonlyArray1<'py, f64>,
    completion_tokens: PyReadonlyArray1<'py, f64>,
    prefix_group_ids: Option<PyReadonlyArray1<'py, i64>>,
    kv_bytes_per_token: f64,
    kv_budget_gb: f64,
    warn_utilization: f64,
    critical_utilization: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec_f = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let p_vec = to_vec_f(prompt_tokens.as_array());
    let c_vec = to_vec_f(completion_tokens.as_array());
    let g_vec: Vec<i64> = match prefix_group_ids {
        Some(g) => {
            let ga = g.as_array();
            if let Some(sl) = ga.as_slice() {
                sl.to_vec()
            } else {
                ga.iter().copied().collect()
            }
        }
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_kv_cache_prefix_schedule_internal(
            &p_vec,
            &c_vec,
            &g_vec,
            kv_bytes_per_token,
            kv_budget_gb,
            warn_utilization,
            critical_utilization,
        )
    });

    let out = PyDict::new(py);
    out.set_item("raw_tokens", Array1::from(res.raw_tokens).to_pyarray(py))?;
    out.set_item(
        "effective_tokens",
        Array1::from(res.effective_tokens).to_pyarray(py),
    )?;
    out.set_item("saved_tokens", Array1::from(res.saved_tokens).to_pyarray(py))?;
    out.set_item("raw_kv_gb", res.raw_kv_gb)?;
    out.set_item("effective_kv_gb", res.effective_kv_gb)?;
    out.set_item("prefix_saved_gb", res.prefix_saved_gb)?;
    out.set_item("prefix_sharing_ratio", res.prefix_sharing_ratio)?;
    out.set_item("raw_utilization", res.raw_utilization)?;
    out.set_item("effective_utilization", res.effective_utilization)?;
    out.set_item("unique_prefix_groups", res.unique_prefix_groups)?;
    out.set_item("max_safe_concurrency", res.max_safe_concurrency)?;
    out.set_item("recommended_batch_scale", res.recommended_batch_scale)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_rollouts", res.num_rollouts)?;
    Ok(out)
}

/// Compute multi-agent tool-dependency credit attribution, zero-sum team advantages,
/// free-rider detection, and BALANCED_TEAM/FREE_RIDER_WARN/BOTTLENECK_COLLAPSE verdict.
#[pyfunction]
#[pyo3(signature = (agent_local_rewards, dependency_matrix=None, team_reward=1.0, agent_token_costs=None, dependency_prop_alpha=0.50, team_weight=0.60, free_rider_threshold=0.05))]
#[allow(clippy::too_many_arguments)]
fn compute_multi_agent_credit<'py>(
    py: Python<'py>,
    agent_local_rewards: PyReadonlyArray1<'py, f64>,
    dependency_matrix: Option<PyReadonlyArray2<'py, f64>>,
    team_reward: f64,
    agent_token_costs: Option<PyReadonlyArray1<'py, f64>>,
    dependency_prop_alpha: f64,
    team_weight: f64,
    free_rider_threshold: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec_f = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let loc_vec = to_vec_f(agent_local_rewards.as_array());
    let a_cnt = loc_vec.len();
    let dep_vec: Vec<f64> = match dependency_matrix {
        Some(dm) => {
            let da = dm.as_array();
            if da.dim() != (a_cnt, a_cnt) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "dependency_matrix must be square [A, A] matching agent_local_rewards",
                ));
            }
            if let Some(sl) = da.as_slice() {
                sl.to_vec()
            } else {
                da.iter().copied().collect()
            }
        }
        None => vec![],
    };
    let cost_vec = match agent_token_costs {
        Some(c) => to_vec_f(c.as_array()),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_multi_agent_credit_internal(
            &loc_vec,
            &dep_vec,
            team_reward,
            &cost_vec,
            dependency_prop_alpha,
            team_weight,
            free_rider_threshold,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "credit_shares",
        Array1::from(res.credit_shares).to_pyarray(py),
    )?;
    out.set_item(
        "agent_credits",
        Array1::from(res.agent_credits).to_pyarray(py),
    )?;
    out.set_item(
        "agent_advantages",
        Array1::from(res.agent_advantages).to_pyarray(py),
    )?;
    out.set_item(
        "upstream_influence",
        Array1::from(res.upstream_influence).to_pyarray(py),
    )?;
    out.set_item(
        "cost_adjusted_efficiency",
        Array1::from(res.cost_adjusted_efficiency).to_pyarray(py),
    )?;
    out.set_item("credit_gini", res.credit_gini)?;
    out.set_item("credit_entropy", res.credit_entropy)?;
    out.set_item("free_rider_indices", res.free_rider_indices)?;
    out.set_item("bottleneck_agent_index", res.bottleneck_agent_index)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_agents", res.num_agents)?;
    Ok(out)
}

/// Plan long-horizon context-window compaction by turn signal density under a hard token budget.
#[pyfunction]
#[pyo3(signature = (turn_tokens, turn_reward_signals=None, turn_novelty_scores=None, pinned_mask=None, context_budget_tokens=32768.0, recency_decay=0.85, pin_recent_turns=2, min_signal_retention=0.70))]
#[allow(clippy::too_many_arguments)]
fn compute_context_compaction_plan<'py>(
    py: Python<'py>,
    turn_tokens: PyReadonlyArray1<'py, f64>,
    turn_reward_signals: Option<PyReadonlyArray1<'py, f64>>,
    turn_novelty_scores: Option<PyReadonlyArray1<'py, f64>>,
    pinned_mask: Option<Vec<bool>>,
    context_budget_tokens: f64,
    recency_decay: f64,
    pin_recent_turns: usize,
    min_signal_retention: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec_f = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let tok_vec = to_vec_f(turn_tokens.as_array());
    let rew_vec = match turn_reward_signals {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let nov_vec = match turn_novelty_scores {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let pin_vec = pinned_mask.unwrap_or_default();

    let res = py.detach(|| {
        advantage::compute_context_compaction_plan_internal(
            &tok_vec,
            &rew_vec,
            &nov_vec,
            &pin_vec,
            context_budget_tokens,
            recency_decay,
            pin_recent_turns,
            min_signal_retention,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "importance_scores",
        Array1::from(res.importance_scores).to_pyarray(py),
    )?;
    out.set_item(
        "density_scores",
        Array1::from(res.density_scores).to_pyarray(py),
    )?;
    out.set_item("keep_mask", res.keep_mask)?;
    out.set_item("compacted_turn_indices", res.compacted_turn_indices)?;
    out.set_item("raw_tokens", res.raw_tokens)?;
    out.set_item("retained_tokens", res.retained_tokens)?;
    out.set_item("compacted_tokens", res.compacted_tokens)?;
    out.set_item("compression_ratio", res.compression_ratio)?;
    out.set_item("retained_signal_ratio", res.retained_signal_ratio)?;
    out.set_item("utilization_before", res.utilization_before)?;
    out.set_item("utilization_after", res.utilization_after)?;
    out.set_item("pinned_count", res.pinned_count)?;
    out.set_item("compacted_count", res.compacted_count)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_turns", res.num_turns)?;
    Ok(out)
}

/// Audit LoRA spectral effective-rank plasticity, update-to-base norm ratios,
/// and anchor-weighted catastrophic-forgetting drift across layers.
#[pyfunction]
#[pyo3(signature = (singular_values, delta_norms=None, base_norms=None, anchor_sensitivities=None, nominal_ranks=None, rank_saturation_threshold=0.85, max_relative_update=0.15, max_forgetting_drift=0.20))]
#[allow(clippy::too_many_arguments)]
fn compute_lora_plasticity_audit<'py>(
    py: Python<'py>,
    singular_values: PyReadonlyArray2<'py, f64>,
    delta_norms: Option<PyReadonlyArray1<'py, f64>>,
    base_norms: Option<PyReadonlyArray1<'py, f64>>,
    anchor_sensitivities: Option<PyReadonlyArray1<'py, f64>>,
    nominal_ranks: Option<PyReadonlyArray1<'py, f64>>,
    rank_saturation_threshold: f64,
    max_relative_update: f64,
    max_forgetting_drift: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec_f = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let sv_arr = singular_values.as_array();
    let (num_layers, num_sv) = sv_arr.dim();
    let sv_vec: Vec<f64> = if let Some(sl) = sv_arr.as_slice() {
        sl.to_vec()
    } else {
        sv_arr.iter().copied().collect()
    };
    let dn_vec = match delta_norms {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let bn_vec = match base_norms {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let sens_vec = match anchor_sensitivities {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let nom_vec = match nominal_ranks {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_lora_plasticity_audit_internal(
            &sv_vec,
            &dn_vec,
            &bn_vec,
            &sens_vec,
            &nom_vec,
            num_layers,
            num_sv,
            rank_saturation_threshold,
            max_relative_update,
            max_forgetting_drift,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "effective_ranks",
        Array1::from(res.effective_ranks).to_pyarray(py),
    )?;
    out.set_item(
        "rank_utilizations",
        Array1::from(res.rank_utilizations).to_pyarray(py),
    )?;
    out.set_item(
        "relative_updates",
        Array1::from(res.relative_updates).to_pyarray(py),
    )?;
    out.set_item(
        "layer_forgetting_drifts",
        Array1::from(res.layer_forgetting_drifts).to_pyarray(py),
    )?;
    out.set_item(
        "recommended_ranks",
        Array1::from(res.recommended_ranks).to_pyarray(py),
    )?;
    out.set_item("mean_effective_rank", res.mean_effective_rank)?;
    out.set_item("mean_rank_utilization", res.mean_rank_utilization)?;
    out.set_item("mean_relative_update", res.mean_relative_update)?;
    out.set_item(
        "max_relative_update_observed",
        res.max_relative_update_observed,
    )?;
    out.set_item("forgetting_risk_score", res.forgetting_risk_score)?;
    out.set_item("recommended_lr_scale", res.recommended_lr_scale)?;
    out.set_item("saturated_layer_indices", res.saturated_layer_indices)?;
    out.set_item("drifting_layer_indices", res.drifting_layer_indices)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_layers", res.num_layers)?;
    Ok(out)
}

/// Audit RL batch for verbosity reward hacking, proxy-vs-gold Goodhart divergence,
/// and repetition gaming before policy gradient updates.
#[pyfunction]
#[pyo3(signature = (proxy_rewards, response_lengths, gold_rewards=None, repetition_ratios=None, max_length_corr=0.45, max_goodhart_gap=0.20, max_repetition_rate=0.35))]
#[allow(clippy::too_many_arguments)]
fn compute_reward_hacking_audit<'py>(
    py: Python<'py>,
    proxy_rewards: PyReadonlyArray1<'py, f64>,
    response_lengths: PyReadonlyArray1<'py, f64>,
    gold_rewards: Option<PyReadonlyArray1<'py, f64>>,
    repetition_ratios: Option<PyReadonlyArray1<'py, f64>>,
    max_length_corr: f64,
    max_goodhart_gap: f64,
    max_repetition_rate: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec_f = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let p_vec = to_vec_f(proxy_rewards.as_array());
    let l_vec = to_vec_f(response_lengths.as_array());
    let g_vec = match gold_rewards {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let rep_vec = match repetition_ratios {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_reward_hacking_audit_internal(
            &p_vec,
            &l_vec,
            &g_vec,
            &rep_vec,
            max_length_corr,
            max_goodhart_gap,
            max_repetition_rate,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "sample_hacking_scores",
        Array1::from(res.sample_hacking_scores).to_pyarray(py),
    )?;
    out.set_item(
        "goodhart_gaps",
        Array1::from(res.goodhart_gaps).to_pyarray(py),
    )?;
    out.set_item("flagged_sample_indices", res.flagged_sample_indices)?;
    out.set_item("pearson_length_corr", res.pearson_length_corr)?;
    out.set_item("spearman_length_corr", res.spearman_length_corr)?;
    out.set_item("mean_goodhart_gap", res.mean_goodhart_gap)?;
    out.set_item("max_goodhart_gap_observed", res.max_goodhart_gap_observed)?;
    out.set_item("proxy_gold_agreement", res.proxy_gold_agreement)?;
    out.set_item("mean_repetition_ratio", res.mean_repetition_ratio)?;
    out.set_item("flagged_fraction", res.flagged_fraction)?;
    out.set_item("recommended_grad_scale", res.recommended_grad_scale)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_samples", res.num_samples)?;
    Ok(out)
}

/// Evaluate per-tool p95 latencies, error rates, reward-per-USD efficiency,
/// circuit-breaker states, and normalized traffic routing weights.
#[pyfunction]
#[pyo3(signature = (tool_latencies_ms, tool_success_flags=None, tool_costs_usd=None, tool_reward_lifts=None, sla_p95_ms=1500.0, max_error_rate=0.15, budget_usd_per_episode=0.10))]
#[allow(clippy::too_many_arguments)]
fn compute_tool_sla_routing<'py>(
    py: Python<'py>,
    tool_latencies_ms: PyReadonlyArray2<'py, f64>,
    tool_success_flags: Option<PyReadonlyArray2<'py, f64>>,
    tool_costs_usd: Option<PyReadonlyArray1<'py, f64>>,
    tool_reward_lifts: Option<PyReadonlyArray1<'py, f64>>,
    sla_p95_ms: f64,
    max_error_rate: f64,
    budget_usd_per_episode: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec_f = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let lat_arr = tool_latencies_ms.as_array();
    let (num_tools, num_calls) = lat_arr.dim();
    let lat_vec: Vec<f64> = if let Some(sl) = lat_arr.as_slice() {
        sl.to_vec()
    } else {
        lat_arr.iter().copied().collect()
    };
    let succ_vec: Vec<f64> = match tool_success_flags {
        Some(v) => {
            let sa = v.as_array();
            if sa.dim() != (num_tools, num_calls) {
                return Err(pyo3::exceptions::PyValueError::new_err(
                    "tool_success_flags shape must match tool_latencies_ms",
                ));
            }
            if let Some(sl) = sa.as_slice() {
                sl.to_vec()
            } else {
                sa.iter().copied().collect()
            }
        }
        None => vec![],
    };
    let cost_vec = match tool_costs_usd {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let lift_vec = match tool_reward_lifts {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_tool_sla_routing_internal(
            &lat_vec,
            &succ_vec,
            &cost_vec,
            &lift_vec,
            num_tools,
            num_calls,
            sla_p95_ms,
            max_error_rate,
            budget_usd_per_episode,
        )
    });

    let out = PyDict::new(py);
    out.set_item("tool_p95_ms", Array1::from(res.tool_p95_ms).to_pyarray(py))?;
    out.set_item(
        "tool_mean_ms",
        Array1::from(res.tool_mean_ms).to_pyarray(py),
    )?;
    out.set_item(
        "tool_error_rates",
        Array1::from(res.tool_error_rates).to_pyarray(py),
    )?;
    out.set_item(
        "reward_per_usd",
        Array1::from(res.reward_per_usd).to_pyarray(py),
    )?;
    out.set_item("circuit_states", res.circuit_states)?;
    out.set_item(
        "routing_weights",
        Array1::from(res.routing_weights).to_pyarray(py),
    )?;
    out.set_item("open_circuit_indices", res.open_circuit_indices)?;
    out.set_item("degraded_tool_indices", res.degraded_tool_indices)?;
    out.set_item("fleet_error_rate", res.fleet_error_rate)?;
    out.set_item("fleet_p95_ms", res.fleet_p95_ms)?;
    out.set_item(
        "estimated_episode_cost_usd",
        res.estimated_episode_cost_usd,
    )?;
    out.set_item("best_value_tool_index", res.best_value_tool_index)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_tools", res.num_tools)?;
    Ok(out)
}

/// Audit rollout group diversity via L2-normalized pairwise cosine similarity,
/// greedy reward-priority deduplication, effective unique count, and collapse gating.
#[pyfunction]
#[pyo3(signature = (trajectory_embeddings, trajectory_rewards=None, dup_sim_threshold=0.92, collapse_dup_fraction=0.50, min_effective_diversity=0.35))]
#[allow(clippy::too_many_arguments)]
fn compute_trajectory_diversity_audit<'py>(
    py: Python<'py>,
    trajectory_embeddings: PyReadonlyArray2<'py, f64>,
    trajectory_rewards: Option<PyReadonlyArray1<'py, f64>>,
    dup_sim_threshold: f64,
    collapse_dup_fraction: f64,
    min_effective_diversity: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let emb_arr = trajectory_embeddings.as_array();
    let (num_trajectories, embed_dim) = emb_arr.dim();
    let emb_vec: Vec<f64> = if let Some(sl) = emb_arr.as_slice() {
        sl.to_vec()
    } else {
        emb_arr.iter().copied().collect()
    };
    let rew_vec: Vec<f64> = match trajectory_rewards {
        Some(v) => {
            let va = v.as_array();
            if let Some(sl) = va.as_slice() {
                sl.to_vec()
            } else {
                va.iter().copied().collect()
            }
        }
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_trajectory_diversity_audit_internal(
            &emb_vec,
            &rew_vec,
            num_trajectories,
            embed_dim,
            dup_sim_threshold,
            collapse_dup_fraction,
            min_effective_diversity,
        )
    });

    let out = PyDict::new(py);
    out.set_item("keep_mask", res.keep_mask)?;
    out.set_item(
        "dedup_weights",
        Array1::from(res.dedup_weights).to_pyarray(py),
    )?;
    out.set_item(
        "max_neighbor_sims",
        Array1::from(res.max_neighbor_sims).to_pyarray(py),
    )?;
    out.set_item("duplicate_indices", res.duplicate_indices)?;
    out.set_item("mean_pairwise_similarity", res.mean_pairwise_similarity)?;
    out.set_item("max_pairwise_similarity", res.max_pairwise_similarity)?;
    out.set_item("duplicate_fraction", res.duplicate_fraction)?;
    out.set_item("effective_unique_count", res.effective_unique_count)?;
    out.set_item("effective_unique_ratio", res.effective_unique_ratio)?;
    out.set_item("recommended_temp_scale", res.recommended_temp_scale)?;
    out.set_item("unique_count", res.unique_count)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_trajectories", res.num_trajectories)?;
    Ok(out)
}

/// Schedule verifiable RL curriculum tasks by Zone-of-Proximal-Development
/// learning-frontier score `4 * p * (1 - p)`, reward variance, and staleness.
#[pyfunction]
#[pyo3(signature = (task_pass_rates, task_reward_vars=None, task_attempts=None, task_staleness_rounds=None, mastery_threshold=0.90, stuck_threshold=0.05, min_attempts_for_retire=4.0, exploration_floor=0.02))]
#[allow(clippy::too_many_arguments)]
fn compute_curriculum_frontier_schedule<'py>(
    py: Python<'py>,
    task_pass_rates: PyReadonlyArray1<'py, f64>,
    task_reward_vars: Option<PyReadonlyArray1<'py, f64>>,
    task_attempts: Option<PyReadonlyArray1<'py, f64>>,
    task_staleness_rounds: Option<PyReadonlyArray1<'py, f64>>,
    mastery_threshold: f64,
    stuck_threshold: f64,
    min_attempts_for_retire: f64,
    exploration_floor: f64,
) -> PyResult<Bound<'py, PyDict>> {
    let to_vec_f = |arr: ndarray::ArrayView1<'_, f64>| -> Vec<f64> {
        if let Some(sl) = arr.as_slice() {
            sl.to_vec()
        } else {
            arr.iter().copied().collect()
        }
    };
    let pr_vec = to_vec_f(task_pass_rates.as_array());
    let rv_vec = match task_reward_vars {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let att_vec = match task_attempts {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };
    let st_vec = match task_staleness_rounds {
        Some(v) => to_vec_f(v.as_array()),
        None => vec![],
    };

    let res = py.detach(|| {
        advantage::compute_curriculum_frontier_schedule_internal(
            &pr_vec,
            &rv_vec,
            &att_vec,
            &st_vec,
            mastery_threshold,
            stuck_threshold,
            min_attempts_for_retire,
            exploration_floor,
        )
    });

    let out = PyDict::new(py);
    out.set_item(
        "frontier_scores",
        Array1::from(res.frontier_scores).to_pyarray(py),
    )?;
    out.set_item(
        "sampling_probs",
        Array1::from(res.sampling_probs).to_pyarray(py),
    )?;
    out.set_item("task_statuses", res.task_statuses)?;
    out.set_item("frontier_indices", res.frontier_indices)?;
    out.set_item("mastered_indices", res.mastered_indices)?;
    out.set_item("stuck_indices", res.stuck_indices)?;
    out.set_item("mean_pass_rate", res.mean_pass_rate)?;
    out.set_item("frontier_task_fraction", res.frontier_task_fraction)?;
    out.set_item("mastered_fraction", res.mastered_fraction)?;
    out.set_item("stuck_fraction", res.stuck_fraction)?;
    out.set_item("expected_info_gain", res.expected_info_gain)?;
    out.set_item("verdict", res.verdict)?;
    out.set_item("num_tasks", res.num_tasks)?;
    Ok(out)
}

/// Python module definition
#[pymodule]
fn stateset_rl_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_group_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dr_grpo_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gigpo_step_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(batch_expand_turn_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(compute_opd_reverse_kl_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(compute_tree_branch_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(select_entropy_fork_points, m)?)?;
    m.add_function(wrap_pyfunction!(compute_pass_at_k_batch, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dapo_overlong_shaping, m)?)?;
    m.add_function(wrap_pyfunction!(compute_entropy_health_stats, m)?)?;
    m.add_function(wrap_pyfunction!(compute_lagrangian_constrained_rewards, m)?)?;
    m.add_function(wrap_pyfunction!(compute_pareto_frontier_ranks, m)?)?;
    m.add_function(wrap_pyfunction!(compute_cvar_risk_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(compute_test_time_scaling_metrics, m)?)?;
    m.add_function(wrap_pyfunction!(compute_bradley_terry_ratings, m)?)?;
    m.add_function(wrap_pyfunction!(compute_paired_bootstrap_promotion, m)?)?;
    m.add_function(wrap_pyfunction!(compute_preference_losses, m)?)?;
    m.add_function(wrap_pyfunction!(compute_verifier_ensemble_scores, m)?)?;
    m.add_function(wrap_pyfunction!(compute_prm_beam_scores, m)?)?;
    m.add_function(wrap_pyfunction!(compute_rollout_mismatch_calibration, m)?)?;
    m.add_function(wrap_pyfunction!(compute_async_staleness_weights, m)?)?;
    m.add_function(wrap_pyfunction!(compute_moe_router_health, m)?)?;
    m.add_function(wrap_pyfunction!(compute_reasoning_budget_efficiency, m)?)?;
    m.add_function(wrap_pyfunction!(compute_speculative_rollout_gate, m)?)?;
    m.add_function(wrap_pyfunction!(compute_kv_cache_prefix_schedule, m)?)?;
    m.add_function(wrap_pyfunction!(compute_multi_agent_credit, m)?)?;
    m.add_function(wrap_pyfunction!(compute_context_compaction_plan, m)?)?;
    m.add_function(wrap_pyfunction!(compute_lora_plasticity_audit, m)?)?;
    m.add_function(wrap_pyfunction!(compute_reward_hacking_audit, m)?)?;
    m.add_function(wrap_pyfunction!(compute_tool_sla_routing, m)?)?;
    m.add_function(wrap_pyfunction!(compute_trajectory_diversity_audit, m)?)?;
    m.add_function(wrap_pyfunction!(compute_curriculum_frontier_schedule, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gae, m)?)?;
    m.add_function(wrap_pyfunction!(batch_compute_gae, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_rewards, m)?)?;
    m.add_function(wrap_pyfunction!(clip_rewards_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gspo_importance_ratios, m)?)?;
    m.add_function(wrap_pyfunction!(apply_gspo_clipping, m)?)?;
    m.add_function(wrap_pyfunction!(compute_ppo_surrogate, m)?)?;
    m.add_function(wrap_pyfunction!(compute_cispo_surrogate, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dr_cispo_batch_loss, m)?)?;
    m.add_function(wrap_pyfunction!(compute_token_kl_divergence, m)?)?;
    m.add_function(wrap_pyfunction!(compute_sequence_ratio_stats, m)?)?;
    m.add_function(wrap_pyfunction!(score_hierarchical_rubric, m)?)?;
    m.add_function(wrap_pyfunction!(batch_score_hierarchical_rubrics, m)?)?;
    m.add_function(wrap_pyfunction!(batch_score_hierarchical_rubrics_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(compute_reward_statistics, m)?)?;

    // Add version info
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(())
}

} // mod python_bindings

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
    use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, ToPyArray as _};
    use ndarray::Array1;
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

/// Python module definition
#[pymodule]
fn stateset_rl_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(compute_group_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dr_grpo_advantages, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gae, m)?)?;
    m.add_function(wrap_pyfunction!(batch_compute_gae, m)?)?;
    m.add_function(wrap_pyfunction!(normalize_rewards, m)?)?;
    m.add_function(wrap_pyfunction!(clip_rewards_py, m)?)?;
    m.add_function(wrap_pyfunction!(compute_gspo_importance_ratios, m)?)?;
    m.add_function(wrap_pyfunction!(apply_gspo_clipping, m)?)?;
    m.add_function(wrap_pyfunction!(compute_ppo_surrogate, m)?)?;
    m.add_function(wrap_pyfunction!(compute_cispo_surrogate, m)?)?;
    m.add_function(wrap_pyfunction!(compute_dr_cispo_batch_loss, m)?)?;
    m.add_function(wrap_pyfunction!(score_hierarchical_rubric, m)?)?;
    m.add_function(wrap_pyfunction!(batch_score_hierarchical_rubrics, m)?)?;
    m.add_function(wrap_pyfunction!(batch_score_hierarchical_rubrics_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(compute_reward_statistics, m)?)?;

    // Add version info
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;

    Ok(())
}

} // mod python_bindings

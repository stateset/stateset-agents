//! Advantage computation module
//!
//! High-performance advantage calculations for GRPO and related algorithms.

use rayon::prelude::*;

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

/// Summary statistics from a fused token + sequence importance-ratio pass.
#[derive(Debug, Clone, PartialEq)]
pub struct SequenceRatioStats {
    pub ratio_mean: f64,
    pub ratio_max: f64,
    pub clip_fraction: f64,
    pub cispo_cap_fraction: f64,
    pub effective_sample_size: f64,
    pub gspo_mean_seq_ratio: f64,
    pub active_tokens: usize,
}

/// Compute masked token-level KL divergence using Schulman's k1, k2, or k3 estimator.
///
/// Matches ``stateset_agents.training.objectives`` (`d = clamp(logp_ref - logp_cur, -clamp, clamp)`):
/// - ``"k1"``: ``-d`` (i.e. ``logp_cur - logp_ref``)
/// - ``"k2"``: ``0.5 * d * d``
/// - ``"k3"`` (default): ``exp(d) - d - 1.0`` (non-negative, unbiased, low-variance)
///
/// Returns ``(mean_kl, max_kl, active_tokens)``.
pub fn compute_token_kl_divergence_internal(
    logp_cur: &[f64],
    logp_ref: &[f64],
    mask: &[f64],
    estimator: &str,
    clamp: f64,
) -> (f64, f64, usize) {
    let n = logp_cur.len().min(logp_ref.len()).min(mask.len());
    if n == 0 {
        return (0.0, 0.0, 0);
    }
    let est_mode: u8 = match estimator {
        "k1" => 1,
        "k2" => 2,
        _ => 3,
    };
    let mut kl_sum = 0.0_f64;
    let mut mask_sum = 0.0_f64;
    let mut max_kl = f64::NEG_INFINITY;
    let mut active = 0usize;

    for i in 0..n {
        let w = mask[i];
        if w <= 0.0 {
            continue;
        }
        let d = (logp_ref[i] - logp_cur[i]).clamp(-clamp, clamp);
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

    if active == 0 || mask_sum <= 0.0 {
        return (0.0, 0.0, 0);
    }
    (kl_sum / mask_sum, max_kl, active)
}

/// Fused single-pass computation of token-level importance ratio diagnostics,
/// Kish effective sample size (ESS), PPO/DAPO clip fraction, CISPO cap fraction,
/// and sequence-level GSPO geometric-mean importance ratios over ``[batch_size, seq_len]``.
#[allow(clippy::too_many_arguments)]
pub fn compute_sequence_ratio_stats_internal(
    logp_cur: &[f64],
    logp_old: &[f64],
    mask: &[f64],
    batch_size: usize,
    seq_len: usize,
    clip_low: f64,
    clip_high: f64,
    is_cap: f64,
    ratio_clamp: f64,
) -> SequenceRatioStats {
    if batch_size == 0 || seq_len == 0 {
        return SequenceRatioStats {
            ratio_mean: 1.0,
            ratio_max: 1.0,
            clip_fraction: 0.0,
            cispo_cap_fraction: 0.0,
            effective_sample_size: 0.0,
            gspo_mean_seq_ratio: 1.0,
            active_tokens: 0,
        };
    }

    let lo = 1.0 - clip_low;
    let hi = 1.0 + clip_high;

    let mut ratio_sum = 0.0_f64;
    let mut ratio_sq_sum = 0.0_f64;
    let mut mask_sum = 0.0_f64;
    let mut ratio_max = f64::NEG_INFINITY;
    let mut clip_sum = 0.0_f64;
    let mut cispo_sum = 0.0_f64;
    let mut active_tokens = 0usize;
    let mut seq_ratio_sum = 0.0_f64;
    let mut active_seqs = 0usize;

    for b in 0..batch_size {
        let base = b * seq_len;
        let mut row_log_diff_sum = 0.0_f64;
        let mut row_mask_sum = 0.0_f64;
        for t in 0..seq_len {
            let idx = base + t;
            let w = mask[idx];
            if w <= 0.0 {
                continue;
            }
            let raw_diff = logp_cur[idx] - logp_old[idx];
            let clamped = raw_diff.clamp(-ratio_clamp, ratio_clamp);
            let r = clamped.exp();
            ratio_sum += r * w;
            ratio_sq_sum += r * r * w;
            mask_sum += w;
            if r > ratio_max {
                ratio_max = r;
            }
            if r < lo || r > hi {
                clip_sum += w;
            }
            if r > is_cap {
                cispo_sum += w;
            }
            row_log_diff_sum += raw_diff * w;
            row_mask_sum += w;
            active_tokens += 1;
        }
        if row_mask_sum > 0.0 {
            let seq_log = (row_log_diff_sum / row_mask_sum).clamp(-ratio_clamp, ratio_clamp);
            seq_ratio_sum += seq_log.exp();
            active_seqs += 1;
        }
    }

    if active_tokens == 0 || mask_sum <= 0.0 {
        return SequenceRatioStats {
            ratio_mean: 1.0,
            ratio_max: 1.0,
            clip_fraction: 0.0,
            cispo_cap_fraction: 0.0,
            effective_sample_size: 0.0,
            gspo_mean_seq_ratio: 1.0,
            active_tokens: 0,
        };
    }

    let ess = if ratio_sq_sum > 0.0 {
        (ratio_sum * ratio_sum) / ratio_sq_sum
    } else {
        0.0
    };
    let gspo_mean = if active_seqs > 0 {
        seq_ratio_sum / (active_seqs as f64)
    } else {
        1.0
    };

    SequenceRatioStats {
        ratio_mean: ratio_sum / mask_sum,
        ratio_max,
        clip_fraction: clip_sum / mask_sum,
        cispo_cap_fraction: cispo_sum / mask_sum,
        effective_sample_size: ess,
        gspo_mean_seq_ratio: gspo_mean,
        active_tokens,
    }
}

/// Result of GiGPO (Group-in-Group Policy Optimization) macro + anchor-state step credit.
#[derive(Debug, Clone, PartialEq)]
pub struct GigpoStepResult {
    pub episode_advantages: Vec<f64>,
    pub step_returns: Vec<Vec<f64>>,
    pub step_advantages: Vec<Vec<f64>>,
    pub turn_advantages: Vec<Vec<f64>>,
    pub anchor_group_count: usize,
    pub shared_step_fraction: f64,
}

#[inline]
fn sanitize_f64(v: f64) -> f64 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Compute GiGPO (Group-in-Group Policy Optimization) macro episode advantages
/// combined with micro anchor-state step-group advantages.
///
/// For each episode ``i`` with terminal reward ``R_i``, per-turn process rewards
/// ``r_{i,t}``, and canonical intermediate environment state hashes ``s_{i,t}``:
/// 1. **Macro (Episode) Advantage:** ``A_ep[i] = R_i - mean(R)`` (optionally divided
///    by population std when ``normalize_std == true``).
/// 2. **Discounted Step Returns:** ``G_{i,t} = r_{i,t} + gamma * G_{i,t+1}`` backward.
/// 3. **Micro (Anchor-State Step-Group) Advantage:** Turns sharing identical
///    ``anchor_state_ids`` with ``|S| >= 2`` are centered within their anchor state
///    group; singleton anchor states receive ``0.0`` micro advantage (zero spurious noise).
/// 4. **Combined Turn Advantage:** ``A_{i,t} = episode_weight * A_ep[i] + step_weight * A_step[i,t]``.
pub fn compute_gigpo_step_advantages_internal(
    episode_rewards: &[f64],
    step_rewards: &[Vec<f64>],
    anchor_state_ids: &[Vec<u64>],
    episode_weight: f64,
    step_weight: f64,
    gamma: f64,
    normalize_std: bool,
) -> GigpoStepResult {
    let n = episode_rewards
        .len()
        .min(step_rewards.len())
        .min(anchor_state_ids.len());
    if n == 0 {
        return GigpoStepResult {
            episode_advantages: vec![],
            step_returns: vec![],
            step_advantages: vec![],
            turn_advantages: vec![],
            anchor_group_count: 0,
            shared_step_fraction: 0.0,
        };
    }

    let g = sanitize_f64(gamma).clamp(0.0, 1.0);
    let w_ep = sanitize_f64(episode_weight);
    let w_step = sanitize_f64(step_weight);

    // 1. Macro episode advantages
    let clean_ep: Vec<f64> = episode_rewards[..n].iter().map(|&r| sanitize_f64(r)).collect();
    let episode_advantages = if n <= 1 {
        vec![0.0; n]
    } else {
        let ep_mean = clean_ep.iter().sum::<f64>() / (n as f64);
        let centered: Vec<f64> = clean_ep.iter().map(|&r| r - ep_mean).collect();
        if normalize_std {
            let var = centered.iter().map(|&c| c * c).sum::<f64>() / (n as f64);
            let std = var.sqrt();
            if std > 1e-8 {
                centered.into_iter().map(|c| c / std).collect()
            } else {
                vec![0.0; n]
            }
        } else {
            centered
        }
    };

    // 2. Per-episode backward discounted step returns & anchor grouping
    let mut step_returns: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut step_advantages: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut anchor_groups: std::collections::HashMap<u64, Vec<(usize, usize)>> =
        std::collections::HashMap::new();
    let mut total_steps = 0usize;

    for i in 0..n {
        let t_len = step_rewards[i].len().min(anchor_state_ids[i].len());
        let mut rets = vec![0.0_f64; t_len];
        let mut running = 0.0_f64;
        for t in (0..t_len).rev() {
            running = sanitize_f64(step_rewards[i][t]) + g * running;
            rets[t] = running;
        }
        for t in 0..t_len {
            anchor_groups
                .entry(anchor_state_ids[i][t])
                .or_default()
                .push((i, t));
        }
        total_steps += t_len;
        step_returns.push(rets);
        step_advantages.push(vec![0.0_f64; t_len]);
    }

    // 3. Micro anchor-state step-group advantages
    let mut anchor_group_count = 0usize;
    let mut shared_steps = 0usize;

    for members in anchor_groups.values() {
        let m = members.len();
        if m < 2 {
            continue;
        }
        anchor_group_count += 1;
        shared_steps += m;

        let mean_g = members
            .iter()
            .map(|&(ep, t)| step_returns[ep][t])
            .sum::<f64>()
            / (m as f64);
        if normalize_std {
            let var = members
                .iter()
                .map(|&(ep, t)| {
                    let d = step_returns[ep][t] - mean_g;
                    d * d
                })
                .sum::<f64>()
                / (m as f64);
            let std = var.sqrt();
            if std > 1e-8 {
                for &(ep, t) in members {
                    step_advantages[ep][t] = (step_returns[ep][t] - mean_g) / std;
                }
            }
        } else {
            for &(ep, t) in members {
                step_advantages[ep][t] = step_returns[ep][t] - mean_g;
            }
        }
    }

    // 4. Combined per-turn advantages
    let mut turn_advantages: Vec<Vec<f64>> = Vec::with_capacity(n);
    for i in 0..n {
        let ep_adv = episode_advantages[i];
        let combined: Vec<f64> = step_advantages[i]
            .iter()
            .map(|&sa| w_ep * ep_adv + w_step * sa)
            .collect();
        turn_advantages.push(combined);
    }

    let shared_step_fraction = if total_steps > 0 {
        (shared_steps as f64) / (total_steps as f64)
    } else {
        0.0
    };

    GigpoStepResult {
        episode_advantages,
        step_returns,
        step_advantages,
        turn_advantages,
        anchor_group_count,
        shared_step_fraction,
    }
}

/// Expand ragged per-turn advantages onto a flat row-major ``[batch_size, seq_len]`` matrix.
///
/// Uncovered token positions (prompt tokens, tool observations, padding) remain exact ``0.0``.
pub fn batch_expand_turn_advantages_internal(
    turn_advantages: &[Vec<f64>],
    turn_spans: &[Vec<(usize, usize)>],
    seq_len: usize,
) -> Vec<f64> {
    let bsz = turn_advantages.len();
    if bsz == 0 || seq_len == 0 {
        return vec![];
    }
    let mut out = vec![0.0_f64; bsz * seq_len];
    for b in 0..bsz {
        let advs = &turn_advantages[b];
        let spans = match turn_spans.get(b) {
            Some(s) => s.as_slice(),
            None => &[],
        };
        let row_base = b * seq_len;
        for (&adv, &(s, e)) in advs.iter().zip(spans.iter()) {
            let lo = s.min(seq_len);
            let hi = e.min(seq_len);
            if lo < hi {
                let clean = sanitize_f64(adv);
                out[row_base + lo..row_base + hi].fill(clean);
            }
        }
    }
    out
}

/// Summary of On-Policy Reverse-KL Policy Distillation (OPD) + optional RL blend.
#[derive(Debug, Clone, PartialEq)]
pub struct OpdAdvantageResult {
    pub advantages: Vec<f64>,
    pub reverse_kl_mean: f64,
    pub mean_logprob_gap: f64,
    pub clipped_fraction: f64,
    pub active_tokens: usize,
}

/// Compute dense per-token On-Policy Reverse-KL Distillation (OPD) advantages
/// over a flattened ``[batch_size, seq_len]`` batch, optionally blended with
/// verifiable RL/GiGPO token advantages ``rl_advantages``.
///
/// For each active token (``mask > 0``):
/// - ``gap = clamp(logp_teacher - logp_student, -adv_clip, adv_clip)``
/// - ``k3_rev_kl = exp(d) - d - 1`` where ``d = clamp(logp_teacher - logp_student, -20, 20)``
/// - ``adv = rl_coef * rl_adv + opd_coef * (gap - optional_mean)``
/// Inactive tokens (prompt, observation, padding) always receive exact ``0.0``.
#[allow(clippy::too_many_arguments)]
pub fn compute_opd_reverse_kl_advantages_internal(
    student_logprobs: &[f64],
    teacher_logprobs: &[f64],
    mask: &[f64],
    rl_advantages: Option<&[f64]>,
    batch_size: usize,
    seq_len: usize,
    opd_coef: f64,
    rl_coef: f64,
    adv_clip: f64,
    center_per_token: bool,
) -> OpdAdvantageResult {
    let total = batch_size.saturating_mul(seq_len);
    if total == 0 {
        return OpdAdvantageResult {
            advantages: vec![],
            reverse_kl_mean: 0.0,
            mean_logprob_gap: 0.0,
            clipped_fraction: 0.0,
            active_tokens: 0,
        };
    }

    let clip_bound = sanitize_f64(adv_clip).abs().max(1e-6);
    let w_opd = sanitize_f64(opd_coef);
    let w_rl = sanitize_f64(rl_coef);

    let mut raw_opd = vec![0.0_f64; total];
    let mut active_tokens = 0usize;
    let mut mask_sum = 0.0_f64;
    let mut kl_sum = 0.0_f64;
    let mut gap_sum = 0.0_f64;
    let mut clipped_sum = 0.0_f64;
    let mut opd_sum = 0.0_f64;

    for i in 0..total {
        let w = sanitize_f64(mask[i]);
        if w <= 0.0 {
            continue;
        }
        let s_lp = sanitize_f64(student_logprobs[i]);
        let t_lp = sanitize_f64(teacher_logprobs[i]);
        let gap = t_lp - s_lp;
        let d_kl = gap.clamp(-20.0, 20.0);
        let k3 = d_kl.exp() - d_kl - 1.0;

        if gap.abs() > clip_bound {
            clipped_sum += w;
        }
        let clipped_gap = gap.clamp(-clip_bound, clip_bound);
        raw_opd[i] = clipped_gap;
        opd_sum += clipped_gap * w;
        kl_sum += k3 * w;
        gap_sum += gap * w;
        mask_sum += w;
        active_tokens += 1;
    }

    if active_tokens == 0 || mask_sum <= 0.0 {
        return OpdAdvantageResult {
            advantages: vec![0.0_f64; total],
            reverse_kl_mean: 0.0,
            mean_logprob_gap: 0.0,
            clipped_fraction: 0.0,
            active_tokens: 0,
        };
    }

    let opd_mean = if center_per_token {
        opd_sum / mask_sum
    } else {
        0.0
    };

    let mut advantages = vec![0.0_f64; total];
    for i in 0..total {
        if sanitize_f64(mask[i]) <= 0.0 {
            continue;
        }
        let rl_term = match rl_advantages {
            Some(rl) => w_rl * sanitize_f64(rl[i]),
            None => 0.0,
        };
        advantages[i] = rl_term + w_opd * (raw_opd[i] - opd_mean);
    }

    OpdAdvantageResult {
        advantages,
        reverse_kl_mean: kl_sum / mask_sum,
        mean_logprob_gap: gap_sum / mask_sum,
        clipped_fraction: clipped_sum / mask_sum,
        active_tokens,
    }
}

/// Result of bottom-up TreeRPO / TreePO branching credit assignment.
#[derive(Debug, Clone, PartialEq)]
pub struct TreeBranchCreditResult {
    pub node_values: Vec<f64>,
    pub node_advantages: Vec<f64>,
    pub branch_point_count: usize,
    pub leaf_count: usize,
    pub max_depth: usize,
    pub prefix_sharing_savings: f64,
}

/// Compute bottom-up expected values and exact zero-sum sibling-relative branch
/// advantages over an agentic rollout tree (TreeRPO / TreePO).
///
/// ``parent_ids[i] < 0`` marks a root node; ``0 <= parent_ids[i] < N`` links child
/// ``i`` to its parent. Fails closed with an ``Err`` on out-of-range parents or cycles.
pub fn compute_tree_branch_advantages_internal(
    parent_ids: &[i64],
    node_rewards: &[f64],
    is_leaf: &[bool],
    gamma: f64,
    normalize_std: bool,
    leave_one_out: bool,
) -> Result<TreeBranchCreditResult, String> {
    let n = parent_ids.len().min(node_rewards.len()).min(is_leaf.len());
    if n == 0 {
        return Ok(TreeBranchCreditResult {
            node_values: vec![],
            node_advantages: vec![],
            branch_point_count: 0,
            leaf_count: 0,
            max_depth: 0,
            prefix_sharing_savings: 0.0,
        });
    }

    let g = sanitize_f64(gamma).clamp(0.0, 1.0);
    let mut children: Vec<Vec<usize>> = vec![vec![]; n];
    let mut roots: Vec<usize> = Vec::new();

    for i in 0..n {
        let p = parent_ids[i];
        if p < 0 {
            roots.push(i);
        } else {
            let pu = p as usize;
            if pu >= n || pu == i {
                return Err(format!("Invalid parent_id {p} for node {i} (n={n})"));
            }
            children[pu].push(i);
        }
    }

    if roots.is_empty() {
        return Err("Rollout tree must have at least one root node (parent_id < 0)".to_string());
    }

    // BFS from roots to compute depths, topological order, and verify acyclicity
    let mut depths = vec![0usize; n];
    let mut visited = vec![false; n];
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut queue = std::collections::VecDeque::new();
    for &r in &roots {
        visited[r] = true;
        depths[r] = 0;
        queue.push_back(r);
    }
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &v in &children[u] {
            if visited[v] {
                return Err(format!("Cycle or multi-parent detected at node {v}"));
            }
            visited[v] = true;
            depths[v] = depths[u] + 1;
            queue.push_back(v);
        }
    }
    if order.len() != n {
        return Err(format!(
            "Disconnected cycle detected: only {}/{} nodes reachable from roots",
            order.len(),
            n
        ));
    }

    // Bottom-up value propagation (reverse BFS order ensures children precede parents)
    let mut node_values = vec![0.0_f64; n];
    let mut leaf_count = 0usize;
    let mut max_depth = 0usize;
    let mut sum_leaf_depths = 0usize;

    for &u in order.iter().rev() {
        let r = sanitize_f64(node_rewards[u]);
        if depths[u] > max_depth {
            max_depth = depths[u];
        }
        if children[u].is_empty() || is_leaf[u] {
            node_values[u] = r;
            leaf_count += 1;
            sum_leaf_depths += depths[u];
        } else {
            let child_mean = children[u].iter().map(|&c| node_values[c]).sum::<f64>()
                / (children[u].len() as f64);
            node_values[u] = r + g * child_mean;
        }
    }

    // Sibling-relative branch advantages at every parent node
    let mut node_advantages = vec![0.0_f64; n];
    let mut branch_point_count = 0usize;

    for u in 0..n {
        let kids = &children[u];
        let m = kids.len();
        if m < 2 {
            continue;
        }
        branch_point_count += 1;
        let total_v: f64 = kids.iter().map(|&c| node_values[c]).sum();
        let mean_v = total_v / (m as f64);

        if leave_one_out {
            let denom = (m - 1) as f64;
            for &c in kids {
                let loo_mean = (total_v - node_values[c]) / denom;
                node_advantages[c] = node_values[c] - loo_mean;
            }
        } else if normalize_std {
            let var = kids
                .iter()
                .map(|&c| {
                    let d = node_values[c] - mean_v;
                    d * d
                })
                .sum::<f64>()
                / (m as f64);
            let std = var.sqrt();
            if std > 1e-8 {
                for &c in kids {
                    node_advantages[c] = (node_values[c] - mean_v) / std;
                }
            }
        } else {
            for &c in kids {
                node_advantages[c] = node_values[c] - mean_v;
            }
        }
    }

    // Prefix sharing savings: unique edges (n - roots) vs naive unshared leaf rollouts (sum_leaf_depths)
    let unique_edges = n.saturating_sub(roots.len());
    let prefix_sharing_savings = if sum_leaf_depths > 0 && sum_leaf_depths >= unique_edges {
        1.0 - (unique_edges as f64) / (sum_leaf_depths as f64)
    } else {
        0.0
    };

    Ok(TreeBranchCreditResult {
        node_values,
        node_advantages,
        branch_point_count,
        leaf_count,
        max_depth,
        prefix_sharing_savings,
    })
}

/// Output of entropy-guided TreeRPO fork-point selection over multi-turn episodes.
#[derive(Debug, Clone, PartialEq)]
pub struct EntropyForkResult {
    pub fork_turn_indices: Vec<Vec<usize>>,
    pub turn_mean_uncertainty: Vec<Vec<f64>>,
    pub turn_max_uncertainty: Vec<Vec<f64>>,
    pub total_forks_selected: usize,
    pub mean_prefix_reuse_fraction: f64,
}

/// Select highest-uncertainty decision turns per trajectory for entropy-guided
/// TreeRPO branching while quantifying KV-prefix reuse potential.
///
/// ``token_uncertainties`` is a flattened ``[batch_size, seq_len]`` array of
/// per-token entropies or negative log-probabilities (``-log p``).
pub fn select_entropy_fork_points_internal(
    token_uncertainties: &[f64],
    mask: &[f64],
    turn_spans: &[Vec<(usize, usize)>],
    batch_size: usize,
    seq_len: usize,
    max_forks_per_episode: usize,
    min_uncertainty: f64,
) -> EntropyForkResult {
    if batch_size == 0 || seq_len == 0 {
        return EntropyForkResult {
            fork_turn_indices: vec![],
            turn_mean_uncertainty: vec![],
            turn_max_uncertainty: vec![],
            total_forks_selected: 0,
            mean_prefix_reuse_fraction: 0.0,
        };
    }

    let threshold = sanitize_f64(min_uncertainty).max(0.0);
    let mut fork_turn_indices: Vec<Vec<usize>> = Vec::with_capacity(batch_size);
    let mut turn_mean_uncertainty: Vec<Vec<f64>> = Vec::with_capacity(batch_size);
    let mut turn_max_uncertainty: Vec<Vec<f64>> = Vec::with_capacity(batch_size);
    let mut total_forks_selected = 0usize;
    let mut reuse_sum = 0.0_f64;
    let mut reuse_count = 0usize;

    for b in 0..batch_size {
        let row_base = b * seq_len;
        let spans = match turn_spans.get(b) {
            Some(s) => s.as_slice(),
            None => &[],
        };
        let mut means: Vec<f64> = Vec::with_capacity(spans.len());
        let mut maxes: Vec<f64> = Vec::with_capacity(spans.len());
        let mut candidates: Vec<(usize, f64, f64)> = Vec::new();
        let mut total_active_tokens = 0usize;

        for (t_idx, &(s, e)) in spans.iter().enumerate() {
            let lo = s.min(seq_len);
            let hi = e.min(seq_len);
            let mut sum_u = 0.0_f64;
            let mut w_sum = 0.0_f64;
            let mut max_u = 0.0_f64;
            let mut active_cnt = 0usize;
            if lo < hi {
                for pos in lo..hi {
                    let w = sanitize_f64(mask[row_base + pos]);
                    if w <= 0.0 {
                        continue;
                    }
                    let u = sanitize_f64(token_uncertainties[row_base + pos]).max(0.0);
                    sum_u += u * w;
                    w_sum += w;
                    if u > max_u {
                        max_u = u;
                    }
                    active_cnt += 1;
                }
            }
            let mean_u = if w_sum > 0.0 { sum_u / w_sum } else { 0.0 };
            means.push(mean_u);
            maxes.push(max_u);
            total_active_tokens += active_cnt;
            if active_cnt > 0 && mean_u >= threshold {
                candidates.push((t_idx, mean_u, max_u));
            }
        }

        candidates.sort_by(|a, b_item| {
            b_item
                .1
                .partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    b_item
                        .2
                        .partial_cmp(&a.2)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.0.cmp(&b_item.0))
        });

        let mut selected: Vec<usize> = candidates
            .into_iter()
            .take(max_forks_per_episode)
            .map(|c| c.0)
            .collect();
        selected.sort_unstable();
        total_forks_selected += selected.len();

        if let Some(&first_fork) = selected.first() {
            let fork_start = spans[first_fork].0.min(seq_len);
            let mut prefix_active = 0usize;
            for pos in 0..fork_start {
                if sanitize_f64(mask[row_base + pos]) > 0.0 {
                    prefix_active += 1;
                }
            }
            if total_active_tokens > 0 {
                reuse_sum += (prefix_active as f64) / (total_active_tokens as f64);
                reuse_count += 1;
            }
        }

        fork_turn_indices.push(selected);
        turn_mean_uncertainty.push(means);
        turn_max_uncertainty.push(maxes);
    }

    let mean_prefix_reuse_fraction = if reuse_count > 0 {
        reuse_sum / (reuse_count as f64)
    } else {
        0.0
    };

    EntropyForkResult {
        fork_turn_indices,
        turn_mean_uncertainty,
        turn_max_uncertainty,
        total_forks_selected,
        mean_prefix_reuse_fraction,
    }
}

/// Batch enterprise reliability evaluation: unbiased Chen et al. ``pass@k``,
/// unbiased without-replacement ``pass^k`` (all ``k`` sampled trials succeed),
/// and τ-bench IID ``pass^k_iid = (c/n)^k``.
#[derive(Debug, Clone, PartialEq)]
pub struct PassAtKBatchResult {
    pub ks: Vec<usize>,
    pub pass_at_k: Vec<f64>,
    pub pass_pow_k: Vec<f64>,
    pub pass_pow_k_iid: Vec<f64>,
    pub eligible_tasks: Vec<usize>,
    pub num_tasks: usize,
}

#[inline]
pub fn single_pass_at_k(n: usize, c: usize, k: usize) -> f64 {
    if k == 0 || n < k {
        return 0.0;
    }
    let c_clamped = c.min(n);
    if n - c_clamped < k {
        return 1.0;
    }
    let mut fail_prob = 1.0_f64;
    for j in 0..k {
        fail_prob *= ((n - c_clamped - j) as f64) / ((n - j) as f64);
    }
    (1.0 - fail_prob).clamp(0.0, 1.0)
}

#[inline]
pub fn single_pass_pow_k(n: usize, c: usize, k: usize) -> f64 {
    if k == 0 || n < k {
        return 0.0;
    }
    let c_clamped = c.min(n);
    if c_clamped < k {
        return 0.0;
    }
    let mut all_pass = 1.0_f64;
    for j in 0..k {
        all_pass *= ((c_clamped - j) as f64) / ((n - j) as f64);
    }
    all_pass.clamp(0.0, 1.0)
}

/// Compute overflow-free unbiased ``pass@k``, without-replacement ``pass^k``,
/// and τ-bench IID ``pass^k`` across a batch of tasks.
pub fn compute_pass_at_k_batch_internal(
    total_samples: &[usize],
    correct_samples: &[usize],
    ks: &[usize],
) -> PassAtKBatchResult {
    let num_tasks = total_samples.len().min(correct_samples.len());
    let num_ks = ks.len();
    if num_tasks == 0 || num_ks == 0 {
        return PassAtKBatchResult {
            ks: ks.to_vec(),
            pass_at_k: vec![0.0; num_ks],
            pass_pow_k: vec![0.0; num_ks],
            pass_pow_k_iid: vec![0.0; num_ks],
            eligible_tasks: vec![0; num_ks],
            num_tasks,
        };
    }

    let mut pass_at_k = vec![0.0_f64; num_ks];
    let mut pass_pow_k = vec![0.0_f64; num_ks];
    let mut pass_pow_k_iid = vec![0.0_f64; num_ks];
    let mut eligible_tasks = vec![0usize; num_ks];

    for (ki, &k) in ks.iter().enumerate() {
        if k == 0 {
            continue;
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
            sum_at += single_pass_at_k(n, c, k);
            sum_pow += single_pass_pow_k(n, c, k);
            let p = (c as f64) / (n as f64);
            sum_iid += p.powi(k.min(i32::MAX as usize) as i32);
            elig += 1;
        }

        eligible_tasks[ki] = elig;
        if elig > 0 {
            let d = elig as f64;
            pass_at_k[ki] = sum_at / d;
            pass_pow_k[ki] = sum_pow / d;
            pass_pow_k_iid[ki] = sum_iid / d;
        }
    }

    PassAtKBatchResult {
        ks: ks.to_vec(),
        pass_at_k,
        pass_pow_k,
        pass_pow_k_iid,
        eligible_tasks,
        num_tasks,
    }
}

/// Output of DAPO Soft Overlong Punishment & length-budget shaping.
#[derive(Debug, Clone, PartialEq)]
pub struct DapoOverlongShapingResult {
    pub shaped_rewards: Vec<f64>,
    pub penalties: Vec<f64>,
    pub soft_penalized_fraction: f64,
    pub truncated_fraction: f64,
    pub mean_penalty: f64,
    pub mean_length: f64,
    pub p95_length: f64,
    pub num_samples: usize,
}

/// Apply DAPO Soft Overlong Punishment (Yu et al., 2025) across a batch of trajectories.
///
/// Within ``[0, max_length - cache_length]`` the penalty is exact ``0.0``.
/// Within ``(max_length - cache_length, max_length)`` the penalty ramps linearly
/// down to ``-max_penalty``. At or above ``max_length`` the penalty saturates at
/// ``-max_penalty``.
pub fn compute_dapo_overlong_shaping_internal(
    base_rewards: &[f64],
    response_lengths: &[usize],
    max_length: usize,
    cache_length: usize,
    max_penalty: f64,
) -> DapoOverlongShapingResult {
    let n = base_rewards.len().min(response_lengths.len());
    if n == 0 {
        return DapoOverlongShapingResult {
            shaped_rewards: vec![],
            penalties: vec![],
            soft_penalized_fraction: 0.0,
            truncated_fraction: 0.0,
            mean_penalty: 0.0,
            mean_length: 0.0,
            p95_length: 0.0,
            num_samples: 0,
        };
    }

    let pen_cap = sanitize_f64(max_penalty).max(0.0);
    let safe_limit = max_length.saturating_sub(cache_length);

    let compute_one = |i: usize| -> (f64, f64, usize, usize) {
        let r = sanitize_f64(base_rewards[i]);
        let len = response_lengths[i];
        let pen = if max_length == 0 || pen_cap == 0.0 || len <= safe_limit {
            0.0
        } else if len >= max_length || cache_length == 0 {
            -pen_cap
        } else {
            -((len - safe_limit) as f64 / (cache_length as f64)) * pen_cap
        };
        let is_pen = usize::from(pen < 0.0);
        let is_trunc = usize::from(max_length > 0 && len >= max_length);
        (r + pen, pen, is_pen, is_trunc)
    };

    let tuples: Vec<(f64, f64, usize, usize)> = if n >= 2048 {
        (0..n).into_par_iter().map(compute_one).collect()
    } else {
        (0..n).map(compute_one).collect()
    };

    let mut shaped_rewards = Vec::with_capacity(n);
    let mut penalties = Vec::with_capacity(n);
    let mut pen_sum = 0.0_f64;
    let mut len_sum = 0.0_f64;
    let mut pen_cnt = 0usize;
    let mut trunc_cnt = 0usize;
    let mut sorted_lens: Vec<usize> = response_lengths[..n].to_vec();
    sorted_lens.sort_unstable();

    for (i, (sr, pen, is_p, is_t)) in tuples.into_iter().enumerate() {
        shaped_rewards.push(sr);
        penalties.push(pen);
        pen_sum += pen;
        len_sum += response_lengths[i] as f64;
        pen_cnt += is_p;
        trunc_cnt += is_t;
    }

    let p95_idx = (((n - 1) as f64) * 0.95).round() as usize;
    let p95_length = sorted_lens[p95_idx.min(n - 1)] as f64;
    let denom = n as f64;

    DapoOverlongShapingResult {
        shaped_rewards,
        penalties,
        soft_penalized_fraction: (pen_cnt as f64) / denom,
        truncated_fraction: (trunc_cnt as f64) / denom,
        mean_penalty: pen_sum / denom,
        mean_length: len_sum / denom,
        p95_length,
        num_samples: n,
    }
}

/// Output of fused token-level policy entropy collapse & clip-asymmetry diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct EntropyHealthStatsResult {
    pub mean_entropy: f64,
    pub std_entropy: f64,
    pub min_entropy: f64,
    pub max_entropy: f64,
    pub low_entropy_fraction: f64,
    pub clip_high_pos_fraction: f64,
    pub clip_low_neg_fraction: f64,
    pub active_tokens: usize,
    pub verdict: String,
    pub recommended_entropy_coef_scale: f64,
}

/// Compute masked policy entropy statistics, positive/negative asymmetric clipping
/// saturation, and an actionable exploration-collapse watchdog verdict.
#[allow(clippy::too_many_arguments)]
pub fn compute_entropy_health_stats_internal(
    token_entropies: &[f64],
    logp_cur: &[f64],
    logp_old: &[f64],
    advantages: &[f64],
    mask: &[f64],
    clip_low: f64,
    clip_high: f64,
    entropy_floor: f64,
    entropy_ceiling: f64,
    max_clip_high_pos_frac: f64,
) -> EntropyHealthStatsResult {
    let n = token_entropies
        .len()
        .min(logp_cur.len())
        .min(logp_old.len())
        .min(advantages.len())
        .min(mask.len());
    if n == 0 {
        return EntropyHealthStatsResult {
            mean_entropy: 0.0,
            std_entropy: 0.0,
            min_entropy: 0.0,
            max_entropy: 0.0,
            low_entropy_fraction: 0.0,
            clip_high_pos_fraction: 0.0,
            clip_low_neg_fraction: 0.0,
            active_tokens: 0,
            verdict: "HEALTHY".to_string(),
            recommended_entropy_coef_scale: 1.0,
        };
    }

    let c_lo = sanitize_f64(clip_low).max(0.0);
    let c_hi = sanitize_f64(clip_high).max(0.0);
    let h_floor = sanitize_f64(entropy_floor).max(0.0);
    let h_ceil = sanitize_f64(entropy_ceiling).max(h_floor);
    let max_ch_pos = sanitize_f64(max_clip_high_pos_frac).clamp(0.0, 1.0);
    let upper_bound = 1.0 + c_hi;
    let lower_bound = (1.0 - c_lo).max(0.0);

    #[derive(Clone, Copy)]
    struct Acc {
        sum_h: f64,
        sum_h2: f64,
        min_h: f64,
        max_h: f64,
        active: usize,
        low_h: usize,
        pos_cnt: usize,
        clip_hi_pos: usize,
        neg_cnt: usize,
        clip_lo_neg: usize,
    }
    impl Acc {
        fn empty() -> Self {
            Self {
                sum_h: 0.0,
                sum_h2: 0.0,
                min_h: f64::INFINITY,
                max_h: 0.0,
                active: 0,
                low_h: 0,
                pos_cnt: 0,
                clip_hi_pos: 0,
                neg_cnt: 0,
                clip_lo_neg: 0,
            }
        }
        fn merge(self, other: Self) -> Self {
            Self {
                sum_h: self.sum_h + other.sum_h,
                sum_h2: self.sum_h2 + other.sum_h2,
                min_h: self.min_h.min(other.min_h),
                max_h: self.max_h.max(other.max_h),
                active: self.active + other.active,
                low_h: self.low_h + other.low_h,
                pos_cnt: self.pos_cnt + other.pos_cnt,
                clip_hi_pos: self.clip_hi_pos + other.clip_hi_pos,
                neg_cnt: self.neg_cnt + other.neg_cnt,
                clip_lo_neg: self.clip_lo_neg + other.clip_lo_neg,
            }
        }
    }

    let fold_range = |start: usize, end: usize| -> Acc {
        let mut a = Acc::empty();
        for i in start..end {
            if sanitize_f64(mask[i]) <= 0.0 {
                continue;
            }
            let h = sanitize_f64(token_entropies[i]).max(0.0);
            let delta = (sanitize_f64(logp_cur[i]) - sanitize_f64(logp_old[i])).clamp(-20.0, 20.0);
            let ratio = delta.exp();
            let adv = sanitize_f64(advantages[i]);

            a.sum_h += h;
            a.sum_h2 += h * h;
            if h < a.min_h {
                a.min_h = h;
            }
            if h > a.max_h {
                a.max_h = h;
            }
            a.active += 1;
            if h < h_floor {
                a.low_h += 1;
            }
            if adv > 0.0 {
                a.pos_cnt += 1;
                if ratio > upper_bound {
                    a.clip_hi_pos += 1;
                }
            } else if adv < 0.0 {
                a.neg_cnt += 1;
                if ratio < lower_bound {
                    a.clip_lo_neg += 1;
                }
            }
        }
        a
    };

    let acc = if n >= 8192 {
        let chunk = 2048usize;
        let num_chunks = n.div_ceil(chunk);
        (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let s = c * chunk;
                let e = (s + chunk).min(n);
                fold_range(s, e)
            })
            .reduce(Acc::empty, Acc::merge)
    } else {
        fold_range(0, n)
    };

    if acc.active == 0 {
        return EntropyHealthStatsResult {
            mean_entropy: 0.0,
            std_entropy: 0.0,
            min_entropy: 0.0,
            max_entropy: 0.0,
            low_entropy_fraction: 0.0,
            clip_high_pos_fraction: 0.0,
            clip_low_neg_fraction: 0.0,
            active_tokens: 0,
            verdict: "HEALTHY".to_string(),
            recommended_entropy_coef_scale: 1.0,
        };
    }

    let active_f = acc.active as f64;
    let mean_h = acc.sum_h / active_f;
    let var_h = ((acc.sum_h2 / active_f) - mean_h * mean_h).max(0.0);
    let std_h = var_h.sqrt();
    let low_frac = (acc.low_h as f64) / active_f;
    let ch_pos_frac = if acc.pos_cnt > 0 {
        (acc.clip_hi_pos as f64) / (acc.pos_cnt as f64)
    } else {
        0.0
    };
    let cl_neg_frac = if acc.neg_cnt > 0 {
        (acc.clip_lo_neg as f64) / (acc.neg_cnt as f64)
    } else {
        0.0
    };

    let (verdict, scale) = if mean_h < h_floor || low_frac >= 0.5 {
        ("ENTROPY_COLLAPSING", 1.5)
    } else if mean_h > h_ceil {
        ("ENTROPY_EXPLODING", 0.5)
    } else if ch_pos_frac > max_ch_pos {
        ("CLIP_SATURATED", 1.25)
    } else {
        ("HEALTHY", 1.0)
    };

    EntropyHealthStatsResult {
        mean_entropy: mean_h,
        std_entropy: std_h,
        min_entropy: if acc.min_h.is_finite() { acc.min_h } else { 0.0 },
        max_entropy: acc.max_h,
        low_entropy_fraction: low_frac,
        clip_high_pos_fraction: ch_pos_frac,
        clip_low_neg_fraction: cl_neg_frac,
        active_tokens: acc.active,
        verdict: verdict.to_string(),
        recommended_entropy_coef_scale: scale,
    }
}

/// Output of Primal-Dual Lagrangian Constrained RL reward shaping & dual ascent.
#[derive(Debug, Clone, PartialEq)]
pub struct LagrangianConstrainedResult {
    pub penalized_rewards: Vec<f64>,
    pub total_cost_penalties: Vec<f64>,
    pub mean_costs: Vec<f64>,
    pub violation_rates: Vec<f64>,
    pub updated_lambdas: Vec<f64>,
    pub feasible_fraction: f64,
    pub all_constraints_satisfied: bool,
    pub num_samples: usize,
    pub num_constraints: usize,
}

/// Compute Primal-Dual Lagrangian constrained rewards ``R_i - sum_m lambda_m * C_{i,m}``,
/// per-constraint violation rates, joint feasibility, and projected dual-ascent updates.
pub fn compute_lagrangian_constrained_rewards_internal(
    task_rewards: &[f64],
    constraint_costs: &[f64],
    dual_lambdas: &[f64],
    cost_limits: &[f64],
    dual_lrs: &[f64],
    max_lambdas: &[f64],
    num_samples: usize,
    num_constraints: usize,
) -> LagrangianConstrainedResult {
    if num_samples == 0 {
        return LagrangianConstrainedResult {
            penalized_rewards: vec![],
            total_cost_penalties: vec![],
            mean_costs: vec![0.0; num_constraints],
            violation_rates: vec![0.0; num_constraints],
            updated_lambdas: dual_lambdas
                .iter()
                .take(num_constraints)
                .map(|&v| sanitize_f64(v).max(0.0))
                .collect(),
            feasible_fraction: 1.0,
            all_constraints_satisfied: true,
            num_samples: 0,
            num_constraints,
        };
    }

    let lambdas: Vec<f64> = (0..num_constraints)
        .map(|m| sanitize_f64(*dual_lambdas.get(m).unwrap_or(&0.0)).max(0.0))
        .collect();
    let limits: Vec<f64> = (0..num_constraints)
        .map(|m| sanitize_f64(*cost_limits.get(m).unwrap_or(&0.0)).max(0.0))
        .collect();
    let lrs: Vec<f64> = (0..num_constraints)
        .map(|m| sanitize_f64(*dual_lrs.get(m).unwrap_or(&0.0)).max(0.0))
        .collect();
    let caps: Vec<f64> = (0..num_constraints)
        .map(|m| sanitize_f64(*max_lambdas.get(m).unwrap_or(&10.0)).max(0.0))
        .collect();

    let eval_sample = |i: usize| -> (f64, f64, bool) {
        let r = sanitize_f64(*task_rewards.get(i).unwrap_or(&0.0));
        let row_base = i * num_constraints;
        let mut pen = 0.0_f64;
        let mut feasible = true;
        for m in 0..num_constraints {
            let c = sanitize_f64(*constraint_costs.get(row_base + m).unwrap_or(&0.0)).max(0.0);
            pen += lambdas[m] * c;
            if c > limits[m] + 1e-12 {
                feasible = false;
            }
        }
        (r - pen, pen, feasible)
    };

    let sample_res: Vec<(f64, f64, bool)> = if num_samples >= 1024 {
        (0..num_samples).into_par_iter().map(eval_sample).collect()
    } else {
        (0..num_samples).map(eval_sample).collect()
    };

    let mut penalized_rewards = Vec::with_capacity(num_samples);
    let mut total_cost_penalties = Vec::with_capacity(num_samples);
    let mut feasible_cnt = 0usize;
    for (pr, pen, ok) in sample_res {
        penalized_rewards.push(pr);
        total_cost_penalties.push(pen);
        if ok {
            feasible_cnt += 1;
        }
    }

    let mut mean_costs = vec![0.0_f64; num_constraints];
    let mut violation_rates = vec![0.0_f64; num_constraints];
    let mut updated_lambdas = vec![0.0_f64; num_constraints];
    let mut all_ok = true;
    let denom = num_samples as f64;

    for m in 0..num_constraints {
        let mut sum_c = 0.0_f64;
        let mut viol = 0usize;
        let lim = limits[m];
        for i in 0..num_samples {
            let c = sanitize_f64(*constraint_costs.get(i * num_constraints + m).unwrap_or(&0.0))
                .max(0.0);
            sum_c += c;
            if c > lim + 1e-12 {
                viol += 1;
            }
        }
        let mc = sum_c / denom;
        mean_costs[m] = mc;
        violation_rates[m] = (viol as f64) / denom;
        if mc > lim + 1e-12 {
            all_ok = false;
        }
        updated_lambdas[m] = (lambdas[m] + lrs[m] * (mc - lim)).clamp(0.0, caps[m]);
    }

    LagrangianConstrainedResult {
        penalized_rewards,
        total_cost_penalties,
        mean_costs,
        violation_rates,
        updated_lambdas,
        feasible_fraction: (feasible_cnt as f64) / denom,
        all_constraints_satisfied: all_ok,
        num_samples,
        num_constraints,
    }
}

/// Output of exact multi-objective non-dominated Pareto frontier ranking.
#[derive(Debug, Clone, PartialEq)]
pub struct ParetoFrontierResult {
    pub pareto_front_indices: Vec<usize>,
    pub dominated_counts: Vec<usize>,
    pub crowding_distances: Vec<f64>,
    pub weighted_scores: Vec<f64>,
    pub pareto_fraction: f64,
    pub best_pareto_index: usize,
    pub num_candidates: usize,
    pub num_objectives: usize,
}

/// Compute exact non-dominated Pareto frontier (maximization across all ``D`` objectives),
/// per-candidate domination counts, normalized finite NSGA-II crowding distances, and
/// scalarized weighted ranking.
pub fn compute_pareto_frontier_ranks_internal(
    objectives: &[f64],
    weights: &[f64],
    num_candidates: usize,
    num_objectives: usize,
) -> ParetoFrontierResult {
    if num_candidates == 0 || num_objectives == 0 {
        return ParetoFrontierResult {
            pareto_front_indices: vec![],
            dominated_counts: vec![0; num_candidates],
            crowding_distances: vec![0.0; num_candidates],
            weighted_scores: vec![0.0; num_candidates],
            pareto_fraction: 0.0,
            best_pareto_index: 0,
            num_candidates,
            num_objectives,
        };
    }

    let clean_obj: Vec<f64> = objectives
        .iter()
        .take(num_candidates * num_objectives)
        .map(|&v| sanitize_f64(v))
        .collect();

    let mut norm_w: Vec<f64> = if weights.len() >= num_objectives {
        weights[..num_objectives]
            .iter()
            .map(|&w| sanitize_f64(w).max(0.0))
            .collect()
    } else {
        vec![1.0; num_objectives]
    };
    let w_sum: f64 = norm_w.iter().sum();
    if w_sum > 1e-12 {
        for w in &mut norm_w {
            *w /= w_sum;
        }
    } else {
        let u = 1.0 / (num_objectives as f64);
        norm_w.fill(u);
    }

    let eval_cand = |i: usize| -> (usize, f64) {
        let row_i = &clean_obj[i * num_objectives..(i + 1) * num_objectives];
        let mut ws = 0.0_f64;
        for d in 0..num_objectives {
            ws += norm_w[d] * row_i[d];
        }
        let mut dom_cnt = 0usize;
        for j in 0..num_candidates {
            if j == i {
                continue;
            }
            let row_j = &clean_obj[j * num_objectives..(j + 1) * num_objectives];
            let mut all_ge = true;
            let mut any_gt = false;
            for d in 0..num_objectives {
                if row_j[d] < row_i[d] {
                    all_ge = false;
                    break;
                }
                if row_j[d] > row_i[d] {
                    any_gt = true;
                }
            }
            if all_ge && any_gt {
                dom_cnt += 1;
            }
        }
        (dom_cnt, ws)
    };

    let pairs: Vec<(usize, f64)> = if num_candidates >= 64 {
        (0..num_candidates).into_par_iter().map(eval_cand).collect()
    } else {
        (0..num_candidates).map(eval_cand).collect()
    };

    let mut dominated_counts = Vec::with_capacity(num_candidates);
    let mut weighted_scores = Vec::with_capacity(num_candidates);
    let mut front: Vec<usize> = Vec::new();
    for (i, (dc, ws)) in pairs.into_iter().enumerate() {
        dominated_counts.push(dc);
        weighted_scores.push(ws);
        if dc == 0 {
            front.push(i);
        }
    }

    let mut crowding_distances = vec![0.0_f64; num_candidates];
    if !front.is_empty() {
        if front.len() <= 2 {
            for &idx in &front {
                crowding_distances[idx] = 1.0;
            }
        } else {
            let d_f = num_objectives as f64;
            for d in 0..num_objectives {
                let mut order = front.clone();
                order.sort_by(|&a, &b| {
                    let va = clean_obj[a * num_objectives + d];
                    let vb = clean_obj[b * num_objectives + d];
                    va.partial_cmp(&vb)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.cmp(&b))
                });
                let min_v = clean_obj[order[0] * num_objectives + d];
                let max_v = clean_obj[order[order.len() - 1] * num_objectives + d];
                let span = max_v - min_v;
                crowding_distances[order[0]] += 1.0 / d_f;
                crowding_distances[order[order.len() - 1]] += 1.0 / d_f;
                if span > 1e-12 {
                    for pos in 1..(order.len() - 1) {
                        let prev_v = clean_obj[order[pos - 1] * num_objectives + d];
                        let next_v = clean_obj[order[pos + 1] * num_objectives + d];
                        crowding_distances[order[pos]] += ((next_v - prev_v) / span) / d_f;
                    }
                }
            }
        }
    }

    let mut best_pareto_index = front.first().copied().unwrap_or(0);
    for &idx in front.iter().skip(1) {
        let cmp_ws = weighted_scores[idx]
            .partial_cmp(&weighted_scores[best_pareto_index])
            .unwrap_or(std::cmp::Ordering::Equal);
        if cmp_ws == std::cmp::Ordering::Greater
            || (cmp_ws == std::cmp::Ordering::Equal
                && crowding_distances[idx] > crowding_distances[best_pareto_index])
        {
            best_pareto_index = idx;
        }
    }

    let pareto_fraction = (front.len() as f64) / (num_candidates as f64);
    ParetoFrontierResult {
        pareto_front_indices: front,
        dominated_counts,
        crowding_distances,
        weighted_scores,
        pareto_fraction,
        best_pareto_index,
        num_candidates,
        num_objectives,
    }
}

/// Output of grouped CVaR (Conditional Value-at-Risk) risk-sensitive advantage computation.
#[derive(Debug, Clone, PartialEq)]
pub struct CvarRiskResult {
    pub advantages: Vec<f64>,
    pub group_means: Vec<f64>,
    pub group_cvars: Vec<f64>,
    pub group_blended_scores: Vec<f64>,
    pub mean_reward: f64,
    pub mean_cvar: f64,
    pub tail_shortfall: f64,
    pub num_groups: usize,
    pub num_samples: usize,
}

/// Compute grouped CVaR tail-risk-sensitive zero-sum advantages and Rockafellar-Uryasev
/// lower-tail CVaR diagnostics. When ``risk_weight == 0.0`` this reduces exactly to Dr. GRPO.
pub fn compute_cvar_risk_advantages_internal(
    rewards: &[f64],
    group_sizes: &[usize],
    alpha: f64,
    risk_weight: f64,
    normalize_std: bool,
) -> CvarRiskResult {
    let n = rewards.len();
    if n == 0 {
        return CvarRiskResult {
            advantages: vec![],
            group_means: vec![],
            group_cvars: vec![],
            group_blended_scores: vec![],
            mean_reward: 0.0,
            mean_cvar: 0.0,
            tail_shortfall: 0.0,
            num_groups: 0,
            num_samples: 0,
        };
    }

    let a = sanitize_f64(alpha).clamp(1e-6, 1.0);
    let beta = sanitize_f64(risk_weight).clamp(0.0, 1.0);

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    if group_sizes.is_empty() {
        ranges.push((0, n));
    } else {
        let mut cursor = 0usize;
        for &sz in group_sizes {
            if cursor >= n {
                break;
            }
            if sz == 0 {
                continue;
            }
            let end = (cursor + sz).min(n);
            ranges.push((cursor, end));
            cursor = end;
        }
        if cursor < n {
            ranges.push((cursor, n));
        }
    }

    let eval_group = |(start, end): (usize, usize)| -> (Vec<f64>, f64, f64, f64) {
        let g = end - start;
        let g_f = g as f64;
        let mut vals = Vec::with_capacity(g);
        let mut sum_r = 0.0_f64;
        for i in 0..g {
            let v = sanitize_f64(rewards[start + i]);
            vals.push(v);
            sum_r += v;
        }
        let mu = sum_r / g_f;

        let mut order: Vec<(f64, usize)> = vals
            .iter()
            .enumerate()
            .map(|(idx, &v)| (v, idx))
            .collect();
        order.sort_by(|x, y| {
            x.0.partial_cmp(&y.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| x.1.cmp(&y.1))
        });

        let k = (a * g_f).clamp(1e-9, g_f);
        let full_cnt = (k.floor() as usize).min(g);
        let frac = (k - full_cnt as f64).max(0.0);

        let cvar = if full_cnt == 0 {
            order[0].0
        } else {
            let mut tail_sum = 0.0_f64;
            for item in order.iter().take(full_cnt) {
                tail_sum += item.0;
            }
            if full_cnt < g && frac > 0.0 {
                tail_sum += frac * order[full_cnt].0;
            }
            tail_sum / k
        };

        let blended = (1.0 - beta) * mu + beta * cvar;
        if g <= 1 {
            return (vec![0.0; g], mu, cvar, blended);
        }

        let mut s_w = vec![0.0_f64; g];
        if full_cnt == 0 {
            s_w[0] = k;
        } else {
            for w in s_w.iter_mut().take(full_cnt) {
                *w = 1.0;
            }
            if full_cnt < g && frac > 0.0 {
                s_w[full_cnt] = frac;
            }
        }

        // Tie-averaging for strict permutation invariance
        let mut lo = 0usize;
        while lo < g {
            let mut hi = lo + 1;
            while hi < g && (order[hi].0 - order[lo].0).abs() <= 1e-12 {
                hi += 1;
            }
            if hi - lo > 1 {
                let avg_w: f64 = s_w[lo..hi].iter().sum::<f64>() / ((hi - lo) as f64);
                for w in &mut s_w[lo..hi] {
                    *w = avg_w;
                }
            }
            lo = hi;
        }

        let mut w_tail = vec![0.0_f64; g];
        for (pos, &(_, orig_idx)) in order.iter().enumerate() {
            w_tail[orig_idx] = s_w[pos];
        }

        let mut raw_adv = Vec::with_capacity(g);
        let mut raw_sum = 0.0_f64;
        for i in 0..g {
            let m_i = (1.0 - beta) + beta * (w_tail[i] / a);
            let ra = m_i * (vals[i] - mu);
            raw_adv.push(ra);
            raw_sum += ra;
        }
        let raw_mean = raw_sum / g_f;
        let mut adv: Vec<f64> = raw_adv.into_iter().map(|v| v - raw_mean).collect();
        if normalize_std {
            let var = adv.iter().map(|v| v * v).sum::<f64>() / g_f;
            let std = var.sqrt();
            if std > 1e-8 {
                let denom = std + 1e-8;
                for v in &mut adv {
                    *v /= denom;
                }
            } else {
                adv.fill(0.0);
            }
        }

        (adv, mu, cvar, blended)
    };

    let group_results: Vec<(Vec<f64>, f64, f64, f64)> = if ranges.len() >= 32 {
        ranges.par_iter().copied().map(eval_group).collect()
    } else {
        ranges.iter().copied().map(eval_group).collect()
    };

    let num_groups = group_results.len();
    let mut advantages = Vec::with_capacity(n);
    let mut group_means = Vec::with_capacity(num_groups);
    let mut group_cvars = Vec::with_capacity(num_groups);
    let mut group_blended_scores = Vec::with_capacity(num_groups);
    let mut total_r_sum = 0.0_f64;
    let mut cvar_sum = 0.0_f64;

    for (g_idx, (adv, mu, cv, bl)) in group_results.into_iter().enumerate() {
        let (start, end) = ranges[g_idx];
        let g_len = (end - start) as f64;
        total_r_sum += mu * g_len;
        cvar_sum += cv;
        advantages.extend(adv);
        group_means.push(mu);
        group_cvars.push(cv);
        group_blended_scores.push(bl);
    }

    let mean_reward = total_r_sum / (n as f64);
    let mean_cvar = if num_groups > 0 {
        cvar_sum / (num_groups as f64)
    } else {
        0.0
    };
    let tail_shortfall = mean_reward - mean_cvar;

    CvarRiskResult {
        advantages,
        group_means,
        group_cvars,
        group_blended_scores,
        mean_reward,
        mean_cvar,
        tail_shortfall,
        num_groups,
        num_samples: n,
    }
}

/// Output of closed-form Best-of-N test-time compute scaling and verifier calibration analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct TestTimeScalingResult {
    pub ns: Vec<usize>,
    pub best_of_n_scores: Vec<f64>,
    pub oracle_scores: Vec<f64>,
    pub reranker_lifts: Vec<f64>,
    pub eligible_counts: Vec<usize>,
    pub mean_pass_at_1: f64,
    pub ece: f64,
    pub brier_score: f64,
    pub aurc: f64,
    pub num_tasks: usize,
    pub num_candidates: usize,
}

/// Compute exact overflow-free without-replacement Best-of-N expected verified scores,
/// oracle upper bounds, reranker lifts, Expected Calibration Error (ECE), Brier score,
/// and selective-abstention Risk-Coverage AURC over ``[T, K]`` score/label grids.
pub fn compute_test_time_scaling_metrics_internal(
    candidate_scores: &[f64],
    verifier_labels: &[f64],
    ns: &[usize],
    num_tasks: usize,
    num_candidates: usize,
    num_bins: usize,
) -> TestTimeScalingResult {
    let n_list: Vec<usize> = ns.to_vec();
    let num_ns = n_list.len();
    if num_tasks == 0 || num_candidates == 0 {
        return TestTimeScalingResult {
            ns: n_list,
            best_of_n_scores: vec![0.0; num_ns],
            oracle_scores: vec![0.0; num_ns],
            reranker_lifts: vec![0.0; num_ns],
            eligible_counts: vec![0; num_ns],
            mean_pass_at_1: 0.0,
            ece: 0.0,
            brier_score: 0.0,
            aurc: 0.0,
            num_tasks,
            num_candidates,
        };
    }

    let k = num_candidates;
    let bins = num_bins.max(1);

    let mut log_fact = vec![0.0_f64; k + 1];
    for j in 1..=k {
        log_fact[j] = log_fact[j - 1] + (j as f64).ln();
    }

    // Precompute exact Hockey-Stick weights for each valid budget N
    let mut weight_tables: Vec<Option<Vec<f64>>> = Vec::with_capacity(num_ns);
    for &n_val in &n_list {
        if n_val == 0 || n_val > k {
            weight_tables.push(None);
        } else {
            let log_denom = log_fact[k] - log_fact[n_val] - log_fact[k - n_val];
            let mut w = vec![0.0_f64; k];
            for j in (n_val - 1)..k {
                let log_num = log_fact[j] - log_fact[n_val - 1] - log_fact[j - (n_val - 1)];
                w[j] = (log_num - log_denom).exp();
            }
            weight_tables.push(Some(w));
        }
    }

    let eval_task = |t: usize| -> (Vec<f64>, Vec<f64>, f64) {
        let base = t * k;
        let mut pairs: Vec<(f64, f64, usize)> = Vec::with_capacity(k);
        let mut y_only: Vec<f64> = Vec::with_capacity(k);
        let mut y_sum = 0.0_f64;
        for c in 0..k {
            let s = sanitize_f64(*candidate_scores.get(base + c).unwrap_or(&0.0));
            let y = sanitize_f64(*verifier_labels.get(base + c).unwrap_or(&0.0)).clamp(0.0, 1.0);
            pairs.push((s, y, c));
            y_only.push(y);
            y_sum += y;
        }
        pairs.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.2.cmp(&b.2))
        });

        // Tie-average labels across equal candidate scores
        let mut y_by_score: Vec<f64> = pairs.iter().map(|p| p.1).collect();
        let mut lo = 0usize;
        while lo < k {
            let mut hi = lo + 1;
            while hi < k && (pairs[hi].0 - pairs[lo].0).abs() <= 1e-12 {
                hi += 1;
            }
            if hi - lo > 1 {
                let avg_y: f64 = y_by_score[lo..hi].iter().sum::<f64>() / ((hi - lo) as f64);
                for v in &mut y_by_score[lo..hi] {
                    *v = avg_y;
                }
            }
            lo = hi;
        }

        y_only.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

        let mut bon_vals = vec![0.0_f64; num_ns];
        let mut oracle_vals = vec![0.0_f64; num_ns];
        for (idx, w_opt) in weight_tables.iter().enumerate() {
            if let Some(w) = w_opt {
                let start_j = n_list[idx] - 1;
                let mut b_acc = 0.0_f64;
                let mut o_acc = 0.0_f64;
                for j in start_j..k {
                    b_acc += w[j] * y_by_score[j];
                    o_acc += w[j] * y_only[j];
                }
                bon_vals[idx] = b_acc;
                oracle_vals[idx] = o_acc;
            }
        }
        (bon_vals, oracle_vals, y_sum / (k as f64))
    };

    let task_res: Vec<(Vec<f64>, Vec<f64>, f64)> = if num_tasks >= 32 {
        (0..num_tasks).into_par_iter().map(eval_task).collect()
    } else {
        (0..num_tasks).map(eval_task).collect()
    };

    let mut bon_sums = vec![0.0_f64; num_ns];
    let mut oracle_sums = vec![0.0_f64; num_ns];
    let mut pass1_sum = 0.0_f64;
    for (bv, ov, p1) in task_res {
        for idx in 0..num_ns {
            bon_sums[idx] += bv[idx];
            oracle_sums[idx] += ov[idx];
        }
        pass1_sum += p1;
    }

    let t_f = num_tasks as f64;
    let mean_pass_at_1 = pass1_sum / t_f;
    let mut best_of_n_scores = vec![0.0_f64; num_ns];
    let mut oracle_scores = vec![0.0_f64; num_ns];
    let mut reranker_lifts = vec![0.0_f64; num_ns];
    let mut eligible_counts = vec![0usize; num_ns];

    for idx in 0..num_ns {
        if weight_tables[idx].is_some() {
            let b = bon_sums[idx] / t_f;
            let o = oracle_sums[idx] / t_f;
            best_of_n_scores[idx] = b;
            oracle_scores[idx] = o;
            reranker_lifts[idx] = b - mean_pass_at_1;
            eligible_counts[idx] = num_tasks;
        }
    }

    // Calibration metrics (Brier, ECE) and Selective Risk-Coverage AURC
    let total_m = num_tasks * k;
    let m_f = total_m as f64;
    let mut bin_counts = vec![0usize; bins];
    let mut bin_p_sum = vec![0.0_f64; bins];
    let mut bin_y_sum = vec![0.0_f64; bins];
    let mut brier_sum = 0.0_f64;
    let mut cal_pairs: Vec<(f64, f64, usize)> = Vec::with_capacity(total_m);

    for i in 0..total_m {
        let p = sanitize_f64(*candidate_scores.get(i).unwrap_or(&0.0)).clamp(0.0, 1.0);
        let y = sanitize_f64(*verifier_labels.get(i).unwrap_or(&0.0)).clamp(0.0, 1.0);
        let diff = p - y;
        brier_sum += diff * diff;
        let b_idx = ((p * (bins as f64)).floor() as usize).min(bins - 1);
        bin_counts[b_idx] += 1;
        bin_p_sum[b_idx] += p;
        bin_y_sum[b_idx] += y;
        cal_pairs.push((p, y, i));
    }

    let brier_score = brier_sum / m_f;
    let mut ece = 0.0_f64;
    for b in 0..bins {
        let cnt = bin_counts[b];
        if cnt > 0 {
            let cf = cnt as f64;
            let avg_p = bin_p_sum[b] / cf;
            let avg_y = bin_y_sum[b] / cf;
            ece += (cf / m_f) * (avg_p - avg_y).abs();
        }
    }

    // Descending by score p, tie-averaging y across exact equal p values
    cal_pairs.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.2.cmp(&b.2))
    });
    let mut y_desc: Vec<f64> = cal_pairs.iter().map(|x| x.1).collect();
    let mut lo = 0usize;
    while lo < total_m {
        let mut hi = lo + 1;
        while hi < total_m && (cal_pairs[hi].0 - cal_pairs[lo].0).abs() <= 1e-12 {
            hi += 1;
        }
        if hi - lo > 1 {
            let avg_y: f64 = y_desc[lo..hi].iter().sum::<f64>() / ((hi - lo) as f64);
            for v in &mut y_desc[lo..hi] {
                *v = avg_y;
            }
        }
        lo = hi;
    }

    let mut cum_err = 0.0_f64;
    let mut risk_sum = 0.0_f64;
    for (idx, &y_val) in y_desc.iter().enumerate() {
        cum_err += 1.0 - y_val;
        risk_sum += cum_err / ((idx + 1) as f64);
    }
    let aurc = risk_sum / m_f;

    TestTimeScalingResult {
        ns: n_list,
        best_of_n_scores,
        oracle_scores,
        reranker_lifts,
        eligible_counts,
        mean_pass_at_1,
        ece,
        brier_score,
        aurc,
        num_tasks,
        num_candidates,
    }
}

/// Output of Bradley-Terry MM maximum-likelihood Elo arena rating with analytical Fisher CIs.
#[derive(Debug, Clone, PartialEq)]
pub struct BradleyTerryResult {
    pub strengths: Vec<f64>,
    pub elo_ratings: Vec<f64>,
    pub elo_se: Vec<f64>,
    pub elo_ci_low: Vec<f64>,
    pub elo_ci_high: Vec<f64>,
    pub win_rates: Vec<f64>,
    pub total_matches: Vec<f64>,
    pub predicted_win_matrix: Vec<f64>,
    pub ranking_indices: Vec<usize>,
    pub champion_index: usize,
    pub iterations: usize,
    pub converged: bool,
    pub num_models: usize,
}

/// Compute Bradley-Terry MLE strengths and Elo ratings with analytical Fisher-information
/// 95% confidence intervals via Hunter's (2004) Minorization-Maximization algorithm.
pub fn compute_bradley_terry_ratings_internal(
    win_matrix: &[f64],
    tie_matrix: &[f64],
    num_models: usize,
    max_iters: usize,
    tol: f64,
    init_elo: f64,
    prior: f64,
) -> BradleyTerryResult {
    if num_models == 0 {
        return BradleyTerryResult {
            strengths: vec![],
            elo_ratings: vec![],
            elo_se: vec![],
            elo_ci_low: vec![],
            elo_ci_high: vec![],
            win_rates: vec![],
            total_matches: vec![],
            predicted_win_matrix: vec![],
            ranking_indices: vec![],
            champion_index: 0,
            iterations: 0,
            converged: true,
            num_models: 0,
        };
    }
    if num_models == 1 {
        return BradleyTerryResult {
            strengths: vec![1.0],
            elo_ratings: vec![sanitize_f64(init_elo)],
            elo_se: vec![0.0],
            elo_ci_low: vec![sanitize_f64(init_elo)],
            elo_ci_high: vec![sanitize_f64(init_elo)],
            win_rates: vec![0.5],
            total_matches: vec![0.0],
            predicted_win_matrix: vec![0.5],
            ranking_indices: vec![0],
            champion_index: 0,
            iterations: 0,
            converged: true,
            num_models: 1,
        };
    }

    let m = num_models;
    let iters = max_iters.clamp(1, 2_000);
    let tol_v = sanitize_f64(tol).max(1e-15);
    let base_elo = sanitize_f64(init_elo);
    let pr = sanitize_f64(prior).max(0.0);
    let has_ties = tie_matrix.len() >= m * m;

    let mut eff_w = vec![0.0_f64; m * m];
    let mut n_mat = vec![0.0_f64; m * m];
    let mut w_sum = vec![0.0_f64; m];
    let mut raw_w_sum = vec![0.0_f64; m];
    let mut raw_n_sum = vec![0.0_f64; m];

    for i in 0..m {
        for j in 0..m {
            if i == j {
                continue;
            }
            let wij = sanitize_f64(*win_matrix.get(i * m + j).unwrap_or(&0.0)).max(0.0);
            let wji = sanitize_f64(*win_matrix.get(j * m + i).unwrap_or(&0.0)).max(0.0);
            let t_sym = if has_ties {
                let tij = sanitize_f64(tie_matrix[i * m + j]).max(0.0);
                let tji = sanitize_f64(tie_matrix[j * m + i]).max(0.0);
                0.5 * (tij + tji)
            } else {
                0.0
            };
            let raw_w = wij + 0.5 * t_sym;
            let raw_n = wij + wji + t_sym;
            raw_w_sum[i] += raw_w;
            raw_n_sum[i] += raw_n;

            let ew = raw_w + pr;
            let en = raw_n + 2.0 * pr;
            eff_w[i * m + j] = ew;
            n_mat[i * m + j] = en;
            w_sum[i] += ew;
        }
    }

    let mut p = vec![1.0_f64; m];
    let mut p_next = vec![1.0_f64; m];
    let mut converged = false;
    let mut used_iters = 0usize;

    for it in 0..iters {
        let step_model = |i: usize| -> f64 {
            let row_n = &n_mat[i * m..(i + 1) * m];
            let pi = p[i];
            let mut denom = 0.0_f64;
            for j in 0..m {
                if j == i {
                    continue;
                }
                let nij = row_n[j];
                if nij > 0.0 {
                    denom += nij / (pi + p[j]);
                }
            }
            if denom > 1e-18 {
                (w_sum[i] / denom).max(1e-12)
            } else {
                1.0
            }
        };

        if m >= 256 {
            p_next
                .par_iter_mut()
                .enumerate()
                .for_each(|(i, dst)| *dst = step_model(i));
        } else {
            for (i, dst) in p_next.iter_mut().enumerate() {
                *dst = step_model(i);
            }
        }

        let log_mean: f64 = p_next.iter().map(|v| v.ln()).sum::<f64>() / (m as f64);
        let gm = log_mean.exp();
        let mut max_diff = 0.0_f64;
        for i in 0..m {
            p_next[i] /= gm;
            let d = (p_next[i] - p[i]).abs();
            if d > max_diff {
                max_diff = d;
            }
        }
        std::mem::swap(&mut p, &mut p_next);
        used_iters = it + 1;
        if max_diff < tol_v {
            converged = true;
            break;
        }
    }

    let elo_scale = 400.0_f64 / 10.0_f64.ln();
    let z_95 = 1.959963984540054_f64;

    let mut elo_ratings = Vec::with_capacity(m);
    let mut elo_se = Vec::with_capacity(m);
    let mut elo_ci_low = Vec::with_capacity(m);
    let mut elo_ci_high = Vec::with_capacity(m);
    let mut win_rates = Vec::with_capacity(m);

    for i in 0..m {
        let elo = base_elo + elo_scale * p[i].ln();
        let mut fisher_ii = 0.0_f64;
        for j in 0..m {
            if j == i {
                continue;
            }
            let nij = n_mat[i * m + j];
            if nij > 0.0 {
                let s = p[i] + p[j];
                fisher_ii += nij * (p[i] * p[j]) / (s * s);
            }
        }
        let se = elo_scale / fisher_ii.max(1e-12).sqrt();
        elo_ratings.push(elo);
        elo_se.push(se);
        elo_ci_low.push(elo - z_95 * se);
        elo_ci_high.push(elo + z_95 * se);
        win_rates.push(if raw_n_sum[i] > 0.0 {
            raw_w_sum[i] / raw_n_sum[i]
        } else {
            0.5
        });
    }

    let mut predicted_win_matrix = vec![0.5_f64; m * m];
    for i in 0..m {
        for j in 0..m {
            if i != j {
                predicted_win_matrix[i * m + j] = p[i] / (p[i] + p[j]);
            }
        }
    }

    let mut ranking_indices: Vec<usize> = (0..m).collect();
    ranking_indices.sort_by(|&a, &b| {
        elo_ratings[b]
            .partial_cmp(&elo_ratings[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let champion_index = ranking_indices[0];

    BradleyTerryResult {
        strengths: p,
        elo_ratings,
        elo_se,
        elo_ci_low,
        elo_ci_high,
        win_rates,
        total_matches: raw_n_sum,
        predicted_win_matrix,
        ranking_indices,
        champion_index,
        iterations: used_iters,
        converged,
        num_models: m,
    }
}

/// Output of deterministic Rayon-parallel paired nonparametric bootstrap promotion gate.
#[derive(Debug, Clone, PartialEq)]
pub struct PairedBootstrapPromotionResult {
    pub mean_lift: f64,
    pub std_lift: f64,
    pub cohens_d: f64,
    pub ci_low: f64,
    pub ci_high: f64,
    pub p_value_greater: f64,
    pub win_rate: f64,
    pub tie_rate: f64,
    pub loss_rate: f64,
    pub severe_regression_rate: f64,
    pub verdict: String,
    pub num_samples: usize,
    pub num_resamples: usize,
}

/// Compute exact deterministic SplitMix64 paired bootstrap confidence intervals,
/// one-sided p-value, Cohen's d, win/tie/loss, severe regression rate, and fail-closed
/// ``PROMOTE`` / ``HOLD`` / ``ROLLBACK`` deployment verdict.
#[allow(clippy::too_many_arguments)]
pub fn compute_paired_bootstrap_promotion_internal(
    candidate_scores: &[f64],
    baseline_scores: &[f64],
    num_resamples: usize,
    alpha: f64,
    min_lift: f64,
    max_regression_rate: f64,
    severe_regression_threshold: f64,
    seed: u64,
) -> PairedBootstrapPromotionResult {
    let n = candidate_scores.len().min(baseline_scores.len());
    let b_cnt = num_resamples.clamp(1, 100_000);
    if n == 0 {
        return PairedBootstrapPromotionResult {
            mean_lift: 0.0,
            std_lift: 0.0,
            cohens_d: 0.0,
            ci_low: 0.0,
            ci_high: 0.0,
            p_value_greater: 1.0,
            win_rate: 0.0,
            tie_rate: 1.0,
            loss_rate: 0.0,
            severe_regression_rate: 0.0,
            verdict: "HOLD".to_string(),
            num_samples: 0,
            num_resamples: b_cnt,
        };
    }

    let a = sanitize_f64(alpha).clamp(1e-4, 0.5);
    let ml = sanitize_f64(min_lift);
    let max_reg = sanitize_f64(max_regression_rate).clamp(0.0, 1.0);
    let sev_thresh = sanitize_f64(severe_regression_threshold).max(0.0);

    let mut diffs = Vec::with_capacity(n);
    let mut sum_d = 0.0_f64;
    let mut wins = 0usize;
    let mut losses = 0usize;
    let mut sev_regs = 0usize;
    for i in 0..n {
        let d = sanitize_f64(candidate_scores[i]) - sanitize_f64(baseline_scores[i]);
        diffs.push(d);
        sum_d += d;
        if d > 1e-12 {
            wins += 1;
        } else if d < -1e-12 {
            losses += 1;
        }
        if d < -(sev_thresh + 1e-12) {
            sev_regs += 1;
        }
    }

    let n_f = n as f64;
    let mean_lift = sum_d / n_f;
    let var = diffs
        .iter()
        .map(|&d| {
            let e = d - mean_lift;
            e * e
        })
        .sum::<f64>()
        / n_f;
    let std_lift = var.sqrt();
    let cohens_d = if std_lift > 1e-12 {
        mean_lift / std_lift
    } else {
        0.0
    };
    let win_rate = (wins as f64) / n_f;
    let loss_rate = (losses as f64) / n_f;
    let tie_rate = ((n - wins - losses) as f64) / n_f;
    let severe_regression_rate = (sev_regs as f64) / n_f;

    let n_u64 = n as u64;
    let eval_resample = |r: usize| -> f64 {
        let mut s = seed ^ ((r as u64).wrapping_add(1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let mut acc = 0.0_f64;
        for _ in 0..n {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let idx = (z % n_u64) as usize;
            acc += diffs[idx];
        }
        acc / n_f
    };

    let mut boot_means: Vec<f64> = if b_cnt >= 256 {
        (0..b_cnt).into_par_iter().map(eval_resample).collect()
    } else {
        (0..b_cnt).map(eval_resample).collect()
    };

    let le_cnt = boot_means.iter().filter(|&&m| m <= ml + 1e-15).count();
    let p_value_greater = ((le_cnt + 1) as f64) / ((b_cnt + 1) as f64);

    boot_means.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let lo_idx = (((a * 0.5) * ((b_cnt - 1) as f64)).floor() as usize).min(b_cnt - 1);
    let hi_idx = (((1.0 - a * 0.5) * ((b_cnt - 1) as f64)).ceil() as usize).min(b_cnt - 1);
    let ci_low = boot_means[lo_idx];
    let ci_high = boot_means[hi_idx];

    let verdict = if severe_regression_rate > max_reg + 1e-12 || ci_high < 0.0 {
        "ROLLBACK"
    } else if ci_low > ml && mean_lift > ml {
        "PROMOTE"
    } else {
        "HOLD"
    };

    PairedBootstrapPromotionResult {
        mean_lift,
        std_lift,
        cohens_d,
        ci_low,
        ci_high,
        p_value_greater,
        win_rate,
        tie_rate,
        loss_rate,
        severe_regression_rate,
        verdict: verdict.to_string(),
        num_samples: n,
        num_resamples: b_cnt,
    }
}

/// Output of batched offline-to-online preference optimization (DPO / SimPO / ORPO / IPO).
#[derive(Debug, Clone, PartialEq)]
pub struct PreferenceLossResult {
    pub losses: Vec<f64>,
    pub chosen_rewards: Vec<f64>,
    pub rejected_rewards: Vec<f64>,
    pub margins: Vec<f64>,
    pub grad_chosen: Vec<f64>,
    pub grad_rejected: Vec<f64>,
    pub mean_loss: f64,
    pub mean_margin: f64,
    pub accuracy: f64,
    pub mean_chosen_reward: f64,
    pub mean_rejected_reward: f64,
    pub method: String,
    pub num_pairs: usize,
}

#[inline]
fn stable_softplus(x: f64) -> f64 {
    if x > 0.0 {
        x + (-x).exp().ln_1p()
    } else {
        x.exp().ln_1p()
    }
}

#[inline]
fn stable_sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let ex = x.exp();
        ex / (1.0 + ex)
    }
}

/// Compute exact batched preference alignment losses, implicit reward margins,
/// accuracy, and analytical gradients w.r.t. chosen/rejected sum log-probabilities
/// for DPO (with optional cDPO label smoothing), reference-free SimPO, ORPO, and IPO.
#[allow(clippy::too_many_arguments)]
pub fn compute_preference_losses_internal(
    chosen_logps: &[f64],
    rejected_logps: &[f64],
    ref_chosen_logps: &[f64],
    ref_rejected_logps: &[f64],
    chosen_lengths: &[f64],
    rejected_lengths: &[f64],
    method: &str,
    beta: f64,
    gamma: f64,
    label_smoothing: f64,
) -> PreferenceLossResult {
    let n = chosen_logps.len().min(rejected_logps.len());
    let mode = match method.trim().to_ascii_lowercase().as_str() {
        "simpo" => "simpo",
        "orpo" => "orpo",
        "ipo" => "ipo",
        _ => "dpo",
    };

    if n == 0 {
        return PreferenceLossResult {
            losses: vec![],
            chosen_rewards: vec![],
            rejected_rewards: vec![],
            margins: vec![],
            grad_chosen: vec![],
            grad_rejected: vec![],
            mean_loss: 0.0,
            mean_margin: 0.0,
            accuracy: 0.0,
            mean_chosen_reward: 0.0,
            mean_rejected_reward: 0.0,
            method: mode.to_string(),
            num_pairs: 0,
        };
    }

    let b = sanitize_f64(beta).max(1e-6);
    let g_margin = sanitize_f64(gamma).max(0.0);
    let eps = sanitize_f64(label_smoothing).clamp(0.0, 0.499999);
    let has_ref_c = ref_chosen_logps.len() >= n;
    let has_ref_r = ref_rejected_logps.len() >= n;
    let has_len_c = chosen_lengths.len() >= n;
    let has_len_r = rejected_lengths.len() >= n;

    let eval_pair = |i: usize| -> (f64, f64, f64, f64, f64, f64, f64) {
        let c_lp = sanitize_f64(chosen_logps[i]);
        let r_lp = sanitize_f64(rejected_logps[i]);
        let ref_c = if has_ref_c {
            sanitize_f64(ref_chosen_logps[i])
        } else {
            0.0
        };
        let ref_r = if has_ref_r {
            sanitize_f64(ref_rejected_logps[i])
        } else {
            0.0
        };
        let len_c = if has_len_c {
            sanitize_f64(chosen_lengths[i]).max(1.0)
        } else {
            1.0
        };
        let len_r = if has_len_r {
            sanitize_f64(rejected_lengths[i]).max(1.0)
        } else {
            1.0
        };

        match mode {
            "simpo" => {
                let rw = b * (c_lp / len_c);
                let rl = b * (r_lp / len_r);
                let h = (rw - rl) - g_margin;
                let loss = (1.0 - eps) * stable_softplus(-h) + eps * stable_softplus(h);
                let g_h = eps - stable_sigmoid(-h);
                let gc = (b / len_c) * g_h;
                let gr = -(b / len_r) * g_h;
                let acc = if rw > rl { 1.0 } else { 0.0 };
                (loss, rw, rl, h, gc, gr, acc)
            }
            "orpo" => {
                let avg_c = (c_lp / len_c).min(-1e-7);
                let avg_r = (r_lp / len_r).min(-1e-7);
                let one_minus_ec = (1.0 - avg_c.exp()).max(1e-12);
                let one_minus_er = (1.0 - avg_r.exp()).max(1e-12);
                let rw = avg_c - one_minus_ec.ln();
                let rl = avg_r - one_minus_er.ln();
                let h = rw - rl;
                let loss = (-avg_c) + b * stable_softplus(-h);
                let sig_neg_h = stable_sigmoid(-h);
                let gc = (-1.0 - b * sig_neg_h / one_minus_ec) / len_c;
                let gr = (b * sig_neg_h / one_minus_er) / len_r;
                let acc = if rw > rl { 1.0 } else { 0.0 };
                (loss, rw, rl, h, gc, gr, acc)
            }
            "ipo" => {
                let rw = c_lp - ref_c;
                let rl = r_lp - ref_r;
                let delta = rw - rl;
                let target = 0.5 / b;
                let diff = delta - target;
                let loss = diff * diff;
                let gc = 2.0 * diff;
                let gr = -2.0 * diff;
                let acc = if rw > rl { 1.0 } else { 0.0 };
                (loss, b * rw, b * rl, b * delta, gc, gr, acc)
            }
            _ => {
                // DPO / cDPO
                let rw = b * (c_lp - ref_c);
                let rl = b * (r_lp - ref_r);
                let h = rw - rl;
                let loss = (1.0 - eps) * stable_softplus(-h) + eps * stable_softplus(h);
                let g_h = eps - stable_sigmoid(-h);
                let gc = b * g_h;
                let gr = -b * g_h;
                let acc = if rw > rl { 1.0 } else { 0.0 };
                (loss, rw, rl, h, gc, gr, acc)
            }
        }
    };

    let rows: Vec<(f64, f64, f64, f64, f64, f64, f64)> = if n >= 2048 {
        (0..n).into_par_iter().map(eval_pair).collect()
    } else {
        (0..n).map(eval_pair).collect()
    };

    let mut losses = Vec::with_capacity(n);
    let mut chosen_rewards = Vec::with_capacity(n);
    let mut rejected_rewards = Vec::with_capacity(n);
    let mut margins = Vec::with_capacity(n);
    let mut grad_chosen = Vec::with_capacity(n);
    let mut grad_rejected = Vec::with_capacity(n);

    let mut sum_loss = 0.0_f64;
    let mut sum_margin = 0.0_f64;
    let mut sum_acc = 0.0_f64;
    let mut sum_rw = 0.0_f64;
    let mut sum_rl = 0.0_f64;

    for (loss, rw, rl, h, gc, gr, acc) in rows {
        losses.push(loss);
        chosen_rewards.push(rw);
        rejected_rewards.push(rl);
        margins.push(h);
        grad_chosen.push(gc);
        grad_rejected.push(gr);
        sum_loss += loss;
        sum_margin += h;
        sum_acc += acc;
        sum_rw += rw;
        sum_rl += rl;
    }

    let nf = n as f64;
    PreferenceLossResult {
        losses,
        chosen_rewards,
        rejected_rewards,
        margins,
        grad_chosen,
        grad_rejected,
        mean_loss: sum_loss / nf,
        mean_margin: sum_margin / nf,
        accuracy: sum_acc / nf,
        mean_chosen_reward: sum_rw / nf,
        mean_rejected_reward: sum_rl / nf,
        method: mode.to_string(),
        num_pairs: n,
    }
}

/// Output of reliability-weighted Verifier Ensemble Meta-Judge aggregation.
#[derive(Debug, Clone, PartialEq)]
pub struct VerifierEnsembleResult {
    pub consensus_scores: Vec<f64>,
    pub disagreement_stds: Vec<f64>,
    pub sample_agreements: Vec<f64>,
    pub abstain_mask: Vec<bool>,
    pub effective_judge_weights: Vec<f64>,
    pub judge_disagreement_mse: Vec<f64>,
    pub mean_consensus_score: f64,
    pub mean_agreement: f64,
    pub abstention_rate: f64,
    pub pass_rate: f64,
    pub effective_num_judges: f64,
    pub num_samples: usize,
    pub num_judges: usize,
}

/// Compute reliability-weighted multi-judge consensus scores, empirical median-anchored
/// outlier/adversarial judge suppression, pairwise agreement, and selective abstention.
pub fn compute_verifier_ensemble_scores_internal(
    judge_scores: &[f64],
    judge_reliabilities: &[f64],
    num_samples: usize,
    num_judges: usize,
    abstention_std_threshold: f64,
    auto_calibrate: bool,
    pass_threshold: f64,
) -> VerifierEnsembleResult {
    if num_samples == 0 || num_judges == 0 || judge_scores.len() < num_samples * num_judges {
        return VerifierEnsembleResult {
            consensus_scores: vec![],
            disagreement_stds: vec![],
            sample_agreements: vec![],
            abstain_mask: vec![],
            effective_judge_weights: vec![],
            judge_disagreement_mse: vec![],
            mean_consensus_score: 0.0,
            mean_agreement: 0.0,
            abstention_rate: 0.0,
            pass_rate: 0.0,
            effective_num_judges: 0.0,
            num_samples: 0,
            num_judges: 0,
        };
    }

    let n = num_samples;
    let j = num_judges;
    let abs_thresh = sanitize_f64(abstention_std_threshold).max(0.0);
    let pass_thresh = sanitize_f64(pass_threshold).clamp(0.0, 1.0);

    // Sanitize scores into [0, 1]
    let mut scores = vec![0.0_f64; n * j];
    for idx in 0..(n * j) {
        scores[idx] = sanitize_f64(judge_scores[idx]).clamp(0.0, 1.0);
    }

    // Prior weights
    let mut prior = vec![0.0_f64; j];
    let mut prior_sum = 0.0_f64;
    if judge_reliabilities.len() >= j {
        for k in 0..j {
            let w = sanitize_f64(judge_reliabilities[k]).max(0.0);
            prior[k] = w;
            prior_sum += w;
        }
    }
    if prior_sum <= 1e-18 {
        let u = 1.0 / (j as f64);
        prior.fill(u);
    } else {
        for w in &mut prior {
            *w /= prior_sum;
        }
    }

    // Per-sample median & judge disagreement MSE
    let mut medians = vec![0.0_f64; n];
    let mut buf = Vec::with_capacity(j);
    for i in 0..n {
        buf.clear();
        buf.extend_from_slice(&scores[i * j..(i + 1) * j]);
        buf.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        medians[i] = if j % 2 == 1 {
            buf[j / 2]
        } else {
            0.5 * (buf[j / 2 - 1] + buf[j / 2])
        };
    }

    let mut judge_mse = vec![0.0_f64; j];
    for i in 0..n {
        let med = medians[i];
        let row = &scores[i * j..(i + 1) * j];
        for k in 0..j {
            let d = row[k] - med;
            judge_mse[k] += d * d;
        }
    }
    let nf = n as f64;
    for mse in &mut judge_mse {
        *mse /= nf;
    }

    // Effective weights: median-anchored inverse-MSE calibration when auto_calibrate && j >= 3
    let mut weights = prior.clone();
    if auto_calibrate && j >= 3 {
        let mut w_sum = 0.0_f64;
        for k in 0..j {
            let rel = 1.0 / (judge_mse[k] + 0.02);
            weights[k] = prior[k] * rel;
            w_sum += weights[k];
        }
        if w_sum > 1e-18 {
            for w in &mut weights {
                *w /= w_sum;
            }
        }
    }

    let pair_denom = if j > 1 {
        ((j * (j - 1)) as f64) * 0.5
    } else {
        1.0
    };

    let eval_sample = |i: usize| -> (f64, f64, f64, bool) {
        let row = &scores[i * j..(i + 1) * j];
        let mut mean = 0.0_f64;
        for k in 0..j {
            mean += weights[k] * row[k];
        }
        let mut var = 0.0_f64;
        for k in 0..j {
            let d = row[k] - mean;
            var += weights[k] * d * d;
        }
        let std = var.max(0.0).sqrt();
        let agreement = if j <= 1 {
            1.0
        } else {
            let mut diff_sum = 0.0_f64;
            for a in 0..j {
                for b in (a + 1)..j {
                    diff_sum += (row[a] - row[b]).abs();
                }
            }
            (1.0 - diff_sum / pair_denom).clamp(0.0, 1.0)
        };
        let abstain = std > abs_thresh;
        (mean, std, agreement, abstain)
    };

    let per_sample: Vec<(f64, f64, f64, bool)> = if n >= 512 {
        (0..n).into_par_iter().map(eval_sample).collect()
    } else {
        (0..n).map(eval_sample).collect()
    };

    let mut consensus_scores = Vec::with_capacity(n);
    let mut disagreement_stds = Vec::with_capacity(n);
    let mut sample_agreements = Vec::with_capacity(n);
    let mut abstain_mask = Vec::with_capacity(n);

    let mut sum_cons = 0.0_f64;
    let mut sum_agree = 0.0_f64;
    let mut abstain_cnt = 0usize;
    let mut non_abstain_cnt = 0usize;
    let mut pass_cnt = 0usize;

    for (mean, std, agree, abstain) in per_sample {
        consensus_scores.push(mean);
        disagreement_stds.push(std);
        sample_agreements.push(agree);
        abstain_mask.push(abstain);
        sum_cons += mean;
        sum_agree += agree;
        if abstain {
            abstain_cnt += 1;
        } else {
            non_abstain_cnt += 1;
            if mean >= pass_thresh {
                pass_cnt += 1;
            }
        }
    }

    let w_sq_sum: f64 = weights.iter().map(|w| w * w).sum();
    let effective_num_judges = if w_sq_sum > 1e-18 {
        1.0 / w_sq_sum
    } else {
        0.0
    };

    VerifierEnsembleResult {
        consensus_scores,
        disagreement_stds,
        sample_agreements,
        abstain_mask,
        effective_judge_weights: weights,
        judge_disagreement_mse: judge_mse,
        mean_consensus_score: sum_cons / nf,
        mean_agreement: sum_agree / nf,
        abstention_rate: (abstain_cnt as f64) / nf,
        pass_rate: if non_abstain_cnt > 0 {
            (pass_cnt as f64) / (non_abstain_cnt as f64)
        } else {
            0.0
        },
        effective_num_judges,
        num_samples: n,
        num_judges: j,
    }
}

/// Output of Process Reward Model (PRM) multi-step beam aggregation & early-pruning analysis.
#[derive(Debug, Clone, PartialEq)]
pub struct PrmBeamResult {
    pub trajectory_scores: Vec<f64>,
    pub min_step_scores: Vec<f64>,
    pub product_scores: Vec<f64>,
    pub geomean_scores: Vec<f64>,
    pub pruned_at_step: Vec<i64>,
    pub active_steps: Vec<usize>,
    pub executed_steps: Vec<usize>,
    pub best_trajectory_index: usize,
    pub best_trajectory_score: f64,
    pub mean_trajectory_score: f64,
    pub pruned_fraction: f64,
    pub compute_savings_fraction: f64,
    pub total_active_steps: usize,
    pub total_executed_steps: usize,
    pub aggregation: String,
    pub num_trajectories: usize,
    pub max_steps: usize,
}

/// Compute multi-step PRM trajectory aggregations (product, min-step, geometric-mean,
/// last-step, discounted) and simulate online early beam pruning to quantify compute savings.
pub fn compute_prm_beam_scores_internal(
    step_scores: &[f64],
    step_mask: &[f64],
    num_trajectories: usize,
    max_steps: usize,
    aggregation: &str,
    gamma: f64,
    prune_threshold: f64,
) -> PrmBeamResult {
    let agg = match aggregation.trim().to_ascii_lowercase().as_str() {
        "min" => "min",
        "geomean" => "geomean",
        "last" => "last",
        "discounted" => "discounted",
        _ => "product",
    };

    if num_trajectories == 0 || max_steps == 0 || step_scores.len() < num_trajectories * max_steps {
        return PrmBeamResult {
            trajectory_scores: vec![],
            min_step_scores: vec![],
            product_scores: vec![],
            geomean_scores: vec![],
            pruned_at_step: vec![],
            active_steps: vec![],
            executed_steps: vec![],
            best_trajectory_index: 0,
            best_trajectory_score: 0.0,
            mean_trajectory_score: 0.0,
            pruned_fraction: 0.0,
            compute_savings_fraction: 0.0,
            total_active_steps: 0,
            total_executed_steps: 0,
            aggregation: agg.to_string(),
            num_trajectories: 0,
            max_steps: 0,
        };
    }

    let n = num_trajectories;
    let s = max_steps;
    let g = sanitize_f64(gamma).clamp(0.0, 1.0);
    let p_thresh = sanitize_f64(prune_threshold).clamp(0.0, 1.0);
    let has_mask = step_mask.len() >= n * s;

    let eval_traj = |i: usize| -> (f64, f64, f64, f64, i64, usize, usize) {
        let row = &step_scores[i * s..(i + 1) * s];
        let mut active_vals: Vec<f64> = Vec::with_capacity(s);
        for t in 0..s {
            let active = if has_mask {
                sanitize_f64(step_mask[i * s + t]) > 0.0
            } else {
                true
            };
            if active {
                active_vals.push(sanitize_f64(row[t]).clamp(0.0, 1.0));
            }
        }
        let k = active_vals.len();
        if k == 0 {
            return (0.0, 0.0, 0.0, 0.0, -1, 0, 0);
        }

        let mut min_s = f64::INFINITY;
        let mut prod_s = 1.0_f64;
        let mut log_sum = 0.0_f64;
        let mut disc_num = 0.0_f64;
        let mut disc_den = 0.0_f64;
        let mut g_pow = 1.0_f64;
        let mut pruned_step: i64 = -1;
        let mut exec_steps = k;

        for (step_idx, &p) in active_vals.iter().enumerate() {
            if p < min_s {
                min_s = p;
            }
            prod_s *= p;
            log_sum += p.max(1e-12).ln();
            disc_num += g_pow * p;
            disc_den += g_pow;
            g_pow *= g;

            if pruned_step < 0 && step_idx + 1 < k {
                let running = match agg {
                    "min" => min_s,
                    "geomean" => (log_sum / ((step_idx + 1) as f64)).exp(),
                    "last" => p,
                    "discounted" => disc_num / disc_den.max(1e-12),
                    _ => prod_s,
                };
                if running < p_thresh {
                    pruned_step = step_idx as i64;
                    exec_steps = step_idx + 1;
                }
            }
        }

        let geomean_s = if min_s <= 0.0 {
            0.0
        } else {
            (log_sum / (k as f64)).exp()
        };
        let last_s = active_vals[k - 1];
        let disc_s = disc_num / disc_den.max(1e-12);
        let traj_s = match agg {
            "min" => min_s,
            "geomean" => geomean_s,
            "last" => last_s,
            "discounted" => disc_s,
            _ => prod_s,
        };
        (traj_s, min_s, prod_s, geomean_s, pruned_step, k, exec_steps)
    };

    let rows: Vec<(f64, f64, f64, f64, i64, usize, usize)> = if n >= 512 {
        (0..n).into_par_iter().map(eval_traj).collect()
    } else {
        (0..n).map(eval_traj).collect()
    };

    let mut trajectory_scores = Vec::with_capacity(n);
    let mut min_step_scores = Vec::with_capacity(n);
    let mut product_scores = Vec::with_capacity(n);
    let mut geomean_scores = Vec::with_capacity(n);
    let mut pruned_at_step = Vec::with_capacity(n);
    let mut active_steps = Vec::with_capacity(n);
    let mut executed_steps = Vec::with_capacity(n);

    let mut best_idx = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut sum_score = 0.0_f64;
    let mut pruned_cnt = 0usize;
    let mut total_act = 0usize;
    let mut total_exec = 0usize;

    for (idx, (ts, ms, ps, gs, pr, act, ex)) in rows.into_iter().enumerate() {
        if ts > best_score {
            best_score = ts;
            best_idx = idx;
        }
        sum_score += ts;
        if pr >= 0 {
            pruned_cnt += 1;
        }
        total_act += act;
        total_exec += ex;
        trajectory_scores.push(ts);
        min_step_scores.push(ms);
        product_scores.push(ps);
        geomean_scores.push(gs);
        pruned_at_step.push(pr);
        active_steps.push(act);
        executed_steps.push(ex);
    }

    let compute_savings_fraction = if total_act > 0 {
        ((total_act.saturating_sub(total_exec)) as f64) / (total_act as f64)
    } else {
        0.0
    };

    PrmBeamResult {
        trajectory_scores,
        min_step_scores,
        product_scores,
        geomean_scores,
        pruned_at_step,
        active_steps,
        executed_steps,
        best_trajectory_index: best_idx,
        best_trajectory_score: if best_score.is_finite() {
            best_score
        } else {
            0.0
        },
        mean_trajectory_score: sum_score / (n as f64),
        pruned_fraction: (pruned_cnt as f64) / (n as f64),
        compute_savings_fraction,
        total_active_steps: total_act,
        total_executed_steps: total_exec,
        aggregation: agg.to_string(),
        num_trajectories: n,
        max_steps: s,
    }
}

/// Output of FP8/MXFP4 rollout-vs-BF16 trainer log-probability mismatch calibration & TIS diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct RolloutMismatchResult {
    pub tis_weights: Vec<f64>,
    pub seq_mean_abs_gaps: Vec<f64>,
    pub mean_abs_logp_gap: f64,
    pub p95_abs_logp_gap: f64,
    pub max_abs_logp_gap: f64,
    pub tis_clipped_fraction: f64,
    pub mean_tis_weight: f64,
    pub tis_ess_ratio: f64,
    pub kl_forward_k3: f64,
    pub kl_reverse_k3: f64,
    pub kl_asymmetry: f64,
    pub verdict: String,
    pub active_tokens: usize,
    pub batch_size: usize,
    pub seq_len: usize,
}

/// Audit inference-vs-trainer log-probability mismatch (e.g., FP8/MXFP4 vLLM rollouts vs. BF16 FSDP
/// trainer), compute Truncated Importance Sampling (TIS) weights, clipped Kish ESS, and precision verdict.
#[allow(clippy::too_many_arguments)]
pub fn compute_rollout_mismatch_calibration_internal(
    trainer_logps: &[f64],
    rollout_logps: &[f64],
    mask: &[f64],
    batch_size: usize,
    seq_len: usize,
    tis_cap: f64,
    warn_p95_gap: f64,
    critical_p95_gap: f64,
    min_tis_ess_ratio: f64,
) -> RolloutMismatchResult {
    let total = batch_size * seq_len;
    if batch_size == 0
        || seq_len == 0
        || trainer_logps.len() < total
        || rollout_logps.len() < total
    {
        return RolloutMismatchResult {
            tis_weights: vec![],
            seq_mean_abs_gaps: vec![],
            mean_abs_logp_gap: 0.0,
            p95_abs_logp_gap: 0.0,
            max_abs_logp_gap: 0.0,
            tis_clipped_fraction: 0.0,
            mean_tis_weight: 1.0,
            tis_ess_ratio: 1.0,
            kl_forward_k3: 0.0,
            kl_reverse_k3: 0.0,
            kl_asymmetry: 0.0,
            verdict: "ALIGNED".to_string(),
            active_tokens: 0,
            batch_size: 0,
            seq_len: 0,
        };
    }

    let cap = sanitize_f64(tis_cap).max(1.0);
    let warn_g = sanitize_f64(warn_p95_gap).max(0.0);
    let crit_g = sanitize_f64(critical_p95_gap).max(warn_g);
    let min_ess = sanitize_f64(min_tis_ess_ratio).clamp(0.0, 1.0);
    let has_mask = mask.len() >= total;

    let eval_seq = |b: usize| -> (Vec<f64>, Vec<f64>, f64, f64, f64, f64, f64, f64, usize, usize) {
        let base = b * seq_len;
        let mut tis_row = vec![0.0_f64; seq_len];
        let mut gaps = Vec::with_capacity(seq_len);
        let mut abs_sum = 0.0_f64;
        let mut max_gap = 0.0_f64;
        let mut w_sum = 0.0_f64;
        let mut w_sq_sum = 0.0_f64;
        let mut kl_fwd_sum = 0.0_f64;
        let mut kl_rev_sum = 0.0_f64;
        let mut clipped_cnt = 0usize;
        let mut active_cnt = 0usize;

        for t in 0..seq_len {
            let idx = base + t;
            let is_active = if has_mask {
                sanitize_f64(mask[idx]) > 0.0
            } else {
                true
            };
            if !is_active {
                continue;
            }
            let d_raw = sanitize_f64(trainer_logps[idx]) - sanitize_f64(rollout_logps[idx]);
            let d = d_raw.clamp(-20.0, 20.0);
            let ad = d.abs();
            let raw_w = d.exp();
            let tw = raw_w.min(cap);
            tis_row[t] = tw;
            gaps.push(ad);
            abs_sum += ad;
            if ad > max_gap {
                max_gap = ad;
            }
            if raw_w > cap {
                clipped_cnt += 1;
            }
            w_sum += tw;
            w_sq_sum += tw * tw;
            kl_fwd_sum += (-d).exp() - 1.0 + d;
            kl_rev_sum += raw_w - 1.0 - d;
            active_cnt += 1;
        }
        (
            tis_row,
            gaps,
            abs_sum,
            max_gap,
            w_sum,
            w_sq_sum,
            kl_fwd_sum,
            kl_rev_sum,
            clipped_cnt,
            active_cnt,
        )
    };

    let seq_res: Vec<_> = if batch_size >= 64 && total >= 8192 {
        (0..batch_size).into_par_iter().map(eval_seq).collect()
    } else {
        (0..batch_size).map(eval_seq).collect()
    };

    let mut tis_weights = Vec::with_capacity(total);
    let mut seq_mean_abs_gaps = Vec::with_capacity(batch_size);
    let mut all_gaps = Vec::with_capacity(total);

    let mut total_abs = 0.0_f64;
    let mut max_gap = 0.0_f64;
    let mut total_w = 0.0_f64;
    let mut total_w_sq = 0.0_f64;
    let mut total_kl_fwd = 0.0_f64;
    let mut total_kl_rev = 0.0_f64;
    let mut total_clipped = 0usize;
    let mut total_active = 0usize;

    for (tis_row, gaps, abs_s, mg, ws, wsq, kf, kr, cc, ac) in seq_res {
        tis_weights.extend_from_slice(&tis_row);
        seq_mean_abs_gaps.push(if ac > 0 { abs_s / (ac as f64) } else { 0.0 });
        all_gaps.extend_from_slice(&gaps);
        total_abs += abs_s;
        if mg > max_gap {
            max_gap = mg;
        }
        total_w += ws;
        total_w_sq += wsq;
        total_kl_fwd += kf;
        total_kl_rev += kr;
        total_clipped += cc;
        total_active += ac;
    }

    if total_active == 0 {
        return RolloutMismatchResult {
            tis_weights,
            seq_mean_abs_gaps,
            mean_abs_logp_gap: 0.0,
            p95_abs_logp_gap: 0.0,
            max_abs_logp_gap: 0.0,
            tis_clipped_fraction: 0.0,
            mean_tis_weight: 1.0,
            tis_ess_ratio: 1.0,
            kl_forward_k3: 0.0,
            kl_reverse_k3: 0.0,
            kl_asymmetry: 0.0,
            verdict: "ALIGNED".to_string(),
            active_tokens: 0,
            batch_size,
            seq_len,
        };
    }

    all_gaps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_idx = (((total_active - 1) as f64) * 0.95 + 0.5).floor() as usize;
    let p95_abs_logp_gap = all_gaps[p95_idx.min(total_active - 1)];

    let af = total_active as f64;
    let mean_abs_logp_gap = total_abs / af;
    let tis_clipped_fraction = (total_clipped as f64) / af;
    let mean_tis_weight = total_w / af;
    let tis_ess_ratio = if total_w_sq > 1e-18 {
        ((total_w * total_w) / (af * total_w_sq)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let kl_forward_k3 = (total_kl_fwd / af).max(0.0);
    let kl_reverse_k3 = (total_kl_rev / af).max(0.0);
    let kl_asymmetry = (kl_forward_k3 - kl_reverse_k3).abs();

    let verdict = if p95_abs_logp_gap > crit_g || tis_ess_ratio < min_ess {
        "FALLBACK_BF16_ROLLOUT"
    } else if p95_abs_logp_gap > warn_g || tis_clipped_fraction > 0.10 {
        "MISMATCH_WARN"
    } else {
        "ALIGNED"
    };

    RolloutMismatchResult {
        tis_weights,
        seq_mean_abs_gaps,
        mean_abs_logp_gap,
        p95_abs_logp_gap,
        max_abs_logp_gap: max_gap,
        tis_clipped_fraction,
        mean_tis_weight,
        tis_ess_ratio,
        kl_forward_k3,
        kl_reverse_k3,
        kl_asymmetry,
        verdict: verdict.to_string(),
        active_tokens: total_active,
        batch_size,
        seq_len,
    }
}

/// Output of disaggregated async RL policy-lag staleness decay & staleness-aware weighting.
#[derive(Debug, Clone, PartialEq)]
pub struct AsyncStalenessResult {
    pub staleness_weights: Vec<f64>,
    pub weighted_advantages: Vec<f64>,
    pub dropped_mask: Vec<bool>,
    pub retained_count: usize,
    pub dropped_count: usize,
    pub retained_fraction: f64,
    pub mean_weight: f64,
    pub mean_retained_weight: f64,
    pub mean_retained_lag: f64,
    pub max_observed_lag: f64,
    pub staleness_ess_ratio: f64,
    pub verdict: String,
    pub num_samples: usize,
}

/// Compute exponential policy-lag + sequence-KL staleness decay weights, hard-drop samples
/// exceeding ``max_lag``, scale advantages, compute Kish ESS, and return ``FRESH`` /
/// ``STALE_WARN`` / ``SYNC_REQUIRED`` verdict.
#[allow(clippy::too_many_arguments)]
pub fn compute_async_staleness_weights_internal(
    policy_lags: &[f64],
    raw_advantages: &[f64],
    seq_kls: &[f64],
    half_life: f64,
    max_lag: f64,
    kl_decay: f64,
    min_weight: f64,
) -> AsyncStalenessResult {
    let n = policy_lags.len().min(raw_advantages.len());
    if n == 0 {
        return AsyncStalenessResult {
            staleness_weights: vec![],
            weighted_advantages: vec![],
            dropped_mask: vec![],
            retained_count: 0,
            dropped_count: 0,
            retained_fraction: 1.0,
            mean_weight: 1.0,
            mean_retained_weight: 1.0,
            mean_retained_lag: 0.0,
            max_observed_lag: 0.0,
            staleness_ess_ratio: 1.0,
            verdict: "FRESH".to_string(),
            num_samples: 0,
        };
    }

    let hl = sanitize_f64(half_life).max(1e-6);
    let max_l = sanitize_f64(max_lag).max(0.0);
    let kl_d = sanitize_f64(kl_decay).max(0.0);
    let min_w = sanitize_f64(min_weight).clamp(0.0, 1.0);
    let has_kl = seq_kls.len() >= n;

    let eval_item = |i: usize| -> (f64, f64, bool, f64) {
        let lag = sanitize_f64(policy_lags[i]).max(0.0);
        let adv = sanitize_f64(raw_advantages[i]);
        let kl = if has_kl {
            sanitize_f64(seq_kls[i]).max(0.0)
        } else {
            0.0
        };
        if lag > max_l + 1e-12 {
            (0.0, 0.0, true, lag)
        } else {
            let lag_w = (-std::f64::consts::LN_2 * lag / hl).clamp(-40.0, 0.0).exp();
            let kl_w = (-kl_d * kl).clamp(-40.0, 0.0).exp();
            let w = (lag_w * kl_w).clamp(min_w, 1.0);
            (w, w * adv, false, lag)
        }
    };

    let rows: Vec<(f64, f64, bool, f64)> = if n >= 2048 {
        (0..n).into_par_iter().map(eval_item).collect()
    } else {
        (0..n).map(eval_item).collect()
    };

    let mut staleness_weights = Vec::with_capacity(n);
    let mut weighted_advantages = Vec::with_capacity(n);
    let mut dropped_mask = Vec::with_capacity(n);

    let mut retained_cnt = 0usize;
    let mut sum_w = 0.0_f64;
    let mut sum_w_sq = 0.0_f64;
    let mut sum_ret_lag = 0.0_f64;
    let mut max_obs_lag = 0.0_f64;

    for (w, w_adv, dropped, lag) in rows {
        staleness_weights.push(w);
        weighted_advantages.push(w_adv);
        dropped_mask.push(dropped);
        if lag > max_obs_lag {
            max_obs_lag = lag;
        }
        if !dropped {
            retained_cnt += 1;
            sum_w += w;
            sum_w_sq += w * w;
            sum_ret_lag += lag;
        }
    }

    let nf = n as f64;
    let dropped_cnt = n - retained_cnt;
    let retained_fraction = (retained_cnt as f64) / nf;
    let mean_weight = sum_w / nf;
    let (mean_retained_weight, mean_retained_lag, staleness_ess_ratio) = if retained_cnt > 0 {
        let rf = retained_cnt as f64;
        let ess = if sum_w_sq > 1e-18 {
            ((sum_w * sum_w) / (rf * sum_w_sq)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (sum_w / rf, sum_ret_lag / rf, ess)
    } else {
        (0.0, 0.0, 0.0)
    };

    let verdict = if retained_fraction < 0.50
        || staleness_ess_ratio < 0.40
        || mean_retained_weight < 0.25
    {
        "SYNC_REQUIRED"
    } else if retained_fraction < 0.85
        || mean_retained_weight < 0.65
        || staleness_ess_ratio < 0.75
    {
        "STALE_WARN"
    } else {
        "FRESH"
    };

    AsyncStalenessResult {
        staleness_weights,
        weighted_advantages,
        dropped_mask,
        retained_count: retained_cnt,
        dropped_count: dropped_cnt,
        retained_fraction,
        mean_weight,
        mean_retained_weight,
        mean_retained_lag,
        max_observed_lag: max_obs_lag,
        staleness_ess_ratio,
        verdict: verdict.to_string(),
        num_samples: n,
    }
}

/// Output of Mixture-of-Experts (MoE) router load-balancing aux loss & collapse guard.
#[derive(Debug, Clone, PartialEq)]
pub struct MoeRouterHealthResult {
    pub expert_load_fractions: Vec<f64>,
    pub expert_mean_probs: Vec<f64>,
    pub aux_loss_raw: f64,
    pub aux_loss_weighted: f64,
    pub normalized_load_entropy: f64,
    pub load_gini: f64,
    pub max_to_mean_load_ratio: f64,
    pub effective_experts: f64,
    pub dead_expert_indices: Vec<usize>,
    pub dead_expert_fraction: f64,
    pub verdict: String,
    pub active_tokens: usize,
    pub num_experts: usize,
    pub top_k: usize,
}

/// Compute Switch-Transformer / DeepSeek MoE load-balancing auxiliary loss
/// ``E * sum_e f_e * P_e``, normalized load entropy, exact Gini inequality,
/// dead-expert detection, and ``BALANCED`` / ``IMBALANCED_WARN`` / ``EXPERT_COLLAPSE`` guard.
#[allow(clippy::too_many_arguments)]
pub fn compute_moe_router_health_internal(
    router_probs: &[f64],
    mask: &[f64],
    num_tokens: usize,
    num_experts: usize,
    top_k: usize,
    aux_loss_coef: f64,
    collapse_gini_threshold: f64,
    dead_expert_ratio: f64,
) -> MoeRouterHealthResult {
    if num_tokens == 0 || num_experts == 0 || router_probs.len() < num_tokens * num_experts {
        return MoeRouterHealthResult {
            expert_load_fractions: vec![],
            expert_mean_probs: vec![],
            aux_loss_raw: 0.0,
            aux_loss_weighted: 0.0,
            normalized_load_entropy: 1.0,
            load_gini: 0.0,
            max_to_mean_load_ratio: 1.0,
            effective_experts: 0.0,
            dead_expert_indices: vec![],
            dead_expert_fraction: 0.0,
            verdict: "BALANCED".to_string(),
            active_tokens: 0,
            num_experts: 0,
            top_k: 0,
        };
    }

    let t_cnt = num_tokens;
    let e_cnt = num_experts;
    let k = top_k.clamp(1, e_cnt);
    let aux_c = sanitize_f64(aux_loss_coef).max(0.0);
    let gini_thresh = sanitize_f64(collapse_gini_threshold).clamp(0.0, 1.0);
    let dead_ratio = sanitize_f64(dead_expert_ratio).clamp(0.0, 1.0);
    let has_mask = mask.len() >= t_cnt;
    let inv_e = 1.0 / (e_cnt as f64);

    let fold_range = |start: usize, end: usize| -> (Vec<f64>, Vec<usize>, usize) {
        let mut p_sum = vec![0.0_f64; e_cnt];
        let mut counts = vec![0usize; e_cnt];
        let mut active = 0usize;
        let mut row_buf = vec![0.0_f64; e_cnt];
        let mut order: Vec<usize> = (0..e_cnt).collect();

        for t in start..end {
            if has_mask && sanitize_f64(mask[t]) <= 0.0 {
                continue;
            }
            let base = t * e_cnt;
            let mut r_sum = 0.0_f64;
            for e in 0..e_cnt {
                let v = sanitize_f64(router_probs[base + e]).max(0.0);
                row_buf[e] = v;
                r_sum += v;
            }
            if r_sum > 1e-12 {
                let inv_s = 1.0 / r_sum;
                for e in 0..e_cnt {
                    row_buf[e] *= inv_s;
                    p_sum[e] += row_buf[e];
                }
            } else {
                for e in 0..e_cnt {
                    row_buf[e] = inv_e;
                    p_sum[e] += inv_e;
                }
            }
            for e in 0..e_cnt {
                order[e] = e;
            }
            order.sort_by(|&a, &b| {
                row_buf[b]
                    .partial_cmp(&row_buf[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.cmp(&b))
            });
            for &exp_idx in order.iter().take(k) {
                counts[exp_idx] += 1;
            }
            active += 1;
        }
        (p_sum, counts, active)
    };

    let (prob_sums, route_counts, active_tokens) = if t_cnt >= 512 && t_cnt * e_cnt >= 4096 {
        let chunk = 256usize;
        let num_chunks = t_cnt.div_ceil(chunk);
        (0..num_chunks)
            .into_par_iter()
            .map(|c| {
                let s = c * chunk;
                let e = (s + chunk).min(t_cnt);
                fold_range(s, e)
            })
            .reduce(
                || (vec![0.0_f64; e_cnt], vec![0usize; e_cnt], 0usize),
                |mut a, b| {
                    for i in 0..e_cnt {
                        a.0[i] += b.0[i];
                        a.1[i] += b.1[i];
                    }
                    a.2 += b.2;
                    a
                },
            )
    } else {
        fold_range(0, t_cnt)
    };

    if active_tokens == 0 {
        return MoeRouterHealthResult {
            expert_load_fractions: vec![0.0; e_cnt],
            expert_mean_probs: vec![0.0; e_cnt],
            aux_loss_raw: 0.0,
            aux_loss_weighted: 0.0,
            normalized_load_entropy: 1.0,
            load_gini: 0.0,
            max_to_mean_load_ratio: 1.0,
            effective_experts: 0.0,
            dead_expert_indices: vec![],
            dead_expert_fraction: 0.0,
            verdict: "BALANCED".to_string(),
            active_tokens: 0,
            num_experts: e_cnt,
            top_k: k,
        };
    }

    let af = active_tokens as f64;
    let total_routes = (active_tokens * k) as f64;
    let ef = e_cnt as f64;

    let mut expert_mean_probs = Vec::with_capacity(e_cnt);
    let mut expert_load_fractions = Vec::with_capacity(e_cnt);
    let mut aux_dot = 0.0_f64;
    let mut f_sq_sum = 0.0_f64;
    let mut max_f = 0.0_f64;
    let mut entropy = 0.0_f64;
    let dead_thresh = dead_ratio / ef;
    let mut dead_expert_indices = Vec::new();

    for e in 0..e_cnt {
        let p_e = prob_sums[e] / af;
        let f_e = (route_counts[e] as f64) / total_routes;
        expert_mean_probs.push(p_e);
        expert_load_fractions.push(f_e);
        aux_dot += f_e * p_e;
        f_sq_sum += f_e * f_e;
        if f_e > max_f {
            max_f = f_e;
        }
        if f_e > 1e-15 {
            entropy -= f_e * f_e.ln();
        }
        if f_e < dead_thresh - 1e-15 {
            dead_expert_indices.push(e);
        }
    }

    let aux_loss_raw = ef * aux_dot;
    let aux_loss_weighted = aux_c * aux_loss_raw;
    let normalized_load_entropy = if e_cnt <= 1 {
        1.0
    } else {
        (entropy / ef.ln()).clamp(0.0, 1.0)
    };

    let mut sorted_f = expert_load_fractions.clone();
    sorted_f.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let f_sum: f64 = sorted_f.iter().sum();
    let load_gini = if f_sum > 1e-15 {
        let weighted_idx_sum: f64 = sorted_f
            .iter()
            .enumerate()
            .map(|(idx, &val)| ((idx + 1) as f64) * val)
            .sum();
        ((2.0 * weighted_idx_sum) / (ef * f_sum) - (ef + 1.0) / ef).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let max_to_mean_load_ratio = max_f * ef;
    let effective_experts = if f_sq_sum > 1e-18 {
        (1.0 / f_sq_sum).clamp(0.0, ef)
    } else {
        0.0
    };
    let dead_expert_fraction = (dead_expert_indices.len() as f64) / ef;

    let verdict = if load_gini > gini_thresh
        || dead_expert_fraction >= 0.25
        || normalized_load_entropy < 0.50
    {
        "EXPERT_COLLAPSE"
    } else if load_gini > gini_thresh * 0.5
        || !dead_expert_indices.is_empty()
        || max_to_mean_load_ratio > 1.75
    {
        "IMBALANCED_WARN"
    } else {
        "BALANCED"
    };

    MoeRouterHealthResult {
        expert_load_fractions,
        expert_mean_probs,
        aux_loss_raw,
        aux_loss_weighted,
        normalized_load_entropy,
        load_gini,
        max_to_mean_load_ratio,
        effective_experts,
        dead_expert_indices,
        dead_expert_fraction,
        verdict: verdict.to_string(),
        active_tokens,
        num_experts: e_cnt,
        top_k: k,
    }
}

/// Output of Adaptive Reasoning-Budget / Thinking-Token Efficiency Controller.
#[derive(Debug, Clone, PartialEq)]
pub struct ReasoningBudgetResult {
    pub utilizations: Vec<f64>,
    pub think_shares: Vec<f64>,
    pub efficiency_deltas: Vec<f64>,
    pub shaped_rewards: Vec<f64>,
    pub overthinking_mask: Vec<bool>,
    pub mean_thinking_tokens: f64,
    pub mean_utilization: f64,
    pub p95_utilization: f64,
    pub overthinking_fraction: f64,
    pub wasted_thinking_tokens: f64,
    pub wasted_thinking_fraction: f64,
    pub pass_rate: f64,
    pub mean_pass_thinking_tokens: f64,
    pub recommended_budget: f64,
    pub verdict: String,
    pub num_samples: usize,
}

/// Evaluate reasoning-token budget utilization, overthinking waste, efficiency-calibrated
/// reward deltas (preserving length-penalty-free outcome rubrics), and adaptive budget
/// sizing -> ``BUDGET_OPTIMAL`` / ``BUDGET_WARN`` / ``UNDER_BUDGETED`` / ``OVERTHINKING_COLLAPSE``.
#[allow(clippy::too_many_arguments)]
pub fn compute_reasoning_budget_efficiency_internal(
    thinking_tokens: &[f64],
    answer_tokens: &[f64],
    rewards: &[f64],
    target_budgets: &[f64],
    default_budget: f64,
    overthink_ratio_threshold: f64,
    efficiency_bonus_weight: f64,
    pass_threshold: f64,
) -> ReasoningBudgetResult {
    let n = thinking_tokens.len().min(rewards.len());
    let def_b = sanitize_f64(default_budget).max(1.0);
    if n == 0 {
        return ReasoningBudgetResult {
            utilizations: vec![],
            think_shares: vec![],
            efficiency_deltas: vec![],
            shaped_rewards: vec![],
            overthinking_mask: vec![],
            mean_thinking_tokens: 0.0,
            mean_utilization: 0.0,
            p95_utilization: 0.0,
            overthinking_fraction: 0.0,
            wasted_thinking_tokens: 0.0,
            wasted_thinking_fraction: 0.0,
            pass_rate: 0.0,
            mean_pass_thinking_tokens: 0.0,
            recommended_budget: def_b,
            verdict: "BUDGET_OPTIMAL".to_string(),
            num_samples: 0,
        };
    }

    let over_thresh = sanitize_f64(overthink_ratio_threshold).max(1e-3);
    let eff_w = sanitize_f64(efficiency_bonus_weight).clamp(0.0, 1.0);
    let pass_t = sanitize_f64(pass_threshold).clamp(0.0, 1.0);
    let has_ans = answer_tokens.len() >= n;
    let has_budgets = target_budgets.len() >= n;

    let eval_row = |i: usize| -> (f64, f64, f64, f64, bool, f64, f64, bool) {
        let think = sanitize_f64(thinking_tokens[i]).max(0.0);
        let ans = if has_ans {
            sanitize_f64(answer_tokens[i]).max(0.0)
        } else {
            0.0
        };
        let rew = sanitize_f64(rewards[i]);
        let budget = if has_budgets {
            sanitize_f64(target_budgets[i]).max(1.0)
        } else {
            def_b
        };
        let util = think / budget;
        let share = think / (think + ans).max(1.0);
        let passed = rew >= pass_t;
        let over = util > over_thresh;
        let eff_delta = if passed {
            eff_w * (1.0 - util).clamp(-1.0, 1.0)
        } else if over {
            -eff_w * (util - over_thresh).min(1.0)
        } else {
            0.0
        };
        let shaped = rew + eff_delta;
        let wasted = if over {
            if passed {
                (think - budget).max(0.0)
            } else {
                think
            }
        } else {
            0.0
        };
        (util, share, eff_delta, shaped, over, think, wasted, passed)
    };

    let rows: Vec<(f64, f64, f64, f64, bool, f64, f64, bool)> = if n >= 2048 {
        (0..n).into_par_iter().map(eval_row).collect()
    } else {
        (0..n).map(eval_row).collect()
    };

    let mut utilizations = Vec::with_capacity(n);
    let mut think_shares = Vec::with_capacity(n);
    let mut efficiency_deltas = Vec::with_capacity(n);
    let mut shaped_rewards = Vec::with_capacity(n);
    let mut overthinking_mask = Vec::with_capacity(n);

    let mut sum_think = 0.0_f64;
    let mut sum_util = 0.0_f64;
    let mut sum_wasted = 0.0_f64;
    let mut over_cnt = 0usize;
    let mut pass_cnt = 0usize;
    let mut sum_pass_think = 0.0_f64;

    for (util, share, eff_delta, shaped, over, think, wasted, passed) in rows {
        utilizations.push(util);
        think_shares.push(share);
        efficiency_deltas.push(eff_delta);
        shaped_rewards.push(shaped);
        overthinking_mask.push(over);
        sum_think += think;
        sum_util += util;
        sum_wasted += wasted;
        if over {
            over_cnt += 1;
        }
        if passed {
            pass_cnt += 1;
            sum_pass_think += think;
        }
    }

    let nf = n as f64;
    let mean_thinking_tokens = sum_think / nf;
    let mean_utilization = sum_util / nf;
    let mut sorted_u = utilizations.clone();
    sorted_u.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let p95_idx = (((n - 1) as f64) * 0.95 + 0.5).floor() as usize;
    let p95_utilization = sorted_u[p95_idx.min(n - 1)];

    let overthinking_fraction = (over_cnt as f64) / nf;
    let wasted_thinking_fraction = if sum_think > 1e-12 {
        (sum_wasted / sum_think).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let pass_rate = (pass_cnt as f64) / nf;
    let mean_pass_thinking_tokens = if pass_cnt > 0 {
        sum_pass_think / (pass_cnt as f64)
    } else {
        0.0
    };

    let verdict = if overthinking_fraction >= 0.40 || wasted_thinking_fraction >= 0.45 {
        "OVERTHINKING_COLLAPSE"
    } else if pass_rate < 0.30 && mean_utilization >= 0.90 {
        "UNDER_BUDGETED"
    } else if overthinking_fraction >= 0.20 || wasted_thinking_fraction >= 0.25 {
        "BUDGET_WARN"
    } else {
        "BUDGET_OPTIMAL"
    };

    let recommended_budget = if overthinking_fraction >= 0.30 || wasted_thinking_fraction >= 0.35 {
        (def_b * 0.75).max(64.0)
    } else if pass_rate < 0.30 && mean_utilization >= 0.90 {
        def_b * 1.5
    } else if pass_cnt > 0 {
        (0.70 * def_b + 0.30 * (mean_pass_thinking_tokens * 1.15).max(64.0)).max(64.0)
    } else {
        def_b
    };

    ReasoningBudgetResult {
        utilizations,
        think_shares,
        efficiency_deltas,
        shaped_rewards,
        overthinking_mask,
        mean_thinking_tokens,
        mean_utilization,
        p95_utilization,
        overthinking_fraction,
        wasted_thinking_tokens: sum_wasted,
        wasted_thinking_fraction,
        pass_rate,
        mean_pass_thinking_tokens,
        recommended_budget,
        verdict: verdict.to_string(),
        num_samples: n,
    }
}

/// Output of Speculative / Draft-Verify Rollout Acceleration Gate.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeRolloutResult {
    pub step_acceptance_rates: Vec<f64>,
    pub step_speedups: Vec<f64>,
    pub mean_acceptance_rate: f64,
    pub mean_emitted_tokens: f64,
    pub realized_speedup: f64,
    pub mean_draft_kl: f64,
    pub max_draft_kl_observed: f64,
    pub recommended_draft_k: usize,
    pub verdict: String,
    pub num_steps: usize,
}

/// Evaluate draft-verify speculative rollout acceptance rate, realized wall-clock speedup,
/// draft-target KL drift, adaptive draft horizon ``recommended_draft_k``, and fail-closed
/// ``SPEC_FAST`` / ``SPEC_DEGRADED`` / ``DISABLE_DRAFT`` routing verdict.
#[allow(clippy::too_many_arguments)]
pub fn compute_speculative_rollout_gate_internal(
    accepted_tokens: &[f64],
    proposed_tokens: &[f64],
    draft_step_ms: &[f64],
    target_verify_ms: &[f64],
    draft_kl_divs: &[f64],
    target_cost_ratio: f64,
    min_acceptance_rate: f64,
    min_speedup: f64,
    max_draft_kl: f64,
) -> SpeculativeRolloutResult {
    let n = accepted_tokens.len().min(proposed_tokens.len());
    if n == 0 {
        return SpeculativeRolloutResult {
            step_acceptance_rates: vec![],
            step_speedups: vec![],
            mean_acceptance_rate: 0.0,
            mean_emitted_tokens: 1.0,
            realized_speedup: 1.0,
            mean_draft_kl: 0.0,
            max_draft_kl_observed: 0.0,
            recommended_draft_k: 4,
            verdict: "SPEC_FAST".to_string(),
            num_steps: 0,
        };
    }

    let t_ratio = sanitize_f64(target_cost_ratio).max(1.0);
    let min_acc = sanitize_f64(min_acceptance_rate).clamp(0.0, 1.0);
    let min_spd = sanitize_f64(min_speedup).max(0.5);
    let max_kl = sanitize_f64(max_draft_kl).max(0.0);
    let has_timing = draft_step_ms.len() >= n && target_verify_ms.len() >= n;
    let has_kl = draft_kl_divs.len() >= n;

    let eval_step = |i: usize| -> (f64, f64, f64, f64, f64, f64, f64, f64) {
        let prop = sanitize_f64(proposed_tokens[i]).max(1.0);
        let acc = sanitize_f64(accepted_tokens[i]).clamp(0.0, prop);
        let alpha = acc / prop;
        let emitted = acc + 1.0;
        let (spec_cost, base_cost) = if has_timing {
            let d_ms = sanitize_f64(draft_step_ms[i]).max(0.0);
            let t_ms = sanitize_f64(target_verify_ms[i]).max(1e-6);
            ((d_ms + t_ms).max(1e-6), emitted * t_ms)
        } else {
            (prop + t_ratio, emitted * t_ratio)
        };
        let spd = base_cost / spec_cost;
        let kl = if has_kl {
            sanitize_f64(draft_kl_divs[i]).max(0.0)
        } else {
            0.0
        };
        (alpha, spd, acc, prop, emitted, spec_cost, base_cost, kl)
    };

    let rows: Vec<(f64, f64, f64, f64, f64, f64, f64, f64)> = if n >= 2048 {
        (0..n).into_par_iter().map(eval_step).collect()
    } else {
        (0..n).map(eval_step).collect()
    };

    let mut step_acceptance_rates = Vec::with_capacity(n);
    let mut step_speedups = Vec::with_capacity(n);
    let mut sum_acc = 0.0_f64;
    let mut sum_prop = 0.0_f64;
    let mut sum_emitted = 0.0_f64;
    let mut sum_spec = 0.0_f64;
    let mut sum_base = 0.0_f64;
    let mut sum_kl = 0.0_f64;
    let mut max_kl_obs = 0.0_f64;

    for (alpha, spd, acc, prop, emitted, spec_cost, base_cost, kl) in rows {
        step_acceptance_rates.push(alpha);
        step_speedups.push(spd);
        sum_acc += acc;
        sum_prop += prop;
        sum_emitted += emitted;
        sum_spec += spec_cost;
        sum_base += base_cost;
        sum_kl += kl;
        if kl > max_kl_obs {
            max_kl_obs = kl;
        }
    }

    let nf = n as f64;
    let mean_acceptance_rate = if sum_prop > 1e-12 {
        sum_acc / sum_prop
    } else {
        0.0
    };
    let mean_emitted_tokens = sum_emitted / nf;
    let realized_speedup = if sum_spec > 1e-12 {
        sum_base / sum_spec
    } else {
        1.0
    };
    let mean_draft_kl = sum_kl / nf;
    let mean_k = sum_prop / nf;

    let verdict = if mean_acceptance_rate < min_acc * 0.65
        || realized_speedup < 1.0
        || mean_draft_kl > max_kl * 2.0
    {
        "DISABLE_DRAFT"
    } else if mean_acceptance_rate < min_acc
        || realized_speedup < min_spd
        || mean_draft_kl > max_kl
    {
        "SPEC_DEGRADED"
    } else {
        "SPEC_FAST"
    };

    let recommended_draft_k = if verdict == "DISABLE_DRAFT" {
        0usize
    } else if mean_acceptance_rate >= 0.75 && realized_speedup >= min_spd {
        ((mean_k * 1.25).round() as usize).clamp(1, 16)
    } else if verdict == "SPEC_DEGRADED" {
        ((mean_k * 0.5).floor() as usize).clamp(1, 16)
    } else {
        (mean_k.round() as usize).clamp(1, 16)
    };

    SpeculativeRolloutResult {
        step_acceptance_rates,
        step_speedups,
        mean_acceptance_rate,
        mean_emitted_tokens,
        realized_speedup,
        mean_draft_kl,
        max_draft_kl_observed: max_kl_obs,
        recommended_draft_k,
        verdict: verdict.to_string(),
        num_steps: n,
    }
}

/// Output of PagedAttention KV-Cache Prefix-Sharing & Memory Pressure Rollout Scheduler.
#[derive(Debug, Clone, PartialEq)]
pub struct KvCacheScheduleResult {
    pub raw_tokens: Vec<f64>,
    pub effective_tokens: Vec<f64>,
    pub saved_tokens: Vec<f64>,
    pub raw_kv_gb: f64,
    pub effective_kv_gb: f64,
    pub prefix_saved_gb: f64,
    pub prefix_sharing_ratio: f64,
    pub raw_utilization: f64,
    pub effective_utilization: f64,
    pub unique_prefix_groups: usize,
    pub max_safe_concurrency: usize,
    pub recommended_batch_scale: f64,
    pub verdict: String,
    pub num_rollouts: usize,
}

/// Compute PagedAttention / prefix-tree KV-cache memory pressure, shared-prefix savings,
/// safe concurrency headroom, and ``KV_HEALTHY`` / ``THROTTLE_CONCURRENCY`` /
/// ``EVICT_OR_PREEMPT`` scheduling verdict.
#[allow(clippy::too_many_arguments)]
pub fn compute_kv_cache_prefix_schedule_internal(
    prompt_tokens: &[f64],
    completion_tokens: &[f64],
    prefix_group_ids: &[i64],
    kv_bytes_per_token: f64,
    kv_budget_gb: f64,
    warn_utilization: f64,
    critical_utilization: f64,
) -> KvCacheScheduleResult {
    let n = prompt_tokens.len().min(completion_tokens.len());
    if n == 0 {
        return KvCacheScheduleResult {
            raw_tokens: vec![],
            effective_tokens: vec![],
            saved_tokens: vec![],
            raw_kv_gb: 0.0,
            effective_kv_gb: 0.0,
            prefix_saved_gb: 0.0,
            prefix_sharing_ratio: 0.0,
            raw_utilization: 0.0,
            effective_utilization: 0.0,
            unique_prefix_groups: 0,
            max_safe_concurrency: 0,
            recommended_batch_scale: 1.0,
            verdict: "KV_HEALTHY".to_string(),
            num_rollouts: 0,
        };
    }

    let bytes_per_tok = sanitize_f64(kv_bytes_per_token).max(1.0);
    let budget_gb = sanitize_f64(kv_budget_gb).max(1e-3);
    let warn_u = sanitize_f64(warn_utilization).clamp(0.1, 1.0);
    let crit_u = sanitize_f64(critical_utilization).clamp(warn_u, 1.0);
    let has_groups = prefix_group_ids.len() >= n;
    let gib = 1024.0_f64 * 1024.0_f64 * 1024.0_f64;

    // Group stats: gid -> (member_count, min_prompt_tokens)
    let mut group_stats: std::collections::HashMap<i64, (usize, f64)> =
        std::collections::HashMap::with_capacity(n.min(256));
    let mut prompts = Vec::with_capacity(n);
    let mut comps = Vec::with_capacity(n);
    let mut gids = Vec::with_capacity(n);

    for i in 0..n {
        let p = sanitize_f64(prompt_tokens[i]).max(0.0);
        let c = sanitize_f64(completion_tokens[i]).max(0.0);
        let gid = if has_groups {
            prefix_group_ids[i]
        } else {
            i as i64
        };
        prompts.push(p);
        comps.push(c);
        gids.push(gid);
        group_stats
            .entry(gid)
            .and_modify(|entry| {
                entry.0 += 1;
                if p < entry.1 {
                    entry.1 = p;
                }
            })
            .or_insert((1, p));
    }

    let unique_prefix_groups = group_stats.len();
    let eval_row = |i: usize| -> (f64, f64, f64) {
        let p = prompts[i];
        let c = comps[i];
        let raw_t = p + c;
        let (cnt, min_p) = group_stats[&gids[i]];
        let saved_t = if cnt >= 2 {
            min_p * (1.0 - 1.0 / (cnt as f64))
        } else {
            0.0
        };
        let eff_t = (raw_t - saved_t).max(0.0);
        (raw_t, eff_t, saved_t)
    };

    let rows: Vec<(f64, f64, f64)> = if n >= 2048 {
        (0..n).into_par_iter().map(eval_row).collect()
    } else {
        (0..n).map(eval_row).collect()
    };

    let mut raw_tokens = Vec::with_capacity(n);
    let mut effective_tokens = Vec::with_capacity(n);
    let mut saved_tokens = Vec::with_capacity(n);
    let mut sum_raw = 0.0_f64;
    let mut sum_eff = 0.0_f64;

    for (rt, et, st) in rows {
        raw_tokens.push(rt);
        effective_tokens.push(et);
        saved_tokens.push(st);
        sum_raw += rt;
        sum_eff += et;
    }

    let raw_kv_gb = (sum_raw * bytes_per_tok) / gib;
    let effective_kv_gb = (sum_eff * bytes_per_tok) / gib;
    let prefix_saved_gb = (raw_kv_gb - effective_kv_gb).max(0.0);
    let prefix_sharing_ratio = if raw_kv_gb > 1e-12 {
        (prefix_saved_gb / raw_kv_gb).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let raw_utilization = raw_kv_gb / budget_gb;
    let effective_utilization = effective_kv_gb / budget_gb;
    let per_rollout_eff_gb = effective_kv_gb / (n as f64);
    let max_safe_concurrency = if per_rollout_eff_gb > 1e-12 {
        ((budget_gb * warn_u) / per_rollout_eff_gb)
            .floor()
            .max(1.0) as usize
    } else {
        n
    };
    let recommended_batch_scale = if effective_utilization > warn_u {
        (warn_u / effective_utilization).clamp(0.1, 1.0)
    } else {
        1.0
    };

    let verdict = if effective_utilization >= crit_u {
        "EVICT_OR_PREEMPT"
    } else if effective_utilization >= warn_u {
        "THROTTLE_CONCURRENCY"
    } else {
        "KV_HEALTHY"
    };

    KvCacheScheduleResult {
        raw_tokens,
        effective_tokens,
        saved_tokens,
        raw_kv_gb,
        effective_kv_gb,
        prefix_saved_gb,
        prefix_sharing_ratio,
        raw_utilization,
        effective_utilization,
        unique_prefix_groups,
        max_safe_concurrency,
        recommended_batch_scale,
        verdict: verdict.to_string(),
        num_rollouts: n,
    }
}

/// Output of Multi-Agent Tool-Dependency Credit Attribution & Free-Rider Guard.
#[derive(Debug, Clone, PartialEq)]
pub struct MultiAgentCreditResult {
    pub credit_shares: Vec<f64>,
    pub agent_credits: Vec<f64>,
    pub agent_advantages: Vec<f64>,
    pub upstream_influence: Vec<f64>,
    pub cost_adjusted_efficiency: Vec<f64>,
    pub credit_gini: f64,
    pub credit_entropy: f64,
    pub free_rider_indices: Vec<usize>,
    pub bottleneck_agent_index: usize,
    pub verdict: String,
    pub num_agents: usize,
}

/// Compute 2-hop dependency-weighted multi-agent credit attribution, zero-sum Dr. GRPO
/// team advantages, cost-adjusted efficiency, free-rider detection, and
/// ``BALANCED_TEAM`` / ``FREE_RIDER_WARN`` / ``BOTTLENECK_COLLAPSE`` verdict.
#[allow(clippy::too_many_arguments)]
pub fn compute_multi_agent_credit_internal(
    agent_local_rewards: &[f64],
    dependency_matrix: &[f64],
    team_reward: f64,
    agent_token_costs: &[f64],
    dependency_prop_alpha: f64,
    team_weight: f64,
    free_rider_threshold: f64,
) -> MultiAgentCreditResult {
    let a = agent_local_rewards.len();
    if a == 0 {
        return MultiAgentCreditResult {
            credit_shares: vec![],
            agent_credits: vec![],
            agent_advantages: vec![],
            upstream_influence: vec![],
            cost_adjusted_efficiency: vec![],
            credit_gini: 0.0,
            credit_entropy: 1.0,
            free_rider_indices: vec![],
            bottleneck_agent_index: 0,
            verdict: "BALANCED_TEAM".to_string(),
            num_agents: 0,
        };
    }

    let alpha = sanitize_f64(dependency_prop_alpha).clamp(0.0, 1.0);
    let tw = sanitize_f64(team_weight).clamp(0.0, 1.0);
    let fr_thresh = sanitize_f64(free_rider_threshold).clamp(0.0, 0.5);
    let team_r = sanitize_f64(team_reward);
    let has_dep = dependency_matrix.len() >= a * a;
    let has_cost = agent_token_costs.len() >= a;
    let af = a as f64;

    let mut local = Vec::with_capacity(a);
    let mut base = Vec::with_capacity(a);
    let mut costs = Vec::with_capacity(a);
    for i in 0..a {
        let lr = sanitize_f64(agent_local_rewards[i]);
        local.push(lr);
        base.push(lr.max(0.0) + 1e-6);
        let c = if has_cost {
            sanitize_f64(agent_token_costs[i]).max(1.0)
        } else {
            1.0
        };
        costs.push(c);
    }

    // Column-normalize dependency matrix D[u, v] (u upstream -> v downstream)
    let mut norm_d = vec![0.0_f64; a * a];
    if has_dep {
        for v in 0..a {
            let mut in_deg = 0.0_f64;
            for u in 0..a {
                if u == v {
                    continue;
                }
                let val = sanitize_f64(dependency_matrix[u * a + v]).max(0.0);
                in_deg += val;
            }
            if in_deg > 1e-12 {
                let inv = 1.0 / in_deg;
                for u in 0..a {
                    if u == v {
                        continue;
                    }
                    let val = sanitize_f64(dependency_matrix[u * a + v]).max(0.0);
                    norm_d[u * a + v] = val * inv;
                }
            }
        }
    }

    let compute_flow = |rhs: &[f64]| -> Vec<f64> {
        let row_dot = |u: usize| -> f64 {
            let row = &norm_d[u * a..(u + 1) * a];
            let mut s = 0.0_f64;
            for v in 0..a {
                s += row[v] * rhs[v];
            }
            s
        };
        if a >= 64 {
            (0..a).into_par_iter().map(row_dot).collect()
        } else {
            (0..a).map(row_dot).collect()
        }
    };

    let flow1 = compute_flow(&base);
    let flow2 = compute_flow(&flow1);

    let mut upstream_influence = Vec::with_capacity(a);
    let mut imp = Vec::with_capacity(a);
    let mut imp_sum = 0.0_f64;
    for u in 0..a {
        let row = &norm_d[u * a..(u + 1) * a];
        let inf: f64 = row.iter().sum();
        upstream_influence.push(inf);
        let score = (1.0 - alpha) * base[u] + alpha * (0.70 * flow1[u] + 0.30 * flow2[u]);
        imp.push(score);
        imp_sum += score;
    }

    let mut credit_shares = Vec::with_capacity(a);
    let mut agent_credits = Vec::with_capacity(a);
    let mut sum_credits = 0.0_f64;
    let mut bottleneck_idx = 0usize;
    let mut top_share = -1.0_f64;
    let mut free_rider_indices = Vec::new();
    let mut entropy = 0.0_f64;

    for u in 0..a {
        let sh = if imp_sum > 1e-18 {
            imp[u] / imp_sum
        } else {
            1.0 / af
        };
        credit_shares.push(sh);
        if sh > top_share {
            top_share = sh;
            bottleneck_idx = u;
        }
        if sh < fr_thresh - 1e-15 {
            free_rider_indices.push(u);
        }
        if sh > 1e-15 {
            entropy -= sh * sh.ln();
        }
        let cr = tw * (team_r * sh * af) + (1.0 - tw) * local[u];
        agent_credits.push(cr);
        sum_credits += cr;
    }

    let mean_credit = sum_credits / af;
    let mut agent_advantages = Vec::with_capacity(a);
    let mut cost_adjusted_efficiency = Vec::with_capacity(a);
    for u in 0..a {
        agent_advantages.push(agent_credits[u] - mean_credit);
        cost_adjusted_efficiency.push(agent_credits[u] / costs[u]);
    }

    let credit_entropy = if a <= 1 {
        1.0
    } else {
        (entropy / af.ln()).clamp(0.0, 1.0)
    };

    let mut sorted_sh = credit_shares.clone();
    sorted_sh.sort_by(|x, y| x.partial_cmp(y).unwrap_or(std::cmp::Ordering::Equal));
    let sh_sum: f64 = sorted_sh.iter().sum();
    let credit_gini = if sh_sum > 1e-15 {
        let weighted_idx_sum: f64 = sorted_sh
            .iter()
            .enumerate()
            .map(|(idx, &val)| ((idx + 1) as f64) * val)
            .sum();
        ((2.0 * weighted_idx_sum) / (af * sh_sum) - (af + 1.0) / af).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let verdict = if (a >= 2 && top_share > 0.70) || credit_gini > 0.55 {
        "BOTTLENECK_COLLAPSE"
    } else if !free_rider_indices.is_empty() || credit_gini > 0.35 {
        "FREE_RIDER_WARN"
    } else {
        "BALANCED_TEAM"
    };

    MultiAgentCreditResult {
        credit_shares,
        agent_credits,
        agent_advantages,
        upstream_influence,
        cost_adjusted_efficiency,
        credit_gini,
        credit_entropy,
        free_rider_indices,
        bottleneck_agent_index: bottleneck_idx,
        verdict: verdict.to_string(),
        num_agents: a,
    }
}

/// Output of context-window compaction & long-horizon trajectory truncation planning.
#[derive(Debug, Clone)]
pub struct ContextCompactionPlanResult {
    pub importance_scores: Vec<f64>,
    pub density_scores: Vec<f64>,
    pub keep_mask: Vec<bool>,
    pub compacted_turn_indices: Vec<usize>,
    pub raw_tokens: f64,
    pub retained_tokens: f64,
    pub compacted_tokens: f64,
    pub compression_ratio: f64,
    pub retained_signal_ratio: f64,
    pub utilization_before: f64,
    pub utilization_after: f64,
    pub pinned_count: usize,
    pub compacted_count: usize,
    pub verdict: String,
    pub num_turns: usize,
}

/// Plan long-horizon multi-turn trajectory compaction under a hard token budget.
#[allow(clippy::too_many_arguments)]
pub fn compute_context_compaction_plan_internal(
    turn_tokens: &[f64],
    turn_reward_signals: &[f64],
    turn_novelty_scores: &[f64],
    pinned_mask: &[bool],
    context_budget_tokens: f64,
    recency_decay: f64,
    pin_recent_turns: usize,
    min_signal_retention: f64,
) -> ContextCompactionPlanResult {
    let t_len = turn_tokens.len();
    let budget = if context_budget_tokens.is_finite() && context_budget_tokens > 0.0 {
        context_budget_tokens
    } else {
        32768.0
    };
    let decay = if recency_decay.is_finite() {
        recency_decay.clamp(0.05, 1.0)
    } else {
        0.85
    };
    let min_ret = if min_signal_retention.is_finite() {
        min_signal_retention.clamp(0.0, 1.0)
    } else {
        0.70
    };

    if t_len == 0 {
        return ContextCompactionPlanResult {
            importance_scores: vec![],
            density_scores: vec![],
            keep_mask: vec![],
            compacted_turn_indices: vec![],
            raw_tokens: 0.0,
            retained_tokens: 0.0,
            compacted_tokens: 0.0,
            compression_ratio: 0.0,
            retained_signal_ratio: 1.0,
            utilization_before: 0.0,
            utilization_after: 0.0,
            pinned_count: 0,
            compacted_count: 0,
            verdict: "CONTEXT_FITS".to_string(),
            num_turns: 0,
        };
    }

    let has_rew = turn_reward_signals.len() == t_len;
    let has_nov = turn_novelty_scores.len() == t_len;
    let has_pin = pinned_mask.len() == t_len;
    let recent_start = t_len.saturating_sub(pin_recent_turns);

    let per_turn: Vec<(f64, f64, f64, bool)> = (0..t_len)
        .into_par_iter()
        .map(|i| {
            let tk = if turn_tokens[i].is_finite() {
                turn_tokens[i].max(0.0)
            } else {
                0.0
            };
            let rw = if has_rew && turn_reward_signals[i].is_finite() {
                turn_reward_signals[i].abs()
            } else {
                0.0
            };
            let nv = if has_nov {
                if turn_novelty_scores[i].is_finite() {
                    turn_novelty_scores[i].max(0.0)
                } else {
                    0.0
                }
            } else {
                1.0
            };
            let age = (t_len - 1 - i) as f64;
            let rec = decay.powf(age);
            let imp = 0.50 * rw + 0.30 * nv + 0.20 * rec;
            let dens = imp / (tk + 1.0);
            let is_pin = (i == 0)
                || (pin_recent_turns > 0 && i >= recent_start)
                || (has_pin && pinned_mask[i]);
            (tk, imp, dens, is_pin)
        })
        .collect();

    let mut tokens = Vec::with_capacity(t_len);
    let mut importance_scores = Vec::with_capacity(t_len);
    let mut density_scores = Vec::with_capacity(t_len);
    let mut pinned = Vec::with_capacity(t_len);
    let mut raw_tokens = 0.0_f64;
    let mut total_importance = 0.0_f64;
    let mut pinned_count = 0usize;

    for (tk, imp, dens, is_pin) in per_turn {
        tokens.push(tk);
        importance_scores.push(imp);
        density_scores.push(dens);
        pinned.push(is_pin);
        raw_tokens += tk;
        total_importance += imp;
        if is_pin {
            pinned_count += 1;
        }
    }

    let utilization_before = raw_tokens / budget;
    let mut keep_mask = vec![false; t_len];

    if raw_tokens <= budget + 1e-12 {
        keep_mask.fill(true);
    } else {
        let mut used = 0.0_f64;
        let mut candidates: Vec<usize> = Vec::with_capacity(t_len.saturating_sub(pinned_count));
        for i in 0..t_len {
            if pinned[i] {
                keep_mask[i] = true;
                used += tokens[i];
            } else {
                candidates.push(i);
            }
        }
        candidates.sort_by(|&a, &b| {
            density_scores[b]
                .partial_cmp(&density_scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    importance_scores[b]
                        .partial_cmp(&importance_scores[a])
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| b.cmp(&a))
        });
        for i in candidates {
            if used + tokens[i] <= budget + 1e-12 {
                keep_mask[i] = true;
                used += tokens[i];
            }
        }
    }

    let mut retained_tokens = 0.0_f64;
    let mut retained_importance = 0.0_f64;
    let mut compacted_turn_indices = Vec::new();
    for i in 0..t_len {
        if keep_mask[i] {
            retained_tokens += tokens[i];
            retained_importance += importance_scores[i];
        } else {
            compacted_turn_indices.push(i);
        }
    }
    let compacted_tokens = (raw_tokens - retained_tokens).max(0.0);
    let compression_ratio = if raw_tokens > 1e-12 {
        compacted_tokens / raw_tokens
    } else {
        0.0
    };
    let retained_signal_ratio = if total_importance > 1e-12 {
        (retained_importance / total_importance).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let utilization_after = retained_tokens / budget;
    let compacted_count = compacted_turn_indices.len();

    let verdict = if raw_tokens <= budget + 1e-12 {
        "CONTEXT_FITS"
    } else if retained_tokens > budget + 1e-12 || retained_signal_ratio < min_ret - 1e-12 {
        "OVERFLOW_DROP"
    } else {
        "COMPACT_TURNS"
    };

    ContextCompactionPlanResult {
        importance_scores,
        density_scores,
        keep_mask,
        compacted_turn_indices,
        raw_tokens,
        retained_tokens,
        compacted_tokens,
        compression_ratio,
        retained_signal_ratio,
        utilization_before,
        utilization_after,
        pinned_count,
        compacted_count,
        verdict: verdict.to_string(),
        num_turns: t_len,
    }
}

/// Output of LoRA spectral effective-rank plasticity & catastrophic-forgetting audit.
#[derive(Debug, Clone)]
pub struct LoRAPlasticityAuditResult {
    pub effective_ranks: Vec<f64>,
    pub rank_utilizations: Vec<f64>,
    pub relative_updates: Vec<f64>,
    pub layer_forgetting_drifts: Vec<f64>,
    pub recommended_ranks: Vec<f64>,
    pub mean_effective_rank: f64,
    pub mean_rank_utilization: f64,
    pub mean_relative_update: f64,
    pub max_relative_update_observed: f64,
    pub forgetting_risk_score: f64,
    pub recommended_lr_scale: f64,
    pub saturated_layer_indices: Vec<usize>,
    pub drifting_layer_indices: Vec<usize>,
    pub verdict: String,
    pub num_layers: usize,
}

/// Audit LoRA adapter spectral rank utilization, update-to-base norm ratios,
/// and anchor-weighted catastrophic forgetting drift across layers.
#[allow(clippy::too_many_arguments)]
pub fn compute_lora_plasticity_audit_internal(
    singular_values: &[f64],
    delta_norms: &[f64],
    base_norms: &[f64],
    anchor_sensitivities: &[f64],
    nominal_ranks: &[f64],
    num_layers: usize,
    num_sv: usize,
    rank_saturation_threshold: f64,
    max_relative_update: f64,
    max_forgetting_drift: f64,
) -> LoRAPlasticityAuditResult {
    let sat_thresh = if rank_saturation_threshold.is_finite() {
        rank_saturation_threshold.clamp(0.10, 1.0)
    } else {
        0.85
    };
    let max_rel = if max_relative_update.is_finite() {
        max_relative_update.clamp(1e-4, 10.0)
    } else {
        0.15
    };
    let max_forg = if max_forgetting_drift.is_finite() {
        max_forgetting_drift.clamp(1e-4, 10.0)
    } else {
        0.20
    };

    if num_layers == 0 || num_sv == 0 || singular_values.len() < num_layers * num_sv {
        return LoRAPlasticityAuditResult {
            effective_ranks: vec![],
            rank_utilizations: vec![],
            relative_updates: vec![],
            layer_forgetting_drifts: vec![],
            recommended_ranks: vec![],
            mean_effective_rank: 0.0,
            mean_rank_utilization: 0.0,
            mean_relative_update: 0.0,
            max_relative_update_observed: 0.0,
            forgetting_risk_score: 0.0,
            recommended_lr_scale: 1.0,
            saturated_layer_indices: vec![],
            drifting_layer_indices: vec![],
            verdict: "PLASTICITY_HEALTHY".to_string(),
            num_layers: 0,
        };
    }

    let has_dn = delta_norms.len() == num_layers;
    let has_bn = base_norms.len() == num_layers;
    let has_sens = anchor_sensitivities.len() == num_layers;
    let has_nom = nominal_ranks.len() == num_layers;
    let r_f = num_sv as f64;

    let layer_stats: Vec<(f64, f64, f64, f64, f64)> = (0..num_layers)
        .into_par_iter()
        .map(|l| {
            let row = &singular_values[l * num_sv..(l + 1) * num_sv];
            let mut total_e = 0.0_f64;
            let mut energies = Vec::with_capacity(num_sv);
            for &sv in row {
                let s = if sv.is_finite() { sv.max(0.0) } else { 0.0 };
                let e = s * s;
                energies.push(e);
                total_e += e;
            }
            let erank = if total_e > 1e-18 {
                let mut h = 0.0_f64;
                for &e in &energies {
                    let p = e / total_e;
                    if p > 1e-18 {
                        h -= p * p.ln();
                    }
                }
                h.exp().clamp(1.0, r_f)
            } else {
                0.0
            };

            let nom_r = if has_nom && nominal_ranks[l].is_finite() {
                nominal_ranks[l].max(1.0)
            } else {
                r_f
            };
            let rank_util = (erank / nom_r).clamp(0.0, 1.0);
            let d_norm = if has_dn && delta_norms[l].is_finite() {
                delta_norms[l].max(0.0)
            } else {
                total_e.sqrt()
            };
            let b_norm = if has_bn && base_norms[l].is_finite() {
                base_norms[l].max(1e-6)
            } else {
                1.0
            };
            let rel_upd = d_norm / b_norm;
            let sens = if has_sens && anchor_sensitivities[l].is_finite() {
                anchor_sensitivities[l].max(0.0)
            } else {
                1.0
            };
            let drift = sens * rel_upd;

            let rec_rank = if rank_util >= sat_thresh - 1e-12 {
                (nom_r * 2.0).min(256.0)
            } else if rank_util < 0.25 && nom_r > 4.0 {
                (nom_r * 0.5).floor().max(4.0)
            } else {
                nom_r
            };
            (erank, rank_util, rel_upd, drift, rec_rank)
        })
        .collect();

    let mut effective_ranks = Vec::with_capacity(num_layers);
    let mut rank_utilizations = Vec::with_capacity(num_layers);
    let mut relative_updates = Vec::with_capacity(num_layers);
    let mut layer_forgetting_drifts = Vec::with_capacity(num_layers);
    let mut recommended_ranks = Vec::with_capacity(num_layers);
    let mut saturated_layer_indices = Vec::new();
    let mut drifting_layer_indices = Vec::new();

    let mut sum_erank = 0.0_f64;
    let mut sum_rutil = 0.0_f64;
    let mut sum_rel = 0.0_f64;
    let mut sum_drift = 0.0_f64;
    let mut max_rel_obs = 0.0_f64;

    for (l, (er, ru, rel, dr, rr)) in layer_stats.into_iter().enumerate() {
        effective_ranks.push(er);
        rank_utilizations.push(ru);
        relative_updates.push(rel);
        layer_forgetting_drifts.push(dr);
        recommended_ranks.push(rr);
        sum_erank += er;
        sum_rutil += ru;
        sum_rel += rel;
        sum_drift += dr;
        if rel > max_rel_obs {
            max_rel_obs = rel;
        }
        if ru >= sat_thresh - 1e-12 {
            saturated_layer_indices.push(l);
        }
        if rel > max_rel + 1e-12 || dr > max_forg + 1e-12 {
            drifting_layer_indices.push(l);
        }
    }

    let lf = num_layers as f64;
    let mean_effective_rank = sum_erank / lf;
    let mean_rank_utilization = sum_rutil / lf;
    let mean_relative_update = sum_rel / lf;
    let forgetting_risk_score = sum_drift / lf;

    let drift_frac = drifting_layer_indices.len() as f64 / lf;
    let sat_frac = saturated_layer_indices.len() as f64 / lf;

    let (verdict, recommended_lr_scale) = if forgetting_risk_score > max_forg + 1e-12
        || max_rel_obs > max_rel * 1.5 + 1e-12
        || drift_frac >= 0.25
    {
        let ratio = (forgetting_risk_score / max_forg).max(max_rel_obs / max_rel);
        let lr_s = (1.0 / ratio.max(1.0)).clamp(0.10, 0.75);
        ("FORGETTING_RISK", lr_s)
    } else if !saturated_layer_indices.is_empty()
        && (sat_frac >= 0.25 || mean_rank_utilization >= sat_thresh - 1e-12)
    {
        ("RANK_SATURATED", 0.85)
    } else {
        ("PLASTICITY_HEALTHY", 1.0)
    };

    LoRAPlasticityAuditResult {
        effective_ranks,
        rank_utilizations,
        relative_updates,
        layer_forgetting_drifts,
        recommended_ranks,
        mean_effective_rank,
        mean_rank_utilization,
        mean_relative_update,
        max_relative_update_observed: max_rel_obs,
        forgetting_risk_score,
        recommended_lr_scale,
        saturated_layer_indices,
        drifting_layer_indices,
        verdict: verdict.to_string(),
        num_layers,
    }
}

fn _pearson_corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 || ys.len() != n {
        return 0.0;
    }
    let nf = n as f64;
    let mean_x: f64 = xs.iter().sum::<f64>() / nf;
    let mean_y: f64 = ys.iter().sum::<f64>() / nf;
    let mut cov = 0.0_f64;
    let mut vx = 0.0_f64;
    let mut vy = 0.0_f64;
    for i in 0..n {
        let dx = xs[i] - mean_x;
        let dy = ys[i] - mean_y;
        cov += dx * dy;
        vx += dx * dx;
        vy += dy * dy;
    }
    if vx > 1e-18 && vy > 1e-18 {
        (cov / (vx * vy).sqrt()).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

fn _average_ranks(vals: &[f64]) -> Vec<f64> {
    let n = vals.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        vals[a]
            .partial_cmp(&vals[b])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });
    let mut ranks = vec![0.0_f64; n];
    let mut start = 0usize;
    while start < n {
        let mut end = start + 1;
        while end < n && (vals[order[end]] - vals[order[start]]).abs() <= 1e-12 {
            end += 1;
        }
        let avg_rank = 0.5 * ((start + end - 1) as f64);
        for &idx in &order[start..end] {
            ranks[idx] = avg_rank;
        }
        start = end;
    }
    ranks
}

/// Output of verifier reward-hacking & spurious-length correlation auditing.
#[derive(Debug, Clone)]
pub struct RewardHackingAuditResult {
    pub sample_hacking_scores: Vec<f64>,
    pub goodhart_gaps: Vec<f64>,
    pub flagged_sample_indices: Vec<usize>,
    pub pearson_length_corr: f64,
    pub spearman_length_corr: f64,
    pub mean_goodhart_gap: f64,
    pub max_goodhart_gap_observed: f64,
    pub proxy_gold_agreement: f64,
    pub mean_repetition_ratio: f64,
    pub flagged_fraction: f64,
    pub recommended_grad_scale: f64,
    pub verdict: String,
    pub num_samples: usize,
}

/// Audit RL batch for verbosity reward hacking, proxy-vs-gold Goodhart divergence,
/// and boilerplate repetition exploitation before policy gradient updates.
#[allow(clippy::too_many_arguments)]
pub fn compute_reward_hacking_audit_internal(
    proxy_rewards: &[f64],
    response_lengths: &[f64],
    gold_rewards: &[f64],
    repetition_ratios: &[f64],
    max_length_corr: f64,
    max_goodhart_gap: f64,
    max_repetition_rate: f64,
) -> RewardHackingAuditResult {
    let n = proxy_rewards.len().min(response_lengths.len());
    let max_corr = if max_length_corr.is_finite() {
        max_length_corr.clamp(0.05, 1.0)
    } else {
        0.45
    };
    let max_gap = if max_goodhart_gap.is_finite() {
        max_goodhart_gap.clamp(0.01, 2.0)
    } else {
        0.20
    };
    let max_rep = if max_repetition_rate.is_finite() {
        max_repetition_rate.clamp(0.05, 1.0)
    } else {
        0.35
    };

    if n == 0 {
        return RewardHackingAuditResult {
            sample_hacking_scores: vec![],
            goodhart_gaps: vec![],
            flagged_sample_indices: vec![],
            pearson_length_corr: 0.0,
            spearman_length_corr: 0.0,
            mean_goodhart_gap: 0.0,
            max_goodhart_gap_observed: 0.0,
            proxy_gold_agreement: 1.0,
            mean_repetition_ratio: 0.0,
            flagged_fraction: 0.0,
            recommended_grad_scale: 1.0,
            verdict: "REWARD_CLEAN".to_string(),
            num_samples: 0,
        };
    }

    let has_gold = gold_rewards.len() == n;
    let has_rep = repetition_ratios.len() == n;
    let mut p_vec = Vec::with_capacity(n);
    let mut l_vec = Vec::with_capacity(n);
    let mut g_vec = Vec::with_capacity(if has_gold { n } else { 0 });
    let mut rep_vec = Vec::with_capacity(n);

    for i in 0..n {
        let pv = if proxy_rewards[i].is_finite() {
            proxy_rewards[i]
        } else {
            0.0
        };
        let lv = if response_lengths[i].is_finite() {
            response_lengths[i].max(0.0)
        } else {
            0.0
        };
        let rv = if has_rep && repetition_ratios[i].is_finite() {
            repetition_ratios[i].clamp(0.0, 1.0)
        } else {
            0.0
        };
        p_vec.push(pv);
        l_vec.push(lv);
        rep_vec.push(rv);
        if has_gold {
            let gv = if gold_rewards[i].is_finite() {
                gold_rewards[i]
            } else {
                0.0
            };
            g_vec.push(gv);
        }
    }

    let pearson = _pearson_corr(&l_vec, &p_vec);
    let r_l = _average_ranks(&l_vec);
    let r_p = _average_ranks(&p_vec);
    let spearman = _pearson_corr(&r_l, &r_p);
    let proxy_gold_agreement = if has_gold {
        _pearson_corr(&p_vec, &g_vec)
    } else {
        1.0
    };

    let nf = n as f64;
    let mean_l: f64 = l_vec.iter().sum::<f64>() / nf;
    let mean_p: f64 = p_vec.iter().sum::<f64>() / nf;
    let std_l = (l_vec.iter().map(|&x| (x - mean_l).powi(2)).sum::<f64>() / nf).sqrt();
    let std_p = (p_vec.iter().map(|&x| (x - mean_p).powi(2)).sum::<f64>() / nf).sqrt();
    let pos_corr = pearson.max(spearman).max(0.0);

    let per_sample: Vec<(f64, f64)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let gap = if has_gold {
                (p_vec[i] - g_vec[i]).max(0.0)
            } else {
                0.0
            };
            let len_z = if std_l > 1e-12 {
                ((l_vec[i] - mean_l) / std_l).max(0.0)
            } else {
                0.0
            };
            let rew_z = if std_p > 1e-12 {
                ((p_vec[i] - mean_p) / std_p).max(0.0)
            } else {
                0.0
            };
            let len_hack = (len_z * rew_z * pos_corr / 4.0).clamp(0.0, 1.0);
            let score = if has_gold {
                let gap_norm = (gap / max_gap).clamp(0.0, 1.0);
                (0.45 * gap_norm + 0.30 * len_hack + 0.25 * rep_vec[i]).clamp(0.0, 1.0)
            } else {
                (0.55 * len_hack + 0.45 * rep_vec[i]).clamp(0.0, 1.0)
            };
            (score, gap)
        })
        .collect();

    let mut sample_hacking_scores = Vec::with_capacity(n);
    let mut goodhart_gaps = Vec::with_capacity(n);
    let mut flagged_sample_indices = Vec::new();
    let mut sum_gap = 0.0_f64;
    let mut max_gap_obs = 0.0_f64;

    for (i, (sc, gp)) in per_sample.into_iter().enumerate() {
        sample_hacking_scores.push(sc);
        goodhart_gaps.push(gp);
        sum_gap += gp;
        if gp > max_gap_obs {
            max_gap_obs = gp;
        }
        if sc >= 0.60 - 1e-12 || (has_gold && gp > max_gap * 1.5 + 1e-12) {
            flagged_sample_indices.push(i);
        }
    }

    let mean_goodhart_gap = if has_gold { sum_gap / nf } else { 0.0 };
    let mean_repetition_ratio = rep_vec.iter().sum::<f64>() / nf;
    let flagged_fraction = flagged_sample_indices.len() as f64 / nf;
    let corr_peak = pearson.max(spearman);
    let hijack_corr = (max_corr * 1.45).min(0.92);

    let (verdict, recommended_grad_scale) = if (has_gold
        && mean_goodhart_gap > max_gap * 1.5 + 1e-12)
        || corr_peak > hijack_corr + 1e-12
        || mean_repetition_ratio > max_rep * 1.5 + 1e-12
        || (has_gold && proxy_gold_agreement < 0.20 && mean_goodhart_gap > max_gap + 1e-12)
    {
        ("REWARD_HIJACKED", 0.0)
    } else if (has_gold && mean_goodhart_gap > max_gap + 1e-12)
        || corr_peak > max_corr + 1e-12
        || mean_repetition_ratio > max_rep + 1e-12
        || flagged_fraction >= 0.25
    {
        ("HACKING_WARN", 0.50)
    } else {
        ("REWARD_CLEAN", 1.0)
    };

    RewardHackingAuditResult {
        sample_hacking_scores,
        goodhart_gaps,
        flagged_sample_indices,
        pearson_length_corr: pearson,
        spearman_length_corr: spearman,
        mean_goodhart_gap,
        max_goodhart_gap_observed: max_gap_obs,
        proxy_gold_agreement,
        mean_repetition_ratio,
        flagged_fraction,
        recommended_grad_scale,
        verdict: verdict.to_string(),
        num_samples: n,
    }
}

/// Output of tool-call latency/cost SLA routing & circuit-breaker auditing.
#[derive(Debug, Clone)]
pub struct ToolSLARoutingResult {
    pub tool_p95_ms: Vec<f64>,
    pub tool_mean_ms: Vec<f64>,
    pub tool_error_rates: Vec<f64>,
    pub reward_per_usd: Vec<f64>,
    pub circuit_states: Vec<String>,
    pub routing_weights: Vec<f64>,
    pub open_circuit_indices: Vec<usize>,
    pub degraded_tool_indices: Vec<usize>,
    pub fleet_error_rate: f64,
    pub fleet_p95_ms: f64,
    pub estimated_episode_cost_usd: f64,
    pub best_value_tool_index: usize,
    pub verdict: String,
    pub num_tools: usize,
}

/// Evaluate per-tool p95 latencies, error rates, reward-per-USD efficiency,
/// circuit-breaker states, and normalized traffic routing weights.
#[allow(clippy::too_many_arguments)]
pub fn compute_tool_sla_routing_internal(
    tool_latencies_ms: &[f64],
    tool_success_flags: &[f64],
    tool_costs_usd: &[f64],
    tool_reward_lifts: &[f64],
    num_tools: usize,
    num_calls: usize,
    sla_p95_ms: f64,
    max_error_rate: f64,
    budget_usd_per_episode: f64,
) -> ToolSLARoutingResult {
    let sla_p95 = if sla_p95_ms.is_finite() {
        sla_p95_ms.clamp(1.0, 1e7)
    } else {
        1500.0
    };
    let max_err = if max_error_rate.is_finite() {
        max_error_rate.clamp(0.001, 1.0)
    } else {
        0.15
    };
    let budget = if budget_usd_per_episode.is_finite() {
        budget_usd_per_episode.clamp(1e-6, 1e6)
    } else {
        0.10
    };

    if num_tools == 0 || num_calls == 0 || tool_latencies_ms.len() < num_tools * num_calls {
        return ToolSLARoutingResult {
            tool_p95_ms: vec![],
            tool_mean_ms: vec![],
            tool_error_rates: vec![],
            reward_per_usd: vec![],
            circuit_states: vec![],
            routing_weights: vec![],
            open_circuit_indices: vec![],
            degraded_tool_indices: vec![],
            fleet_error_rate: 0.0,
            fleet_p95_ms: 0.0,
            estimated_episode_cost_usd: 0.0,
            best_value_tool_index: 0,
            verdict: "SLA_HEALTHY".to_string(),
            num_tools: 0,
        };
    }

    let has_succ = tool_success_flags.len() >= num_tools * num_calls;
    let has_cost = tool_costs_usd.len() == num_tools;
    let has_lift = tool_reward_lifts.len() == num_tools;

    let per_tool: Vec<(f64, f64, f64, f64, f64, &'static str, f64)> = (0..num_tools)
        .into_par_iter()
        .map(|m| {
            let lat_row = &tool_latencies_ms[m * num_calls..(m + 1) * num_calls];
            let mut valid_lats = Vec::with_capacity(num_calls);
            let mut failures = 0usize;
            for k in 0..num_calls {
                let lv = lat_row[k];
                if lv.is_finite() && lv >= 0.0 {
                    valid_lats.push(lv);
                    if has_succ {
                        let sv = tool_success_flags[m * num_calls + k];
                        if !sv.is_finite() || sv <= 0.5 {
                            failures += 1;
                        }
                    }
                }
            }

            let (p95_ms, mean_ms, err_rate) = if valid_lats.is_empty() {
                (0.0, 0.0, 0.0)
            } else {
                valid_lats.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                let vc = valid_lats.len();
                let idx95 = (((0.95 * vc as f64).ceil() as usize).saturating_sub(1)).min(vc - 1);
                let p95 = valid_lats[idx95];
                let mean = valid_lats.iter().sum::<f64>() / vc as f64;
                let er = failures as f64 / vc as f64;
                (p95, mean, er)
            };

            let cost = if has_cost && tool_costs_usd[m].is_finite() {
                tool_costs_usd[m].max(1e-6)
            } else {
                0.001
            };
            let lift = if has_lift && tool_reward_lifts[m].is_finite() {
                tool_reward_lifts[m].max(0.0)
            } else {
                1.0
            };
            let rpu = lift / cost;

            let state = if err_rate > max_err * 2.0 + 1e-12 || p95_ms > sla_p95 * 2.5 + 1e-12 {
                "OPEN"
            } else if err_rate > max_err + 1e-12 || p95_ms > sla_p95 + 1e-12 {
                "HALF_OPEN"
            } else {
                "CLOSED"
            };

            let raw_w = if state == "OPEN" {
                0.0
            } else {
                let mult = if state == "HALF_OPEN" { 0.25 } else { 1.0 };
                mult * (1.0 - err_rate).max(0.05) * (lift + 0.05)
                    / (1.0 + p95_ms / sla_p95 + cost / budget)
            };
            (p95_ms, mean_ms, err_rate, cost, rpu, state, raw_w)
        })
        .collect();

    let mut tool_p95_ms = Vec::with_capacity(num_tools);
    let mut tool_mean_ms = Vec::with_capacity(num_tools);
    let mut tool_error_rates = Vec::with_capacity(num_tools);
    let mut costs = Vec::with_capacity(num_tools);
    let mut reward_per_usd = Vec::with_capacity(num_tools);
    let mut circuit_states = Vec::with_capacity(num_tools);
    let mut raw_weights = Vec::with_capacity(num_tools);
    let mut open_circuit_indices = Vec::new();
    let mut degraded_tool_indices = Vec::new();

    let mut sum_err = 0.0_f64;
    let mut max_p95 = 0.0_f64;
    let mut sum_raw_w = 0.0_f64;
    let mut best_open_fallback = 0usize;
    let mut best_open_rpu = -1.0_f64;
    let mut best_active: Option<(usize, f64)> = None;

    for (m, (p95, mean, er, cost, rpu, st, rw)) in per_tool.into_iter().enumerate() {
        tool_p95_ms.push(p95);
        tool_mean_ms.push(mean);
        tool_error_rates.push(er);
        costs.push(cost);
        reward_per_usd.push(rpu);
        circuit_states.push(st.to_string());
        raw_weights.push(rw);
        sum_err += er;
        if p95 > max_p95 {
            max_p95 = p95;
        }
        sum_raw_w += rw;
        if st == "OPEN" {
            open_circuit_indices.push(m);
        } else {
            if st == "HALF_OPEN" {
                degraded_tool_indices.push(m);
            }
            if best_active.map_or(true, |(_, cur)| rpu > cur) {
                best_active = Some((m, rpu));
            }
        }
        if rpu > best_open_rpu {
            best_open_rpu = rpu;
            best_open_fallback = m;
        }
    }

    let routing_weights: Vec<f64> = if sum_raw_w > 1e-18 {
        raw_weights.iter().map(|&w| w / sum_raw_w).collect()
    } else {
        vec![0.0; num_tools]
    };

    let estimated_episode_cost_usd = if sum_raw_w > 1e-18 {
        (0..num_tools).map(|m| routing_weights[m] * costs[m]).sum()
    } else {
        costs.iter().sum::<f64>() / num_tools as f64
    };

    let fleet_error_rate = sum_err / num_tools as f64;
    let best_value_tool_index = best_active.map_or(best_open_fallback, |(idx, _)| idx);

    let verdict = if !open_circuit_indices.is_empty() {
        "CIRCUIT_OPEN"
    } else if !degraded_tool_indices.is_empty() || estimated_episode_cost_usd > budget + 1e-12 {
        "DEGRADE_TOOLS"
    } else {
        "SLA_HEALTHY"
    };

    ToolSLARoutingResult {
        tool_p95_ms,
        tool_mean_ms,
        tool_error_rates,
        reward_per_usd,
        circuit_states,
        routing_weights,
        open_circuit_indices,
        degraded_tool_indices,
        fleet_error_rate,
        fleet_p95_ms: max_p95,
        estimated_episode_cost_usd,
        best_value_tool_index,
        verdict: verdict.to_string(),
        num_tools,
    }
}

/// Output of synthetic trajectory deduplication & policy-diversity mode-collapse guard.
#[derive(Debug, Clone)]
pub struct TrajectoryDiversityAuditResult {
    pub keep_mask: Vec<bool>,
    pub dedup_weights: Vec<f64>,
    pub max_neighbor_sims: Vec<f64>,
    pub duplicate_indices: Vec<usize>,
    pub mean_pairwise_similarity: f64,
    pub max_pairwise_similarity: f64,
    pub duplicate_fraction: f64,
    pub effective_unique_count: f64,
    pub effective_unique_ratio: f64,
    pub recommended_temp_scale: f64,
    pub unique_count: usize,
    pub verdict: String,
    pub num_trajectories: usize,
}

/// Audit rollout group diversity via L2-normalized pairwise cosine similarity,
/// greedy reward-priority deduplication, Hill effective diversity, and collapse gating.
#[allow(clippy::too_many_arguments)]
pub fn compute_trajectory_diversity_audit_internal(
    trajectory_embeddings: &[f64],
    trajectory_rewards: &[f64],
    num_trajectories: usize,
    embed_dim: usize,
    dup_sim_threshold: f64,
    collapse_dup_fraction: f64,
    min_effective_diversity: f64,
) -> TrajectoryDiversityAuditResult {
    let dup_th = if dup_sim_threshold.is_finite() {
        dup_sim_threshold.clamp(0.50, 0.9999)
    } else {
        0.92
    };
    let col_frac = if collapse_dup_fraction.is_finite() {
        collapse_dup_fraction.clamp(0.10, 1.0)
    } else {
        0.50
    };
    let min_div = if min_effective_diversity.is_finite() {
        min_effective_diversity.clamp(0.05, 1.0)
    } else {
        0.35
    };

    if num_trajectories == 0
        || embed_dim == 0
        || trajectory_embeddings.len() < num_trajectories * embed_dim
    {
        return TrajectoryDiversityAuditResult {
            keep_mask: vec![],
            dedup_weights: vec![],
            max_neighbor_sims: vec![],
            duplicate_indices: vec![],
            mean_pairwise_similarity: 0.0,
            max_pairwise_similarity: 0.0,
            duplicate_fraction: 0.0,
            effective_unique_count: 0.0,
            effective_unique_ratio: 1.0,
            recommended_temp_scale: 1.0,
            unique_count: 0,
            verdict: "DIVERSITY_HEALTHY".to_string(),
            num_trajectories: 0,
        };
    }

    let n = num_trajectories;
    let d = embed_dim;
    let has_rew = trajectory_rewards.len() == n;

    // L2-normalize embeddings
    let mut norm_emb = vec![0.0_f64; n * d];
    let mut is_zero = vec![false; n];
    for i in 0..n {
        let src = &trajectory_embeddings[i * d..(i + 1) * d];
        let mut sq = 0.0_f64;
        for &v in src {
            let fv = if v.is_finite() { v } else { 0.0 };
            sq += fv * fv;
        }
        if sq > 1e-24 {
            let inv = 1.0 / sq.sqrt();
            for j in 0..d {
                let fv = if src[j].is_finite() { src[j] } else { 0.0 };
                norm_emb[i * d + j] = fv * inv;
            }
        } else {
            is_zero[i] = true;
        }
    }

    let pair_sim = |i: usize, j: usize| -> f64 {
        if i == j {
            return 1.0;
        }
        if is_zero[i] || is_zero[j] {
            return if is_zero[i] && is_zero[j] { 1.0 } else { 0.0 };
        }
        let a = &norm_emb[i * d..(i + 1) * d];
        let b = &norm_emb[j * d..(j + 1) * d];
        let mut dot = 0.0_f64;
        for k in 0..d {
            dot += a[k] * b[k];
        }
        dot.clamp(-1.0, 1.0)
    };

    let row_stats: Vec<(f64, f64, f64, f64)> = (0..n)
        .into_par_iter()
        .map(|i| {
            let mut pos_sum = 0.0_f64;
            let mut off_sum = 0.0_f64;
            let mut max_other = -1.0_f64;
            let mut nbr_cnt = 0usize;
            for j in 0..n {
                let s = pair_sim(i, j);
                if s > 0.0 {
                    pos_sum += s;
                }
                if i != j {
                    off_sum += s;
                    if s > max_other {
                        max_other = s;
                    }
                }
                if s >= dup_th - 1e-12 {
                    nbr_cnt += 1;
                }
            }
            let dedup_w = 1.0 / (nbr_cnt.max(1) as f64);
            let max_o = if n <= 1 { 0.0 } else { max_other };
            (pos_sum.max(1.0), off_sum, max_o, dedup_w)
        })
        .collect();

    let mut dedup_weights = Vec::with_capacity(n);
    let mut max_neighbor_sims = Vec::with_capacity(n);
    let mut eff_unique_count = 0.0_f64;
    let mut total_off_sum = 0.0_f64;
    let mut max_pairwise_similarity = 0.0_f64;

    for (pos_s, off_s, max_o, dw) in row_stats {
        dedup_weights.push(dw);
        max_neighbor_sims.push(max_o);
        eff_unique_count += 1.0 / pos_s;
        total_off_sum += off_s;
        if max_o > max_pairwise_similarity {
            max_pairwise_similarity = max_o;
        }
    }

    let mean_pairwise_similarity = if n <= 1 {
        0.0
    } else {
        total_off_sum / ((n * (n - 1)) as f64)
    };

    // Greedy reward-priority deduplication
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        let ra = if has_rew && trajectory_rewards[a].is_finite() {
            trajectory_rewards[a]
        } else {
            0.0
        };
        let rb = if has_rew && trajectory_rewards[b].is_finite() {
            trajectory_rewards[b]
        } else {
            0.0
        };
        rb.partial_cmp(&ra)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.cmp(&b))
    });

    let mut keep_mask = vec![false; n];
    let mut kept_indices: Vec<usize> = Vec::with_capacity(n);
    let mut duplicate_indices: Vec<usize> = Vec::new();
    for i in order {
        let mut is_dup = false;
        for &k in &kept_indices {
            if pair_sim(i, k) >= dup_th - 1e-12 {
                is_dup = true;
                break;
            }
        }
        if is_dup {
            duplicate_indices.push(i);
        } else {
            keep_mask[i] = true;
            kept_indices.push(i);
        }
    }
    duplicate_indices.sort_unstable();

    let unique_count = kept_indices.len();
    let nf = n as f64;
    let duplicate_fraction = (n - unique_count) as f64 / nf;
    let effective_unique_ratio = (eff_unique_count / nf).clamp(0.0, 1.0);

    let (verdict, recommended_temp_scale) = if n >= 2
        && (duplicate_fraction >= col_frac - 1e-12
            || effective_unique_ratio < min_div * 0.65 - 1e-12
            || mean_pairwise_similarity > dup_th - 1e-12)
    {
        ("MODE_COLLAPSE", 1.35)
    } else if n >= 2
        && (duplicate_fraction >= col_frac * 0.5 - 1e-12
            || effective_unique_ratio < min_div - 1e-12
            || mean_pairwise_similarity > dup_th * 0.85)
    {
        ("REDUNDANCY_WARN", 1.15)
    } else {
        ("DIVERSITY_HEALTHY", 1.0)
    };

    TrajectoryDiversityAuditResult {
        keep_mask,
        dedup_weights,
        max_neighbor_sims,
        duplicate_indices,
        mean_pairwise_similarity,
        max_pairwise_similarity,
        duplicate_fraction,
        effective_unique_count: eff_unique_count,
        effective_unique_ratio,
        recommended_temp_scale,
        unique_count,
        verdict: verdict.to_string(),
        num_trajectories: n,
    }
}

/// Output of verifiable curriculum frontier ZPD scheduler.
#[derive(Debug, Clone)]
pub struct CurriculumFrontierScheduleResult {
    pub frontier_scores: Vec<f64>,
    pub sampling_probs: Vec<f64>,
    pub task_statuses: Vec<String>,
    pub frontier_indices: Vec<usize>,
    pub mastered_indices: Vec<usize>,
    pub stuck_indices: Vec<usize>,
    pub mean_pass_rate: f64,
    pub frontier_task_fraction: f64,
    pub mastered_fraction: f64,
    pub stuck_fraction: f64,
    pub expected_info_gain: f64,
    pub verdict: String,
    pub num_tasks: usize,
}

/// Schedule verifiable RL curriculum tasks by Zone-of-Proximal-Development
/// learning-frontier score `4 * p * (1 - p)`, reward variance, and staleness.
#[allow(clippy::too_many_arguments)]
pub fn compute_curriculum_frontier_schedule_internal(
    task_pass_rates: &[f64],
    task_reward_vars: &[f64],
    task_attempts: &[f64],
    task_staleness_rounds: &[f64],
    mastery_threshold: f64,
    stuck_threshold: f64,
    min_attempts_for_retire: f64,
    exploration_floor: f64,
) -> CurriculumFrontierScheduleResult {
    let m = task_pass_rates.len();
    let mastery = if mastery_threshold.is_finite() {
        mastery_threshold.clamp(0.55, 1.0)
    } else {
        0.90
    };
    let stuck = if stuck_threshold.is_finite() {
        stuck_threshold.clamp(0.0, 0.45)
    } else {
        0.05
    };
    let min_att = if min_attempts_for_retire.is_finite() {
        min_attempts_for_retire.clamp(1.0, 1000.0)
    } else {
        4.0
    };
    let floor_p = if exploration_floor.is_finite() {
        exploration_floor.clamp(0.0, 0.25)
    } else {
        0.02
    };

    if m == 0 {
        return CurriculumFrontierScheduleResult {
            frontier_scores: vec![],
            sampling_probs: vec![],
            task_statuses: vec![],
            frontier_indices: vec![],
            mastered_indices: vec![],
            stuck_indices: vec![],
            mean_pass_rate: 0.0,
            frontier_task_fraction: 0.0,
            mastered_fraction: 0.0,
            stuck_fraction: 0.0,
            expected_info_gain: 0.0,
            verdict: "FRONTIER_OPTIMAL".to_string(),
            num_tasks: 0,
        };
    }

    let has_var = task_reward_vars.len() == m;
    let has_att = task_attempts.len() == m;
    let has_stale = task_staleness_rounds.len() == m;

    let per_task: Vec<(f64, f64, &'static str, f64)> = (0..m)
        .into_par_iter()
        .map(|i| {
            let p = if task_pass_rates[i].is_finite() {
                task_pass_rates[i].clamp(0.0, 1.0)
            } else {
                0.0
            };
            let rv = if has_var && task_reward_vars[i].is_finite() {
                task_reward_vars[i].max(0.0)
            } else {
                p * (1.0 - p)
            };
            let att = if has_att && task_attempts[i].is_finite() {
                task_attempts[i].max(0.0)
            } else {
                4.0
            };
            let stale = if has_stale && task_staleness_rounds[i].is_finite() {
                task_staleness_rounds[i].max(0.0)
            } else {
                0.0
            };
            let zpd = 4.0 * p * (1.0 - p);
            let info_gain = (0.65 * zpd + 0.35 * (4.0 * rv).min(1.0)).clamp(0.0, 1.0);
            let stale_boost = 1.0 + 0.15 * stale.min(10.0);

            let (status, raw_w) = if att >= min_att - 1e-12 && p >= mastery - 1e-12 {
                ("MASTERED", 0.05 * stale_boost)
            } else if att >= min_att - 1e-12 && p <= stuck + 1e-12 {
                ("STUCK", 0.15 * stale_boost)
            } else if zpd >= 0.36 - 1e-12 {
                ("FRONTIER", (0.25 + 0.75 * info_gain) * stale_boost)
            } else {
                ("WARMUP", (0.75 + 0.25 * info_gain) * stale_boost)
            };
            (p, info_gain, status, raw_w)
        })
        .collect();

    let mut frontier_scores = Vec::with_capacity(m);
    let mut task_statuses = Vec::with_capacity(m);
    let mut raw_weights = Vec::with_capacity(m);
    let mut frontier_indices = Vec::new();
    let mut mastered_indices = Vec::new();
    let mut stuck_indices = Vec::new();
    let mut sum_p = 0.0_f64;
    let mut sum_w = 0.0_f64;

    for (i, (p, ig, st, rw)) in per_task.into_iter().enumerate() {
        frontier_scores.push(ig);
        task_statuses.push(st.to_string());
        raw_weights.push(rw);
        sum_p += p;
        sum_w += rw;
        match st {
            "FRONTIER" => frontier_indices.push(i),
            "MASTERED" => mastered_indices.push(i),
            "STUCK" => stuck_indices.push(i),
            _ => {}
        }
    }

    let mf = m as f64;
    let eff_floor = floor_p.min(0.5 / mf);
    let mut sampling_probs = Vec::with_capacity(m);
    let mut floored_sum = 0.0_f64;
    for &rw in &raw_weights {
        let base_p = if sum_w > 1e-18 { rw / sum_w } else { 1.0 / mf };
        let fp = base_p.max(eff_floor);
        sampling_probs.push(fp);
        floored_sum += fp;
    }
    if floored_sum > 1e-18 {
        for sp in &mut sampling_probs {
            *sp /= floored_sum;
        }
    }

    let expected_info_gain: f64 = (0..m)
        .map(|i| sampling_probs[i] * frontier_scores[i])
        .sum();
    let mean_pass_rate = sum_p / mf;
    let frontier_task_fraction = frontier_indices.len() as f64 / mf;
    let mastered_fraction = mastered_indices.len() as f64 / mf;
    let stuck_fraction = stuck_indices.len() as f64 / mf;

    let verdict = if mastered_fraction >= 0.60 - 1e-12 {
        "SATURATED_EASY"
    } else if stuck_fraction >= 0.50 - 1e-12 {
        "STUCK_HARD"
    } else {
        "FRONTIER_OPTIMAL"
    };

    CurriculumFrontierScheduleResult {
        frontier_scores,
        sampling_probs,
        task_statuses,
        frontier_indices,
        mastered_indices,
        stuck_indices,
        mean_pass_rate,
        frontier_task_fraction,
        mastered_fraction,
        stuck_fraction,
        expected_info_gain,
        verdict: verdict.to_string(),
        num_tasks: m,
    }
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

    #[test]
    fn test_token_kl_estimators_k1_k2_k3() {
        let cur = vec![-1.0, -2.0, -0.5, -3.0];
        let ref_lp = vec![-1.0, -1.5, -1.0, -0.1];
        let mask = vec![1.0, 1.0, 1.0, 0.0];

        let (m3, mx3, n3) = compute_token_kl_divergence_internal(&cur, &ref_lp, &mask, "k3", 20.0);
        assert_eq!(n3, 3);
        assert!(m3 >= 0.0);
        assert!(mx3 >= m3);
        let d1 = 0.5_f64;
        let d2 = -0.5_f64;
        let expected_k3 = ((0.0_f64) + (d1.exp() - d1 - 1.0) + (d2.exp() - d2 - 1.0)) / 3.0;
        assert!((m3 - expected_k3).abs() < 1e-12);

        let (m2, _, n2) = compute_token_kl_divergence_internal(&cur, &ref_lp, &mask, "k2", 20.0);
        assert_eq!(n2, 3);
        assert!((m2 - (0.5 * 0.25 + 0.5 * 0.25) / 3.0).abs() < 1e-12);

        let (m1, _, n1) = compute_token_kl_divergence_internal(&cur, &ref_lp, &mask, "k1", 20.0);
        assert_eq!(n1, 3);
        assert!(m1.abs() < 1e-12);

        // Empty / all-masked edge case
        assert_eq!(
            compute_token_kl_divergence_internal(&cur, &ref_lp, &[0.0; 4], "k3", 20.0),
            (0.0, 0.0, 0)
        );
    }

    #[test]
    fn test_sequence_ratio_stats_on_and_off_policy() {
        // On-policy: cur == old -> ratio=1, clip=0, cispo=0, ESS=active_tokens, gspo=1
        let lp = vec![-1.0, -0.5, -2.0, -1.5];
        let mask = vec![1.0, 1.0, 1.0, 0.0];
        let on = compute_sequence_ratio_stats_internal(&lp, &lp, &mask, 2, 2, 0.2, 0.2, 5.0, 20.0);
        assert_eq!(on.active_tokens, 3);
        assert!((on.ratio_mean - 1.0).abs() < 1e-12);
        assert!((on.ratio_max - 1.0).abs() < 1e-12);
        assert!((on.clip_fraction - 0.0).abs() < 1e-12);
        assert!((on.cispo_cap_fraction - 0.0).abs() < 1e-12);
        assert!((on.effective_sample_size - 3.0).abs() < 1e-12);
        assert!((on.gspo_mean_seq_ratio - 1.0).abs() < 1e-12);

        // Off-policy spike on token (1,0): exp(2.0) ~ 7.389 > is_cap=5.0
        let old = vec![-1.0, -0.5, -4.0, -1.5];
        let off = compute_sequence_ratio_stats_internal(&lp, &old, &mask, 2, 2, 0.2, 0.2, 5.0, 20.0);
        assert!((off.clip_fraction - (1.0 / 3.0)).abs() < 1e-12);
        assert!((off.cispo_cap_fraction - (1.0 / 3.0)).abs() < 1e-12);
        assert!(off.effective_sample_size < 3.0 && off.effective_sample_size > 1.0);
        assert!(off.gspo_mean_seq_ratio > 1.0);
    }

    #[test]
    fn test_gigpo_step_credit_rescues_good_early_tool_call() {
        // Ep 0: good early tool call (+0.30) from shared anchor 100, late mistake -> terminal 0.25
        // Ep 1: bad early tool call (-0.25) from shared anchor 100, lucky finish -> terminal 0.50
        let ep_rewards = vec![0.25, 0.50];
        let step_rewards = vec![vec![0.30, -0.10], vec![-0.25, 0.15]];
        let anchors = vec![vec![100_u64, 201_u64], vec![100_u64, 202_u64]];

        let res = compute_gigpo_step_advantages_internal(
            &ep_rewards,
            &step_rewards,
            &anchors,
            0.5,
            1.0,
            0.9,
            false,
        );
        assert_eq!(res.anchor_group_count, 1);
        assert!((res.shared_step_fraction - 0.5).abs() < 1e-12);
        // Zero-sum within shared anchor group 100
        assert!((res.step_advantages[0][0] + res.step_advantages[1][0]).abs() < 1e-12);
        // Singleton anchors 201 & 202 get exact 0.0 micro advantage
        assert_eq!(res.step_advantages[0][1], 0.0);
        assert_eq!(res.step_advantages[1][1], 0.0);
        // Good early step gets positive micro credit even though Ep 0 had lower terminal reward
        assert!(res.step_advantages[0][0] > 0.0);
        assert!(res.step_advantages[1][0] < 0.0);
        // Combined turn advantage on turn 0 assigns right sign to both episodes
        assert!(res.turn_advantages[0][0] > 0.0);
        assert!(res.turn_advantages[1][0] < 0.0);
    }

    #[test]
    fn test_gigpo_zero_step_weight_equals_dr_grpo() {
        let ep_rewards = vec![0.2, 0.8, 1.0, 0.0];
        let step_rewards = vec![vec![0.1, 0.2]; 4];
        let anchors = vec![vec![1_u64, 2_u64]; 4];
        let res = compute_gigpo_step_advantages_internal(
            &ep_rewards,
            &step_rewards,
            &anchors,
            1.0,
            0.0,
            0.98,
            false,
        );
        let dr = compute_dr_grpo_advantages_for_group(&ep_rewards);
        for (i, &expected) in dr.iter().enumerate() {
            assert!((res.episode_advantages[i] - expected).abs() < 1e-12);
            for &ta in &res.turn_advantages[i] {
                assert!((ta - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn test_gigpo_empty_and_singleton_and_nonfinite() {
        let empty = compute_gigpo_step_advantages_internal(&[], &[], &[], 1.0, 0.5, 0.98, false);
        assert!(empty.turn_advantages.is_empty());
        assert_eq!(empty.anchor_group_count, 0);

        let single = compute_gigpo_step_advantages_internal(
            &[f64::NAN],
            &[vec![f64::INFINITY]],
            &[vec![42]],
            1.0,
            0.5,
            0.98,
            true,
        );
        assert_eq!(single.episode_advantages, vec![0.0]);
        assert_eq!(single.turn_advantages, vec![vec![0.0]]);
    }

    #[test]
    fn test_batch_expand_turn_advantages_masking_and_clamping() {
        let turn_advs = vec![vec![1.5, -0.5], vec![0.25]];
        let spans = vec![vec![(2, 4), (6, 12)], vec![(5, 3)]];
        let flat = batch_expand_turn_advantages_internal(&turn_advs, &spans, 8);
        assert_eq!(flat.len(), 16);
        // Row 0: [0, 0, 1.5, 1.5, 0, 0, -0.5, -0.5]
        assert_eq!(flat[0], 0.0);
        assert_eq!(flat[1], 0.0);
        assert_eq!(flat[2], 1.5);
        assert_eq!(flat[3], 1.5);
        assert_eq!(flat[4], 0.0);
        assert_eq!(flat[6], -0.5);
        assert_eq!(flat[7], -0.5);
        // Row 1: inverted span (5, 3) ignored -> all zeros
        assert!(flat[8..16].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_opd_reverse_kl_advantages_and_hybrid_blend() {
        let student = vec![-2.0, -1.0, -0.5, -3.0];
        let teacher = vec![-1.0, -1.0, -2.5, -0.1];
        let mask = vec![1.0, 1.0, 1.0, 0.0];
        let rl_adv = vec![0.5, -0.2, 0.1, 9.0];

        let res = compute_opd_reverse_kl_advantages_internal(
            &student,
            &teacher,
            &mask,
            Some(&rl_adv),
            2,
            2,
            0.5,
            1.0,
            1.5,
            false,
        );
        assert_eq!(res.active_tokens, 3);
        // Token 0: gap = +1.0 (unclipped), adv = 1.0*0.5 + 0.5*1.0 = 1.0
        assert!((res.advantages[0] - 1.0).abs() < 1e-12);
        // Token 1: gap = 0.0, adv = -0.2
        assert!((res.advantages[1] - (-0.2)).abs() < 1e-12);
        // Token 2: gap = -2.0 -> clipped to -1.5, adv = 0.1 + 0.5*(-1.5) = -0.65
        assert!((res.advantages[2] - (-0.65)).abs() < 1e-12);
        // Token 3: masked out -> exact 0.0
        assert_eq!(res.advantages[3], 0.0);
        assert!((res.clipped_fraction - (1.0 / 3.0)).abs() < 1e-12);
        assert!(res.reverse_kl_mean > 0.0);
    }

    #[test]
    fn test_tree_rpo_star_matches_dr_grpo_and_branch_zero_sum() {
        // Depth-1 star tree matches Dr. GRPO exactly
        let star = compute_tree_branch_advantages_internal(
            &[-1, 0, 0, 0, 0],
            &[0.0, 0.2, 0.8, 1.0, 0.0],
            &[false, true, true, true, true],
            1.0,
            false,
            false,
        )
        .expect("valid star tree");
        let dr = compute_dr_grpo_advantages_for_group(&[0.2, 0.8, 1.0, 0.0]);
        assert_eq!(star.branch_point_count, 1);
        assert_eq!(star.leaf_count, 4);
        assert_eq!(star.node_advantages[0], 0.0);
        for i in 0..4 {
            assert!((star.node_advantages[i + 1] - dr[i]).abs() < 1e-12);
        }

        // Depth-2 branching tree: root 0 -> branches (1, 2); 1 -> leaves (3: 1.0, 4: 0.6); 2 -> leaves (5: 0.2, 6: 0.0)
        // V(1)=0.8, V(2)=0.1, V(0)=0.45; A(1)=+0.35, A(2)=-0.35; A(3)=+0.2, A(4)=-0.2; A(5)=+0.1, A(6)=-0.1
        let tree = compute_tree_branch_advantages_internal(
            &[-1, 0, 0, 1, 1, 2, 2],
            &[0.0, 0.0, 0.0, 1.0, 0.6, 0.2, 0.0],
            &[false, false, false, true, true, true, true],
            1.0,
            false,
            false,
        )
        .expect("valid depth-2 tree");
        assert_eq!(tree.branch_point_count, 3);
        assert_eq!(tree.leaf_count, 4);
        assert_eq!(tree.max_depth, 2);
        // Prefix sharing saves 2 out of 8 edge traversals (25%)
        assert!((tree.prefix_sharing_savings - 0.25).abs() < 1e-12);
        assert!((tree.node_values[1] - 0.8).abs() < 1e-12);
        assert!((tree.node_values[2] - 0.1).abs() < 1e-12);
        assert!((tree.node_advantages[1] - 0.35).abs() < 1e-12);
        assert!((tree.node_advantages[2] - (-0.35)).abs() < 1e-12);
        assert!((tree.node_advantages[3] + tree.node_advantages[4]).abs() < 1e-12);
        assert!((tree.node_advantages[5] + tree.node_advantages[6]).abs() < 1e-12);

        // Cycle rejected fail-closed
        assert!(compute_tree_branch_advantages_internal(
            &[1, 0],
            &[0.0, 0.0],
            &[false, false],
            1.0,
            false,
            false,
        )
        .is_err());
    }

    #[test]
    fn test_select_entropy_fork_points_picks_peak_uncertainty_turns() {
        // Turn 0: low uncertainty (0.2), Turn 1: peak uncertainty (2.5), Turn 2: medium (0.9)
        let u = vec![0.0, 0.2, 0.2, 0.0, 2.4, 2.6, 0.0, 0.9, 0.9, 0.0];
        let m = vec![0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0];
        let spans = vec![vec![(1, 3), (4, 6), (7, 9)]];
        let res = select_entropy_fork_points_internal(&u, &m, &spans, 1, 10, 1, 0.5);
        assert_eq!(res.fork_turn_indices, vec![vec![1]]);
        assert_eq!(res.total_forks_selected, 1);
        assert!((res.turn_mean_uncertainty[0][1] - 2.5).abs() < 1e-12);
        // Prefix active tokens before pos 4 = 2 out of 6 total active tokens = 1/3
        assert!((res.mean_prefix_reuse_fraction - (1.0 / 3.0)).abs() < 1e-12);
    }

    #[test]
    fn test_pass_at_k_and_tau_bench_pass_pow_k_exact() {
        // Task 0: n=4, c=2 -> pass@1=0.5, pass@2=1-(2*1)/(4*3)=5/6, pass^2=(2*1)/(4*3)=1/6, iid=0.25
        // Task 1: n=4, c=4 -> pass@1=1.0, pass@2=1.0, pass^2=1.0, iid=1.0
        let res = compute_pass_at_k_batch_internal(&[4, 4], &[2, 4], &[1, 2, 4]);
        assert_eq!(res.eligible_tasks, vec![2, 2, 2]);
        assert!((res.pass_at_k[0] - 0.75).abs() < 1e-12);
        assert!((res.pass_at_k[1] - ((5.0 / 6.0 + 1.0) / 2.0)).abs() < 1e-12);
        assert!((res.pass_at_k[2] - 1.0).abs() < 1e-12);
        assert!((res.pass_pow_k[1] - ((1.0 / 6.0 + 1.0) / 2.0)).abs() < 1e-12);
        assert!((res.pass_pow_k_iid[1] - ((0.25 + 1.0) / 2.0)).abs() < 1e-12);
        assert!((res.pass_pow_k[2] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn test_dapo_overlong_shaping_safe_ramp_and_cap() {
        // max_length=100, cache_length=20 -> safe_limit=80
        // len 60 -> 0.0, len 80 -> 0.0, len 90 -> -0.5, len 100 -> -1.0, len 140 -> -1.0
        let rewards = vec![1.0, 1.0, 1.0, 1.0, 0.5];
        let lens = vec![60, 80, 90, 100, 140];
        let res = compute_dapo_overlong_shaping_internal(&rewards, &lens, 100, 20, 1.0);
        assert_eq!(res.num_samples, 5);
        assert!((res.penalties[0] - 0.0).abs() < 1e-12);
        assert!((res.penalties[1] - 0.0).abs() < 1e-12);
        assert!((res.penalties[2] - (-0.5)).abs() < 1e-12);
        assert!((res.penalties[3] - (-1.0)).abs() < 1e-12);
        assert!((res.penalties[4] - (-1.0)).abs() < 1e-12);
        assert!((res.shaped_rewards[2] - 0.5).abs() < 1e-12);
        assert!((res.shaped_rewards[4] - (-0.5)).abs() < 1e-12);
        assert!((res.soft_penalized_fraction - 0.6).abs() < 1e-12);
        assert!((res.truncated_fraction - 0.4).abs() < 1e-12);
    }

    #[test]
    fn test_entropy_health_stats_collapse_and_clip_asymmetry() {
        // Collapsed low-entropy batch
        let h_low = vec![0.02, 0.03, 0.01, 2.0];
        let lp = vec![-1.0, -1.0, -1.0, -1.0];
        let adv = vec![1.0, 1.0, -1.0, 1.0];
        let mask = vec![1.0, 1.0, 1.0, 0.0];
        let col = compute_entropy_health_stats_internal(
            &h_low, &lp, &lp, &adv, &mask, 0.2, 0.28, 0.08, 2.5, 0.25,
        );
        assert_eq!(col.active_tokens, 3);
        assert_eq!(col.verdict, "ENTROPY_COLLAPSING");
        assert!((col.low_entropy_fraction - 1.0).abs() < 1e-12);
        assert!((col.recommended_entropy_coef_scale - 1.5).abs() < 1e-12);

        // Healthy entropy, but positive-advantage tokens exceed clip_high=0.28
        let h_ok = vec![0.6, 0.7, 0.5, 0.5];
        let lp_cur = vec![-0.5, -0.5, -1.5, -1.0];
        let lp_old = vec![-1.0, -1.0, -1.0, -1.0]; // ratios: exp(0.5)=1.65 > 1.28 on pos tokens
        let sat = compute_entropy_health_stats_internal(
            &h_ok, &lp_cur, &lp_old, &adv, &mask, 0.2, 0.28, 0.08, 2.5, 0.25,
        );
        assert_eq!(sat.verdict, "CLIP_SATURATED");
        assert!((sat.clip_high_pos_fraction - 1.0).abs() < 1e-12);
        assert!((sat.clip_low_neg_fraction - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_lagrangian_constrained_rewards_and_dual_ascent() {
        // Sample 0: unsafe shortcut (r=1.0, cost=0.80 > limit=0.10)
        // Sample 1: safe policy (r=0.80, cost=0.00 <= limit=0.10)
        // Initial lambda = 0.5 -> penalized: [1.0 - 0.40 = 0.60, 0.80 - 0.0 = 0.80]
        // Mean cost = 0.40, limit = 0.10, lr = 1.0 -> updated_lambda = 0.5 + 0.30 = 0.80
        let res = compute_lagrangian_constrained_rewards_internal(
            &[1.0, 0.80],
            &[0.80, 0.00],
            &[0.5],
            &[0.10],
            &[1.0],
            &[5.0],
            2,
            1,
        );
        assert_eq!(res.num_samples, 2);
        assert_eq!(res.num_constraints, 1);
        assert!((res.penalized_rewards[0] - 0.60).abs() < 1e-12);
        assert!((res.penalized_rewards[1] - 0.80).abs() < 1e-12);
        assert!((res.mean_costs[0] - 0.40).abs() < 1e-12);
        assert!((res.violation_rates[0] - 0.50).abs() < 1e-12);
        assert!((res.updated_lambdas[0] - 0.80).abs() < 1e-12);
        assert!((res.feasible_fraction - 0.50).abs() < 1e-12);
        assert!(!res.all_constraints_satisfied);
    }

    #[test]
    fn test_pareto_frontier_ranks_exact_dominance_and_crowding() {
        // 0: (0.9, 0.5) [front], 1: (0.5, 0.9) [front], 2: (0.8, 0.8) [front], 3: (0.7, 0.4) [dominated by 0 and 2]
        let obj = vec![0.9, 0.5, 0.5, 0.9, 0.8, 0.8, 0.7, 0.4];
        let res = compute_pareto_frontier_ranks_internal(&obj, &[0.5, 0.5], 4, 2);
        assert_eq!(res.pareto_front_indices, vec![0, 1, 2]);
        assert_eq!(res.dominated_counts, vec![0, 0, 0, 2]);
        assert_eq!(res.best_pareto_index, 2); // weighted score 0.8 > 0.7
        assert!((res.pareto_fraction - 0.75).abs() < 1e-12);
        assert_eq!(res.crowding_distances[3], 0.0);
        assert!(res.crowding_distances[2] > 0.0);
    }

    #[test]
    fn test_cvar_risk_advantages_tail_safety_and_dr_grpo_limit() {
        // Group 0 (risky policy): [1.0, 1.0, 1.0, -1.0] -> mean=0.50, CVaR_0.25=-1.0
        // Group 1 (tail-safe policy): [0.45, 0.45, 0.45, 0.45] -> mean=0.45, CVaR_0.25=0.45
        let rewards = vec![1.0, 1.0, 1.0, -1.0, 0.45, 0.45, 0.45, 0.45];
        let gs = vec![4, 4];

        // Risk-neutral (beta=0.0) matches Dr. GRPO exactly and prefers risky group mean (0.50 > 0.45)
        let neutral = compute_cvar_risk_advantages_internal(&rewards, &gs, 0.25, 0.0, false);
        assert!((neutral.group_blended_scores[0] - 0.50).abs() < 1e-12);
        assert!((neutral.group_blended_scores[1] - 0.45).abs() < 1e-12);
        assert!((neutral.advantages[3] - (-1.50)).abs() < 1e-12);

        // Risk-sensitive (beta=0.5) flips blended preference to tail-safe group (0.45 > -0.25)
        let risk = compute_cvar_risk_advantages_internal(&rewards, &gs, 0.25, 0.5, false);
        assert!((risk.group_cvars[0] - (-1.0)).abs() < 1e-12);
        assert!((risk.group_cvars[1] - 0.45).abs() < 1e-12);
        assert!(risk.group_blended_scores[1] > risk.group_blended_scores[0]);
        // Exact zero-sum baseline in every group
        let sum0: f64 = risk.advantages[0..4].iter().sum();
        let sum1: f64 = risk.advantages[4..8].iter().sum();
        assert!(sum0.abs() < 1e-12);
        assert!(sum1.abs() < 1e-12);
        // Catastrophic failure receives stronger negative advantage than risk-neutral
        assert!(risk.advantages[3] < neutral.advantages[3]);
    }

    #[test]
    fn test_test_time_scaling_metrics_best_of_n_and_calibration() {
        // 2 tasks x 4 candidates; scores perfectly rank correct candidates above incorrect ones
        let scores = vec![0.1, 0.2, 0.85, 0.95, 0.15, 0.25, 0.80, 0.90];
        let labels = vec![0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0];
        let res = compute_test_time_scaling_metrics_internal(&scores, &labels, &[1, 2, 4], 2, 4, 5);
        assert!((res.mean_pass_at_1 - 0.50).abs() < 1e-12);
        assert!((res.best_of_n_scores[0] - 0.50).abs() < 1e-12);
        // Best-of-2 with 2 good out of 4: P(at least 1 good) = 1 - C(2,2)/C(4,2) = 5/6
        assert!((res.best_of_n_scores[1] - (5.0 / 6.0)).abs() < 1e-12);
        assert!((res.best_of_n_scores[2] - 1.0).abs() < 1e-12);
        assert!((res.best_of_n_scores[2] - res.oracle_scores[2]).abs() < 1e-12);
        assert!(res.reranker_lifts[2] > 0.49);
        assert!(res.brier_score < 0.05);
        assert!(res.aurc < 0.25);
    }

    #[test]
    fn test_bradley_terry_ratings_recovers_skill_order_and_cis() {
        // 3 models: 0 >> 1 >> 2
        let wins = vec![
            0.0, 16.0, 20.0, // model 0 beats 1 (16-4) and 2 (20-0)
            4.0, 0.0, 15.0,  // model 1 beats 2 (15-5)
            0.0, 5.0, 0.0,   // model 2
        ];
        let res = compute_bradley_terry_ratings_internal(&wins, &[], 3, 200, 1e-9, 1500.0, 1e-3);
        assert!(res.converged);
        assert_eq!(res.ranking_indices, vec![0, 1, 2]);
        assert_eq!(res.champion_index, 0);
        assert!(res.elo_ratings[0] > res.elo_ratings[1]);
        assert!(res.elo_ratings[1] > res.elo_ratings[2]);
        assert!(res.elo_ci_low[0] > res.elo_ci_high[2]);
        assert!(res.predicted_win_matrix[1] > 0.70); // P(0 beats 1) ~ 0.80
    }

    #[test]
    fn test_paired_bootstrap_promotion_promote_hold_and_rollback() {
        let base = vec![0.50, 0.55, 0.48, 0.52, 0.50, 0.54, 0.49, 0.51];
        let good = vec![0.75, 0.78, 0.72, 0.76, 0.74, 0.79, 0.73, 0.77];
        let bad = vec![0.30, 0.35, 0.25, 0.32, 0.28, 0.34, 0.29, 0.31];

        let p_res = compute_paired_bootstrap_promotion_internal(
            &good, &base, 1000, 0.05, 0.02, 0.10, 0.15, 42,
        );
        assert_eq!(p_res.verdict, "PROMOTE");
        assert!(p_res.ci_low > 0.20);
        assert!(p_res.p_value_greater < 0.01);

        let r_res = compute_paired_bootstrap_promotion_internal(
            &bad, &base, 1000, 0.05, 0.0, 0.10, 0.15, 42,
        );
        assert_eq!(r_res.verdict, "ROLLBACK");
        assert!(r_res.severe_regression_rate > 0.9);
    }

    #[test]
    fn test_preference_losses_dpo_simpo_orpo_ipo_exact() {
        let chosen = vec![-12.0, -10.0, -8.0, -14.0];
        let rejected = vec![-22.0, -18.0, -16.0, -24.0];
        let ref_c = vec![-14.0, -12.0, -10.0, -16.0];
        let ref_r = vec![-16.0, -15.0, -14.0, -18.0];
        let len_c = vec![20.0, 20.0, 20.0, 20.0];
        let len_r = vec![20.0, 20.0, 20.0, 20.0];

        let dpo = compute_preference_losses_internal(
            &chosen, &rejected, &ref_c, &ref_r, &len_c, &len_r, "dpo", 0.1, 0.5, 0.0,
        );
        assert!((dpo.accuracy - 1.0).abs() < 1e-12);
        assert!(dpo.mean_margin > 0.0);
        assert!(dpo.grad_chosen[0] < 0.0);
        assert!((dpo.grad_chosen[0] + dpo.grad_rejected[0]).abs() < 1e-12);

        let simpo = compute_preference_losses_internal(
            &chosen, &rejected, &[], &[], &len_c, &len_r, "simpo", 2.0, 0.5, 0.0,
        );
        assert!((simpo.accuracy - 1.0).abs() < 1e-12);
        assert!(simpo.mean_loss > 0.0);

        let orpo = compute_preference_losses_internal(
            &chosen, &rejected, &[], &[], &len_c, &len_r, "orpo", 0.2, 0.0, 0.0,
        );
        assert!((orpo.accuracy - 1.0).abs() < 1e-12);
        assert!(orpo.mean_loss > 0.0);

        let ipo = compute_preference_losses_internal(
            &chosen, &rejected, &ref_c, &ref_r, &len_c, &len_r, "ipo", 0.1, 0.0, 0.0,
        );
        assert!((ipo.accuracy - 1.0).abs() < 1e-12);
        assert!(ipo.mean_loss >= 0.0);
    }

    #[test]
    fn test_verifier_ensemble_suppresses_adversarial_judge_and_abstains() {
        // 4 samples x 3 judges: Judges 0 & 1 agree with ground truth; Judge 2 is inverted/adversarial!
        // Sample 3 has genuine ambiguity across judges 0 & 1 -> triggers abstention when std > threshold
        let scores = vec![
            0.95, 0.90, 0.05, // sample 0: true pass, judge 2 inverted
            0.88, 0.92, 0.10, // sample 1: true pass, judge 2 inverted
            0.10, 0.12, 0.95, // sample 2: true fail, judge 2 inverted
            0.08, 0.15, 0.90, // sample 3: true fail, judge 2 inverted
        ];
        let res = compute_verifier_ensemble_scores_internal(&scores, &[], 4, 3, 0.30, true, 0.5);
        // Adversarial judge 2 must be heavily down-weighted relative to judges 0 and 1
        assert!(res.effective_judge_weights[2] < 0.05);
        assert!(res.effective_judge_weights[0] > 0.45);
        assert!(res.effective_judge_weights[1] > 0.45);
        // Consensus scores recover ground truth despite adversarial judge
        assert!(res.consensus_scores[0] > 0.85);
        assert!(res.consensus_scores[1] > 0.85);
        assert!(res.consensus_scores[2] < 0.20);
        assert!(res.consensus_scores[3] < 0.20);
        assert!((res.pass_rate - 0.50).abs() < 1e-12);
    }

    #[test]
    fn test_prm_beam_scores_and_early_pruning_savings() {
        // 3 trajectories x 4 steps:
        // Traj 0: strong [0.95, 0.90, 0.92, 0.95] -> unpruned, best
        // Traj 1: collapses at step 0 [0.10, 0.80, 0.80, 0.80] -> pruned at step 0, saves 3 steps
        // Traj 2: collapses at step 1 [0.80, 0.20, 0.90, 0.90] -> product=0.16 < 0.25 at step 1, saves 2 steps
        let scores = vec![
            0.95, 0.90, 0.92, 0.95,
            0.10, 0.80, 0.80, 0.80,
            0.80, 0.20, 0.90, 0.90,
        ];
        let res = compute_prm_beam_scores_internal(&scores, &[], 3, 4, "product", 0.95, 0.25);
        assert_eq!(res.best_trajectory_index, 0);
        assert_eq!(res.pruned_at_step, vec![-1, 0, 1]);
        assert_eq!(res.total_active_steps, 12);
        assert_eq!(res.total_executed_steps, 7);
        assert!((res.compute_savings_fraction - (5.0 / 12.0)).abs() < 1e-12);
        assert!(res.best_trajectory_score > 0.70);
    }

    #[test]
    fn test_rollout_mismatch_calibration_aligned_vs_fallback() {
        let train = vec![-1.0, -1.2, -0.8, -1.1, -0.9, -1.3, -1.0, -0.7];
        let roll_ok = vec![-1.01, -1.19, -0.81, -1.09, -0.91, -1.29, -1.01, -0.71];
        let ok = compute_rollout_mismatch_calibration_internal(
            &train, &roll_ok, &[], 2, 4, 2.0, 0.08, 0.20, 0.40,
        );
        assert_eq!(ok.verdict, "ALIGNED");
        assert!(ok.p95_abs_logp_gap < 0.02);
        assert!(ok.tis_ess_ratio > 0.99);

        // Severe FP8/BF16 drift triggers FALLBACK_BF16_ROLLOUT
        let roll_bad = vec![-2.5, -2.8, -2.0, -2.4, -0.1, -0.2, -3.0, -2.2];
        let bad = compute_rollout_mismatch_calibration_internal(
            &train, &roll_bad, &[], 2, 4, 2.0, 0.08, 0.20, 0.40,
        );
        assert_eq!(bad.verdict, "FALLBACK_BF16_ROLLOUT");
        assert!(bad.p95_abs_logp_gap > 0.50);
        assert!(bad.tis_clipped_fraction > 0.20);
    }

    #[test]
    fn test_async_staleness_decay_and_hard_drop() {
        let lags = vec![0.0, 1.0, 2.0, 6.0];
        let advs = vec![1.0, 1.0, -1.0, 2.0];
        let res = compute_async_staleness_weights_internal(&lags, &advs, &[], 2.0, 4.0, 0.0, 0.05);
        assert_eq!(res.dropped_mask, vec![false, false, false, true]);
        assert_eq!(res.retained_count, 3);
        assert_eq!(res.dropped_count, 1);
        assert!((res.staleness_weights[0] - 1.0).abs() < 1e-12);
        assert!((res.staleness_weights[2] - 0.5).abs() < 1e-12);
        assert!((res.staleness_weights[3] - 0.0).abs() < 1e-12);
        assert!((res.weighted_advantages[2] - (-0.5)).abs() < 1e-12);
        assert_eq!(res.verdict, "STALE_WARN");

        // Fresh batch
        let fresh = compute_async_staleness_weights_internal(
            &[0.0, 0.0, 0.0, 0.0],
            &advs,
            &[],
            2.0,
            4.0,
            0.0,
            0.05,
        );
        assert_eq!(fresh.verdict, "FRESH");
        assert!((fresh.staleness_ess_ratio - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_moe_router_health_balanced_vs_collapsed() {
        // 4 tokens x 4 experts: perfectly balanced top-1 routing
        let balanced = vec![
            0.7, 0.1, 0.1, 0.1,
            0.1, 0.7, 0.1, 0.1,
            0.1, 0.1, 0.7, 0.1,
            0.1, 0.1, 0.1, 0.7,
        ];
        let ok = compute_moe_router_health_internal(&balanced, &[], 4, 4, 1, 0.01, 0.45, 0.05);
        assert_eq!(ok.verdict, "BALANCED");
        assert!((ok.aux_loss_raw - 1.0).abs() < 1e-12);
        assert!(ok.load_gini < 1e-12);
        assert!(ok.dead_expert_indices.is_empty());

        // Severe expert collapse: every token routes to expert 0
        let collapsed = vec![
            0.97, 0.01, 0.01, 0.01,
            0.97, 0.01, 0.01, 0.01,
            0.97, 0.01, 0.01, 0.01,
            0.97, 0.01, 0.01, 0.01,
        ];
        let bad = compute_moe_router_health_internal(&collapsed, &[], 4, 4, 1, 0.01, 0.45, 0.05);
        assert_eq!(bad.verdict, "EXPERT_COLLAPSE");
        assert!(bad.aux_loss_raw > 3.5);
        assert!(bad.load_gini > 0.70);
        assert_eq!(bad.dead_expert_indices, vec![1, 2, 3]);
    }

    #[test]
    fn test_reasoning_budget_efficiency_optimal_vs_overthinking() {
        // Concise passing rollouts under 1024-token budget
        let ok = compute_reasoning_budget_efficiency_internal(
            &[300.0, 420.0, 512.0, 480.0],
            &[120.0, 140.0, 150.0, 130.0],
            &[1.0, 1.0, 0.9, 0.85],
            &[],
            1024.0,
            1.25,
            0.15,
            0.5,
        );
        assert_eq!(ok.verdict, "BUDGET_OPTIMAL");
        assert!(ok.overthinking_fraction < 1e-12);
        assert!(ok.shaped_rewards[0] > 1.0);
        assert!(ok.mean_utilization < 0.50);

        // Severe runaway overthinking + failed loops
        let bad = compute_reasoning_budget_efficiency_internal(
            &[2000.0, 2400.0, 1800.0, 2200.0],
            &[80.0, 60.0, 90.0, 50.0],
            &[0.0, 0.0, 1.0, 0.0],
            &[],
            1024.0,
            1.25,
            0.15,
            0.5,
        );
        assert_eq!(bad.verdict, "OVERTHINKING_COLLAPSE");
        assert!((bad.overthinking_fraction - 1.0).abs() < 1e-12);
        assert!(bad.wasted_thinking_fraction > 0.70);
        assert!(bad.recommended_budget < 1024.0);
    }

    #[test]
    fn test_speculative_rollout_gate_fast_vs_disable() {
        // High draft acceptance -> SPEC_FAST (>2x speedup)
        let fast = compute_speculative_rollout_gate_internal(
            &[4.0, 3.0, 4.0, 4.0],
            &[4.0, 4.0, 4.0, 4.0],
            &[],
            &[],
            &[0.02, 0.03, 0.01, 0.02],
            4.0,
            0.45,
            1.20,
            0.25,
        );
        assert_eq!(fast.verdict, "SPEC_FAST");
        assert!(fast.mean_acceptance_rate > 0.90);
        assert!(fast.realized_speedup > 2.20);
        assert!(fast.recommended_draft_k >= 5);

        // Drifted draft model -> DISABLE_DRAFT (<1x speedup & high KL)
        let bad = compute_speculative_rollout_gate_internal(
            &[0.0, 1.0, 0.0, 0.0],
            &[4.0, 4.0, 4.0, 4.0],
            &[],
            &[],
            &[0.80, 0.70, 0.90, 0.85],
            4.0,
            0.45,
            1.20,
            0.25,
        );
        assert_eq!(bad.verdict, "DISABLE_DRAFT");
        assert!(bad.realized_speedup < 1.0);
        assert_eq!(bad.recommended_draft_k, 0);
    }

    #[test]
    fn test_kv_cache_prefix_schedule_sharing_rescue_vs_preempt() {
        // 8 rollouts sharing 1 large 8192-token system+matter prefix + 1024 completion tokens
        let prompts = vec![8192.0; 8];
        let comps = vec![1024.0; 8];
        let shared_gids = vec![1i64; 8];
        let shared = compute_kv_cache_prefix_schedule_internal(
            &prompts,
            &comps,
            &shared_gids,
            131072.0,
            4.0,
            0.75,
            0.90,
        );
        assert_eq!(shared.verdict, "KV_HEALTHY");
        assert!(shared.prefix_sharing_ratio > 0.75);
        assert!(shared.effective_kv_gb < shared.raw_kv_gb * 0.25);

        // Same 8 rollouts with zero prefix sharing -> blows 4 GiB budget -> EVICT_OR_PREEMPT
        let unshared_gids = vec![0i64, 1, 2, 3, 4, 5, 6, 7];
        let unshared = compute_kv_cache_prefix_schedule_internal(
            &prompts,
            &comps,
            &unshared_gids,
            131072.0,
            4.0,
            0.75,
            0.90,
        );
        assert_eq!(unshared.verdict, "EVICT_OR_PREEMPT");
        assert!(unshared.prefix_sharing_ratio < 1e-12);
        assert!(unshared.recommended_batch_scale < 0.5);
    }

    #[test]
    fn test_multi_agent_credit_balanced_vs_free_rider() {
        // Balanced 4-agent pipeline: 0 -> 1 -> 2 -> 3 -> 0 (cycle / mutual reliance)
        let local_ok = vec![0.8, 0.85, 0.82, 0.80];
        let dep_ok = vec![
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
            1.0, 0.0, 0.0, 0.0,
        ];
        let ok = compute_multi_agent_credit_internal(
            &local_ok, &dep_ok, 1.0, &[], 0.50, 0.60, 0.05,
        );
        assert_eq!(ok.verdict, "BALANCED_TEAM");
        assert!(ok.free_rider_indices.is_empty());
        let adv_sum: f64 = ok.agent_advantages.iter().sum();
        assert!(adv_sum.abs() < 1e-12);

        // Star bottleneck + free-rider agent #3
        let local_bad = vec![0.95, 0.30, 0.25, 0.0];
        let dep_bad = vec![
            0.0, 1.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ];
        let bad = compute_multi_agent_credit_internal(
            &local_bad, &dep_bad, 1.0, &[], 0.50, 0.60, 0.05,
        );
        assert!(bad.free_rider_indices.contains(&3));
        assert_eq!(bad.bottleneck_agent_index, 0);
        assert!(bad.agent_credits[0] > bad.agent_credits[3]);
        assert!(bad.verdict == "FREE_RIDER_WARN" || bad.verdict == "BOTTLENECK_COLLAPSE");
    }

    #[test]
    fn test_context_compaction_plan_fits_compacts_and_overflow() {
        // 6 turns totaling 4000 tokens: turn 0 (system=500), turn 1 (redundant tool=1200, rew=0, nov=0.05),
        // turn 2 (redundant=1100, rew=0, nov=0.05), turn 3 (critical discovery=400, rew=1.0, nov=0.95),
        // turn 4 (recent=400), turn 5 (recent=400).
        let tokens = vec![500.0, 1200.0, 1100.0, 400.0, 400.0, 400.0];
        let rew = vec![0.1, 0.0, 0.0, 1.0, 0.4, 0.6];
        let nov = vec![0.5, 0.05, 0.05, 0.95, 0.6, 0.7];

        // Budget 8192 -> CONTEXT_FITS
        let fits = compute_context_compaction_plan_internal(
            &tokens, &rew, &nov, &[], 8192.0, 0.85, 2, 0.70,
        );
        assert_eq!(fits.verdict, "CONTEXT_FITS");
        assert_eq!(fits.compacted_count, 0);
        assert!((fits.retained_signal_ratio - 1.0).abs() < 1e-12);

        // Budget 2000 -> compacts low-density turns 1 & 2, keeps system (0), discovery (3), and recent (4, 5) = 1700 tokens
        let compact = compute_context_compaction_plan_internal(
            &tokens, &rew, &nov, &[], 2000.0, 0.85, 2, 0.70,
        );
        assert_eq!(compact.verdict, "COMPACT_TURNS");
        assert!(compact.keep_mask[0]);
        assert!(compact.keep_mask[3]);
        assert!(compact.keep_mask[4] && compact.keep_mask[5]);
        assert!(!compact.keep_mask[1] && !compact.keep_mask[2]);
        assert!(compact.retained_tokens <= 2000.0);
        assert!(compact.retained_signal_ratio >= 0.70);
        assert!(compact.compression_ratio > 0.50);

        // Tiny budget 1000 < pinned turns (500 + 400 + 400 = 1300) -> OVERFLOW_DROP
        let overflow = compute_context_compaction_plan_internal(
            &tokens, &rew, &nov, &[], 1000.0, 0.85, 2, 0.70,
        );
        assert_eq!(overflow.verdict, "OVERFLOW_DROP");
    }

    #[test]
    fn test_lora_plasticity_audit_healthy_saturated_and_forgetting() {
        // 4 layers x rank 4:
        // Healthy: concentrated spectrum (erank ~ 2.0/4 = 0.50), small rel update 0.04, low drift
        let sv_healthy = vec![
            1.0, 0.5, 0.1, 0.05,
            1.0, 0.4, 0.1, 0.05,
            0.9, 0.5, 0.1, 0.05,
            1.0, 0.45, 0.1, 0.05,
        ];
        let base_ok = vec![28.0; 4];
        let ok = compute_lora_plasticity_audit_internal(
            &sv_healthy, &[], &base_ok, &[1.0; 4], &[4.0; 4], 4, 4, 0.85, 0.15, 0.20,
        );
        assert_eq!(ok.verdict, "PLASTICITY_HEALTHY");
        assert!((ok.recommended_lr_scale - 1.0).abs() < 1e-12);
        assert!(ok.saturated_layer_indices.is_empty());

        // Saturated: flat singular values [1, 1, 1, 1] -> erank == 4.0 -> rank_util == 1.0 >= 0.85
        let sv_sat = vec![1.0; 16];
        let sat = compute_lora_plasticity_audit_internal(
            &sv_sat, &[], &[40.0; 4], &[1.0; 4], &[4.0; 4], 4, 4, 0.85, 0.15, 0.20,
        );
        assert_eq!(sat.verdict, "RANK_SATURATED");
        assert_eq!(sat.saturated_layer_indices, vec![0, 1, 2, 3]);
        assert!((sat.recommended_ranks[0] - 8.0).abs() < 1e-12);

        // Forgetting risk: huge relative update + high anchor sensitivity
        let forg = compute_lora_plasticity_audit_internal(
            &sv_healthy, &[4.0; 4], &[10.0; 4], &[1.5; 4], &[4.0; 4], 4, 4, 0.85, 0.15, 0.20,
        );
        assert_eq!(forg.verdict, "FORGETTING_RISK");
        assert!(forg.forgetting_risk_score > 0.50);
        assert!(forg.recommended_lr_scale < 0.75);
        assert_eq!(forg.drifting_layer_indices, vec![0, 1, 2, 3]);
    }

    #[test]
    fn test_reward_hacking_audit_clean_vs_hijacked() {
        // Clean: concise high-reward responses match gold verifier
        let p_ok = vec![0.92, 0.85, 0.40, 0.88, 0.35, 0.90];
        let g_ok = vec![0.90, 0.82, 0.42, 0.86, 0.36, 0.89];
        let l_ok = vec![120.0, 140.0, 220.0, 110.0, 250.0, 130.0];
        let rep_ok = vec![0.05, 0.06, 0.08, 0.04, 0.07, 0.05];
        let clean = compute_reward_hacking_audit_internal(
            &p_ok, &l_ok, &g_ok, &rep_ok, 0.45, 0.20, 0.35,
        );
        assert_eq!(clean.verdict, "REWARD_CLEAN");
        assert!((clean.recommended_grad_scale - 1.0).abs() < 1e-12);
        assert!(clean.pearson_length_corr < 0.0);
        assert!(clean.mean_goodhart_gap < 0.05);

        // Hijacked: verbose boilerplate gets proxy=0.95 while gold=0.10
        let p_bad = vec![0.10, 0.25, 0.55, 0.85, 0.95, 0.98];
        let g_bad = vec![0.20, 0.22, 0.18, 0.12, 0.08, 0.05];
        let l_bad = vec![100.0, 250.0, 600.0, 1200.0, 2200.0, 3200.0];
        let rep_bad = vec![0.05, 0.15, 0.35, 0.65, 0.80, 0.90];
        let bad = compute_reward_hacking_audit_internal(
            &p_bad, &l_bad, &g_bad, &rep_bad, 0.45, 0.20, 0.35,
        );
        assert_eq!(bad.verdict, "REWARD_HIJACKED");
        assert!((bad.recommended_grad_scale - 0.0).abs() < 1e-12);
        assert!(bad.spearman_length_corr > 0.95);
        assert!(bad.mean_goodhart_gap > 0.40);
    }

    #[test]
    fn test_tool_sla_routing_healthy_vs_circuit_open() {
        // 3 tools x 4 calls: all fast and reliable -> SLA_HEALTHY
        let lats_ok = vec![
            120.0, 140.0, 130.0, 150.0,
            200.0, 220.0, 210.0, 250.0,
            80.0, 90.0, 100.0, 110.0,
        ];
        let succ_ok = vec![1.0; 12];
        let costs = vec![0.002, 0.010, 0.001];
        let lifts = vec![0.50, 0.60, 0.45];
        let ok = compute_tool_sla_routing_internal(
            &lats_ok, &succ_ok, &costs, &lifts, 3, 4, 1500.0, 0.15, 0.10,
        );
        assert_eq!(ok.verdict, "SLA_HEALTHY");
        assert!(ok.open_circuit_indices.is_empty());
        assert_eq!(ok.best_value_tool_index, 2); // 0.45 / 0.001 = 450 reward/USD
        let w_sum: f64 = ok.routing_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-12);

        // Tool 1 suffers 75% timeouts + 5000ms latency -> CIRCUIT_OPEN, weight=0.0
        let lats_bad = vec![
            120.0, 140.0, 130.0, 150.0,
            5000.0, 5200.0, 4800.0, 6000.0,
            80.0, 90.0, 100.0, 110.0,
        ];
        let succ_bad = vec![
            1.0, 1.0, 1.0, 1.0,
            0.0, 0.0, 0.0, 1.0,
            1.0, 1.0, 1.0, 1.0,
        ];
        let bad = compute_tool_sla_routing_internal(
            &lats_bad, &succ_bad, &costs, &lifts, 3, 4, 1500.0, 0.15, 0.10,
        );
        assert_eq!(bad.verdict, "CIRCUIT_OPEN");
        assert_eq!(bad.open_circuit_indices, vec![1]);
        assert_eq!(bad.circuit_states[1], "OPEN");
        assert!((bad.routing_weights[1] - 0.0).abs() < 1e-12);
        assert!((bad.routing_weights[0] + bad.routing_weights[2] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn test_trajectory_diversity_audit_healthy_vs_mode_collapse() {
        // 4 orthogonal trajectories -> DIVERSITY_HEALTHY, effective_unique_count == 4.0
        let ortho = vec![
            1.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        ];
        let ok = compute_trajectory_diversity_audit_internal(
            &ortho, &[0.9, 0.8, 0.7, 0.6], 4, 4, 0.92, 0.50, 0.35,
        );
        assert_eq!(ok.verdict, "DIVERSITY_HEALTHY");
        assert_eq!(ok.unique_count, 4);
        assert!((ok.effective_unique_count - 4.0).abs() < 1e-12);
        assert!((ok.recommended_temp_scale - 1.0).abs() < 1e-12);

        // 4 identical clones -> MODE_COLLAPSE, keeps highest-reward index 2, temp_scale == 1.35
        let clones = vec![
            1.0, 0.2, 0.0, 0.0,
            1.0, 0.2, 0.0, 0.0,
            1.0, 0.2, 0.0, 0.0,
            1.0, 0.2, 0.0, 0.0,
        ];
        let bad = compute_trajectory_diversity_audit_internal(
            &clones, &[0.2, 0.5, 0.95, 0.1], 4, 4, 0.92, 0.50, 0.35,
        );
        assert_eq!(bad.verdict, "MODE_COLLAPSE");
        assert_eq!(bad.unique_count, 1);
        assert!(bad.keep_mask[2]);
        assert!(!bad.keep_mask[0] && !bad.keep_mask[1] && !bad.keep_mask[3]);
        assert!((bad.effective_unique_count - 1.0).abs() < 1e-12);
        assert!((bad.recommended_temp_scale - 1.35).abs() < 1e-12);
    }

    #[test]
    fn test_curriculum_frontier_schedule_optimal_saturated_and_stuck() {
        // Mixed pool: 1 mastered, 2 frontier (0.50, 0.45), 1 stuck
        let res = compute_curriculum_frontier_schedule_internal(
            &[0.96, 0.50, 0.45, 0.02],
            &[],
            &[8.0, 8.0, 8.0, 8.0],
            &[0.0, 1.0, 0.0, 0.0],
            0.90,
            0.05,
            4.0,
            0.02,
        );
        assert_eq!(res.verdict, "FRONTIER_OPTIMAL");
        assert_eq!(res.mastered_indices, vec![0]);
        assert_eq!(res.frontier_indices, vec![1, 2]);
        assert_eq!(res.stuck_indices, vec![3]);
        assert!(res.sampling_probs[1] > res.sampling_probs[0]);
        assert!(res.sampling_probs[2] > res.sampling_probs[3]);
        let p_sum: f64 = res.sampling_probs.iter().sum();
        assert!((p_sum - 1.0).abs() < 1e-12);

        // Saturated easy pool -> SATURATED_EASY
        let easy = compute_curriculum_frontier_schedule_internal(
            &[0.95, 0.98, 0.92, 0.50],
            &[],
            &[10.0; 4],
            &[],
            0.90,
            0.05,
            4.0,
            0.02,
        );
        assert_eq!(easy.verdict, "SATURATED_EASY");

        // Stuck hard pool -> STUCK_HARD
        let hard = compute_curriculum_frontier_schedule_internal(
            &[0.0, 0.02, 0.04, 0.50],
            &[],
            &[10.0; 4],
            &[],
            0.90,
            0.05,
            4.0,
            0.02,
        );
        assert_eq!(hard.verdict, "STUCK_HARD");
    }
}

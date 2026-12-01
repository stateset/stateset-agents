"""The group-advantage, Dr. GRPO, CISPO, and hierarchical binary rubric
accelerators (Rust kernel and NumPy/Python fallback) must agree bit-for-bit
with ``objectives`` and ``rubric_reward``."""

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from stateset_agents.core import rust_accelerator  # noqa: E402
from stateset_agents.rewards.rubric_reward import (  # noqa: E402
    CriterionVerdict,
    RubricRewardConfig,
    score_rubric_verdicts,
)
from stateset_agents.training import objectives as O  # noqa: E402


@pytest.mark.parametrize(
    "rewards",
    [
        [0.1, 0.9, 0.4, 0.4, 0.7],
        [1.0, 0.0, 1.0, 0.0],
        [0.5, 0.5, 0.5],  # constant group -> zeros, never NaN
    ],
)
def test_accelerator_group_advantages_match_group_norm(rewards):
    got = rust_accelerator.compute_group_advantages(np.asarray([rewards]), "mean", True)
    want = O.compute_advantages(
        torch.tensor(rewards),
        torch.zeros(len(rewards), dtype=torch.long),
        O.OBJECTIVES["grpo"],
    )
    torch.testing.assert_close(
        torch.tensor(np.asarray(got).reshape(-1), dtype=torch.float32),
        want,
        atol=1e-6,
        rtol=0,
    )


@pytest.mark.parametrize(
    "groups",
    [
        [[0.1, 0.9, 0.4, 0.6], [1.0, 0.0, 0.5, 0.5]],
        [[0.75, 0.75, 0.75]],
        [[0.8]],  # single-element group -> 0.0
    ],
)
def test_accelerator_dr_grpo_advantages_match_objectives(groups):
    arr = np.asarray(groups, dtype=np.float64)
    got = rust_accelerator.compute_dr_grpo_advantages(arr)
    flat_rewards = torch.tensor(arr.reshape(-1), dtype=torch.float32)
    group_ids = torch.tensor(
        [g for g, row in enumerate(groups) for _ in row], dtype=torch.long
    )
    want = O.compute_advantages(flat_rewards, group_ids, O.OBJECTIVES["dr_cispo"])
    torch.testing.assert_close(
        torch.tensor(got, dtype=torch.float32), want, atol=1e-6, rtol=0
    )


def test_accelerator_cispo_surrogate_and_batch_loss_match_objectives():
    torch.manual_seed(7)
    logp_cur = -torch.rand(4, 6, dtype=torch.float64) * 2.5 - 0.1
    logp_old = logp_cur + torch.randn(4, 6, dtype=torch.float64) * 1.5
    mask = torch.tensor(
        [
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    rewards = torch.tensor([1.0, 0.2, 0.8, 0.0], dtype=torch.float64)
    group_ids = torch.tensor([0, 0, 0, 0], dtype=torch.long)
    obj = O.OBJECTIVES["dr_cispo"].with_(max_completion_length=12)

    adv = O.compute_advantages(rewards, group_ids, obj)
    ratios = torch.exp(
        torch.clamp(logp_cur - logp_old, -obj.ratio_clamp, obj.ratio_clamp)
    )
    want_surr = O.surrogate(obj, ratios, adv.unsqueeze(-1), logp_cur)
    got_surr = rust_accelerator.compute_cispo_surrogate(
        ratios.numpy().reshape(-1),
        adv.unsqueeze(-1).expand_as(ratios).numpy().reshape(-1),
        logp_cur.numpy().reshape(-1),
        is_cap=obj.is_cap,
    ).reshape(4, 6)
    np.testing.assert_allclose(got_surr, want_surr.numpy(), atol=1e-10, rtol=0)

    want_res = O.policy_loss(
        logp_cur=logp_cur,
        logp_old=logp_old,
        mask=mask,
        advantages=adv,
        group_ids=group_ids,
        objective=obj,
    )
    got_loss, got_clip, got_ratio = rust_accelerator.compute_dr_cispo_batch_loss(
        logp_cur.numpy(),
        logp_old.numpy(),
        adv.numpy(),
        mask.numpy(),
        is_cap=obj.is_cap,
        ratio_clamp=obj.ratio_clamp,
        max_completion_length=12,
    )
    assert got_loss == pytest.approx(float(want_res.loss.item()), abs=1e-6)
    assert got_ratio == pytest.approx(float(want_res.metrics["ratio_mean"]), abs=1e-6)
    assert got_clip == pytest.approx(float(want_res.metrics["clip_fraction"]), abs=1e-6)


def test_accelerator_hierarchical_rubric_matches_rubric_reward():
    cases = [
        ([True, True, True, False], ["clause", "clause", "notice", "notice"]),
        ([True, True, True, True], ["clause", "clause", "notice", "notice"]),
        ([False, False, False], ["a", "b", "c"]),
        ([], []),
    ]
    cfg = RubricRewardConfig()
    batch_p = []
    batch_g = []
    expected_rewards = []
    for passed, groups in cases:
        verdicts = [
            CriterionVerdict(criterion_id=f"c{i}", issue_group=g, passed=p)
            for i, (p, g) in enumerate(zip(passed, groups, strict=False))
        ]
        want = score_rubric_verdicts(verdicts, cfg)
        got = rust_accelerator.score_hierarchical_rubric(
            passed,
            groups,
            criteria_weight=cfg.criteria_weight,
            issue_group_weight=cfg.issue_group_weight,
            all_pass_bonus=cfg.all_pass_bonus,
        )
        for key in (
            "reward",
            "criteria_passed",
            "criteria_total",
            "criteria_fraction",
            "issue_groups_passed",
            "issue_groups_total",
            "issue_group_fraction",
            "all_criteria_passed",
            "all_pass_bonus_awarded",
            "length_penalty",
        ):
            assert (
                got[key] == want[key]
            ), f"Mismatch on {key}: {got[key]} != {want[key]}"
        assert got["length_penalty"] == 0.0
        batch_p.append(passed)
        batch_g.append(groups)
        expected_rewards.append(want["reward"])

    got_batch = rust_accelerator.batch_score_hierarchical_rubrics(batch_p, batch_g)
    np.testing.assert_allclose(got_batch, np.asarray(expected_rewards), atol=1e-9)


def test_rust_and_numpy_fallback_parity_when_extension_installed(monkeypatch):
    """When stateset_rl_core is installed, Rust and pure-Python fallback must match bit-for-bit."""
    pytest.importorskip("stateset_rl_core")
    assert rust_accelerator.is_rust_available() is True

    groups = np.asarray([[0.2, 0.8, 1.0, 0.0], [0.5, 0.1, 0.9, 0.5]], dtype=np.float64)
    ratios = np.asarray([0.8, 1.2, 7.5, 12.0], dtype=np.float64)
    adv = np.asarray([0.5, -0.3, 0.9, -0.7], dtype=np.float64)
    logp = np.asarray([-1.2, -0.4, -2.1, -0.8], dtype=np.float64)

    rust_dr = rust_accelerator.compute_dr_grpo_advantages(groups)
    rust_cispo = rust_accelerator.compute_cispo_surrogate(ratios, adv, logp, is_cap=5.0)
    rust_rubric = rust_accelerator.score_hierarchical_rubric(
        [True, True, False, True], ["g1", "g1", "g2", "g2"]
    )

    monkeypatch.setattr(rust_accelerator, "_RUST_AVAILABLE", False)
    py_dr = rust_accelerator.compute_dr_grpo_advantages(groups)
    py_cispo = rust_accelerator.compute_cispo_surrogate(ratios, adv, logp, is_cap=5.0)
    py_rubric = rust_accelerator.score_hierarchical_rubric(
        [True, True, False, True], ["g1", "g1", "g2", "g2"]
    )

    np.testing.assert_allclose(rust_dr, py_dr, atol=1e-12)
    np.testing.assert_allclose(rust_cispo, py_cispo, atol=1e-12)
    assert rust_rubric == py_rubric


def test_full_rust_accelerator_surface_and_python_fallback_parity(monkeypatch):
    """Exercise every rust_accelerator API under both Rust and pure-Python fallback."""
    rewards_2d = np.asarray([[1.0, 2.0, 3.0, 4.0], [0.5, 1.5, 2.5, 3.5]])
    r1 = np.asarray([1.0, 0.5, 2.0, -0.5])
    v1 = np.asarray([0.5, 0.5, 0.5, 0.5, 0.0])
    lp_new = np.asarray([-10.0, -12.0, -11.0])
    lp_old = np.asarray([-10.5, -11.5, -11.0])
    seq_lens = np.asarray([50, 60, 55])
    ratios = np.asarray([0.8, 1.0, 1.35])
    adv = np.asarray([1.0, -0.5, 0.8])
    lp_cur_2d = np.asarray([[-1.0, -0.5], [-2.0, -1.0]])
    lp_old_2d = np.asarray([[-1.0, -0.5], [-4.5, -1.0]])
    mask_2d = np.asarray([[1.0, 1.0], [1.0, 0.0]])
    adv_1d = np.asarray([1.0, -1.0])

    def _run_all() -> dict[str, object]:
        norm_cls = rust_accelerator.RunningRewardNormalizer()
        norm_out = norm_cls.normalize(r1)
        norm_cls.reset()
        return {
            "grp_mean": rust_accelerator.compute_group_advantages(
                rewards_2d, "mean", True
            ),
            "grp_med": rust_accelerator.compute_group_advantages(
                rewards_2d, "median", False
            ),
            "grp_min": rust_accelerator.compute_group_advantages(
                rewards_2d, "min", False
            ),
            "dr_grpo": rust_accelerator.compute_dr_grpo_advantages(rewards_2d),
            "gae": rust_accelerator.compute_gae(r1, v1, 0.99, 0.95),
            "batch_gae": rust_accelerator.batch_compute_gae(
                [r1, r1 * 0.5], [v1, v1], 0.99, 0.95
            ),
            "norm": norm_out,
            "clip": rust_accelerator.clip_rewards(r1, 0.0, 1.5),
            "gspo_r": rust_accelerator.compute_gspo_importance_ratios(
                lp_new, lp_old, seq_lens
            ),
            "gspo_c": rust_accelerator.apply_gspo_clipping(ratios, adv, 3e-4, 4e-4),
            "ppo": rust_accelerator.compute_ppo_surrogate(ratios, adv, 0.2),
            "cispo_b": rust_accelerator.compute_dr_cispo_batch_loss(
                lp_cur_2d,
                lp_old_2d,
                adv_1d,
                mask_2d,
                is_cap=5.0,
                max_completion_length=4,
            ),
            "stats": rust_accelerator.compute_reward_statistics([1.0, 2.0, 3.0, 4.0]),
            "stats_empty": rust_accelerator.compute_reward_statistics([]),
            "batch_rubric": rust_accelerator.batch_score_hierarchical_rubrics(
                [[True, False], [True, True]], [["a", "b"], ["a", "a"]]
            ),
            "batch_rubric_matrix": rust_accelerator.batch_score_hierarchical_rubrics(
                np.asarray([[True, True, False, True], [True, True, True, True]]),
                np.asarray([0, 0, 1, 1], dtype=np.int64),
            ),
        }

    primary = _run_all()
    monkeypatch.setattr(rust_accelerator, "_RUST_AVAILABLE", False)
    fallback = _run_all()

    for key in (
        "grp_mean",
        "grp_med",
        "grp_min",
        "dr_grpo",
        "gae",
        "norm",
        "clip",
        "gspo_r",
        "gspo_c",
        "ppo",
        "batch_rubric",
        "batch_rubric_matrix",
    ):
        np.testing.assert_allclose(primary[key], fallback[key], atol=1e-9)
    for a, b in zip(primary["batch_gae"], fallback["batch_gae"], strict=True):
        np.testing.assert_allclose(a, b, atol=1e-9)
    np.testing.assert_allclose(primary["cispo_b"], fallback["cispo_b"], atol=1e-9)
    assert primary["stats"]["mean"] == pytest.approx(fallback["stats"]["mean"])
    assert fallback["stats_empty"]["mean"] == 0.0
    # Exercise 1D fallback shapes & empty inputs
    assert rust_accelerator.compute_dr_grpo_advantages(np.array([])).size == 0
    assert rust_accelerator.compute_group_advantages(
        np.array([1.0, 3.0]), "mean", False
    ).tolist() == [-1.0, 1.0]
    assert rust_accelerator.compute_dr_cispo_batch_loss(
        np.empty((0, 0)), np.empty((0, 0)), np.array([]), np.empty((0, 0))
    ) == (0.0, 0.0, 1.0)


@pytest.mark.parametrize("estimator", ["k1", "k2", "k3"])
def test_token_kl_divergence_matches_objectives_and_fallback_parity(
    estimator: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(123)
    # Test both small (scalar path) and large (>= 16384 Rayon parallel path)
    for shape in ((4, 8), (128, 256)):
        lp_cur = -rng.random(shape, dtype=np.float64) * 3.0 - 0.1
        lp_ref = lp_cur + rng.normal(0.0, 0.7, size=shape)
        mask = (rng.random(shape) > 0.2).astype(np.float64)

        rust_out = rust_accelerator.compute_token_kl_divergence(
            lp_cur, lp_ref, mask, estimator=estimator
        )
        monkeypatch.setattr(rust_accelerator, "_RUST_AVAILABLE", False)
        py_out = rust_accelerator.compute_token_kl_divergence(
            lp_cur, lp_ref, mask, estimator=estimator
        )
        monkeypatch.undo()

        assert rust_out[2] == py_out[2] == int(np.sum(mask > 0.0))
        assert rust_out[0] == pytest.approx(py_out[0], abs=1e-12)
        assert rust_out[1] == pytest.approx(py_out[1], abs=1e-12)

        if estimator == "k3" and shape == (4, 8):
            t_cur = torch.tensor(lp_cur, dtype=torch.float64)
            t_ref = torch.tensor(lp_ref, dtype=torch.float64)
            t_mask = torch.tensor(mask, dtype=torch.float64)
            d = torch.clamp(t_ref - t_cur, -20.0, 20.0)
            k3 = torch.exp(d) - d - 1.0
            want_mean = float((k3 * t_mask).sum().item() / t_mask.sum().item())
            assert rust_out[0] == pytest.approx(want_mean, abs=1e-12)

    # 1D, mask=None, all-zero mask, empty & error handling
    m1, mx1, n1 = rust_accelerator.compute_token_kl_divergence(
        np.array([-1.0, -2.0]), np.array([-1.0, -2.0])
    )
    assert (m1, mx1, n1) == (0.0, 0.0, 2)
    assert rust_accelerator.compute_token_kl_divergence(
        np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0))
    ) == (0.0, 0.0, 0)
    assert rust_accelerator.compute_token_kl_divergence(
        np.array([[-1.0, -2.0]]),
        np.array([[-1.5, -2.5]]),
        np.zeros((1, 2)),
    ) == (0.0, 0.0, 0)
    with pytest.raises(ValueError, match="Unsupported KL estimator"):
        rust_accelerator.compute_token_kl_divergence(
            np.array([[-1.0]]), np.array([[-1.0]]), estimator="k99"
        )
    with pytest.raises(ValueError, match="Shape mismatch"):
        rust_accelerator.compute_token_kl_divergence(np.zeros((2, 3)), np.zeros((2, 4)))


def test_sequence_ratio_stats_parity_and_ess_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # On-policy invariants
    lp = np.asarray([[-1.0, -0.5, -2.0], [-1.5, -0.8, -0.2]], dtype=np.float64)
    mask = np.asarray([[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    on = rust_accelerator.compute_sequence_ratio_stats(lp, lp, mask)
    assert on["active_tokens"] == 5
    assert on["ratio_mean"] == pytest.approx(1.0, abs=1e-12)
    assert on["ratio_max"] == pytest.approx(1.0, abs=1e-12)
    assert on["clip_fraction"] == pytest.approx(0.0, abs=1e-12)
    assert on["cispo_cap_fraction"] == pytest.approx(0.0, abs=1e-12)
    assert on["effective_sample_size"] == pytest.approx(5.0, abs=1e-12)
    assert on["gspo_mean_seq_ratio"] == pytest.approx(1.0, abs=1e-12)

    # Off-policy small & large (>= 16384 Rayon parallel) Rust vs NumPy parity
    rng = np.random.default_rng(77)
    for shape in ((4, 6), (128, 256)):
        lp_cur = -rng.random(shape, dtype=np.float64) * 3.0 - 0.1
        lp_old = lp_cur + rng.normal(0.0, 0.9, size=shape)
        m = (rng.random(shape) > 0.15).astype(np.float64)

        rust_s = rust_accelerator.compute_sequence_ratio_stats(
            lp_cur, lp_old, m, clip_low=0.2, clip_high=0.28, is_cap=5.0
        )
        monkeypatch.setattr(rust_accelerator, "_RUST_AVAILABLE", False)
        py_s = rust_accelerator.compute_sequence_ratio_stats(
            lp_cur, lp_old, m, clip_low=0.2, clip_high=0.28, is_cap=5.0
        )
        monkeypatch.undo()

        assert rust_s["active_tokens"] == py_s["active_tokens"]
        for key in (
            "ratio_mean",
            "ratio_max",
            "clip_fraction",
            "cispo_cap_fraction",
            "effective_sample_size",
            "gspo_mean_seq_ratio",
        ):
            assert float(rust_s[key]) == pytest.approx(
                float(py_s[key]), rel=1e-11, abs=1e-11
            )

    # Empty, all-masked, & mismatch guards
    empty = rust_accelerator.compute_sequence_ratio_stats(
        np.empty((0, 0)), np.empty((0, 0)), np.empty((0, 0))
    )
    assert empty["active_tokens"] == 0 and empty["ratio_mean"] == 1.0
    zeroed = rust_accelerator.compute_sequence_ratio_stats(lp, lp, np.zeros_like(lp))
    assert zeroed["active_tokens"] == 0 and zeroed["effective_sample_size"] == 0.0
    with pytest.raises(ValueError, match="Shape mismatch"):
        rust_accelerator.compute_sequence_ratio_stats(
            np.zeros((2, 3)), np.zeros((2, 4))
        )

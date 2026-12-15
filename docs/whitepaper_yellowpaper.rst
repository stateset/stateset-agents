Whitepaper & Yellow Paper
=========================

StateSet Agents ``v1.17.0`` ships both an architectural **Technical Whitepaper
(v2)** and a formal **Yellow Paper** specifying exact equations, state machines,
and fail-closed verification contracts.

* **Whitepaper v2 (Markdown):** `docs/WHITEPAPER_V2.md <https://github.com/stateset/stateset-agents/blob/master/docs/WHITEPAPER_V2.md>`_
* **Yellow Paper (Markdown):** `docs/YELLOWPAPER.md <https://github.com/stateset/stateset-agents/blob/master/docs/YELLOWPAPER.md>`_
* **Historical v1 Whitepaper (v0.13.4):** `docs/WHITEPAPER.md <https://github.com/stateset/stateset-agents/blob/master/docs/WHITEPAPER.md>`_

Whitepaper v2 Highlights
------------------------

* **Closed-Loop Post-Deployment Flywheel:** Production OTLP traces →
  ``AdaptiveDifficultyCurriculum`` → 7-domain verifiable MCP sandboxes →
  memory-efficient RL → ``OnlineRewardHackingGuard`` → zero-downtime vLLM /
  River / Tinker serving.
* **Open-Weight RL Engine:** 12 declarative ``PolicyObjective`` presets, cached
  Triton forward+backward SRAM kernels, MoE router load-balancing, FP8
  TIS/IcePop precision correction, and fail-safe vLLM Level-1 sleep/wake sync.
* **Honest Evidence Discipline:** Strictly separates measured GPU benchmarks,
  live hardware proofs, microbenchmarks, analytical projections, and CPU
  synthetic proof-of-life checks per ``docs/BENCHMARKS.md``.

Yellow Paper Formal Coverage
----------------------------

* **Policy Objective Algebra:** Closed-form equations across
  ``Advantage × Ratio × Clip × Aggregate × KL`` with numerical stability clamps.
* **Triton Forward + Backward Derivation:** Exact 2-pass online log-sum-exp and
  analytical SRAM backward law for joint log-probability and entropy gradients.
* **Safety Automata:** Formal state transitions for fail-safe vLLM sleep/wake,
  Step-0 CAA masked projection and rollback, online reward-hacking circuit-breaker,
  rollback-safe snapshot monotonicity, and the fail-closed ``a_plus_gate.py``
  publication contract.

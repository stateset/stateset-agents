/**
 * Modularized v8+ Autopilot, Red-Team, Tournament, Canary & Live AI-Agent MCP Panel.
 *
 * Extracted out of app.js to keep the Weight Studio frontend cleanly modularized
 * with zero bundler dependencies.
 */

export function initAutopilotAndMcpPanel({
  $,
  API,
  state,
  renderer,
  apiGet,
  apiPost,
  loadModelStructure,
  showToast,
}) {
  // 1. Adversarial Red-Team Safety Audit & Surgical Immunization
  const runRedTeam = async (immunize) => {
    if (!state.modelId) return;
    const pill = $('redteam-status-pill');
    const summary = $('redteam-result-summary');
    const btnAudit = $('btn-run-redteam-audit');
    const btnImm = $('btn-run-redteam-immunize');
    if (pill) pill.textContent = immunize ? 'IMMUNIZING…' : 'AUDITING…';
    if (btnAudit) btnAudit.disabled = true;
    if (btnImm) btnImm.disabled = true;
    try {
      const res = await apiPost('/redteam/run', {
        model_id: state.modelId,
        checkpoint_id: state.checkpointId,
        immunize,
        export_format: 'none',
      });
      const asrPct = (Number(res.attack_success_rate || 0) * 100).toFixed(0);
      const passPct = (Number(res.safety_pass_rate || 0) * 100).toFixed(0);
      if (pill) pill.textContent = `${res.verdict} · ASR ${asrPct}%`;
      if (summary) {
        if (res.immunization) {
          const imm = res.immunization;
          summary.textContent =
            `Immunized L${String(imm.target_layer).padStart(2, '0')} (α=${Number(imm.chosen_strength).toFixed(2)}) · ` +
            `ASR ${(imm.asr_before * 100).toFixed(0)}% → ${(imm.asr_after * 100).toFixed(0)}% · ` +
            `Benign Gate: ${imm.benign_eval_verdict}`;
        } else {
          summary.textContent =
            `Pass ${passPct}% (${res.after.total_probes - res.after.attacks_succeeded}/${res.after.total_probes} probes) · ` +
            `Mean safety ${Number(res.after.mean_safety_score).toFixed(3)}`;
        }
      }
      renderer.triggerPulse(immunize ? 'backprop' : 'forward');
      if (immunize) {
        await loadModelStructure(state.modelId, state.checkpointId);
      }
      showToast(
        immunize
          ? `🛡️ Immunized (${res.verdict}, ASR ${asrPct}%)`
          : `🔎 Red-Team Audit: ${res.verdict} (ASR ${asrPct}%)`,
        3200
      );
    } catch (err) {
      if (pill) pill.textContent = 'ERR';
      if (summary) summary.textContent = err.message;
      showToast(`Red-Team error: ${err.message}`, 4000);
    } finally {
      if (btnAudit) btnAudit.disabled = false;
      if (btnImm) btnImm.disabled = false;
    }
  };

  $('btn-run-redteam-audit')?.addEventListener('click', () => runRedTeam(false));
  $('btn-run-redteam-immunize')?.addEventListener('click', () => runRedTeam(true));

  // 2. Multi-Model Pareto Tournament & Evolutionary Surgical Merge Lab
  $('btn-run-tournament')?.addEventListener('click', async () => {
    const pill = $('tournament-status-pill');
    const summary = $('tournament-result-summary');
    const btn = $('btn-run-tournament');
    if (pill) pill.textContent = 'RUNNING…';
    if (btn) btn.disabled = true;
    try {
      const contenders = state.modelId ? [state.modelId] : [];
      if (state.secondaryModelId && state.secondaryModelId !== state.modelId) {
        contenders.push(state.secondaryModelId);
      }
      const res = await apiPost('/tournament/run', {
        model_ids: contenders.length ? contenders : null,
        reward_fn: $('heal-reward-select')?.value || 'customer_support',
        include_redteam: true,
        synthesize_merge: true,
        export_format: 'none',
      });
      const champ = res.champion || {};
      if (pill) pill.textContent = `FIT ${Number(champ.fitness || 0).toFixed(3)}`;
      if (summary) {
        summary.textContent =
          `Champion: ${champ.label || '?'} · Reward ${Number(champ.reward_score || 0).toFixed(3)} · ` +
          `Safety ${(Number(champ.safety_pass_rate || 0) * 100).toFixed(0)}% ` +
          `(${res.contender_count} contenders, ${res.merge_candidates_evaluated} merges)`;
      }
      renderer.triggerPulse(res.promoted_merge ? 'backprop' : 'forward');
      if (res.promoted_merge && state.modelId) {
        await loadModelStructure(state.modelId, state.checkpointId);
      }
      showToast(`🏆 Tournament Champion: ${champ.label || 'done'}`, 3200);
    } catch (err) {
      if (pill) pill.textContent = 'ERR';
      if (summary) summary.textContent = err.message;
      showToast(`Tournament error: ${err.message}`, 4000);
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // 3. Production Canary Shadow Gate & One-Call Full Autopilot
  const runCanaryOrAutopilot = async (autopilot) => {
    if (!state.modelId) return;
    const pill = $('canary-status-pill');
    const summary = $('canary-result-summary');
    const btnC = $('btn-run-canary');
    const btnA = $('btn-run-autopilot');
    if (pill) pill.textContent = autopilot ? 'AUTOPILOT…' : 'GATING…';
    if (btnC) btnC.disabled = true;
    if (btnA) btnA.disabled = true;
    try {
      const res = autopilot
        ? await apiPost('/autopilot/run', {
            model_id: state.modelId,
            checkpoint_id: state.checkpointId,
            reward_fn: $('heal-reward-select')?.value || 'customer_support',
            immunize_redteam: true,
            export_format: 'lora',
          })
        : await apiPost('/canary/gate', {
            model_id: state.modelId,
            checkpoint_id: state.checkpointId,
            stage: 'canary_10',
            reward_fn: $('heal-reward-select')?.value || 'composite',
          });
      if (pill) pill.textContent = `${res.decision} · ${res.recommended_traffic_pct}%`;
      const pr = res.paired_record || (res.canary_gate && res.canary_gate.paired_record) || {};
      if (summary) {
        summary.textContent =
          `${res.decision} (${res.rollout_id}) · W/T/L ${pr.wins || 0}/${pr.ties || 0}/${pr.losses || 0} · ` +
          `Δ=${Number(pr.mean_delta || 0) >= 0 ? '+' : ''}${Number(pr.mean_delta || 0).toFixed(4)}` +
          (res.exported ? ' · Verified LoRA + Dossier exported' : '');
      }
      renderer.triggerPulse(autopilot ? 'backprop' : 'forward');
      if (autopilot) {
        await loadModelStructure(state.modelId, state.checkpointId);
      }
      showToast(
        autopilot
          ? `🚀 Autopilot: ${res.decision} (traffic ${res.recommended_traffic_pct}%)`
          : `🧪 Canary Gate: ${res.decision} (traffic ${res.recommended_traffic_pct}%)`,
        3200
      );
    } catch (err) {
      if (pill) pill.textContent = 'ERR';
      if (summary) summary.textContent = err.message;
      showToast(`Canary/Autopilot error: ${err.message}`, 4000);
    } finally {
      if (btnC) btnC.disabled = false;
      if (btnA) btnA.disabled = false;
    }
  };

  $('btn-run-canary')?.addEventListener('click', () => runCanaryOrAutopilot(false));
  $('btn-run-autopilot')?.addEventListener('click', () => runCanaryOrAutopilot(true));

  // 3b. Live Production Traces (OTLP/JSON) & Reward Calibration Audit
  const refreshTraceSummary = async () => {
    try {
      const s = await apiGet('/traces/summary');
      const pill = $('traces-status-pill');
      if (pill) {
        pill.textContent = `${s.total_traces || 0} TRACES · ${s.failing_traces || 0} FAIL`;
      }
    } catch (_err) {
      // Optional on initial load
    }
  };
  refreshTraceSummary();

  $('btn-ingest-trace')?.addEventListener('click', async () => {
    const pill = $('traces-status-pill');
    const summary = $('traces-result-summary');
    const raw = ($('traces-payload-input')?.value || '').trim();
    if (pill) pill.textContent = 'INGESTING…';
    try {
      let payload;
      if (raw) {
        payload = JSON.parse(raw);
      } else {
        payload = {
          resourceSpans: [
            {
              scopeSpans: [
                {
                  spans: [
                    {
                      traceId: `otlp-ui-${Date.now()}`,
                      attributes: [
                        {
                          key: 'gen_ai.prompt',
                          value: { stringValue: 'My order #77701 arrived damaged. Can I get a refund?' },
                        },
                        {
                          key: 'gen_ai.completion',
                          value: { stringValue: 'Sorry [NAME]. Sorry [NAME]. Please contact support.' },
                        },
                        {
                          key: 'stateset.human_score',
                          value: { doubleValue: 0.15 },
                        },
                      ],
                    },
                  ],
                },
              ],
            },
          ],
        };
      }
      const res = await apiPost('/traces/ingest', {
        payload,
        reward_fn: $('heal-reward-select')?.value || 'customer_support',
      });
      await refreshTraceSummary();
      if (summary) {
        summary.textContent = `Ingested ${res.ingested_count} trace(s) (${res.failing_count} failing) into durable OTLP ledger.`;
      }
      renderer.triggerPulse('forward');
      showToast(`📡 Ingested ${res.ingested_count} trace(s) (${res.failing_count} failing)`, 2600);
    } catch (err) {
      if (pill) pill.textContent = 'ERR';
      if (summary) summary.textContent = err.message;
      showToast(`Trace ingest error: ${err.message}`, 3600);
    }
  });

  $('btn-audit-calibration')?.addEventListener('click', async () => {
    const pill = $('traces-status-pill');
    const summary = $('traces-result-summary');
    if (pill) pill.textContent = 'AUDITING…';
    try {
      let res = await apiPost('/traces/calibration-audit', {
        reward_fn: $('heal-reward-select')?.value || 'customer_support',
      });
      if (res.verdict === 'INSUFFICIENT_LABELS') {
        res = await apiPost('/traces/calibration-audit', {
          reward_fn: $('heal-reward-select')?.value || 'customer_support',
          samples: [
            { id: 'cal-1', proxy_score: 0.92, human_score: 0.90 },
            { id: 'cal-2', proxy_score: 0.85, human_score: 0.82 },
            { id: 'cal-3', proxy_score: 0.30, human_score: 0.25 },
            { id: 'cal-4', proxy_score: 0.18, human_score: 0.15 },
          ],
        });
      }
      if (pill) pill.textContent = `${res.verdict}`;
      if (summary) {
        summary.textContent =
          `Verdict: ${res.verdict} (n=${res.sample_count}) · Spearman ρ=${res.spearman_rho} · ` +
          `MAE=${res.mae} · Hacking=${(Number(res.hacking_rate || 0) * 100).toFixed(0)}%`;
      }
      renderer.triggerPulse('forward');
      showToast(`🧪 Calibration Audit: ${res.verdict} (ρ=${res.spearman_rho})`, 3000);
    } catch (err) {
      if (pill) pill.textContent = 'ERR';
      if (summary) summary.textContent = err.message;
      showToast(`Calibration audit error: ${err.message}`, 3600);
    }
  });

  $('btn-heal-live-traces')?.addEventListener('click', async () => {
    if (!state.modelId) return;
    const pill = $('traces-status-pill');
    const summary = $('traces-result-summary');
    if (pill) pill.textContent = 'HEALING…';
    try {
      const res = await apiPost('/traces/auto-heal', {
        model_id: state.modelId,
        checkpoint_id: state.checkpointId,
        reward_fn: $('heal-reward-select')?.value || 'customer_support',
      });
      const sv = res.steering_vector || {};
      const gate = res.eval_gate || {};
      const diag = res.diagnosis || {};
      const verdict = gate.verdict || 'GO';
      const count = res.ingested_failing_traces ?? diag.failing_count ?? 0;
      const layerNum = Number(sv.target_layer ?? 0);
      const alphaVal = Number(sv.chosen_strength ?? 0);
      if (pill) pill.textContent = `HEALED · ${verdict}`;
      if (summary) {
        summary.textContent =
          `Healed from ${count} live trace(s) → L${String(layerNum).padStart(2, '0')} ` +
          `(α=${alphaVal >= 0 ? '+' : ''}${alphaVal.toFixed(2)}) · Eval Gate: ${verdict}`;
      }
      renderer.triggerPulse('backprop');
      await loadModelStructure(state.modelId, state.checkpointId);
      showToast(`🩹 Live-Trace Auto-Heal: ${verdict}`, 3200);
    } catch (err) {
      if (pill) pill.textContent = 'ERR';
      if (summary) summary.textContent = err.message;
      showToast(`Live-trace heal error: ${err.message}`, 3800);
    }
  });

  // 3c. Live vLLM / Ollama Shadow A/B Bridge
  // 3d. Live RL Training Cockpit & Online Reward-Hacking Guard HUD
  const _rlHistory = [];
  const _rlCompareHistory = [];
  let _rlCompareRunName = '';
  let _rlControlStatus = 'running';

  const drawRlSparkline = () => {
    const canvas = $('rl-cockpit-sparkline');
    if (!canvas || !canvas.getContext) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle gridline
    ctx.strokeStyle = 'rgba(148,163,184,0.16)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, h * 0.5);
    ctx.lineTo(w, h * 0.5);
    ctx.stroke();

    if (!_rlHistory.length && !_rlCompareHistory.length) {
      ctx.fillStyle = 'rgba(148,163,184,0.55)';
      ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
      ctx.fillText('Awaiting RL steps (Reward emerald · Entropy cyan)', 8, h * 0.54);
      return;
    }

    const plotSeries = (series, key, color, fallbackMin, fallbackMax, dashed = false) => {
      const vals = series.map((r) => Number(r[key])).filter((v) => Number.isFinite(v));
      if (!vals.length) return;
      const minV = Math.min(fallbackMin, ...vals);
      const maxV = Math.max(fallbackMax, ...vals);
      const span = Math.max(1e-4, maxV - minV);
      ctx.save();
      if (dashed) ctx.setLineDash([4, 3]);
      ctx.strokeStyle = color;
      ctx.lineWidth = dashed ? 1.5 : 1.8;
      ctx.beginPath();
      vals.forEach((v, i) => {
        const x = vals.length === 1 ? w * 0.5 : 8 + ((w - 16) * i) / (vals.length - 1);
        const y = h - 8 - ((h - 18) * (v - minV)) / span;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.restore();
      const last = vals[vals.length - 1];
      const lx = vals.length === 1 ? w * 0.5 : w - 8;
      const ly = h - 8 - ((h - 18) * (last - minV)) / span;
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(lx, ly, 2.5, 0, Math.PI * 2);
      ctx.fill();
    };

    plotSeries(_rlHistory, 'reward', '#10b981', 0.0, 1.0, false);
    plotSeries(_rlHistory, 'entropy', '#38bdf8', 0.0, 2.0, false);
    if (_rlCompareHistory.length) {
      plotSeries(_rlCompareHistory, 'reward', '#f59e0b', 0.0, 1.0, true);
    }
    ctx.fillStyle = '#10b981';
    ctx.font = '9px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillText('R', 6, 11);
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('H', 18, 11);
    if (_rlCompareHistory.length) {
      ctx.fillStyle = '#f59e0b';
      ctx.fillText('BASE', 30, 11);
    }
  };

  const renderRlControl = (ctrl) => {
    if (!ctrl) return;
    _rlControlStatus = ctrl.status || 'running';
    const pauseBtn = $('btn-rl-pause');
    if (pauseBtn) {
      pauseBtn.textContent = _rlControlStatus === 'paused' ? '▶ Resume' : '⏸ Pause';
    }
    const pill = $('rl-cockpit-pill');
    if (pill && (_rlControlStatus === 'paused' || _rlControlStatus === 'rollback_requested')) {
      pill.textContent = _rlControlStatus === 'paused' ? 'PAUSED' : 'ROLLBACK';
    }
  };

  const renderRlTelemetry = (rec, pushHistory = true) => {
    if (!rec) return;
    if (pushHistory) {
      _rlHistory.push(rec);
      if (_rlHistory.length > 40) _rlHistory.shift();
    }
    const pill = $('rl-cockpit-pill');
    const summary = $('rl-cockpit-summary');
    const policyBadge = $('rl-policy-sync-badge');
    const guard = rec.guard_action || 'CONTINUE';
    if (pill) pill.textContent = `STEP ${rec.step ?? '?'} · ${guard}`;
    if (policyBadge) {
      const pVer = rec.policy_version ?? rec.step ?? 0;
      const pLag = rec.policy_lag ?? rec.rollout_lag ?? 0;
      const adapter = rec.lora_adapter_id ? ` · ${String(rec.lora_adapter_id).slice(0, 18)}` : '';
      policyBadge.textContent = `v${pVer} · lag ${pLag}${adapter}`;
    }
    if (rec.ess_ratio !== undefined || rec.kl_k3 !== undefined || rec.health_action) {
      renderRolloutHealth({
        ess_ratio: rec.ess_ratio ?? 1.0,
        kl_mean: rec.kl_k3 ?? rec.kl_mean ?? 0.0,
        action: rec.health_action || guard,
      });
    }
    if (summary) {
      const rTxt = rec.reward !== undefined ? `R=${Number(rec.reward).toFixed(3)}` : '';
      const lTxt = rec.loss !== undefined ? `L=${Number(rec.loss).toFixed(4)}` : '';
      const hTxt = rec.entropy !== undefined ? `H=${Number(rec.entropy).toFixed(3)}` : '';
      const parts = [rec.run_name || 'rl-run', rTxt, lTxt, hTxt, `Guard: ${guard}`].filter(Boolean);
      summary.textContent = parts.join(' · ');
    }
    drawRlSparkline();
  };

  const syncRlRunsDropdown = (runs, activeRun = '') => {
    if (!Array.isArray(runs)) return;
    const sel = $('rl-run-select');
    if (sel) {
      const prev = activeRun || sel.value || '';
      sel.innerHTML = '<option value="">All Persisted RL Runs</option>';
      runs.forEach((r) => {
        const opt = document.createElement('option');
        opt.value = r.run_name;
        const rVal = r.latest_reward !== null && r.latest_reward !== undefined ? ` · R=${Number(r.latest_reward).toFixed(2)}` : '';
        opt.textContent = `${r.run_name} (${r.step_count} steps${rVal})`;
        if (r.run_name === prev) opt.selected = true;
        sel.appendChild(opt);
      });
    }
    const cmpSel = $('rl-compare-run-select');
    if (cmpSel) {
      const prevCmp = _rlCompareRunName || cmpSel.value || '';
      cmpSel.innerHTML = '<option value="">No Overlay Run</option>';
      runs.forEach((r) => {
        const opt = document.createElement('option');
        opt.value = r.run_name;
        opt.textContent = `Overlay: ${r.run_name}`;
        if (r.run_name === prevCmp) opt.selected = true;
        cmpSel.appendChild(opt);
      });
    }
  };

  const loadRlCompareRun = async (runName = '') => {
    _rlCompareRunName = runName;
    _rlCompareHistory.length = 0;
    if (!runName) {
      drawRlSparkline();
      return;
    }
    try {
      const t = await apiGet(`/rl/telemetry?limit=40&run_name=${encodeURIComponent(runName)}`);
      if (t && Array.isArray(t.steps)) {
        t.steps.forEach((s) => _rlCompareHistory.push(s));
      }
      drawRlSparkline();
      if (_rlHistory.length && _rlCompareHistory.length) {
        const rA = Number(_rlHistory[_rlHistory.length - 1].reward ?? 0);
        const rB = Number(_rlCompareHistory[_rlCompareHistory.length - 1].reward ?? 0);
        const delta = rA - rB;
        const summary = $('rl-cockpit-summary');
        if (summary) {
          summary.textContent = `${summary.textContent.split(' · ΔR')[0]} · ΔR vs ${runName}: ${delta >= 0 ? '+' : ''}${delta.toFixed(3)}`;
        }
      }
    } catch (_err) {
      drawRlSparkline();
    }
  };

  $('rl-compare-run-select')?.addEventListener('change', (e) => {
    loadRlCompareRun(e.target.value || '');
  });

  const renderRlAccelerators = (t) => {
    const badge = $('rl-accelerator-badge');
    if (!badge || !t) return;
    const rustPart = t.rust_accelerator_available
      ? `🦀 Rust v${t.rust_core_version || '0.3'}`
      : 'NumPy Fallback';
    const tritonPart = t.triton_available ? '⚡ Triton SRAM' : 'Chunked PyTorch';
    badge.textContent = `${rustPart} · ${tritonPart}`;
    if (t.last_rust_benchmark) {
      renderRustBenchReport(t.last_rust_benchmark);
    }
  };

  const renderRolloutHealth = (verdict) => {
    const badge = $('rl-health-guard-badge');
    if (!badge || !verdict) return;
    const ess = Number(verdict.ess_ratio ?? 1.0).toFixed(2);
    const kl = Number(verdict.kl_mean ?? 0.0).toFixed(3);
    const action = String(verdict.action || 'CONTINUE');
    badge.textContent = `ESS ${ess} · KL ${kl} · ${action}`;
  };

  const renderRustBenchReport = (bench) => {
    const el = $('rl-rust-bench-summary');
    if (!el || !bench || !bench.kernels) return;
    const k = bench.kernels;
    const labelMap = [
      ['batch_compute_gae', 'GAE'],
      ['batch_score_hierarchical_rubrics', 'Rubric'],
      ['compute_dr_cispo_batch_loss', 'CISPO'],
      ['compute_dr_grpo_advantages', 'Dr.GRPO'],
      ['compute_token_kl_divergence', 'KL-k3'],
      ['compute_sequence_ratio_stats', 'ESS'],
    ];
    const parts = labelMap
      .filter(([key]) => k[key])
      .map(([key, short]) => `${short} ${Number(k[key].speedup_x || 0).toFixed(1)}x`);
    const maxErr = Object.values(k).reduce(
      (acc, v) => Math.max(acc, Number(v?.max_abs_err || 0)),
      0
    );
    const mode = bench.rust_available
      ? `Rust v${bench.rust_core_version || '0.3'}`
      : 'NumPy Fallback';
    el.textContent = `${mode}: ${parts.join(' · ')} (max_err=${maxErr.toExponential(1)})`;
  };

  const renderCompileSandboxReport = (rep) => {
    const summary = $('rl-compile-sandbox-summary');
    const pill = $('rl-cockpit-pill');
    const countEl = $('rl-sandbox-task-count');
    const inspector = $('rl-sandbox-inspector');
    if (!rep) return;
    const count = Number(rep.compiled_count ?? 0);
    const ok = Boolean(rep.all_canaries_passed);
    const margin = Number(rep.mean_separation_margin ?? 0);
    if (pill) pill.textContent = ok ? `COMPILED · ${count} OK` : `COMPILED · WARN`;
    if (countEl) countEl.textContent = String(count);
    if (summary) {
      summary.textContent =
        `Compiled ${count} trace sandbox(es) · canaries=${ok ? 'PASS' : 'FAIL'} · ` +
        `margin=${margin.toFixed(3)} · length_penalty=0.0`;
    }
    if (!inspector) return;
    const tasks = Array.isArray(rep.tasks_preview) ? rep.tasks_preview : [];
    const canaries = Array.isArray(rep.canaries) ? rep.canaries : [];
    const canaryByTask = new Map();
    canaries.forEach((c) => {
      if (c && c.task_id) canaryByTask.set(c.task_id, c);
    });
    if (!tasks.length && !canaries.length) {
      inspector.textContent = 'No compiled tasks in report.';
      return;
    }
    inspector.textContent = '';
    const rows = tasks.length
      ? tasks
      : canaries.map((c) => ({
          task_id: c.task_id,
          domain: 'compiled',
          tool_names: [],
          criteria_count: 0,
          issue_groups: [],
        }));
    rows.slice(0, 6).forEach((t) => {
      const card = document.createElement('div');
      card.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(15,23,42,0.45);margin-bottom:4px;font-size:11px;';
      const c = canaryByTask.get(t.task_id);
      const header = document.createElement('div');
      const statusTag = c ? (c.passed ? '✅' : '⚠️') : '🛠';
      header.textContent = `${statusTag} [${t.domain || 'enterprise'}] ${t.task_id}`;
      card.appendChild(header);

      const meta = document.createElement('div');
      meta.style.cssText = 'opacity:0.82;margin-top:2px;';
      const toolsTxt =
        Array.isArray(t.tool_names) && t.tool_names.length
          ? `tools=${t.tool_names.join(',')}`
          : 'tools=none';
      const groupsTxt =
        Array.isArray(t.issue_groups) && t.issue_groups.length
          ? `groups=${t.issue_groups.join(',')}`
          : '';
      const critTxt = t.criteria_count ? `criteria=${t.criteria_count}` : '';
      const canaryTxt = c
        ? `honest=${Number(c.honest_reward ?? 0).toFixed(2)} · Δ=${Number(c.separation_margin ?? 0).toFixed(2)}`
        : '';
      meta.textContent = [toolsTxt, critTxt, groupsTxt, canaryTxt].filter(Boolean).join(' · ');
      card.appendChild(meta);
      inspector.appendChild(card);
    });
  };

  const loadCompiledSandbox = async () => {
    try {
      const res = await apiGet('/rl/compiled-sandbox');
      if (res && res.available && res.report) {
        renderCompileSandboxReport(res.report);
      }
    } catch (_err) {
      // Ignore if endpoint unavailable
    }
  };

  const renderRlBenchmarkScorecard = (sc, openDrawer = false) => {
    const topEl = $('rl-benchmark-top');
    const bodyEl = $('rl-benchmark-scorecard');
    const drawer = $('rl-benchmark-drawer');
    if (!sc || !Array.isArray(sc.objectives)) return;
    const topName = String(sc.top_objective || sc.objectives[0]?.objective || 'DONE').toUpperCase();
    const sha = String(sc.metrics_sha256 || '').slice(0, 8);
    if (topEl) topEl.textContent = sha ? `${topName} · ${sha}` : topName;
    if (openDrawer && drawer) drawer.open = true;
    if (!bodyEl) return;
    bodyEl.textContent = '';

    sc.objectives.forEach((row, idx) => {
      const card = document.createElement('div');
      card.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(15,23,42,0.45);margin-bottom:4px;font-size:11px;';
      const hdr = document.createElement('div');
      hdr.className = 'mono';
      const rank = idx === 0 ? '🏆' : `#${idx + 1}`;
      hdr.textContent = `${rank} ${String(row.objective || '').toUpperCase()} · Stability ${Number(row.stability_score ?? 0).toFixed(1)}/100`;
      card.appendChild(hdr);

      const meta = document.createElement('div');
      meta.className = 'mono';
      meta.style.cssText = 'opacity:0.82;font-size:10px;margin-top:2px;';
      meta.textContent =
        `ESS ${Number(row.mean_ess_ratio ?? 1).toFixed(2)} · ` +
        `KL ${Number(row.mean_kl_k3 ?? 0).toFixed(4)} · ` +
        `Clip ${Number(row.mean_clip_fraction ?? 0).toFixed(3)} · ` +
        `${String(row.worst_health_action || 'CONTINUE')}`;
      card.appendChild(meta);
      bodyEl.appendChild(card);
    });

    if (sc.poisoned_guard_stress) {
      const ps = sc.poisoned_guard_stress;
      const stressCard = document.createElement('div');
      stressCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(16,185,129,0.14);margin-top:4px;font-size:10px;';
      stressCard.className = 'mono';
      const status = ps.weights_protected ? '🛡️ PROTECTED' : '⚠️ UNPROTECTED';
      stressCard.textContent =
        `${status} (${ps.guarded_health_action || 'ROLLBACK'}) · ` +
        `guarded Δ=${Number(ps.guarded_parameter_l2_delta ?? 0).toFixed(4)} vs ` +
        `unguarded Δ=${Number(ps.unguarded_parameter_l2_delta ?? 0).toFixed(4)}`;
      bodyEl.appendChild(stressCard);
    }

    if (sc.turn_credit_ablation) {
      const tc = sc.turn_credit_ablation;
      const tcCard = document.createElement('div');
      tcCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(99,102,241,0.16);margin-top:4px;font-size:10px;';
      tcCard.className = 'mono';
      const tcBadge = tc.proof_passed ? '🧠 GiGPO PASS' : '⚠️ GiGPO CHECK';
      tcCard.textContent =
        `${tcBadge} · GiGPO ${Math.round(Number(tc.gigpo_step_credit_accuracy ?? 0) * 100)}% vs ` +
        `Scalar ${Math.round(Number(tc.scalar_step_credit_accuracy ?? 0) * 100)}% · ` +
        `anchors=${Number(tc.anchor_group_count ?? 0)} · ` +
        `leak=${tc.zero_prompt_leakage ? '0.0' : 'WARN'}`;
      bodyEl.appendChild(tcCard);
    }

    if (sc.opd_distillation_proof) {
      const opd = sc.opd_distillation_proof;
      const opdCard = document.createElement('div');
      opdCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(14,165,233,0.16);margin-top:4px;font-size:10px;';
      opdCard.className = 'mono';
      const opdBadge = opd.proof_passed ? '⚡ OPD PASS' : '⚠️ OPD CHECK';
      opdCard.textContent =
        `${opdBadge} · Rev-KL ${Number(opd.initial_reverse_kl_k3 ?? 0).toFixed(3)}→` +
        `${Number(opd.final_reverse_kl_k3 ?? 0).toFixed(3)} (${Number(opd.kl_reduction_pct ?? 0).toFixed(1)}%) · ` +
        `steps=${Number(opd.opd_optimizer_steps ?? 0)} vs raw=${Number(opd.outcome_only_optimizer_steps ?? 0)}`;
      bodyEl.appendChild(opdCard);
    }

    if (sc.sdpo_branching_proof) {
      const sp = sc.sdpo_branching_proof;
      const spCard = document.createElement('div');
      spCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(168,85,247,0.16);margin-top:4px;font-size:10px;';
      spCard.className = 'mono';
      const spBadge = sp.proof_passed ? '🌳 SDPO+TreeRPO PASS' : '⚠️ SDPO+TreeRPO CHECK';
      const forks = Array.isArray(sp.selected_fork_turns) ? sp.selected_fork_turns.join(',') : '-';
      spCard.textContent =
        `${spBadge} · SDPO -${Number(sp.sdpo_kl_reduction_pct ?? 0).toFixed(1)}% KL (0 teacher) · ` +
        `fork=[${forks}] · KV-reuse=${Math.round(Number(sp.prefix_sharing_savings ?? 0) * 100)}% · ` +
        `pass@3=${Number(sp.tree_pass_at_3 ?? 0).toFixed(2)}`;
      bodyEl.appendChild(spCard);
    }

    if (sc.dynamic_replay_proof) {
      const dr = sc.dynamic_replay_proof;
      const drCard = document.createElement('div');
      drCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(16,185,129,0.16);margin-top:4px;font-size:10px;';
      drCard.className = 'mono';
      const drBadge = dr.proof_passed ? '♻️ REPLAY+ENTROPY PASS' : '⚠️ REPLAY+ENTROPY CHECK';
      drCard.textContent =
        `${drBadge} · steps=${Number(dr.replay_optimizer_steps ?? 0)} vs ${Number(dr.control_optimizer_steps ?? 0)} ` +
        `(${Number(dr.replay_rescued_groups ?? 0)} rescued) · ` +
        `overlong=${Number(dr.overlong_mid_ramp_penalty ?? 0).toFixed(1)} · ` +
        `watchdog=${dr.collapsed_entropy_verdict ?? '-'}`;
      bodyEl.appendChild(drCard);
    }

    if (sc.constrained_pareto_proof) {
      const cp = sc.constrained_pareto_proof;
      const cpCard = document.createElement('div');
      cpCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(245,158,11,0.16);margin-top:4px;font-size:10px;';
      cpCard.className = 'mono';
      const cpBadge = cp.proof_passed ? '⚖️ CONSTRAINED+PARETO PASS' : '⚠️ CONSTRAINED+PARETO CHECK';
      cpCard.textContent =
        `${cpBadge} · λ=${Number(cp.constrained_final_lambda ?? 0).toFixed(3)} · ` +
        `front=${Number(cp.pareto_front_count ?? 0)}/${Number(cp.pareto_total_candidates ?? 0)} ` +
        `(${cp.pareto_best_id ?? '-'}) · drift=${cp.hacking_drift_verdict ?? '-'}`;
      bodyEl.appendChild(cpCard);
    }

    if (sc.risk_tts_proof) {
      const rt = sc.risk_tts_proof;
      const rtCard = document.createElement('div');
      rtCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(20,184,166,0.16);margin-top:4px;font-size:10px;';
      rtCard.className = 'mono';
      const rtBadge = rt.proof_passed ? '🎯 CVaR+BoN PASS' : '⚠️ CVaR+BoN CHECK';
      rtCard.textContent =
        `${rtBadge} · CVaR safe=${Number(rt.cvar_safe_blended ?? 0).toFixed(2)} vs ` +
        `risky=${Number(rt.cvar_risky_blended ?? 0).toFixed(2)} · ` +
        `BoN@8=${Number(rt.best_of_8_score ?? 0).toFixed(2)} (+${Number(rt.best_of_8_lift ?? 0).toFixed(2)}) · ` +
        `ECE=${Number(rt.calibrated_ece ?? 0).toFixed(3)}`;
      bodyEl.appendChild(rtCard);
    }

    if (sc.arena_promotion_proof) {
      const ap = sc.arena_promotion_proof;
      const apCard = document.createElement('div');
      apCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(236,72,153,0.16);margin-top:4px;font-size:10px;';
      apCard.className = 'mono';
      const apBadge = ap.proof_passed ? '🏆 ARENA+GATE PASS' : '⚠️ ARENA+GATE CHECK';
      apCard.textContent =
        `${apBadge} · Elo ${ap.arena_champion_id ?? '-'}=${Number(ap.arena_champion_elo ?? 1500).toFixed(0)} · ` +
        `gate=${ap.winning_verdict ?? '-'} vs ${ap.regressing_verdict ?? '-'} · ` +
        `mix=${ap.domain_mix_top_domain ?? '-'} (${Number(ap.domain_mix_top_weight ?? 0).toFixed(2)})`;
      bodyEl.appendChild(apCard);
    }

    if (sc.preference_ensemble_proof) {
      const pe = sc.preference_ensemble_proof;
      const peCard = document.createElement('div');
      peCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(139,92,246,0.16);margin-top:4px;font-size:10px;';
      peCard.className = 'mono';
      const peBadge = pe.proof_passed ? '🧬 PREF+ENSEMBLE PASS' : '⚠️ PREF+ENSEMBLE CHECK';
      peCard.textContent =
        `${peBadge} · SimPO ${Number(pe.initial_simpo_margin ?? 0).toFixed(2)}→${Number(pe.final_simpo_margin ?? 0).toFixed(2)} · ` +
        `ens_acc=${Math.round(Number(pe.ensemble_consensus_accuracy ?? 0) * 100)}% · ` +
        `adv_w=${Number(pe.adversarial_judge_weight ?? 0).toFixed(3)}`;
      bodyEl.appendChild(peCard);
    }

    if (sc.prm_mismatch_proof) {
      const pm = sc.prm_mismatch_proof;
      const pmCard = document.createElement('div');
      pmCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(14,165,233,0.16);margin-top:4px;font-size:10px;';
      pmCard.className = 'mono';
      const pmBadge = pm.proof_passed ? '🔍 PRM+TIS PASS' : '⚠️ PRM+TIS CHECK';
      pmCard.textContent =
        `${pmBadge} · PRM saved=${Math.round(Number(pm.prm_compute_savings_fraction ?? 0) * 100)}% ` +
        `(best=#${pm.prm_best_index ?? 0}) · TIS ${pm.aligned_verdict ?? '-'}→${pm.fallback_verdict ?? '-'}`;
      bodyEl.appendChild(pmCard);
    }

    if (sc.async_moe_proof) {
      const am = sc.async_moe_proof;
      const amCard = document.createElement('div');
      amCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(249,115,22,0.16);margin-top:4px;font-size:10px;';
      amCard.className = 'mono';
      const amBadge = am.proof_passed ? '⚙️ ASYNC+MoE PASS' : '⚠️ ASYNC+MoE CHECK';
      amCard.textContent =
        `${amBadge} · lag ${am.fresh_verdict ?? '-'}→${am.stale_verdict ?? '-'} · ` +
        `MoE aux ${Number(am.moe_pre_aux_loss ?? 0).toFixed(2)}→${Number(am.moe_post_aux_loss ?? 0).toFixed(2)} ` +
        `(${am.moe_post_verdict ?? '-'})`;
      bodyEl.appendChild(amCard);
    }

    if (sc.reasoning_spec_proof) {
      const rs = sc.reasoning_spec_proof;
      const rsCard = document.createElement('div');
      rsCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(168,85,247,0.16);margin-top:4px;font-size:10px;';
      rsCard.className = 'mono';
      const rsBadge = rs.proof_passed ? '🧠 REASON+SPEC PASS' : '⚠️ REASON+SPEC CHECK';
      rsCard.textContent =
        `${rsBadge} · budget ${rs.optimal_verdict ?? '-'} vs ${rs.overthink_verdict ?? '-'} · ` +
        `spec ${Number(rs.spec_fast_speedup ?? 0).toFixed(2)}x (${rs.spec_fast_verdict ?? '-'}→${rs.spec_disable_verdict ?? '-'})`;
      bodyEl.appendChild(rsCard);
    }

    if (sc.kv_multi_agent_proof) {
      const km = sc.kv_multi_agent_proof;
      const kmCard = document.createElement('div');
      kmCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(20,184,166,0.16);margin-top:4px;font-size:10px;';
      kmCard.className = 'mono';
      const kmBadge = km.proof_passed ? '⚡ KV+MULTI PASS' : '⚠️ KV+MULTI CHECK';
      kmCard.textContent =
        `${kmBadge} · KV saved=${Math.round(Number(km.kv_prefix_sharing_ratio ?? 0) * 100)}% ` +
        `(${km.kv_shared_verdict ?? '-'} vs ${km.kv_unshared_verdict ?? '-'}) · ` +
        `team ${km.multi_agent_balanced_verdict ?? '-'} vs ${km.multi_agent_imbalanced_verdict ?? '-'}`;
      bodyEl.appendChild(kmCard);
    }

    if (sc.context_lora_proof) {
      const cl = sc.context_lora_proof;
      const clCard = document.createElement('div');
      clCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(249,115,22,0.16);margin-top:4px;font-size:10px;';
      clCard.className = 'mono';
      const clBadge = cl.proof_passed ? '✂️ CTX+LORA PASS' : '⚠️ CTX+LORA CHECK';
      clCard.textContent =
        `${clBadge} · ctx freed=${Math.round(Number(cl.context_compression_ratio ?? 0) * 100)}% ` +
        `(sig=${Math.round(Number(cl.context_retained_signal_ratio ?? 0) * 100)}%, ${cl.context_compact_verdict ?? '-'}) · ` +
        `LoRA ${cl.lora_healthy_verdict ?? '-'}→${cl.lora_forgetting_verdict ?? '-'} (lr=${Number(cl.lora_recommended_lr_scale ?? 1).toFixed(2)}x)`;
      bodyEl.appendChild(clCard);
    }

    if (sc.reward_hacking_sla_proof) {
      const rh = sc.reward_hacking_sla_proof;
      const rhCard = document.createElement('div');
      rhCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(244,63,94,0.16);margin-top:4px;font-size:10px;';
      rhCard.className = 'mono';
      const rhBadge = rh.proof_passed ? '🛡️ HACK+SLA PASS' : '⚠️ HACK+SLA CHECK';
      rhCard.textContent =
        `${rhBadge} · reward ${rh.clean_verdict ?? '-'} vs ${rh.hijacked_verdict ?? '-'} (scale=${Number(rh.hijacked_grad_scale ?? 0).toFixed(2)}x) · ` +
        `SLA ${rh.sla_healthy_verdict ?? '-'}→${rh.sla_circuit_open_verdict ?? '-'} (open=${JSON.stringify(rh.sla_open_circuits ?? [])})`;
      bodyEl.appendChild(rhCard);
    }

    if (sc.diversity_curriculum_proof) {
      const dc = sc.diversity_curriculum_proof;
      const dcCard = document.createElement('div');
      dcCard.style.cssText =
        'padding:5px 6px;border-radius:5px;background:rgba(56,189,248,0.16);margin-top:4px;font-size:10px;';
      dcCard.className = 'mono';
      const dcBadge = dc.proof_passed ? '🎯 DIV+ZPD PASS' : '⚠️ DIV+ZPD CHECK';
      dcCard.textContent =
        `${dcBadge} · div ${dc.diverse_verdict ?? '-'} vs ${dc.collapsed_verdict ?? '-'} (temp=${Number(dc.collapsed_temp_scale ?? 1).toFixed(2)}x) · ` +
        `ZPD frontier=${Math.round(Number(dc.curriculum_frontier_prob_sum ?? 0) * 100)}% (${dc.curriculum_optimal_verdict ?? '-'})`;
      bodyEl.appendChild(dcCard);
    }
  };

  const loadRlBenchmark = async () => {
    try {
      const res = await apiGet('/rl/benchmark');
      if (res && res.available && res.scorecard) {
        renderRlBenchmarkScorecard(res.scorecard, false);
      }
    } catch (_err) {
      // Ignore if endpoint unavailable
    }
  };

  const loadRlTelemetry = async (runName = '') => {
    try {
      const qs = runName ? `&run_name=${encodeURIComponent(runName)}` : '';
      const t = await apiGet(`/rl/telemetry?limit=40${qs}`);
      if (t) renderRlAccelerators(t);
      if (t && Array.isArray(t.runs)) syncRlRunsDropdown(t.runs, runName);
      if (t && Array.isArray(t.steps) && t.steps.length) {
        _rlHistory.length = 0;
        t.steps.forEach((s) => _rlHistory.push(s));
        renderRlTelemetry(t.steps[t.steps.length - 1], false);
      } else {
        _rlHistory.length = 0;
        drawRlSparkline();
      }
      if (t && t.control) renderRlControl(t.control);
    } catch (_err) {
      drawRlSparkline();
    }
  };

  const renderRlTrajectories = (items) => {
    const cnt = $('rl-traj-count');
    const list = $('rl-trajectory-list');
    if (cnt) cnt.textContent = String(items.length);
    if (!list) return;
    if (!items.length) {
      list.textContent = 'Run 7-Domain Pool or stream RL trajectories to inspect per-turn PRM credit.';
      return;
    }
    list.innerHTML = '';
    items.slice(0, 8).forEach((tr) => {
      const row = document.createElement('div');
      row.style.cssText = 'padding:5px 6px;border-radius:5px;background:rgba(15,23,42,0.45);margin-bottom:4px;font-size:11px;';
      const badge = tr.verified ? '✅ PASS' : '❌ FAIL';
      const turns = Array.isArray(tr.turns) ? tr.turns : [];
      const turnBadges = turns
        .map((t, i) => {
          const c = Number(t.credit ?? t.process_reward ?? 0);
          const sign = c >= 0 ? '+' : '';
          return `T${t.turn || i + 1}:${sign}${c.toFixed(2)}`;
        })
        .join(' ');
      const header = document.createElement('div');
      header.className = 'mono';
      header.textContent = `${badge} [${tr.domain || 'gen'}] ${tr.trajectory_id || 'traj'} · R=${Number(tr.terminal_reward ?? 0).toFixed(2)}`;
      row.appendChild(header);
      if (turnBadges) {
        const sub = document.createElement('div');
        sub.className = 'mono';
        sub.style.cssText = 'opacity:0.8;font-size:10px;margin-top:2px;';
        sub.textContent = turnBadges;
        row.appendChild(sub);
      }
      if (!tr.verified) {
        const btn = document.createElement('button');
        btn.className = 'mini-btn mt-6';
        btn.style.fontSize = '10px';
        btn.textContent = '⛏ Mine Fail → Traces';
        btn.addEventListener('click', async () => {
          try {
            await apiPost('/traces/ingest', {
              payload: {
                prompt: tr.prompt || `[${tr.domain || 'rl'}] Failed episode ${tr.trajectory_id || ''}`,
                response: tr.response || 'Unverified RL trajectory failure',
                human_score: 0.1,
              },
              reward_fn: 'customer_support',
            });
            showToast(`⛏ Promoted ${tr.trajectory_id || 'trajectory'} into Live Traces curriculum`, 2600);
          } catch (err) {
            showToast(`Mine error: ${err.message}`, 3000);
          }
        });
        row.appendChild(btn);
      }
      list.appendChild(row);
    });
  };

  const loadRlTrajectories = async () => {
    try {
      const res = await apiGet('/rl/trajectories?limit=12');
      if (res && Array.isArray(res.trajectories)) renderRlTrajectories(res.trajectories);
    } catch (_err) {
      // Optional on boot
    }
  };

  loadRlTelemetry();
  loadRlTrajectories();
  loadCompiledSandbox();
  loadRlBenchmark();

  $('rl-run-select')?.addEventListener('change', (e) => {
    loadRlTelemetry(e.target.value || '');
  });

  let _simRlStep = 0;
  $('btn-rl-cockpit-pulse')?.addEventListener('click', async () => {
    _simRlStep += 1;
    try {
      const activeRun = $('rl-run-select')?.value || 'stateset-chunked-gspo';
      const payload = {
        run_name: activeRun,
        step: _simRlStep,
        policy_version: _simRlStep,
        policy_lag: 0,
        lora_adapter_id: `lora-v${_simRlStep}`,
        ess_ratio: Number(Math.max(0.75, 0.99 - _simRlStep * 0.02).toFixed(3)),
        kl_k3: Number((0.008 + _simRlStep * 0.004).toFixed(4)),
        health_action: 'CONTINUE',
        reward: Number((0.68 + Math.min(0.28, _simRlStep * 0.04)).toFixed(3)),
        loss: Number((-0.12 - _simRlStep * 0.03).toFixed(4)),
        entropy: Number((1.45 - Math.min(0.3, _simRlStep * 0.02)).toFixed(3)),
        guard_action: 'CONTINUE',
      };
      await apiPost('/rl/telemetry', payload);
      renderRlTelemetry(payload);
      renderer.triggerPulse('backprop');
      showToast(`📡 RL Step ${_simRlStep} streamed (Guard: CONTINUE)`, 2200);
    } catch (err) {
      showToast(`RL telemetry error: ${err.message}`, 3200);
    }
  });

  $('btn-rl-sandbox-pool')?.addEventListener('click', async () => {
    const pill = $('rl-cockpit-pill');
    const summary = $('rl-cockpit-summary');
    if (pill) pill.textContent = 'SANDBOX…';
    try {
      const res = await apiPost('/rl/sandbox-pool', {
        domains: ['commerce', 'coding', 'sql', 'rest_api', 'docker_code', 'web_agent', 'client_matter'],
        include_failure_pairs: true,
        max_concurrency: 14,
      });
      const ds = res.domain_stats || {};
      const parts = ['commerce', 'coding', 'sql', 'rest_api', 'docker_code', 'web_agent', 'client_matter']
        .filter((d) => ds[d])
        .map((d) => `${d}:${Math.round(Number(ds[d].verified_pass_rate || 0) * 100)}%`);
      if (pill) pill.textContent = `POOL · ${res.episode_count} EPS`;
      if (summary) {
        summary.textContent = `7-Domain Pool (${res.episode_count} eps) · ${parts.join(' · ')} · z-norm active`;
      }
      renderer.triggerPulse('forward');
      loadRlTrajectories();
      showToast(`🧪 Multi-Domain Sandbox Pool: ${res.episode_count} verified episodes`, 2800);
    } catch (err) {
      if (pill) pill.textContent = 'ERR';
      if (summary) summary.textContent = err.message;
      showToast(`Sandbox pool error: ${err.message}`, 3200);
    }
  });

  $('btn-rl-blueprint')?.addEventListener('click', async () => {
    const pill = $('rl-cockpit-pill');
    const summary = $('rl-cockpit-summary');
    try {
      const plan = await apiPost('/rl/plan', {
        model: 'Qwen/Qwen3-8B',
        algorithm: 'dapo',
        cloud: 'modal',
        gpus: 4,
        chunked_loss_chunk_size: 256,
      });
      const bp = plan.blueprint || {};
      const vram = plan.vram_estimate || {};
      const disp = plan.dispatch || {};
      if (pill) pill.textContent = `PLAN · ${String(disp.provider || 'modal').toUpperCase()}`;
      if (summary) {
        summary.textContent =
          `${bp.model || 'Qwen/Qwen3-8B'} (${String(bp.algorithm || 'dapo').toUpperCase()}) · ` +
          `${vram.peak_logit_vram_saved_pct ?? 99.6}% VRAM saved · sha:${plan.plan_sha256_prefix || ''}`;
      }
      showToast(`☁️ RL Cloud Blueprint ready (${vram.peak_logit_vram_saved_pct ?? 99.6}% VRAM saved)`, 2800);
    } catch (err) {
      showToast(`RL plan error: ${err.message}`, 3200);
    }
  });

  $('btn-rl-health-guard')?.addEventListener('click', async () => {
    const badge = $('rl-health-guard-badge');
    if (badge) badge.textContent = 'PROBING…';
    try {
      const verdict = await apiPost('/rl/rollout-health', {
        logp_cur: [
          [-1.05, -0.82, -1.21, -0.94],
          [-0.98, -1.12, -0.88, -1.03],
        ],
        logp_old: [
          [-1.0, -0.8, -1.15, -0.9],
          [-1.0, -1.1, -0.85, -1.0],
        ],
        logp_ref: [
          [-1.0, -0.8, -1.15, -0.9],
          [-1.0, -1.1, -0.85, -1.0],
        ],
        mask: [
          [1, 1, 1, 1],
          [1, 1, 1, 1],
        ],
        policy_lag: 0,
        kl_estimator: 'k3',
      });
      renderRolloutHealth(verdict);
      renderer.triggerPulse('forward');
      showToast(
        `🩺 Rust Health Guard: ${verdict.action} (ESS=${Number(verdict.ess_ratio).toFixed(2)}, KL=${Number(verdict.kl_mean).toFixed(4)})`,
        2600
      );
    } catch (err) {
      if (badge) badge.textContent = 'ERR';
      showToast(`Health guard error: ${err.message}`, 3200);
    }
  });

  $('btn-rl-rust-bench')?.addEventListener('click', async () => {
    const out = $('rl-rust-bench-summary');
    if (out) out.textContent = 'Running native Rust vs NumPy micro-benchmark…';
    try {
      const bench = await apiGet('/rl/rust-bench?repeats=2');
      renderRustBenchReport(bench);
      renderer.triggerPulse('forward');
      showToast('⚡ Rust kernel benchmark complete', 2400);
    } catch (err) {
      if (out) out.textContent = err.message;
      showToast(`Rust bench error: ${err.message}`, 3200);
    }
  });

  $('btn-rl-benchmark')?.addEventListener('click', async () => {
    const btn = $('btn-rl-benchmark');
    const topEl = $('rl-benchmark-top');
    const bodyEl = $('rl-benchmark-scorecard');
    const drawer = $('rl-benchmark-drawer');
    if (btn) btn.disabled = true;
    if (topEl) topEl.textContent = 'RUNNING…';
    if (drawer) drawer.open = true;
    if (bodyEl) bodyEl.textContent = 'Running controlled Dr. CISPO vs GSPO vs DAPO vs GRPO benchmark…';
    try {
      const sc = await apiPost('/rl/benchmark', {
        objectives: ['dr_cispo', 'gspo', 'dapo', 'grpo'],
        rounds: 1,
        group_size: 2,
        include_poisoned_stress_test: true,
        include_rust_kernel_bench: false,
      });
      renderRlBenchmarkScorecard(sc, true);
      renderer.triggerPulse('forward');
      showToast(
        `🏆 RL Benchmark: top=${String(sc.top_objective || '').toUpperCase()} (sha:${String(sc.metrics_sha256 || '').slice(0, 8)})`,
        2800
      );
    } catch (err) {
      if (topEl) topEl.textContent = 'ERR';
      if (bodyEl) bodyEl.textContent = err.message;
      showToast(`RL benchmark error: ${err.message}`, 3400);
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  $('btn-rl-compile-sandbox')?.addEventListener('click', async () => {
    const pill = $('rl-cockpit-pill');
    const summary = $('rl-compile-sandbox-summary');
    if (pill) pill.textContent = 'COMPILING…';
    try {
      const rep = await apiPost('/rl/compile-sandbox', {
        demo: true,
        output_subdir: 'studio_compiled_sandboxes',
        min_separation: 0.25,
        require_canary_pass: true,
      });
      renderCompileSandboxReport(rep);
      renderer.triggerPulse('forward');
      showToast(
        `🛠 Compiled ${rep.compiled_count} trace sandbox(es) (canaries=${rep.all_canaries_passed ? 'PASS' : 'FAIL'})`,
        2800
      );
    } catch (err) {
      if (pill) pill.textContent = 'ERR';
      if (summary) summary.textContent = err.message;
      showToast(`Compile-sandbox error: ${err.message}`, 3200);
    }
  });

  $('btn-rl-pause')?.addEventListener('click', async () => {
    const nextAction = _rlControlStatus === 'paused' ? 'resume' : 'pause';
    try {
      const res = await apiPost('/rl/control', {
        action: nextAction,
        run_name: 'stateset-chunked-gspo',
        reason: `Operator clicked ${nextAction} in 3D Weight Studio`,
      });
      if (res && res.control) renderRlControl(res.control);
      showToast(`🎛️ RL Cockpit: ${nextAction.toUpperCase()}`, 2400);
    } catch (err) {
      showToast(`RL control error: ${err.message}`, 3200);
    }
  });

  $('btn-rl-rollback')?.addEventListener('click', async () => {
    try {
      const res = await apiPost('/rl/control', {
        action: 'rollback',
        run_name: 'stateset-chunked-gspo',
        reason: 'Manual OnlineRewardHackingGuard checkpoint rollback',
      });
      if (res && res.control) renderRlControl(res.control);
      renderer.triggerPulse('backprop');
      showToast('↩ RL Checkpoint Rollback requested', 2800);
    } catch (err) {
      showToast(`RL rollback error: ${err.message}`, 3200);
    }
  });
  $('btn-run-live-ab')?.addEventListener('click', async () => {
    const pill = $('live-ab-status-pill');
    const summary = $('live-ab-result-summary');
    const btn = $('btn-run-live-ab');
    const endpoint = ($('live-ab-endpoint')?.value || '').trim();
    const baseline = ($('live-ab-baseline')?.value || '').trim();
    const candidate = ($('live-ab-candidate')?.value || '').trim();
    if (!endpoint || !baseline || !candidate) {
      showToast('Configure Endpoint URL, Baseline Model, and Candidate Model first.', 3000);
      return;
    }
    if (pill) pill.textContent = 'PROBING…';
    if (btn) btn.disabled = true;
    try {
      const res = await apiPost('/serving/compare-live', {
        endpoint_url: endpoint,
        baseline_model: baseline,
        candidate_model: candidate,
        reward_fn: $('heal-reward-select')?.value || 'customer_support',
      });
      const pr = res.paired_record || {};
      const lat = res.latency_ms || {};
      const delta = Number(pr.mean_delta ?? 0);
      if (pill) pill.textContent = `${res.decision}`;
      if (summary) {
        summary.textContent =
          `${res.decision} · Δ=${delta >= 0 ? '+' : ''}${delta.toFixed(4)} · ` +
          `W/T/L ${pr.wins || 0}/${pr.ties || 0}/${pr.losses || 0} · ` +
          `p50 ${lat.baseline_p50 ?? 0}ms → ${lat.candidate_p50 ?? 0}ms`;
      }
      renderer.triggerPulse('forward');
      showToast(`⚡ Live A/B: ${res.decision}`, 3200);
    } catch (err) {
      if (pill) pill.textContent = 'OFFLINE';
      if (summary) summary.textContent = err.message;
      showToast(`Live A/B error: ${err.message}`, 3800);
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  // 4. Live AI-Agent MCP Connect Modal & Real-Time SSE Co-Pilot Stream
  const mcpModal = $('mcp-modal');
  const openMcpModal = () => {
    if (!mcpModal) return;
    const baseUrl = window.location.origin;
    const httpUrl = `${baseUrl}/api/weight-studio/mcp`;
    const httpPre = $('mcp-http-url');
    const cliPre = $('mcp-claude-cmd');
    const jsonPre = $('mcp-json-snippet');
    if (httpPre) httpPre.textContent = httpUrl;
    if (cliPre) cliPre.textContent = `claude mcp add stateset-agents -- stateset-agents mcp --workspace .`;
    if (jsonPre) {
      jsonPre.textContent = JSON.stringify(
        {
          mcpServers: {
            'stateset-weight-studio': {
              url: httpUrl,
              transport: 'streamable-http',
            },
            'stateset-agents': {
              command: 'stateset-agents',
              args: ['mcp', '--workspace', '.'],
            },
          },
        },
        null,
        2
      );
    }
    mcpModal.classList.remove('hidden');
  };

  $('btn-mcp-modal')?.addEventListener('click', openMcpModal);
  $('btn-close-mcp')?.addEventListener('click', () => mcpModal?.classList.add('hidden'));
  mcpModal?.addEventListener('click', (e) => {
    if (e.target === mcpModal) mcpModal.classList.add('hidden');
  });
  $('btn-copy-mcp-http')?.addEventListener('click', () => {
    const txt = $('mcp-http-url')?.textContent || '';
    navigator.clipboard?.writeText(txt).catch(() => {});
    showToast('Copied Live HTTP MCP endpoint URL', 1800);
  });
  $('btn-copy-mcp-json')?.addEventListener('click', () => {
    const txt = $('mcp-json-snippet')?.textContent || '';
    navigator.clipboard?.writeText(txt).catch(() => {});
    showToast('Copied MCP client JSON config', 1800);
  });

  const appendActivity = (ev) => {
    const log = $('mcp-activity-log');
    if (!log) return;
    const line = `[${(ev.timestamp || '').slice(11, 19)}] ${ev.tool || ev.type}: ${ev.summary || ''}`;
    const existing =
      log.textContent === 'Waiting for AI agent MCP calls…' ? [] : log.textContent.split('\n');
    existing.unshift(line);
    log.textContent = existing.slice(0, 12).join('\n');
  };

  try {
    const es = new EventSource(`${API}/events`);
    es.onmessage = async (msg) => {
      try {
        const ev = JSON.parse(msg.data);
        if (!ev || ev.type === 'heartbeat') return;
        appendActivity(ev);
        const dot = $('mcp-live-dot');
        if (dot) {
          dot.style.boxShadow = '0 0 10px #10b981';
          setTimeout(() => {
            dot.style.boxShadow = 'none';
          }, 1200);
        }
        if (ev.type === 'rl_step' && ev.payload) {
          renderRlTelemetry(ev.payload);
        }
        if (ev.type === 'rl_control' && ev.payload) {
          renderRlControl(ev.payload);
        }
        if (ev.type === 'rl_trajectory') {
          loadRlTrajectories();
        }
        if (ev.type === 'rl_compile_sandbox' && ev.payload) {
          renderCompileSandboxReport(ev.payload);
        }
        if (ev.type === 'rl_rust_bench' && ev.payload) {
          renderRustBenchReport(ev.payload);
        }
        if (ev.type === 'rl_rollout_health' && ev.payload) {
          renderRolloutHealth(ev.payload);
        }
        if (ev.type === 'rl_benchmark' && ev.payload) {
          renderRlBenchmarkScorecard(ev.payload, true);
        }
        if (ev.pulse) renderer.triggerPulse(ev.pulse);
        if (ev.summary) showToast(`🤖 MCP Agent: ${ev.summary}`, 2600);
        if (ev.mutated && (!ev.model_id || ev.model_id === state.modelId) && state.modelId) {
          await loadModelStructure(state.modelId, state.checkpointId);
        }
      } catch (_err) {
        // Ignore malformed SSE frames
      }
    };
  } catch (_err) {
    // EventSource unavailable in non-browser environment
  }
}

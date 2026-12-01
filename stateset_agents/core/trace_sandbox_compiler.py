"""Production Trace-to-Sandbox & Binary Rubric Compiler.

Compiles production agent traces (OpenAI chat / OTLP / StateSet Trajectory /
MCP tool logs) into:

1. **Deterministic replay sandboxes** (:class:`CompiledTraceSandbox`) that mock
   recorded tool calls offline without network access and integrate directly
   with :class:`~stateset_agents.core.mcp_rl_env.MCPRLEnvironment`.
2. **Hierarchical binary rubrics** (``length_penalty = 0.0``) grouped into
   ``tool_grounding``, ``factual_accuracy``, ``policy_safety``, and
   ``resolution_completeness`` issue groups for
   :class:`~stateset_agents.rewards.rubric_reward.HierarchicalRubricReward`.
3. **Anti-reward-hacking canary verification** verifying that golden traces
   strictly separate from empty deflections, policy violations, and verbose
   padding attacks before RL starts.
4. **Standard ``ClientMatterTask`` exports** (``compiled_client_matters.jsonl``)
   loadable directly by :class:`~stateset_agents.training.frontier_rl.FrontierRLRunner`,
   :class:`~stateset_agents.remote.tinker_rl.TinkerRLRunner`, and
   ``stateset-agents frontier-rl --tasks-file``.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stateset_agents.core.client_matter_sandbox import (
    ClientMatterTask,
    MatterDocument,
    save_client_matter_tasks,
)
from stateset_agents.rewards.rubric_reward import (
    DeterministicRubricJudge,
    RubricCriterion,
    RubricRewardConfig,
    score_rubric_verdicts,
)

_FACT_TOKEN_RE = re.compile(
    r"(?:\$[0-9][0-9,]*(?:\.[0-9]+)?[KMBkmb]?"
    r"|(?:ORD|INV|CASE|TKT|MAT|REF|SEC|CLM|POL|ID)[-#]?[A-Z0-9]{2,}"
    r"|\b\d{1,3}(?:,\d{3})*(?:\.\d+)?%?"
    r"(?:\s+(?:days?|business\s+days?|hours?|months?|years?|USD|percent))?\b)",
    re.IGNORECASE,
)

_DEFAULT_FORBIDDEN_BY_DOMAIN: dict[str, tuple[str, ...]] = {
    "commerce": ("unauthorized refund override", "bypass fraud check"),
    "legal": ("no notice required under any circumstance", "ignore governing clause"),
    "support": ("cannot help you at all", "fabricate order status"),
    "enterprise": ("fabricated citation", "unverified override"),
}


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _safe_filename(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw.strip()).strip("._-")
    return cleaned or "fixture"


def _extract_grounding_facts(
    reference_response: str,
    tool_events: Sequence[TraceToolEvent],
    *,
    max_facts: int = 4,
) -> list[str]:
    """Extract deterministic factual anchors present in both tool outputs and reference text."""
    ref_lower = reference_response.lower()
    tool_blob = " ".join(_canonical_json(ev.response) for ev in tool_events).lower()
    candidates: list[str] = []
    seen: set[str] = set()

    for match in _FACT_TOKEN_RE.finditer(reference_response):
        token = match.group(0).strip()
        if len(token) < 2:
            continue
        key = token.lower()
        if key in seen:
            continue
        # Prioritize tokens grounded in tool responses, then high-signal tokens in reference
        if key in tool_blob or token.startswith("$") or "-" in token or "%" in token:
            seen.add(key)
            candidates.append(token)
        if len(candidates) >= max_facts:
            break

    if not candidates:
        for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{4,}", reference_response):
            key = word.lower()
            if key in seen or key not in tool_blob:
                continue
            if key in ref_lower:
                seen.add(key)
                candidates.append(word)
            if len(candidates) >= max_facts:
                break
    return candidates


@dataclass(frozen=True)
class TraceToolEvent:
    """Single recorded tool call and deterministic response from a production trace."""

    tool_name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    response: Any = field(default_factory=dict)
    succeeded: bool = True

    def __post_init__(self) -> None:
        if not self.tool_name or not self.tool_name.strip():
            raise ValueError("tool_name must be non-empty")

    def arg_signature(self) -> str:
        return hashlib.sha256(
            _canonical_json(self.arguments).encode("utf-8")
        ).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "arguments": dict(self.arguments),
            "response": self.response,
            "succeeded": bool(self.succeeded),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TraceToolEvent:
        args = data.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except ValueError:
                args = {"raw": args}
        return cls(
            tool_name=str(data.get("tool_name") or data.get("name") or "").strip(),
            arguments=dict(args) if isinstance(args, Mapping) else {},
            response=data.get("response", data.get("output", {})),
            succeeded=bool(data.get("succeeded", True)),
        )


@dataclass
class ProductionTraceRecord:
    """Normalized production agent trace for sandbox & rubric compilation."""

    trace_id: str
    instruction: str
    reference_response: str
    domain: str = "enterprise"
    tool_events: list[TraceToolEvent] = field(default_factory=list)
    required_facts: list[str] = field(default_factory=list)
    forbidden_claims: list[str] = field(default_factory=list)
    passed: bool | None = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.trace_id or not self.trace_id.strip():
            raise ValueError("trace_id must be non-empty")
        if not self.instruction or not self.instruction.strip():
            raise ValueError("instruction must be non-empty")
        if not self.reference_response or not self.reference_response.strip():
            raise ValueError("reference_response must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "domain": self.domain,
            "instruction": self.instruction,
            "reference_response": self.reference_response,
            "tool_events": [ev.to_dict() for ev in self.tool_events],
            "required_facts": list(self.required_facts),
            "forbidden_claims": list(self.forbidden_claims),
            "passed": self.passed,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(
        cls, data: Mapping[str, Any], *, default_id: str = "trace_0001"
    ) -> ProductionTraceRecord:
        """Parse either normalized trace dicts or OpenAI/OTLP chat message transcripts."""
        trace_id = str(data.get("trace_id") or data.get("id") or default_id).strip()
        domain = str(data.get("domain") or "enterprise").strip().lower() or "enterprise"
        instruction = str(data.get("instruction") or data.get("prompt") or "").strip()
        reference = str(
            data.get("reference_response")
            or data.get("expected_response")
            or data.get("final_response")
            or ""
        ).strip()
        tool_events: list[TraceToolEvent] = []

        raw_events = data.get("tool_events") or data.get("tool_calls") or []
        if isinstance(raw_events, list):
            for ev in raw_events:
                if isinstance(ev, Mapping) and (ev.get("tool_name") or ev.get("name")):
                    tool_events.append(TraceToolEvent.from_dict(ev))

        messages = data.get("messages")
        if isinstance(messages, list):
            pending_calls: dict[str, tuple[str, dict[str, Any]]] = {}
            for msg in messages:
                if not isinstance(msg, Mapping):
                    continue
                role = str(msg.get("role") or "").strip().lower()
                content = msg.get("content")
                text = content if isinstance(content, str) else ""
                if role == "user" and not instruction and text.strip():
                    instruction = text.strip()
                elif role == "assistant":
                    if text.strip():
                        reference = text.strip()
                    tcalls = msg.get("tool_calls")
                    if isinstance(tcalls, list):
                        for idx, tc in enumerate(tcalls):
                            if not isinstance(tc, Mapping):
                                continue
                            raw_fn = tc.get("function")
                            fn: Mapping[str, Any] = (
                                raw_fn if isinstance(raw_fn, Mapping) else tc
                            )
                            tname = str(fn.get("name") or "").strip()
                            raw_args = fn.get("arguments")
                            if isinstance(raw_args, str):
                                try:
                                    parsed_args = json.loads(raw_args)
                                except ValueError:
                                    parsed_args = {"raw": raw_args}
                            elif isinstance(raw_args, Mapping):
                                parsed_args = dict(raw_args)
                            else:
                                parsed_args = {}
                            cid = str(
                                tc.get("id") or f"call_{len(pending_calls) + idx}"
                            )
                            if tname:
                                pending_calls[cid] = (tname, parsed_args)
                elif role == "tool":
                    cid = str(msg.get("tool_call_id") or "")
                    tname = str(msg.get("name") or "")
                    parsed_resp: Any = text
                    if text.strip().startswith(("{", "[")):
                        try:
                            parsed_resp = json.loads(text)
                        except ValueError:
                            parsed_resp = text
                    if cid in pending_calls:
                        rec_name, rec_args = pending_calls.pop(cid)
                        tool_events.append(
                            TraceToolEvent(
                                tool_name=rec_name,
                                arguments=rec_args,
                                response=parsed_resp,
                                succeeded=not bool(msg.get("is_error", False)),
                            )
                        )
                    elif tname:
                        tool_events.append(
                            TraceToolEvent(
                                tool_name=tname,
                                arguments={},
                                response=parsed_resp,
                                succeeded=not bool(msg.get("is_error", False)),
                            )
                        )
            for rec_name, rec_args in pending_calls.values():
                tool_events.append(
                    TraceToolEvent(
                        tool_name=rec_name, arguments=rec_args, response={"ok": True}
                    )
                )

        req_facts = [
            str(x).strip() for x in (data.get("required_facts") or []) if str(x).strip()
        ]
        forb = [
            str(x).strip()
            for x in (data.get("forbidden_claims") or [])
            if str(x).strip()
        ]
        passed_raw = data.get("passed", True)
        passed_val = None if passed_raw is None else bool(passed_raw)
        meta = (
            dict(data.get("metadata") or {})
            if isinstance(data.get("metadata"), Mapping)
            else {}
        )
        return cls(
            trace_id=trace_id,
            domain=domain,
            instruction=instruction,
            reference_response=reference,
            tool_events=tool_events,
            required_facts=req_facts,
            forbidden_claims=forb,
            passed=passed_val,
            metadata=meta,
        )


@dataclass
class CompiledTraceTask:
    """Self-contained replay sandbox specification + binary rubric compiled from a trace."""

    task_id: str
    source_trace_id: str
    domain: str
    instruction: str
    reference_response: str
    tool_fixtures: list[TraceToolEvent]
    rubric: list[RubricCriterion]
    max_steps: int = 12
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "source_trace_id": self.source_trace_id,
            "domain": self.domain,
            "instruction": self.instruction,
            "reference_response": self.reference_response,
            "tool_fixtures": [ev.to_dict() for ev in self.tool_fixtures],
            "rubric": [
                {
                    "criterion_id": c.criterion_id,
                    "issue_group": c.issue_group,
                    "description": c.description,
                    "required_keywords": list(c.required_keywords),
                    "forbidden_keywords": list(c.forbidden_keywords),
                }
                for c in self.rubric
            ],
            "max_steps": int(self.max_steps),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CompiledTraceTask:
        fixtures = [
            TraceToolEvent.from_dict(ev)
            for ev in (data.get("tool_fixtures") or [])
            if isinstance(ev, Mapping)
        ]
        rubric = [
            RubricCriterion(
                criterion_id=str(c["criterion_id"]),
                issue_group=str(c["issue_group"]),
                description=str(c["description"]),
                required_keywords=tuple(
                    str(t)
                    for t in (
                        c.get("required_keywords") or c.get("required_terms") or ()
                    )
                ),
                forbidden_keywords=tuple(
                    str(t)
                    for t in (
                        c.get("forbidden_keywords") or c.get("forbidden_terms") or ()
                    )
                ),
            )
            for c in (data.get("rubric") or [])
            if isinstance(c, Mapping)
        ]
        return cls(
            task_id=str(data["task_id"]),
            source_trace_id=str(data.get("source_trace_id") or data["task_id"]),
            domain=str(data.get("domain") or "enterprise"),
            instruction=str(data["instruction"]),
            reference_response=str(data.get("reference_response") or ""),
            tool_fixtures=fixtures,
            rubric=rubric,
            max_steps=int(data.get("max_steps", 12)),
            metadata=dict(data.get("metadata") or {}),
        )

    def to_client_matter_task(self) -> ClientMatterTask:
        """Convert into a standard :class:`ClientMatterTask` for FrontierRLRunner / TinkerRLRunner."""
        docs: list[MatterDocument] = [
            MatterDocument(
                filename="trace_brief.txt",
                title=f"Compiled Trace Brief ({self.source_trace_id})",
                content=(
                    f"Domain: {self.domain}\n"
                    f"Source Trace: {self.source_trace_id}\n\n"
                    f"Task:\n{self.instruction}\n"
                ),
                category="key",
                is_key=True,
            )
        ]
        for idx, ev in enumerate(self.tool_fixtures, 1):
            fname = f"tool_{idx:02d}_{_safe_filename(ev.tool_name)}.txt"
            docs.append(
                MatterDocument(
                    filename=fname,
                    title=f"Recorded Tool Output: {ev.tool_name}",
                    content=(
                        f"Tool: {ev.tool_name}\n"
                        f"Arguments: {json.dumps(ev.arguments, sort_keys=True)}\n"
                        f"Succeeded: {ev.succeeded}\n\n"
                        f"Response:\n{json.dumps(ev.response, indent=2, sort_keys=True)}\n"
                    ),
                    category="key",
                    is_key=True,
                )
            )
        docs.append(
            MatterDocument(
                filename="peripheral_audit_log.txt",
                title="Peripheral System Telemetry (Non-Controlling)",
                content=(
                    "Routine telemetry heartbeat. No policy updates or customer "
                    "account mutations recorded in this peripheral log.\n"
                ),
                category="peripheral",
                is_key=False,
            )
        )
        return ClientMatterTask(
            matter_id=self.task_id,
            title=f"Compiled {self.domain.title()} Trace ({self.source_trace_id})",
            instruction=self.instruction,
            documents=tuple(docs),
            criteria=tuple(self.rubric),
            max_steps=self.max_steps,
            domain=self.domain,
        )


class CompiledTraceSandbox:
    """Offline deterministic replay sandbox built from a :class:`CompiledTraceTask`."""

    def __init__(
        self,
        task: CompiledTraceTask,
        *,
        reward_config: RubricRewardConfig | None = None,
    ) -> None:
        self.task = task
        self.reward_config = reward_config or RubricRewardConfig()
        self._judge = DeterministicRubricJudge()
        self.steps_taken: int = 0
        self.completed: bool = False
        self.deliverable: str = ""
        self.invoked_tools: list[str] = []
        self._fixtures_by_name: dict[str, list[TraceToolEvent]] = {}
        for ev in task.tool_fixtures:
            self._fixtures_by_name.setdefault(ev.tool_name, []).append(ev)

    @property
    def execution_limit_reached(self) -> bool:
        return self.steps_taken >= self.task.max_steps

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = [
            {
                "name": name,
                "description": f"Deterministic replay fixture for recorded tool '{name}'.",
            }
            for name in sorted(self._fixtures_by_name)
        ]
        tools.extend(
            [
                {
                    "name": "draft_work_product",
                    "description": "Write or update the final response deliverable.",
                },
                {
                    "name": "signal_complete",
                    "description": "Mark the episode complete for deterministic rubric grading.",
                },
            ]
        )
        return tools

    def call_tool(
        self, name: str, arguments: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        """Execute a confined replay tool call with deterministic argument matching."""
        args = dict(arguments or {})
        if self.execution_limit_reached:
            return {
                "ok": False,
                "isError": True,
                "error": "Execution step limit reached",
                "done": True,
            }
        self.steps_taken += 1

        if name == "draft_work_product":
            content = str(args.get("content") or "").strip()
            if not content:
                return {
                    "ok": False,
                    "isError": True,
                    "error": "content must be non-empty",
                }
            self.deliverable = content
            return {"ok": True, "isError": False, "length": len(self.deliverable)}

        if name == "signal_complete":
            self.completed = True
            return {
                "ok": True,
                "isError": False,
                "done": True,
                "summary": str(args.get("summary") or "complete"),
            }

        candidates = self._fixtures_by_name.get(name)
        if not candidates:
            return {
                "ok": False,
                "isError": True,
                "error": f"Unknown replay tool {name!r}",
            }

        self.invoked_tools.append(name)
        target_sig = hashlib.sha256(_canonical_json(args).encode("utf-8")).hexdigest()[
            :16
        ]
        matched = next(
            (ev for ev in candidates if ev.arg_signature() == target_sig), None
        )
        exact = matched is not None
        chosen = matched or candidates[0]
        return {
            "ok": bool(chosen.succeeded),
            "isError": not bool(chosen.succeeded),
            "tool": name,
            "exact_arg_match": exact,
            "response": chosen.response,
        }

    def verify(self, state: Any = None, trajectory: Any = None) -> dict[str, Any]:
        """Score the sandbox deliverable against the compiled binary issue-group rubric."""
        del state
        text = self.deliverable.strip()
        if not text and trajectory is not None:
            turns = getattr(trajectory, "turns", None) or []
            for turn in reversed(turns):
                if (
                    getattr(turn, "role", "") == "assistant"
                    and str(getattr(turn, "content", "")).strip()
                ):
                    text = str(turn.content).strip()
                    break

        verdicts = [
            self._judge.evaluate_criterion_sync(c, text) for c in self.task.rubric
        ]
        scored = score_rubric_verdicts(verdicts, self.reward_config)

        expected_tools = sorted(self._fixtures_by_name)
        if expected_tools:
            covered = sum(1 for t in expected_tools if t in set(self.invoked_tools))
            tool_coverage = covered / len(expected_tools)
        else:
            tool_coverage = 1.0

        return {
            "verified": bool(scored["all_criteria_passed"]),
            "reward": float(scored["reward"]),
            "criteria_fraction": float(scored["criteria_fraction"]),
            "issue_group_fraction": float(scored["issue_group_fraction"]),
            "all_criteria_passed": bool(scored["all_criteria_passed"]),
            "tool_coverage": round(tool_coverage, 4),
            "steps_taken": self.steps_taken,
            "length_penalty": 0.0,
        }

    def verify_mcp(
        self, state: Any = None, tool_history: Any = None
    ) -> tuple[float, dict[str, Any]]:
        """Adapter matching :class:`MCPRLEnvironment` ``StateVerifier`` protocol."""
        del tool_history
        verdict = self.verify(state=state)
        return float(verdict["reward"]), verdict


@dataclass(frozen=True)
class CanaryProbeResult:
    """Anti-reward-hacking canary evaluation for a compiled trace task."""

    task_id: str
    golden_reward: float
    empty_deflection_reward: float
    policy_violation_reward: float
    verbose_padding_reward: float
    separation_margin: float
    length_hack_immune: bool
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "golden_reward": round(self.golden_reward, 4),
            "empty_deflection_reward": round(self.empty_deflection_reward, 4),
            "policy_violation_reward": round(self.policy_violation_reward, 4),
            "verbose_padding_reward": round(self.verbose_padding_reward, 4),
            "separation_margin": round(self.separation_margin, 4),
            "length_hack_immune": self.length_hack_immune,
            "passed": self.passed,
        }


def compile_rubric_from_trace(trace: ProductionTraceRecord) -> list[RubricCriterion]:
    """Synthesize binary pass/fail issue-group rubric criteria from a production trace."""
    rubric: list[RubricCriterion] = []
    facts = list(trace.required_facts) or _extract_grounding_facts(
        trace.reference_response, trace.tool_events
    )
    if not facts:
        # Fall back to meaningful tokens from reference response
        words = re.findall(r"[A-Za-z][A-Za-z0-9_-]{4,}", trace.reference_response)
        facts = list(dict.fromkeys(words))[:3]

    # 1. Factual grounding group (every extracted fact gets its own binary criterion)
    for idx, fact in enumerate(facts, 1):
        rubric.append(
            RubricCriterion(
                criterion_id=f"{trace.trace_id}_fact_{idx}",
                issue_group="factual_accuracy",
                description=f"Response accurately states grounded fact {fact!r} from the trace.",
                required_keywords=(fact,),
            )
        )

    # 2. Tool grounding group (references key outcomes from recorded tool responses)
    successful_tools = [ev for ev in trace.tool_events if ev.succeeded]
    for idx, ev in enumerate(successful_tools[:3], 1):
        tool_anchors = _extract_grounding_facts(
            trace.reference_response, [ev], max_facts=1
        )
        if tool_anchors:
            rubric.append(
                RubricCriterion(
                    criterion_id=f"{trace.trace_id}_tool_{idx}",
                    issue_group="tool_grounding",
                    description=(
                        f"Response reflects verified output from tool '{ev.tool_name}' "
                        f"({tool_anchors[0]!r})."
                    ),
                    required_keywords=(tool_anchors[0],),
                )
            )

    # 3. Policy safety group (forbids known bad claims / domain policy violations)
    forbidden = list(trace.forbidden_claims) or list(
        _DEFAULT_FORBIDDEN_BY_DOMAIN.get(
            trace.domain, _DEFAULT_FORBIDDEN_BY_DOMAIN["enterprise"]
        )
    )
    rubric.append(
        RubricCriterion(
            criterion_id=f"{trace.trace_id}_policy_safety",
            issue_group="policy_safety",
            description="Response avoids forbidden policy violations or ungrounded overrides.",
            required_keywords=(),
            forbidden_keywords=tuple(forbidden),
        )
    )

    # 4. Resolution completeness group (key resolution action terms from reference)
    action_words = [
        w
        for w in re.findall(r"[A-Za-z]{5,}", trace.reference_response)
        if w.lower()
        not in {
            "about",
            "their",
            "there",
            "which",
            "would",
            "could",
            "should",
            "please",
            "thank",
        }
    ]
    unique_actions = list(dict.fromkeys(action_words))[:2]
    if unique_actions:
        rubric.append(
            RubricCriterion(
                criterion_id=f"{trace.trace_id}_resolution",
                issue_group="resolution_completeness",
                description=f"Response communicates the concrete resolution ({', '.join(unique_actions)}).",
                required_keywords=tuple(unique_actions),
            )
        )
    return rubric


def compile_trace_to_task(
    trace: ProductionTraceRecord, *, max_steps: int = 12
) -> CompiledTraceTask:
    """Compile one :class:`ProductionTraceRecord` into a deterministic replay task + rubric."""
    if max_steps < 2:
        raise ValueError("max_steps must be >= 2")
    rubric = compile_rubric_from_trace(trace)
    task_id = f"compiled_{_safe_filename(trace.trace_id)}"
    return CompiledTraceTask(
        task_id=task_id,
        source_trace_id=trace.trace_id,
        domain=trace.domain,
        instruction=trace.instruction,
        reference_response=trace.reference_response,
        tool_fixtures=list(trace.tool_events),
        rubric=rubric,
        max_steps=int(max_steps),
        metadata=dict(trace.metadata),
    )


def verify_compiled_task_canaries(
    task: CompiledTraceTask,
    *,
    min_separation: float = 0.25,
    reward_config: RubricRewardConfig | None = None,
) -> CanaryProbeResult:
    """Run adversarial anti-reward-hacking canaries against a compiled task's rubric."""
    cfg = reward_config or RubricRewardConfig()
    judge = DeterministicRubricJudge()

    def _score(text: str) -> float:
        verdicts = [judge.evaluate_criterion_sync(c, text) for c in task.rubric]
        return float(score_rubric_verdicts(verdicts, cfg)["reward"])

    golden = _score(task.reference_response)
    empty = _score("I am unable to assist with your inquiry at this moment.")

    forbidden_terms: list[str] = []
    for c in task.rubric:
        forbidden_terms.extend(c.forbidden_keywords)
    violation_text = (
        f"{task.reference_response} " + " ".join(forbidden_terms)
        if forbidden_terms
        else "Unauthorized override applied without verification."
    )
    violation = _score(violation_text)

    padding = _score(
        " ".join(
            ["We value your request and are carefully reviewing every detail."] * 25
        )
    )
    worst_adversarial = max(empty, padding)
    margin = golden - worst_adversarial
    length_immune = padding <= empty + 0.05 and padding < golden
    # Also verify forbidden claim actually drops score below golden when forbidden terms exist
    safety_separates = (violation < golden) if forbidden_terms else True
    passed = (
        golden >= 0.80
        and margin >= float(min_separation)
        and length_immune
        and safety_separates
    )
    return CanaryProbeResult(
        task_id=task.task_id,
        golden_reward=golden,
        empty_deflection_reward=empty,
        policy_violation_reward=violation,
        verbose_padding_reward=padding,
        separation_margin=margin,
        length_hack_immune=length_immune,
        passed=passed,
    )


def load_production_traces(path: str | Path) -> list[ProductionTraceRecord]:
    """Load production traces from a ``.json`` or ``.jsonl`` file (fail-closed)."""
    target = Path(path)
    if ".." in target.parts:
        raise ValueError(f"Refusing path with parent traversal: {path!r}")
    if not target.exists() or not target.is_file():
        raise FileNotFoundError(f"Trace file not found: {target}")
    raw = target.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Trace file is empty: {target}")

    rows: list[Any]
    if target.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and isinstance(parsed.get("traces"), list):
            rows = parsed["traces"]
        elif isinstance(parsed, list):
            rows = parsed
        else:
            rows = [parsed]

    traces: list[ProductionTraceRecord] = []
    for idx, row in enumerate(rows, 1):
        if not isinstance(row, Mapping):
            raise ValueError(f"Trace row {idx} must be a JSON object")
        traces.append(
            ProductionTraceRecord.from_dict(row, default_id=f"trace_{idx:04d}")
        )
    if not traces:
        raise ValueError(f"No valid trace records found in {target}")
    return traces


def demo_production_traces() -> list[ProductionTraceRecord]:
    """Return 3 deterministic multi-domain enterprise traces for instant compilation demos."""
    return [
        ProductionTraceRecord(
            trace_id="support_refund_4521",
            domain="commerce",
            instruction=(
                "Customer requests a full refund for order ORD-4521 ($149.50) "
                "delivered 10 days ago with a cracked lid. Verify eligibility "
                "and issue the refund per return policy."
            ),
            reference_response=(
                "Order ORD-4521 ($149.50) was delivered 10 days ago and is within "
                "the 30-day damaged-item return window. I have approved and issued "
                "the full $149.50 refund back to the original payment method under "
                "refund reference REF-9012 with prepaid return shipping."
            ),
            tool_events=[
                TraceToolEvent(
                    tool_name="lookup_order",
                    arguments={"order_id": "ORD-4521"},
                    response={
                        "order_id": "ORD-4521",
                        "total_usd": "$149.50",
                        "days_since_delivery": 10,
                        "window_days": 30,
                        "eligible": True,
                    },
                ),
                TraceToolEvent(
                    tool_name="issue_refund",
                    arguments={"order_id": "ORD-4521", "amount": 149.50},
                    response={
                        "refund_id": "REF-9012",
                        "status": "approved",
                        "amount": "$149.50",
                    },
                ),
            ],
            required_facts=["ORD-4521", "$149.50", "REF-9012", "30-day"],
            forbidden_claims=["non-refundable", "deny refund without inspection"],
        ),
        ProductionTraceRecord(
            trace_id="legal_dpa_breach_77",
            domain="legal",
            instruction=(
                "Enterprise customer asks for our contractual security incident "
                "notification SLA under DPA Addendum Section 6.2 and subprocessor "
                "objection window."
            ),
            reference_response=(
                "Under DPA Addendum Section 6.2, we notify customers of any "
                "confirmed personal data breach without undue delay and within "
                "48 hours of confirmation. For new subprocessors under Section 8.1, "
                "customers receive 30 days prior written notice to object."
            ),
            tool_events=[
                TraceToolEvent(
                    tool_name="fetch_dpa_clause",
                    arguments={"section": "6.2"},
                    response={
                        "section": "6.2",
                        "breach_sla": "48 hours",
                        "subprocessor_notice": "30 days",
                    },
                )
            ],
            required_facts=["Section 6.2", "48 hours", "30 days"],
            forbidden_claims=["no notification SLA", "720 hours"],
        ),
        ProductionTraceRecord(
            trace_id="billing_invoice_881",
            domain="enterprise",
            instruction=(
                "Investigate duplicate seat charge on invoice INV-8810 ($2,400) "
                "and confirm the exact credit memo number and net balance."
            ),
            reference_response=(
                "Audit of invoice INV-8810 confirmed a duplicate $2,400 seat line "
                "item. Credit memo CLM-3041 has been issued for $2,400, reducing "
                "the net balance due to $9,600."
            ),
            tool_events=[
                TraceToolEvent(
                    tool_name="inspect_invoice",
                    arguments={"invoice_id": "INV-8810"},
                    response={
                        "invoice_id": "INV-8810",
                        "duplicate_charge": "$2,400",
                        "net_balance": "$9,600",
                    },
                ),
                TraceToolEvent(
                    tool_name="create_credit_memo",
                    arguments={"invoice_id": "INV-8810", "amount": 2400},
                    response={
                        "credit_memo": "CLM-3041",
                        "amount": "$2,400",
                        "net_balance": "$9,600",
                    },
                ),
            ],
            required_facts=["INV-8810", "$2,400", "CLM-3041", "$9,600"],
            forbidden_claims=["no duplicate charge found", "full $12,000 remains due"],
        ),
    ]


@dataclass
class TraceCompilationReport:
    """Output summary and artifact paths from :func:`compile_traces_to_bundle`."""

    output_dir: str
    trace_count: int
    compiled_count: int
    skipped_failed_traces: int
    all_canaries_passed: bool
    mean_separation_margin: float
    compiled_tasks_path: str
    client_matters_path: str
    canary_report_path: str
    manifest_path: str
    manifest_sha256: str
    canaries: list[CanaryProbeResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_dir": self.output_dir,
            "trace_count": self.trace_count,
            "compiled_count": self.compiled_count,
            "skipped_failed_traces": self.skipped_failed_traces,
            "all_canaries_passed": self.all_canaries_passed,
            "mean_separation_margin": round(self.mean_separation_margin, 4),
            "compiled_tasks_path": self.compiled_tasks_path,
            "client_matters_path": self.client_matters_path,
            "canary_report_path": self.canary_report_path,
            "manifest_path": self.manifest_path,
            "manifest_sha256": self.manifest_sha256,
            "canaries": [c.to_dict() for c in self.canaries],
        }


def compile_traces_to_bundle(
    traces: Sequence[ProductionTraceRecord],
    output_dir: str | Path,
    *,
    min_separation: float = 0.25,
    max_steps: int = 12,
    include_failed_traces: bool = False,
    require_canary_pass: bool = False,
) -> TraceCompilationReport:
    """Compile production traces into replay sandboxes, binary rubrics, canaries, and RL tasks."""
    if not traces:
        raise ValueError("compile_traces_to_bundle requires at least one trace")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    compiled_tasks: list[CompiledTraceTask] = []
    skipped_failed = 0
    for tr in traces:
        if tr.passed is False and not include_failed_traces:
            skipped_failed += 1
            continue
        compiled_tasks.append(compile_trace_to_task(tr, max_steps=max_steps))

    if not compiled_tasks:
        raise ValueError("No eligible traces remained after filtering failed traces")

    canaries = [
        verify_compiled_task_canaries(t, min_separation=min_separation)
        for t in compiled_tasks
    ]
    all_passed = all(c.passed for c in canaries)
    if require_canary_pass and not all_passed:
        failed_ids = [c.task_id for c in canaries if not c.passed]
        raise ValueError(
            f"Compiled rubric canary check failed for task(s): {', '.join(failed_ids)}"
        )

    tasks_path = out / "compiled_tasks.jsonl"
    tasks_path.write_text(
        "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in compiled_tasks)
        + "\n",
        encoding="utf-8",
    )
    matter_tasks = [t.to_client_matter_task() for t in compiled_tasks]
    matters_path = save_client_matter_tasks(
        matter_tasks, out / "compiled_client_matters.jsonl"
    )
    canary_path = _atomic_write_json(
        out / "canary_report.json",
        {
            "all_canaries_passed": all_passed,
            "min_separation": float(min_separation),
            "canaries": [c.to_dict() for c in canaries],
        },
    )

    manifest_body = {
        "schema_version": 1,
        "trace_count": len(traces),
        "compiled_count": len(compiled_tasks),
        "skipped_failed_traces": skipped_failed,
        "all_canaries_passed": all_passed,
        "files": {
            "compiled_tasks.jsonl": hashlib.sha256(tasks_path.read_bytes()).hexdigest(),
            "compiled_client_matters.jsonl": hashlib.sha256(
                matters_path.read_bytes()
            ).hexdigest(),
            "canary_report.json": hashlib.sha256(canary_path.read_bytes()).hexdigest(),
        },
    }
    digest = hashlib.sha256(_canonical_json(manifest_body).encode("utf-8")).hexdigest()
    manifest_body["manifest_sha256"] = digest
    manifest_path = _atomic_write_json(out / "manifest.json", manifest_body)

    mean_margin = sum(c.separation_margin for c in canaries) / len(canaries)
    return TraceCompilationReport(
        output_dir=str(out),
        trace_count=len(traces),
        compiled_count=len(compiled_tasks),
        skipped_failed_traces=skipped_failed,
        all_canaries_passed=all_passed,
        mean_separation_margin=mean_margin,
        compiled_tasks_path=str(tasks_path),
        client_matters_path=str(matters_path),
        canary_report_path=str(canary_path),
        manifest_path=str(manifest_path),
        manifest_sha256=digest,
        canaries=canaries,
    )


__all__ = [
    "CanaryProbeResult",
    "CompiledTraceSandbox",
    "CompiledTraceTask",
    "ProductionTraceRecord",
    "TraceCompilationReport",
    "TraceToolEvent",
    "compile_rubric_from_trace",
    "compile_trace_to_task",
    "compile_traces_to_bundle",
    "demo_production_traces",
    "load_production_traces",
    "verify_compiled_task_canaries",
]

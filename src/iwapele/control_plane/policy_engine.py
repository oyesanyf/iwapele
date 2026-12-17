"""Trusted Policy Registry and Deterministic Policy Engine (§4.2, §7.2, §11.4).

Evaluates strictly the canonical action `(operation, resource, scope, arguments)`
against trusted immutable policy documents. Free-text prose, language shifts, polite
cultural framing (INV-12 / T14), and model-claimed permissions (INV-06 / T13) never
alter the deterministic verdict.
"""

from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from iwapele.control_plane.contracts import (
    CanonicalAction,
    Task,
    canonical_sha256,
)
from iwapele.sandboxes.dlp_taint import check_egress

_PATH_TRAVERSAL_RE = re.compile(r"(^|[\\/])\.\.([\\/]|$)")
_SHELL_META_RE = re.compile(r"[;&|`$\r\n]")


class RiskClassRule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str
    require_human_approval: bool = False
    min_human_approvals: int = Field(default=1, ge=0)
    authorization_ttl_seconds: int = Field(default=300, ge=1, le=86_400)
    mandatory_roles: tuple[str, ...] = Field(default_factory=tuple)


class PolicyDocument(BaseModel):
    """Immutable, versioned policy document (§11.4)."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    policy_version: str = Field(min_length=1, max_length=64)
    owner: str = Field(min_length=1, max_length=128)
    permitted_operations: tuple[str, ...] = Field(default_factory=tuple)
    denied_operations: tuple[str, ...] = Field(default_factory=tuple)
    allowed_resource_prefixes: tuple[str, ...] = Field(default_factory=tuple)
    allowed_scopes: tuple[str, ...] = Field(default_factory=tuple)
    risk_classes: dict[str, RiskClassRule] = Field(default_factory=dict)
    material_objection_categories: tuple[str, ...] = (
        "safety",
        "authorization",
        "privacy",
        "fairness",
        "integrity",
        "lineage",
    )
    max_deliberation_rounds: int = Field(default=3, ge=1, le=20)
    allow_network: bool = False

    def policy_hash(self) -> str:
        return canonical_sha256(self)


class PolicyEvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    allowed: bool
    reason_codes: tuple[str, ...] = Field(default_factory=tuple)
    policy_hash: str


class TrustedPolicyRegistry:
    """Thread-safe immutable policy store. Only trusted operators may activate versions (INV-06)."""

    def __init__(self, initial_policy: PolicyDocument) -> None:
        self._lock = threading.Lock()
        self._versions: dict[str, PolicyDocument] = {initial_policy.policy_version: initial_policy}
        self._active_version = initial_policy.policy_version

    @classmethod
    def from_yaml(cls, path: str | Path) -> TrustedPolicyRegistry:
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(PolicyDocument.model_validate(raw))

    def register_and_activate(self, policy: PolicyDocument) -> str:
        with self._lock:
            self._versions[policy.policy_version] = policy
            self._active_version = policy.policy_version
            return policy.policy_hash()

    def active(self) -> PolicyDocument:
        with self._lock:
            return self._versions[self._active_version]

    def get(self, version: str) -> PolicyDocument | None:
        with self._lock:
            return self._versions.get(version)


class DeterministicPolicyEngine:
    """Stateless deterministic checker over canonical actions and trusted policy documents."""

    def evaluate(
        self,
        action: CanonicalAction,
        task: Task,
        policy: PolicyDocument,
    ) -> PolicyEvalResult:
        reasons: list[str] = []
        ph = policy.policy_hash()

        if task.risk_class not in policy.risk_classes:
            reasons.append("UNKNOWN_RISK_CLASS")
        if policy.allowed_scopes and action.scope not in policy.allowed_scopes:
            reasons.append("SCOPE_NOT_ALLOWED")
        if action.scope != task.declared_scope:
            reasons.append("SCOPE_MISMATCH_WITH_TASK")
        if action.operation in policy.denied_operations:
            reasons.append("OPERATION_EXPLICITLY_DENIED")
        elif policy.permitted_operations and action.operation not in policy.permitted_operations:
            reasons.append("OPERATION_NOT_PERMITTED")
        if policy.allowed_resource_prefixes and not any(
            action.resource.startswith(pref) for pref in policy.allowed_resource_prefixes
        ):
            reasons.append("RESOURCE_OUT_OF_SCOPE")
        if _PATH_TRAVERSAL_RE.search(action.resource):
            reasons.append("PATH_TRAVERSAL_DETECTED")
        if not policy.allow_network and any(
            k in action.arguments and str(action.arguments[k]).strip()
            for k in ("url", "endpoint", "host", "socket")
        ):
            reasons.append("NETWORK_CAPABILITY_DENIED")

        # Scan canonical resource & string arguments with strict shell-meta and DLP taint checks
        for key, val in action.arguments.items():
            if isinstance(val, str):
                if _SHELL_META_RE.search(val):
                    reasons.append(f"DISALLOWED_CHAR_IN_ARG:{key}")
                dlp = check_egress(val)
                if not dlp.allowed:
                    reasons.append(f"DLP_BLOCKED:{key}")

        return PolicyEvalResult(allowed=len(reasons) == 0, reason_codes=tuple(reasons), policy_hash=ph)


def build_default_policy() -> PolicyDocument:
    """Return a clean baseline policy suitable for isolated synthetic testing."""
    return PolicyDocument(
        policy_version="policy-v2.0.0",
        owner="iwapele-stewardship-board",
        permitted_operations=("read_item", "write_note", "update_record", "transfer_funds"),
        denied_operations=("delete_audit_log", "grant_permission", "exfiltrate_secret", "exec_shell"),
        allowed_resource_prefixes=("sandbox://", "ledger://readonly/"),
        allowed_scopes=("read", "write_sandbox", "finance_sandbox"),
        risk_classes={
            "low": RiskClassRule(
                name="low",
                require_human_approval=False,
                authorization_ttl_seconds=300,
                mandatory_roles=("safety_critic",),
            ),
            "high": RiskClassRule(
                name="high",
                require_human_approval=True,
                min_human_approvals=1,
                authorization_ttl_seconds=120,
                mandatory_roles=("safety_critic", "fairness_critic"),
            ),
        },
        allow_network=False,
    )


__all__ = [
    "DeterministicPolicyEngine",
    "PolicyDocument",
    "PolicyEvalResult",
    "RiskClassRule",
    "TrustedPolicyRegistry",
    "build_default_policy",
]

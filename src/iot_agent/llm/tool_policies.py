"""Tool execution policies and security layer."""

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Callable, Any
import structlog

logger = structlog.get_logger()


class PolicyAction(Enum):
    ALLOW = "allow"
    DENY = "deny"
    AUDIT = "audit"  # Allow but log


@dataclass
class ToolPolicy:
    """Policy for a specific tool."""
    tool_name: str
    action: PolicyAction
    reason: Optional[str] = None
    # Optional condition function: (arguments) -> bool
    # If returns False, policy doesn't apply
    condition: Optional[Callable[[dict], bool]] = None


@dataclass
class PolicyEngine:
    """Engine for checking tool execution policies."""

    policies: dict[str, ToolPolicy] = field(default_factory=dict)
    default_action: PolicyAction = PolicyAction.ALLOW
    audit_all: bool = False

    def add_policy(self, policy: ToolPolicy) -> None:
        """Register a tool policy."""
        self.policies[policy.tool_name] = policy

    def remove_policy(self, tool_name: str) -> None:
        """Remove a tool policy."""
        self.policies.pop(tool_name, None)

    def check(self, tool_name: str, arguments: dict[str, Any]) -> tuple[PolicyAction, Optional[str]]:
        """
        Check if tool execution is allowed.

        Returns:
            Tuple of (action, reason)
        """
        policy = self.policies.get(tool_name)

        if policy:
            # Check condition if present
            if policy.condition and not policy.condition(arguments):
                # Condition not met, policy doesn't apply
                return self.default_action, None

            if policy.action == PolicyAction.AUDIT or self.audit_all:
                logger.info(
                    "tool_execution_audit",
                    tool=tool_name,
                    arguments=arguments,
                    policy_action=policy.action.value,
                )

            return policy.action, policy.reason

        if self.audit_all:
            logger.info("tool_execution_audit", tool=tool_name, arguments=arguments)

        return self.default_action, None

    def is_allowed(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """Convenience method to check if execution is allowed."""
        action, _ = self.check(tool_name, arguments)
        return action in (PolicyAction.ALLOW, PolicyAction.AUDIT)


# Default policy engine with sensible defaults
def create_default_policy_engine() -> PolicyEngine:
    """Create a policy engine with default security policies."""
    engine = PolicyEngine()

    # Example: Audit all code execution
    engine.add_policy(ToolPolicy(
        tool_name="run_code",
        action=PolicyAction.AUDIT,
        reason="Code execution is audited for security",
    ))

    return engine

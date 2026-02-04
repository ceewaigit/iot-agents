"""Capability Registry Module for IoT Agent.

This module provides capability-aware behavior for the IoT agent by aggregating
and exposing information about available sensors, tools, and external APIs.

Main components:
- CapabilityManifest: Central registry aggregating all capabilities
- SensorCapability: Model for sensor capability information
- ToolCapability: Model for tool capability information
- APICapability: Model for API capability information
- FeasibilityAssessor: Pre-execution checking for task feasibility
- FeasibilityResult: Result of feasibility assessment
- CapabilityAwarePromptBuilder: Dynamic system prompt generation with capability context
- ReflectionMemory: Episodic memory for learning from task outcomes (Reflexion pattern)
- Reflection: Model for recorded task reflections

Usage:
    from iot_agent.capabilities import (
        CapabilityManifest,
        SensorCapability,
        ToolCapability,
        APICapability,
        FeasibilityAssessor,
        FeasibilityResult,
        CapabilityAwarePromptBuilder,
        ReflectionMemory,
        Reflection,
        get_manifest,
        set_manifest,
    )

    # Create manifest from existing registries
    manifest = CapabilityManifest.from_registries(sensor_registry, tool_registry)

    # Check if a capability is available
    can_do, reason = manifest.can_do("temperature")

    # Assess task feasibility
    assessor = FeasibilityAssessor(manifest)
    result = await assessor.assess("what's the temperature?")
    if not result.feasible:
        print(result.decline_message)

    # Build dynamic system prompt with capabilities
    builder = CapabilityAwarePromptBuilder(manifest)
    system_prompt = builder.build()

    # Get system prompt context
    context = manifest.get_system_prompt_context()

    # Export as A2A Agent Card
    agent_card = manifest.to_agent_card()

    # Use reflection memory for learning
    memory = ReflectionMemory()
    await memory.initialize()
    reflection = await memory.record(
        task="what's the temperature?",
        outcome="success",
        reason="Temperature sensor available and working"
    )
    similar = await memory.recall_similar("show me temperature trends")
"""

from .models import SensorCapability, ToolCapability, APICapability
from .registry import (
    CapabilityManifest,
    get_manifest,
    set_manifest,
    reset_manifest,
)
from .assessor import FeasibilityAssessor, FeasibilityResult
from .prompt_builder import CapabilityAwarePromptBuilder
from .memory import Reflection, ReflectionMemory

__all__ = [
    # Models
    "SensorCapability",
    "ToolCapability",
    "APICapability",
    # Registry
    "CapabilityManifest",
    "get_manifest",
    "set_manifest",
    "reset_manifest",
    # Assessor
    "FeasibilityAssessor",
    "FeasibilityResult",
    # Prompt Builder
    "CapabilityAwarePromptBuilder",
    # Memory
    "Reflection",
    "ReflectionMemory",
]

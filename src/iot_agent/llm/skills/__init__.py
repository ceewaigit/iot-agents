"""
LLM Skills Module

This module provides skill templates and knowledge that can be injected into LLM prompts
to improve generation quality for specific tasks like video creation.

Available Skills:
- video_templates: Remotion animation patterns and templates
- remotion_knowledge: Comprehensive Remotion reference documentation
"""

from iot_agent.llm.skills.video_templates import (
    # Template constants
    ANIMATED_GAUGE_TEMPLATE,
    ANIMATED_LINE_CHART_TEMPLATE,
    DATA_STORY_TEMPLATE,
    FADE_IN_TEXT_TEMPLATE,
    # Template dictionary
    TEMPLATES,
    TEMPLATE_DESCRIPTIONS,
    # Helper functions
    get_template,
    get_template_prompt,
    get_all_templates_summary,
    get_templates_for_visualization_type,
    build_video_generation_context,
)

__all__ = [
    # Template constants
    "ANIMATED_GAUGE_TEMPLATE",
    "ANIMATED_LINE_CHART_TEMPLATE",
    "DATA_STORY_TEMPLATE",
    "FADE_IN_TEXT_TEMPLATE",
    # Collections
    "TEMPLATES",
    "TEMPLATE_DESCRIPTIONS",
    # Functions
    "get_template",
    "get_template_prompt",
    "get_all_templates_summary",
    "get_templates_for_visualization_type",
    "build_video_generation_context",
]

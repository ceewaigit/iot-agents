# Remotion Example Reference Library

## Purpose

These are **REFERENCE EXAMPLES** for the LLM agent to learn from. They demonstrate various Remotion patterns, animation techniques, and visualization approaches.

**Important**: These are NOT templates, NOT constraints, NOT part of the execution pipeline. The agent can and should generate ANY code it needs - these examples merely show what is possible.

## What These Examples Teach

### animated-line-chart.tsx
- `useCurrentFrame()` for frame-by-frame animation control
- `interpolate()` for mapping frame values to animation properties
- SVG path animation using `stroke-dasharray` and `stroke-dashoffset`
- Multi-phase animation sequencing (title, grid, line, dots)
- Gradient definitions and glow filters

### gauge-animation.tsx
- `spring()` for physics-based, bouncy animations
- Circular arc rendering with SVG stroke techniques
- Color thresholds and dynamic state visualization
- Pulse effects for attention/warning states
- Ring gauge patterns (Apple Watch style)

### data-story.tsx
- `<Sequence>` component for timed multi-scene narratives
- Scene transitions with fade effects
- Building a data narrative arc (hook, context, discovery, conclusion)
- Reusable animation components (FadeIn)
- Progress indicators

### particle-visualization.tsx
- Procedural particle generation from data
- Noise-based organic movement patterns
- Multiple visualization modes (flow, cluster, wave, explosion)
- Particle lifecycle management (birth, life, death)
- Creative, non-standard data representation

## Key Remotion Concepts

| Concept | Description | Used In |
|---------|-------------|---------|
| `useCurrentFrame()` | Returns current frame number (0, 1, 2, ...) | All examples |
| `useVideoConfig()` | Access fps, duration, dimensions | All examples |
| `interpolate()` | Map frame ranges to value ranges | All examples |
| `spring()` | Physics-based easing with overshoot | gauge, data-story, particle |
| `<Sequence>` | Time-based composition segments | data-story |
| `<AbsoluteFill>` | Full-frame container | All examples |
| `Easing` | Easing functions (cubic, back, etc.) | line-chart, gauge |

## What the Agent Should Know

1. **Frame-based animation**: Everything is driven by `frame` number. At 30 fps, frame 30 = 1 second.

2. **Interpolate is king**: `interpolate(frame, [inputStart, inputEnd], [outputStart, outputEnd])` handles most animations.

3. **Spring for physics**: `spring({ frame, fps, config })` creates natural bouncy motion.

4. **SVG is powerful**: Most visualizations use SVG for crisp, scalable graphics.

5. **Sequences for scenes**: Use `<Sequence from={frameNumber} durationInFrames={n}>` for multi-part compositions.

## The Agent is NOT Limited To These Patterns

The agent should feel free to:
- Invent completely new visualization types
- Combine techniques in novel ways
- Use CSS animations, Canvas, or any web technology
- Create abstract, artistic, or unconventional visualizations
- Adapt to whatever data and story the user needs

These examples are a starting vocabulary, not a complete language.

"""
Video Animation Templates for Remotion

This module provides reusable animation templates that can be injected into LLM prompts
to help generate proper Remotion video code. Each template is a complete, working
component that demonstrates key animation concepts.

Usage:
    from iot_agent.llm.skills.video_templates import (
        ANIMATED_GAUGE_TEMPLATE,
        ANIMATED_LINE_CHART_TEMPLATE,
        DATA_STORY_TEMPLATE,
        FADE_IN_TEXT_TEMPLATE,
        get_template_prompt,
        get_all_templates_summary,
    )

    # Inject specific template into prompt
    prompt = f"Create a gauge visualization. Here's a reference template:\\n{ANIMATED_GAUGE_TEMPLATE}"

    # Or get a summary of all available templates
    summary = get_all_templates_summary()
"""

from typing import Dict, List, Optional


# =============================================================================
# FADE IN TEXT TEMPLATE
# =============================================================================
# The simplest animation pattern - text that fades in with upward motion.
# Perfect for titles, labels, and any text content.

FADE_IN_TEXT_TEMPLATE = '''
/**
 * Fade In Text Component
 *
 * A simple, reusable text reveal animation.
 * Combines opacity fade with upward translateY motion.
 *
 * Animation Logic:
 * - useCurrentFrame() returns the current frame number (0, 1, 2, ...)
 * - interpolate() maps frame values to animation values
 * - extrapolateRight: 'clamp' prevents values from going beyond the target
 * - Easing.out(Easing.cubic) makes the motion start fast and slow down
 */

import React from 'react';
import {
  AbsoluteFill,
  useCurrentFrame,
  interpolate,
  Easing,
} from 'remotion';

interface FadeInTextProps {
  text: string;
  delay?: number;        // Frame to start animation (default 0)
  duration?: number;     // Animation duration in frames (default 20)
  fontSize?: number;
  color?: string;
}

export const FadeInText: React.FC<FadeInTextProps> = ({
  text,
  delay = 0,
  duration = 20,
  fontSize = 48,
  color = '#fff',
}) => {
  // Get the current frame number
  const frame = useCurrentFrame();

  // Opacity: fades from 0 to 1 over the duration
  // interpolate(currentValue, inputRange, outputRange, options)
  const opacity = interpolate(
    frame,
    [delay, delay + duration],    // When frame is between delay and delay+duration
    [0, 1],                        // Map to opacity 0 to 1
    {
      extrapolateLeft: 'clamp',    // Before delay: stay at 0
      extrapolateRight: 'clamp',   // After delay+duration: stay at 1
    }
  );

  // Y position: moves from 30px below to 0 (final position)
  const translateY = interpolate(
    frame,
    [delay, delay + duration],
    [30, 0],
    {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
      easing: Easing.out(Easing.cubic),  // Smooth deceleration
    }
  );

  return (
    <div
      style={{
        opacity,
        transform: `translateY(${translateY}px)`,
        fontSize,
        color,
        fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif',
        fontWeight: 600,
      }}
    >
      {text}
    </div>
  );
};

// Example usage in a composition:
export const FadeInTextDemo: React.FC = () => {
  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        alignItems: 'center',
        gap: 20,
      }}
    >
      {/* Staggered text reveals */}
      <FadeInText text="Hello" delay={0} fontSize={64} />
      <FadeInText text="World" delay={15} fontSize={64} />
      <FadeInText text="From Remotion" delay={30} fontSize={32} color="rgba(255,255,255,0.6)" />
    </AbsoluteFill>
  );
};
'''


# =============================================================================
# ANIMATED GAUGE TEMPLATE
# =============================================================================
# A circular gauge with spring physics for displaying sensor values.
# Uses SVG circle with stroke-dasharray/dashoffset for the arc animation.

ANIMATED_GAUGE_TEMPLATE = '''
/**
 * Animated Gauge Component
 *
 * A circular ring gauge for displaying sensor values (0-100 scale).
 * Uses spring() for bouncy, physics-based fill animation.
 *
 * Animation Logic:
 * - spring() creates natural motion with overshoot and settle
 * - SVG stroke-dasharray defines the total circumference
 * - stroke-dashoffset controls how much of the circle is visible
 * - Color changes based on value thresholds
 */

import React from 'react';
import {
  AbsoluteFill,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
  spring,
} from 'remotion';

interface AnimatedGaugeProps {
  value: number;           // Value to display (0-100)
  label?: string;          // Label text (e.g., "Temperature")
  unit?: string;           // Unit text (e.g., "°C", "%")
  size?: number;           // Gauge diameter in pixels
  thresholds?: [number, number];  // [warning, critical] thresholds
}

export const AnimatedGauge: React.FC<AnimatedGaugeProps> = ({
  value = 75,
  label = 'Sensor Value',
  unit = '%',
  size = 300,
  thresholds = [30, 70],
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Normalize value to 0-1 range
  const normalizedValue = Math.min(Math.max(value / 100, 0), 1);

  // Spring animation for smooth fill
  // spring() returns 0 to ~1 with physics-based easing
  const springProgress = spring({
    frame,
    fps,
    config: {
      damping: 15,      // Lower = more bouncy
      stiffness: 80,    // Higher = faster
      mass: 1,
    },
    durationInFrames: 90,
  });

  // Animated value for the gauge
  const animatedValue = normalizedValue * springProgress;

  // SVG circle calculations
  const strokeWidth = size * 0.08;
  const radius = (size - strokeWidth) / 2;
  const circumference = 2 * Math.PI * radius;
  const center = size / 2;

  // stroke-dashoffset controls the fill amount
  // Full circumference = empty circle, 0 = full circle
  const strokeDashoffset = circumference * (1 - animatedValue);

  // Color based on thresholds
  const getColor = (): string => {
    const percentage = value;
    if (percentage <= thresholds[0]) return '#30D158';  // Green - normal
    if (percentage <= thresholds[1]) return '#FF9F0A';  // Orange - warning
    return '#FF453A';  // Red - critical
  };
  const gaugeColor = getColor();

  // Animated display value (counts up with spring)
  const displayValue = Math.round(value * springProgress);

  // Label fade-in animation
  const labelOpacity = interpolate(frame, [20, 40], [0, 1], {
    extrapolateRight: 'clamp',
  });

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        display: 'flex',
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif',
      }}
    >
      {/* Gauge container */}
      <div style={{ position: 'relative', width: size, height: size }}>

        {/* SVG Gauge */}
        <svg
          width={size}
          height={size}
          style={{ transform: 'rotate(-90deg)' }}  // Start from top
        >
          {/* Background track */}
          <circle
            cx={center}
            cy={center}
            r={radius}
            fill="none"
            stroke="rgba(255, 255, 255, 0.1)"
            strokeWidth={strokeWidth}
          />

          {/* Animated fill arc */}
          <circle
            cx={center}
            cy={center}
            r={radius}
            fill="none"
            stroke={gaugeColor}
            strokeWidth={strokeWidth}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
          />
        </svg>

        {/* Center text */}
        <div
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
            width: size,
            height: size,
            display: 'flex',
            flexDirection: 'column',
            justifyContent: 'center',
            alignItems: 'center',
          }}
        >
          {/* Value display */}
          <div style={{ color: '#fff', fontSize: size * 0.2, fontWeight: 700 }}>
            {displayValue}
            <span style={{ fontSize: size * 0.08, color: 'rgba(255,255,255,0.7)' }}>
              {unit}
            </span>
          </div>

          {/* Label */}
          <div
            style={{
              color: 'rgba(255, 255, 255, 0.6)',
              fontSize: size * 0.05,
              marginTop: 8,
              opacity: labelOpacity,
            }}
          >
            {label}
          </div>

          {/* Status indicator */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              marginTop: 12,
              opacity: labelOpacity,
            }}
          >
            <div
              style={{
                width: 8,
                height: 8,
                borderRadius: '50%',
                backgroundColor: gaugeColor,
                marginRight: 8,
              }}
            />
            <span style={{ color: gaugeColor, fontSize: size * 0.04, fontWeight: 600 }}>
              {value <= thresholds[0] ? 'Normal' : value <= thresholds[1] ? 'Warning' : 'Critical'}
            </span>
          </div>
        </div>
      </div>
    </AbsoluteFill>
  );
};
'''


# =============================================================================
# ANIMATED LINE CHART TEMPLATE
# =============================================================================
# A time series chart that "draws" itself with an animated line.
# Perfect for sensor data trends.

ANIMATED_LINE_CHART_TEMPLATE = '''
/**
 * Animated Line Chart Component
 *
 * A line chart that draws itself over time.
 * Uses stroke-dashoffset animation for the "drawing" effect.
 *
 * Animation Logic:
 * - Convert data points to SVG path coordinates
 * - Use stroke-dasharray set to path length
 * - Animate stroke-dashoffset from pathLength to 0
 * - Stagger dot appearance after line draws
 */

import React from 'react';
import {
  AbsoluteFill,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
  Easing,
} from 'remotion';

interface DataPoint {
  x: number;  // 0-1 normalized
  y: number;  // 0-1 normalized
}

interface AnimatedLineChartProps {
  data: DataPoint[];
  title?: string;
  subtitle?: string;
  lineColor?: string;
  showDots?: boolean;
}

// Default sample data
const DEFAULT_DATA: DataPoint[] = [
  { x: 0, y: 0.3 },
  { x: 0.2, y: 0.45 },
  { x: 0.4, y: 0.55 },
  { x: 0.6, y: 0.48 },
  { x: 0.8, y: 0.72 },
  { x: 1, y: 0.68 },
];

export const AnimatedLineChart: React.FC<AnimatedLineChartProps> = ({
  data = DEFAULT_DATA,
  title = 'Sensor Trend',
  subtitle = 'Over time',
  lineColor = '#0A84FF',
  showDots = true,
}) => {
  const frame = useCurrentFrame();

  // Chart dimensions
  const padding = { top: 100, right: 60, bottom: 60, left: 60 };
  const chartWidth = 1920 - padding.left - padding.right;
  const chartHeight = 1080 - padding.top - padding.bottom;

  // Title fade-in (frames 0-30)
  const titleOpacity = interpolate(frame, [0, 30], [0, 1], {
    extrapolateRight: 'clamp',
  });

  // Convert data points to SVG path
  const pointsToPath = (points: DataPoint[]): string => {
    return points
      .map((point, index) => {
        const x = padding.left + point.x * chartWidth;
        const y = padding.top + (1 - point.y) * chartHeight;  // Invert Y
        return `${index === 0 ? 'M' : 'L'} ${x} ${y}`;
      })
      .join(' ');
  };

  const pathData = pointsToPath(data);

  // Approximate path length for animation
  const pathLength = data.reduce((acc, point, index) => {
    if (index === 0) return 0;
    const prev = data[index - 1];
    const dx = (point.x - prev.x) * chartWidth;
    const dy = (point.y - prev.y) * chartHeight;
    return acc + Math.sqrt(dx * dx + dy * dy);
  }, 0);

  // Line drawing animation (frames 30-120)
  const lineProgress = interpolate(frame, [30, 120], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.inOut(Easing.cubic),
  });

  const strokeDashoffset = pathLength * (1 - lineProgress);

  // Dot animations (appear after line, staggered)
  const getDotOpacity = (index: number): number => {
    const dotStart = 120 + index * 5;
    return interpolate(frame, [dotStart, dotStart + 10], [0, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    });
  };

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif',
      }}
    >
      {/* Title */}
      <div
        style={{
          position: 'absolute',
          top: 30,
          left: padding.left,
          opacity: titleOpacity,
        }}
      >
        <h1 style={{ color: '#fff', fontSize: 42, fontWeight: 600, margin: 0 }}>
          {title}
        </h1>
        <p style={{ color: 'rgba(255,255,255,0.6)', fontSize: 20, margin: '8px 0 0' }}>
          {subtitle}
        </p>
      </div>

      {/* Chart SVG */}
      <svg width={1920} height={1080}>
        {/* Grid lines */}
        <line
          x1={padding.left}
          y1={padding.top + chartHeight}
          x2={padding.left + chartWidth}
          y2={padding.top + chartHeight}
          stroke="rgba(255,255,255,0.2)"
          strokeWidth={1}
        />
        <line
          x1={padding.left}
          y1={padding.top}
          x2={padding.left}
          y2={padding.top + chartHeight}
          stroke="rgba(255,255,255,0.2)"
          strokeWidth={1}
        />

        {/* Animated line */}
        <path
          d={pathData}
          fill="none"
          stroke={lineColor}
          strokeWidth={4}
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray={pathLength}
          strokeDashoffset={strokeDashoffset}
        />

        {/* Data point dots */}
        {showDots && data.map((point, index) => {
          const x = padding.left + point.x * chartWidth;
          const y = padding.top + (1 - point.y) * chartHeight;
          const opacity = getDotOpacity(index);

          return (
            <g key={index} opacity={opacity}>
              <circle cx={x} cy={y} r={8} fill={lineColor} />
              <circle cx={x} cy={y} r={4} fill="#fff" opacity={0.8} />
            </g>
          );
        })}
      </svg>

      {/* Current value display */}
      <div
        style={{
          position: 'absolute',
          right: padding.right,
          top: padding.top,
          textAlign: 'right',
          opacity: interpolate(frame, [140, 160], [0, 1], { extrapolateRight: 'clamp' }),
        }}
      >
        <div style={{ color: lineColor, fontSize: 64, fontWeight: 700 }}>
          {Math.round(data[data.length - 1].y * 100)}
        </div>
        <div style={{ color: 'rgba(255,255,255,0.6)', fontSize: 18 }}>
          Latest Value
        </div>
      </div>
    </AbsoluteFill>
  );
};
'''


# =============================================================================
# DATA STORY TEMPLATE
# =============================================================================
# A multi-scene narrative video using Sequence components.
# Perfect for presenting insights with a story arc.

DATA_STORY_TEMPLATE = '''
/**
 * Data Story Component
 *
 * A multi-scene narrative using Remotion's Sequence component.
 * Structure: Hook -> Context -> Discovery -> Conclusion
 *
 * Animation Logic:
 * - Sequence defines when each scene appears and how long it lasts
 * - Inside Sequence, useCurrentFrame() resets to 0
 * - Scene transitions use opacity interpolation
 * - Each scene has its own internal animations
 */

import React from 'react';
import {
  AbsoluteFill,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
  Sequence,
  spring,
  Easing,
} from 'remotion';

// Reusable fade-in component
const FadeIn: React.FC<{
  children: React.ReactNode;
  delay?: number;
  duration?: number;
}> = ({ children, delay = 0, duration = 20 }) => {
  const frame = useCurrentFrame();
  const opacity = interpolate(frame, [delay, delay + duration], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });
  const translateY = interpolate(frame, [delay, delay + duration], [30, 0], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.cubic),
  });

  return (
    <div style={{ opacity, transform: `translateY(${translateY}px)` }}>
      {children}
    </div>
  );
};

// Scene 1: Hook - Grab attention with a question
const HookScene: React.FC<{ question: string }> = ({ question }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const scale = spring({ frame, fps, config: { damping: 15, stiffness: 100 } });

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif',
      }}
    >
      <div style={{ transform: `scale(${scale})`, textAlign: 'center' }}>
        <h1 style={{ color: '#fff', fontSize: 64, fontWeight: 700, margin: 0 }}>
          {question}
        </h1>
        <div style={{ color: '#FF453A', fontSize: 100, marginTop: 20 }}>?</div>
      </div>
    </AbsoluteFill>
  );
};

// Scene 2: Insight - Present the key finding
const InsightScene: React.FC<{ value: number; label: string; unit: string }> = ({
  value,
  label,
  unit,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const numberProgress = spring({ frame: frame - 20, fps, config: { damping: 20 } });
  const displayValue = Math.round(value * numberProgress);

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif',
      }}
    >
      <FadeIn delay={0}>
        <div style={{ color: 'rgba(255,255,255,0.5)', fontSize: 18, textTransform: 'uppercase', letterSpacing: '0.2em' }}>
          Key Finding
        </div>
      </FadeIn>

      <FadeIn delay={15}>
        <div style={{ color: '#0A84FF', fontSize: 120, fontWeight: 700, marginTop: 20 }}>
          {displayValue}
          <span style={{ fontSize: 48 }}>{unit}</span>
        </div>
      </FadeIn>

      <FadeIn delay={30}>
        <div style={{ color: '#fff', fontSize: 32, marginTop: 20 }}>
          {label}
        </div>
      </FadeIn>
    </AbsoluteFill>
  );
};

// Scene 3: Conclusion - Summarize and recommend
const ConclusionScene: React.FC<{ title: string; action: string }> = ({
  title,
  action,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const checkScale = spring({ frame: frame - 20, fps, config: { damping: 12 } });

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        display: 'flex',
        flexDirection: 'column',
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily: '-apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif',
      }}
    >
      {/* Checkmark */}
      <div
        style={{
          width: 100,
          height: 100,
          borderRadius: '50%',
          backgroundColor: 'rgba(48, 209, 88, 0.2)',
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
          transform: `scale(${checkScale})`,
        }}
      >
        <svg width={50} height={50} viewBox="0 0 24 24">
          <path d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z" fill="#30D158" />
        </svg>
      </div>

      <FadeIn delay={30}>
        <h1 style={{ color: '#fff', fontSize: 48, fontWeight: 700, margin: '30px 0 0', textAlign: 'center', maxWidth: 800 }}>
          {title}
        </h1>
      </FadeIn>

      <FadeIn delay={50}>
        <div
          style={{
            backgroundColor: 'rgba(255,255,255,0.05)',
            borderRadius: 16,
            padding: '20px 40px',
            marginTop: 30,
            border: '1px solid rgba(255,255,255,0.1)',
          }}
        >
          <div style={{ color: '#0A84FF', fontSize: 14, fontWeight: 600, textTransform: 'uppercase', letterSpacing: '0.1em' }}>
            Recommended Action
          </div>
          <div style={{ color: 'rgba(255,255,255,0.8)', fontSize: 20, marginTop: 8 }}>
            {action}
          </div>
        </div>
      </FadeIn>
    </AbsoluteFill>
  );
};

// Main composition
interface DataStoryProps {
  question?: string;
  insightValue?: number;
  insightLabel?: string;
  insightUnit?: string;
  conclusionTitle?: string;
  recommendedAction?: string;
}

export const DataStory: React.FC<DataStoryProps> = ({
  question = 'What caused the temperature spike?',
  insightValue = 89,
  insightLabel = 'Peak Temperature Recorded',
  insightUnit = '°C',
  conclusionTitle = 'Cooling system malfunction detected',
  recommendedAction = 'Schedule maintenance inspection within 24 hours',
}) => {
  // Scene durations (at 30fps)
  // Scene 1: Hook - 3 seconds (90 frames)
  // Scene 2: Insight - 4 seconds (120 frames)
  // Scene 3: Conclusion - 4 seconds (120 frames)

  return (
    <AbsoluteFill style={{ backgroundColor: '#000' }}>
      {/* Scene 1: Hook */}
      <Sequence from={0} durationInFrames={90}>
        <HookScene question={question} />
      </Sequence>

      {/* Scene 2: Insight */}
      <Sequence from={90} durationInFrames={120}>
        <InsightScene value={insightValue} label={insightLabel} unit={insightUnit} />
      </Sequence>

      {/* Scene 3: Conclusion */}
      <Sequence from={210} durationInFrames={120}>
        <ConclusionScene title={conclusionTitle} action={recommendedAction} />
      </Sequence>

      {/* Progress indicator */}
      <div
        style={{
          position: 'absolute',
          bottom: 40,
          left: '50%',
          transform: 'translateX(-50%)',
          display: 'flex',
          gap: 8,
        }}
      >
        {/* Dot indicators handled by parent */}
      </div>
    </AbsoluteFill>
  );
};

// Total duration: 330 frames = 11 seconds at 30fps
'''


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

# Dictionary of all templates for easy access
TEMPLATES: Dict[str, str] = {
    "fade_in_text": FADE_IN_TEXT_TEMPLATE,
    "animated_gauge": ANIMATED_GAUGE_TEMPLATE,
    "animated_line_chart": ANIMATED_LINE_CHART_TEMPLATE,
    "data_story": DATA_STORY_TEMPLATE,
}

# Template descriptions for the LLM to understand when to use each
TEMPLATE_DESCRIPTIONS: Dict[str, str] = {
    "fade_in_text": (
        "Simple text reveal animation with opacity fade and upward motion. "
        "Use for titles, labels, and any text content. Supports staggered delays."
    ),
    "animated_gauge": (
        "Circular ring gauge with spring physics for sensor values (0-100 scale). "
        "Features color thresholds (normal/warning/critical), counting animation, "
        "and status indicator. Perfect for temperature, humidity, CPU usage, etc."
    ),
    "animated_line_chart": (
        "Time series line chart that draws itself progressively. "
        "Includes staggered dot appearance and current value display. "
        "Use for sensor trends, historical data, and continuous measurements."
    ),
    "data_story": (
        "Multi-scene narrative video using Sequence components. "
        "Structure: Hook (question) -> Insight (key finding) -> Conclusion (action). "
        "Perfect for presenting analysis results and recommendations."
    ),
}


def get_template(name: str) -> Optional[str]:
    """
    Get a specific template by name.

    Args:
        name: Template name (fade_in_text, animated_gauge, animated_line_chart, data_story)

    Returns:
        Template string or None if not found
    """
    return TEMPLATES.get(name.lower())


def get_template_prompt(name: str, include_description: bool = True) -> str:
    """
    Get a template formatted for injection into an LLM prompt.

    Args:
        name: Template name
        include_description: Whether to include the description

    Returns:
        Formatted template string with description and code
    """
    template = TEMPLATES.get(name.lower())
    if not template:
        return f"Template '{name}' not found. Available: {', '.join(TEMPLATES.keys())}"

    description = TEMPLATE_DESCRIPTIONS.get(name.lower(), "")

    if include_description:
        return f"""## {name.replace('_', ' ').title()} Template

**When to use:** {description}

**Code:**
```tsx
{template}
```
"""
    return template


def get_all_templates_summary() -> str:
    """
    Get a summary of all available templates for prompt injection.

    Returns:
        Formatted summary of all templates
    """
    summary = """# Available Video Animation Templates

These are ready-to-use Remotion component templates. Reference them when generating video code.

"""
    for name, description in TEMPLATE_DESCRIPTIONS.items():
        summary += f"## {name.replace('_', ' ').title()}\n{description}\n\n"

    summary += """
## Quick Reference - Key Remotion Concepts

```tsx
// Get current frame (your animation clock)
const frame = useCurrentFrame();

// Get video settings
const { fps, width, height, durationInFrames } = useVideoConfig();

// Linear animation (opacity, position, etc.)
const value = interpolate(frame, [startFrame, endFrame], [startValue, endValue], {
  extrapolateLeft: 'clamp',
  extrapolateRight: 'clamp',
  easing: Easing.out(Easing.cubic),  // Optional
});

// Physics-based animation (bouncy, natural feel)
const progress = spring({
  frame,
  fps,
  config: { damping: 15, stiffness: 100 },
});

// Scene timing
<Sequence from={frameNumber} durationInFrames={length}>
  <YourScene />
</Sequence>
```
"""
    return summary


def get_templates_for_visualization_type(viz_type: str) -> List[str]:
    """
    Suggest templates based on visualization type.

    Args:
        viz_type: Type of visualization (gauge, chart, story, text)

    Returns:
        List of recommended template names
    """
    viz_type = viz_type.lower()

    if any(word in viz_type for word in ["gauge", "meter", "ring", "circular", "dial"]):
        return ["animated_gauge", "fade_in_text"]

    if any(word in viz_type for word in ["chart", "line", "trend", "series", "graph"]):
        return ["animated_line_chart", "fade_in_text"]

    if any(word in viz_type for word in ["story", "narrative", "report", "presentation"]):
        return ["data_story", "fade_in_text"]

    if any(word in viz_type for word in ["text", "title", "label", "message"]):
        return ["fade_in_text"]

    # Default: return all
    return list(TEMPLATES.keys())


# =============================================================================
# COMBINED PROMPT INJECTION
# =============================================================================

def build_video_generation_context(
    visualization_type: Optional[str] = None,
    include_all: bool = False,
) -> str:
    """
    Build a context string for video generation prompts.

    Args:
        visualization_type: Optional type hint for filtering templates
        include_all: If True, include all templates regardless of type

    Returns:
        Formatted context string for prompt injection
    """
    context = """# Remotion Video Generation Reference

You are generating Remotion video code. Use these templates and patterns as reference.

"""

    if include_all or not visualization_type:
        # Include all templates
        for name in TEMPLATES:
            context += get_template_prompt(name) + "\n\n"
    else:
        # Include relevant templates based on type
        relevant = get_templates_for_visualization_type(visualization_type)
        for name in relevant:
            context += get_template_prompt(name) + "\n\n"

    context += """
## Important Reminders

1. **Frame is your clock**: At 30fps, frame 30 = 1 second
2. **Always clamp interpolations**: Use `extrapolateLeft/Right: 'clamp'`
3. **Use spring for UI elements**: Creates natural, bouncy motion
4. **AbsoluteFill for layout**: Full-canvas container for layering
5. **SVG for graphics**: Scalable, animatable, and performant

Generate clean, working code that follows these patterns.
"""
    return context

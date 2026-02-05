/**
 * Gauge Animation - Remotion Composition
 *
 * A circular ring gauge inspired by Apple Watch fitness rings.
 * Uses spring() for bouncy, natural-feeling fill animations.
 *
 * Key Animation Concepts:
 * - spring(): Physics-based animation for natural motion
 * - SVG arc drawing using stroke-dasharray/stroke-dashoffset
 * - Color interpolation based on value thresholds
 *
 * Apple Watch Aesthetic:
 * - Ring gauge design
 * - Gradient colors
 * - Glowing effects
 * - Bold SF Pro typography
 */

import React from 'react';
import {
  AbsoluteFill,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
  spring,
  Easing,
} from 'remotion';

interface GaugeAnimationProps {
  // Value to display (0-100)
  value: number;
  // Maximum value for the gauge
  maxValue?: number;
  // Label for the metric
  label?: string;
  // Unit to display (e.g., '%', '°C', 'ppm')
  unit?: string;
  // Size of the gauge in pixels
  size?: number;
  // Ring thickness
  thickness?: number;
  // Color thresholds: [low, medium, high]
  thresholds?: [number, number];
  // Colors for each threshold zone
  colors?: {
    low: string;
    medium: string;
    high: string;
  };
}

export const GaugeAnimation: React.FC<GaugeAnimationProps> = ({
  value = 75,
  maxValue = 100,
  label = 'CPU Usage',
  unit = '%',
  size = 400,
  thickness = 30,
  thresholds = [30, 70],
  colors = {
    low: '#30D158', // Apple green - good
    medium: '#FF9F0A', // Apple orange - warning
    high: '#FF453A', // Apple red - critical
  },
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Calculate the normalized value (0-1)
  const normalizedValue = Math.min(value / maxValue, 1);

  // Determine color based on thresholds
  const getColor = (val: number): string => {
    const percentage = (val / maxValue) * 100;
    if (percentage <= thresholds[0]) return colors.low;
    if (percentage <= thresholds[1]) return colors.medium;
    return colors.high;
  };

  const gaugeColor = getColor(value);

  // Spring animation for the gauge fill
  // The spring() function creates a physics-based animation
  // that naturally overshoots and settles
  const springProgress = spring({
    frame,
    fps,
    config: {
      damping: 15, // Lower = more bouncy
      stiffness: 80, // Higher = faster
      mass: 1,
    },
    durationInFrames: 90, // Animation completes in ~3 seconds
  });

  // Current animated value
  const animatedValue = normalizedValue * springProgress;

  // SVG circle calculations
  const center = size / 2;
  const radius = (size - thickness) / 2;
  const circumference = 2 * Math.PI * radius;

  // Stroke dashoffset controls how much of the circle is visible
  // Full circumference = empty, 0 = full circle
  const strokeDashoffset = circumference * (1 - animatedValue);

  // Background ring opacity animation
  const bgOpacity = interpolate(frame, [0, 30], [0, 0.2], {
    extrapolateRight: 'clamp',
  });

  // Label animations
  const labelOpacity = interpolate(frame, [20, 40], [0, 1], {
    extrapolateRight: 'clamp',
  });
  const labelY = interpolate(frame, [20, 40], [20, 0], {
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.cubic),
  });

  // Value counter animation
  const displayValue = Math.round(value * springProgress);

  // Glow intensity based on value (higher = more glow)
  const glowIntensity = interpolate(normalizedValue, [0, 1], [5, 15]);

  // Pulse animation for high values (warning effect)
  const shouldPulse = value / maxValue > thresholds[1] / 100;
  const pulseScale = shouldPulse
    ? 1 + 0.02 * Math.sin((frame / fps) * Math.PI * 2)
    : 1;
  const pulseOpacity = shouldPulse
    ? 0.3 + 0.1 * Math.sin((frame / fps) * Math.PI * 2)
    : 0.3;

  // Tick marks around the gauge
  const tickCount = 12;
  const ticks = Array.from({ length: tickCount }, (_, i) => {
    const angle = (i / tickCount) * 360 - 90; // Start from top
    const radian = (angle * Math.PI) / 180;
    const innerRadius = radius - thickness / 2 - 15;
    const outerRadius = radius - thickness / 2 - 5;

    return {
      x1: center + Math.cos(radian) * innerRadius,
      y1: center + Math.sin(radian) * innerRadius,
      x2: center + Math.cos(radian) * outerRadius,
      y2: center + Math.sin(radian) * outerRadius,
      isMajor: i % 3 === 0,
    };
  });

  // Color interpolation for smooth transitions
  const getGradientColors = () => {
    const startColor = colors.low;
    const endColor = gaugeColor;
    return { startColor, endColor };
  };

  const { startColor, endColor } = getGradientColors();

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        display: 'flex',
        justifyContent: 'center',
        alignItems: 'center',
        fontFamily:
          '-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", sans-serif',
      }}
    >
      {/* SVG Definitions */}
      <svg style={{ position: 'absolute', width: 0, height: 0 }}>
        <defs>
          {/* Gradient for the gauge arc */}
          <linearGradient
            id="gaugeGradient"
            x1="0%"
            y1="0%"
            x2="100%"
            y2="100%"
          >
            <stop offset="0%" stopColor={startColor} />
            <stop offset="100%" stopColor={endColor} />
          </linearGradient>

          {/* Glow filter */}
          <filter
            id="gaugeGlow"
            x="-50%"
            y="-50%"
            width="200%"
            height="200%"
          >
            <feGaussianBlur
              stdDeviation={glowIntensity}
              result="coloredBlur"
            />
            <feMerge>
              <feMergeNode in="coloredBlur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>

          {/* Drop shadow for depth */}
          <filter id="shadow" x="-20%" y="-20%" width="140%" height="140%">
            <feDropShadow
              dx="0"
              dy="4"
              stdDeviation="8"
              floodColor="#000"
              floodOpacity="0.5"
            />
          </filter>
        </defs>
      </svg>

      {/* Main gauge container */}
      <div
        style={{
          position: 'relative',
          width: size,
          height: size,
          transform: `scale(${pulseScale})`,
        }}
      >
        {/* SVG Gauge */}
        <svg
          width={size}
          height={size}
          style={{ transform: 'rotate(-90deg)' }} // Start from top
        >
          {/* Background track */}
          <circle
            cx={center}
            cy={center}
            r={radius}
            fill="none"
            stroke="rgba(255, 255, 255, 0.1)"
            strokeWidth={thickness}
            opacity={bgOpacity}
          />

          {/* Animated fill arc */}
          <circle
            cx={center}
            cy={center}
            r={radius}
            fill="none"
            stroke={gaugeColor}
            strokeWidth={thickness}
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            filter="url(#gaugeGlow)"
            style={{
              transition: 'stroke 0.3s ease',
            }}
          />

          {/* Inner glow ring */}
          <circle
            cx={center}
            cy={center}
            r={radius - thickness / 2}
            fill="none"
            stroke={gaugeColor}
            strokeWidth={2}
            opacity={pulseOpacity}
          />
        </svg>

        {/* Tick marks (decorative) */}
        <svg
          width={size}
          height={size}
          style={{
            position: 'absolute',
            top: 0,
            left: 0,
          }}
        >
          {ticks.map((tick, i) => {
            const tickOpacity = interpolate(
              frame,
              [10 + i * 2, 20 + i * 2],
              [0, tick.isMajor ? 0.6 : 0.3],
              { extrapolateRight: 'clamp' }
            );
            return (
              <line
                key={i}
                x1={tick.x1}
                y1={tick.y1}
                x2={tick.x2}
                y2={tick.y2}
                stroke="rgba(255, 255, 255, 1)"
                strokeWidth={tick.isMajor ? 2 : 1}
                opacity={tickOpacity}
              />
            );
          })}
        </svg>

        {/* Center content */}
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
          <div
            style={{
              color: '#fff',
              fontSize: size * 0.2,
              fontWeight: 700,
              letterSpacing: '-0.03em',
              lineHeight: 1,
            }}
          >
            {displayValue}
            <span
              style={{
                fontSize: size * 0.08,
                fontWeight: 500,
                color: 'rgba(255, 255, 255, 0.7)',
                marginLeft: 4,
              }}
            >
              {unit}
            </span>
          </div>

          {/* Label */}
          <div
            style={{
              color: 'rgba(255, 255, 255, 0.6)',
              fontSize: size * 0.05,
              fontWeight: 500,
              marginTop: 8,
              opacity: labelOpacity,
              transform: `translateY(${labelY}px)`,
            }}
          >
            {label}
          </div>

          {/* Status indicator */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              marginTop: 16,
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
                boxShadow: `0 0 10px ${gaugeColor}`,
              }}
            />
            <span
              style={{
                color: gaugeColor,
                fontSize: size * 0.035,
                fontWeight: 600,
                textTransform: 'uppercase',
                letterSpacing: '0.1em',
              }}
            >
              {value <= thresholds[0]
                ? 'Normal'
                : value <= thresholds[1]
                  ? 'Warning'
                  : 'Critical'}
            </span>
          </div>
        </div>
      </div>

      {/* Min/Max labels */}
      <div
        style={{
          position: 'absolute',
          bottom: '15%',
          width: '100%',
          display: 'flex',
          justifyContent: 'center',
          gap: 60,
          opacity: labelOpacity,
        }}
      >
        <div style={{ textAlign: 'center' }}>
          <div
            style={{
              color: 'rgba(255, 255, 255, 0.4)',
              fontSize: 14,
              marginBottom: 4,
            }}
          >
            MIN
          </div>
          <div style={{ color: 'rgba(255, 255, 255, 0.7)', fontSize: 20 }}>
            0{unit}
          </div>
        </div>
        <div style={{ textAlign: 'center' }}>
          <div
            style={{
              color: 'rgba(255, 255, 255, 0.4)',
              fontSize: 14,
              marginBottom: 4,
            }}
          >
            MAX
          </div>
          <div style={{ color: 'rgba(255, 255, 255, 0.7)', fontSize: 20 }}>
            {maxValue}
            {unit}
          </div>
        </div>
      </div>

      {/* Threshold indicators */}
      <div
        style={{
          position: 'absolute',
          right: '10%',
          top: '50%',
          transform: 'translateY(-50%)',
          opacity: labelOpacity,
        }}
      >
        {[
          { label: 'Low', color: colors.low, range: `0-${thresholds[0]}` },
          {
            label: 'Medium',
            color: colors.medium,
            range: `${thresholds[0]}-${thresholds[1]}`,
          },
          { label: 'High', color: colors.high, range: `${thresholds[1]}-100` },
        ].map((item) => (
          <div
            key={item.label}
            style={{
              display: 'flex',
              alignItems: 'center',
              marginBottom: 16,
            }}
          >
            <div
              style={{
                width: 12,
                height: 12,
                borderRadius: 3,
                backgroundColor: item.color,
                marginRight: 12,
              }}
            />
            <div>
              <div style={{ color: 'rgba(255, 255, 255, 0.8)', fontSize: 14 }}>
                {item.label}
              </div>
              <div style={{ color: 'rgba(255, 255, 255, 0.4)', fontSize: 12 }}>
                {item.range}%
              </div>
            </div>
          </div>
        ))}
      </div>
    </AbsoluteFill>
  );
};

// Remotion composition configuration
// Register this in your Root.tsx like:
// <Composition
//   id="GaugeAnimation"
//   component={GaugeAnimation}
//   durationInFrames={150}
//   fps={30}
//   width={1920}
//   height={1080}
//   defaultProps={{
//     value: 75,
//     label: "CPU Usage",
//     unit: "%",
//   }}
// />

export default GaugeAnimation;

/**
 * Animated Line Chart - Remotion Composition
 *
 * A line chart that draws itself over time, perfect for visualizing sensor trends.
 * Uses useCurrentFrame() for frame-by-frame animation and interpolate() for smooth transitions.
 *
 * Key Animation Concepts:
 * - useCurrentFrame(): Returns the current frame number (0, 1, 2, ...)
 * - interpolate(): Maps frame values to animation values (position, opacity, etc.)
 * - SVG path animation via stroke-dashoffset for the "drawing" effect
 *
 * Apple Aesthetic:
 * - Dark background (#000)
 * - Subtle gradient lines
 * - SF Pro font family
 * - Smooth, precise animations
 */

import React from 'react';
import {
  AbsoluteFill,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
  Easing,
} from 'remotion';

// Type definitions for our data
interface DataPoint {
  x: number;
  y: number;
  label?: string;
}

interface AnimatedLineChartProps {
  // The data points to visualize (normalized 0-1 for both x and y)
  data: DataPoint[];
  // Title displayed at the top
  title?: string;
  // Subtitle or unit label
  subtitle?: string;
  // Primary color for the line (Apple blue default)
  lineColor?: string;
  // Secondary color for gradient effect
  gradientColor?: string;
  // Show data point dots
  showDots?: boolean;
  // Show grid lines
  showGrid?: boolean;
}

// Default sample data simulating temperature sensor readings
const DEFAULT_DATA: DataPoint[] = [
  { x: 0, y: 0.3 },
  { x: 0.1, y: 0.35 },
  { x: 0.2, y: 0.45 },
  { x: 0.3, y: 0.42 },
  { x: 0.4, y: 0.55 },
  { x: 0.5, y: 0.65 },
  { x: 0.6, y: 0.58 },
  { x: 0.7, y: 0.72 },
  { x: 0.8, y: 0.78 },
  { x: 0.9, y: 0.82 },
  { x: 1, y: 0.75 },
];

export const AnimatedLineChart: React.FC<AnimatedLineChartProps> = ({
  data = DEFAULT_DATA,
  title = 'Temperature Trend',
  subtitle = '°C over 24 hours',
  lineColor = '#0A84FF', // Apple blue
  gradientColor = '#5E5CE6', // Apple purple
  showDots = true,
  showGrid = true,
}) => {
  const frame = useCurrentFrame();
  const { durationInFrames, fps } = useVideoConfig();

  // Chart dimensions (with padding)
  const padding = { top: 100, right: 60, bottom: 80, left: 60 };
  const chartWidth = 1920 - padding.left - padding.right;
  const chartHeight = 1080 - padding.top - padding.bottom;

  // Animation phases (in frames)
  // Phase 1: Title fades in (0-30 frames, ~1 second)
  // Phase 2: Grid draws (30-60 frames)
  // Phase 3: Line draws (60-180 frames, ~4 seconds)
  // Phase 4: Dots appear (180-240 frames)
  // Phase 5: Hold (240+)

  // Title animation
  const titleOpacity = interpolate(frame, [0, 30], [0, 1], {
    extrapolateRight: 'clamp',
  });
  const titleY = interpolate(frame, [0, 30], [-20, 0], {
    extrapolateRight: 'clamp',
    easing: Easing.out(Easing.cubic),
  });

  // Grid animation
  const gridOpacity = interpolate(frame, [30, 60], [0, 0.3], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
  });

  // Convert data points to SVG path coordinates
  const pointsToPath = (points: DataPoint[]): string => {
    return points
      .map((point, index) => {
        const x = padding.left + point.x * chartWidth;
        const y = padding.top + (1 - point.y) * chartHeight;
        return `${index === 0 ? 'M' : 'L'} ${x} ${y}`;
      })
      .join(' ');
  };

  const pathData = pointsToPath(data);

  // Calculate approximate path length for stroke animation
  // This is a simplified calculation; for production, use path.getTotalLength()
  const pathLength = data.reduce((acc, point, index) => {
    if (index === 0) return 0;
    const prevPoint = data[index - 1];
    const dx = (point.x - prevPoint.x) * chartWidth;
    const dy = (point.y - prevPoint.y) * chartHeight;
    return acc + Math.sqrt(dx * dx + dy * dy);
  }, 0);

  // Line drawing animation using stroke-dashoffset
  // The line "draws" itself from left to right
  const lineProgress = interpolate(frame, [60, 180], [0, 1], {
    extrapolateLeft: 'clamp',
    extrapolateRight: 'clamp',
    easing: Easing.inOut(Easing.cubic),
  });

  const strokeDashoffset = pathLength * (1 - lineProgress);

  // Dot visibility - each dot appears sequentially
  const getDotOpacity = (index: number): number => {
    const dotStartFrame = 180 + index * 5; // Stagger dot appearance
    return interpolate(frame, [dotStartFrame, dotStartFrame + 10], [0, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    });
  };

  // Dot scale animation (pop-in effect)
  const getDotScale = (index: number): number => {
    const dotStartFrame = 180 + index * 5;
    return interpolate(frame, [dotStartFrame, dotStartFrame + 15], [0, 1], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
      easing: Easing.out(Easing.back(2)),
    });
  };

  // Grid lines
  const horizontalGridLines = [0.25, 0.5, 0.75];
  const verticalGridLines = [0.25, 0.5, 0.75];

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        fontFamily:
          '-apple-system, BlinkMacSystemFont, "SF Pro Display", "SF Pro Text", sans-serif',
      }}
    >
      {/* SVG Gradient Definition */}
      <svg style={{ position: 'absolute', width: 0, height: 0 }}>
        <defs>
          <linearGradient id="lineGradient" x1="0%" y1="0%" x2="100%" y2="0%">
            <stop offset="0%" stopColor={lineColor} />
            <stop offset="100%" stopColor={gradientColor} />
          </linearGradient>
          <linearGradient id="areaGradient" x1="0%" y1="0%" x2="0%" y2="100%">
            <stop offset="0%" stopColor={lineColor} stopOpacity={0.3} />
            <stop offset="100%" stopColor={lineColor} stopOpacity={0} />
          </linearGradient>
          {/* Glow filter for the line */}
          <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4" result="coloredBlur" />
            <feMerge>
              <feMergeNode in="coloredBlur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>
        </defs>
      </svg>

      {/* Title */}
      <div
        style={{
          position: 'absolute',
          top: 30,
          left: padding.left,
          opacity: titleOpacity,
          transform: `translateY(${titleY}px)`,
        }}
      >
        <h1
          style={{
            color: '#fff',
            fontSize: 42,
            fontWeight: 600,
            margin: 0,
            letterSpacing: '-0.02em',
          }}
        >
          {title}
        </h1>
        <p
          style={{
            color: 'rgba(255, 255, 255, 0.6)',
            fontSize: 20,
            fontWeight: 400,
            margin: '8px 0 0 0',
          }}
        >
          {subtitle}
        </p>
      </div>

      {/* Chart SVG */}
      <svg
        width={1920}
        height={1080}
        style={{ position: 'absolute', top: 0, left: 0 }}
      >
        {/* Grid Lines */}
        {showGrid && (
          <g opacity={gridOpacity}>
            {/* Horizontal grid lines */}
            {horizontalGridLines.map((ratio) => (
              <line
                key={`h-${ratio}`}
                x1={padding.left}
                y1={padding.top + (1 - ratio) * chartHeight}
                x2={padding.left + chartWidth}
                y2={padding.top + (1 - ratio) * chartHeight}
                stroke="rgba(255, 255, 255, 0.2)"
                strokeWidth={1}
                strokeDasharray="4 4"
              />
            ))}
            {/* Vertical grid lines */}
            {verticalGridLines.map((ratio) => (
              <line
                key={`v-${ratio}`}
                x1={padding.left + ratio * chartWidth}
                y1={padding.top}
                x2={padding.left + ratio * chartWidth}
                y2={padding.top + chartHeight}
                stroke="rgba(255, 255, 255, 0.2)"
                strokeWidth={1}
                strokeDasharray="4 4"
              />
            ))}
            {/* Axis lines */}
            <line
              x1={padding.left}
              y1={padding.top + chartHeight}
              x2={padding.left + chartWidth}
              y2={padding.top + chartHeight}
              stroke="rgba(255, 255, 255, 0.4)"
              strokeWidth={2}
            />
            <line
              x1={padding.left}
              y1={padding.top}
              x2={padding.left}
              y2={padding.top + chartHeight}
              stroke="rgba(255, 255, 255, 0.4)"
              strokeWidth={2}
            />
          </g>
        )}

        {/* Animated area fill under the line */}
        <path
          d={`${pathData} L ${padding.left + chartWidth} ${padding.top + chartHeight} L ${padding.left} ${padding.top + chartHeight} Z`}
          fill="url(#areaGradient)"
          opacity={lineProgress * 0.5}
          clipPath={`inset(0 ${(1 - lineProgress) * 100}% 0 0)`}
        />

        {/* Animated line with gradient */}
        <path
          d={pathData}
          fill="none"
          stroke="url(#lineGradient)"
          strokeWidth={4}
          strokeLinecap="round"
          strokeLinejoin="round"
          strokeDasharray={pathLength}
          strokeDashoffset={strokeDashoffset}
          filter="url(#glow)"
        />

        {/* Data point dots */}
        {showDots &&
          data.map((point, index) => {
            const x = padding.left + point.x * chartWidth;
            const y = padding.top + (1 - point.y) * chartHeight;
            const opacity = getDotOpacity(index);
            const scale = getDotScale(index);

            return (
              <g
                key={index}
                transform={`translate(${x}, ${y}) scale(${scale})`}
                opacity={opacity}
              >
                {/* Outer glow */}
                <circle r={12} fill={lineColor} opacity={0.3} />
                {/* Inner dot */}
                <circle r={6} fill={lineColor} />
                {/* Center highlight */}
                <circle r={3} fill="#fff" opacity={0.8} />
              </g>
            );
          })}
      </svg>

      {/* Y-axis labels */}
      <div
        style={{
          position: 'absolute',
          left: 20,
          top: padding.top,
          height: chartHeight,
          display: 'flex',
          flexDirection: 'column',
          justifyContent: 'space-between',
          opacity: gridOpacity,
        }}
      >
        {['100', '75', '50', '25', '0'].map((label) => (
          <span
            key={label}
            style={{
              color: 'rgba(255, 255, 255, 0.5)',
              fontSize: 14,
              transform: 'translateY(-50%)',
            }}
          >
            {label}
          </span>
        ))}
      </div>

      {/* X-axis labels */}
      <div
        style={{
          position: 'absolute',
          left: padding.left,
          bottom: padding.bottom - 40,
          width: chartWidth,
          display: 'flex',
          justifyContent: 'space-between',
          opacity: gridOpacity,
        }}
      >
        {['0h', '6h', '12h', '18h', '24h'].map((label) => (
          <span
            key={label}
            style={{
              color: 'rgba(255, 255, 255, 0.5)',
              fontSize: 14,
            }}
          >
            {label}
          </span>
        ))}
      </div>

      {/* Current value display (appears with dots) */}
      <div
        style={{
          position: 'absolute',
          right: padding.right,
          top: padding.top,
          textAlign: 'right',
          opacity: interpolate(frame, [200, 220], [0, 1], {
            extrapolateLeft: 'clamp',
            extrapolateRight: 'clamp',
          }),
        }}
      >
        <div
          style={{
            color: lineColor,
            fontSize: 64,
            fontWeight: 700,
            letterSpacing: '-0.03em',
          }}
        >
          {Math.round(data[data.length - 1].y * 100)}
        </div>
        <div
          style={{
            color: 'rgba(255, 255, 255, 0.6)',
            fontSize: 18,
          }}
        >
          Current Value
        </div>
      </div>
    </AbsoluteFill>
  );
};

// Remotion composition configuration
// Register this in your Root.tsx like:
// <Composition
//   id="AnimatedLineChart"
//   component={AnimatedLineChart}
//   durationInFrames={300}
//   fps={30}
//   width={1920}
//   height={1080}
//   defaultProps={{
//     data: [...],
//     title: "Temperature Trend",
//   }}
// />

export default AnimatedLineChart;

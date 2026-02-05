/**
 * Particle Visualization - Remotion Composition
 *
 * A creative particle system that represents data points as animated particles.
 * Shows that the agent can create non-standard, artistic visualizations.
 *
 * Key Animation Concepts:
 * - Procedural particle generation based on data values
 * - Noise-based organic movement (simplex/perlin-like)
 * - Particle properties driven by data: size, color, velocity
 * - Canvas-like rendering with SVG for smooth scaling
 *
 * Creative Applications:
 * - Network traffic visualization (particles as packets)
 * - Sensor field activity (particles show readings)
 * - Data flow representation
 * - Ambient data art installations
 */

import React, { useMemo } from 'react';
import {
  AbsoluteFill,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
  spring,
  Easing,
} from 'remotion';

// Type definitions
interface DataPoint {
  id: string;
  value: number; // 0-1 normalized
  category?: string;
  timestamp?: number;
}

interface Particle {
  id: string;
  x: number;
  y: number;
  vx: number;
  vy: number;
  size: number;
  color: string;
  opacity: number;
  value: number;
  birthFrame: number;
  lifespan: number;
}

interface ParticleVisualizationProps {
  // Data points to visualize as particles
  data?: DataPoint[];
  // Visualization mode
  mode?: 'flow' | 'cluster' | 'wave' | 'explosion';
  // Primary color palette
  colors?: string[];
  // Particle count multiplier
  density?: number;
  // Background style
  showGrid?: boolean;
  // Title for the visualization
  title?: string;
}

// Simple pseudo-random number generator for deterministic animations
const seededRandom = (seed: number): number => {
  const x = Math.sin(seed * 12.9898) * 43758.5453;
  return x - Math.floor(x);
};

// Simplex-like noise function for organic movement
const noise = (x: number, y: number, t: number): number => {
  const a = seededRandom(Math.floor(x) + Math.floor(y) * 57);
  const b = seededRandom(Math.floor(x) + 1 + Math.floor(y) * 57);
  const c = seededRandom(Math.floor(x) + (Math.floor(y) + 1) * 57);
  const d = seededRandom(Math.floor(x) + 1 + (Math.floor(y) + 1) * 57);

  const fx = x - Math.floor(x);
  const fy = y - Math.floor(y);

  const smooth = (t: number) => t * t * (3 - 2 * t);

  const i1 = a + smooth(fx) * (b - a);
  const i2 = c + smooth(fx) * (d - c);

  return i1 + smooth(fy) * (i2 - i1) + Math.sin(t * 0.01) * 0.2;
};

// Default sample data
const DEFAULT_DATA: DataPoint[] = Array.from({ length: 50 }, (_, i) => ({
  id: `point-${i}`,
  value: seededRandom(i * 17),
  category: ['sensor', 'network', 'system'][Math.floor(seededRandom(i * 23) * 3)],
}));

// Apple-inspired color palette
const DEFAULT_COLORS = [
  '#0A84FF', // Blue
  '#5E5CE6', // Purple
  '#BF5AF2', // Violet
  '#FF375F', // Pink
  '#FF9F0A', // Orange
  '#30D158', // Green
  '#64D2FF', // Cyan
];

export const ParticleVisualization: React.FC<ParticleVisualizationProps> = ({
  data = DEFAULT_DATA,
  mode = 'flow',
  colors = DEFAULT_COLORS,
  density = 1,
  showGrid = true,
  title = 'Sensor Network Activity',
}) => {
  const frame = useCurrentFrame();
  const { fps, width, height, durationInFrames } = useVideoConfig();

  // Generate particles based on data points
  const particles: Particle[] = useMemo(() => {
    const result: Particle[] = [];
    const particlesPerPoint = Math.floor(3 * density);

    data.forEach((point, dataIndex) => {
      for (let i = 0; i < particlesPerPoint; i++) {
        const seed = dataIndex * 100 + i;
        const startAngle = seededRandom(seed) * Math.PI * 2;
        const startRadius = seededRandom(seed + 1) * 200 + 100;

        // Initial position based on mode
        let x: number, y: number, vx: number, vy: number;

        switch (mode) {
          case 'cluster':
            // Particles cluster around data value position
            x = width * 0.3 + point.value * width * 0.4 + (seededRandom(seed) - 0.5) * 200;
            y = height * 0.5 + (seededRandom(seed + 1) - 0.5) * 300;
            vx = (seededRandom(seed + 2) - 0.5) * 2;
            vy = (seededRandom(seed + 3) - 0.5) * 2;
            break;

          case 'wave':
            // Particles arranged in wave formation
            x = (dataIndex / data.length) * width;
            y = height / 2 + Math.sin(dataIndex * 0.3) * 100;
            vx = 2 + seededRandom(seed) * 2;
            vy = (seededRandom(seed + 1) - 0.5) * 3;
            break;

          case 'explosion':
            // Particles explode from center
            x = width / 2;
            y = height / 2;
            vx = Math.cos(startAngle) * (3 + point.value * 5);
            vy = Math.sin(startAngle) * (3 + point.value * 5);
            break;

          case 'flow':
          default:
            // Particles flow from left to right
            x = -50 + seededRandom(seed) * 100;
            y = seededRandom(seed + 1) * height;
            vx = 2 + point.value * 4;
            vy = (seededRandom(seed + 2) - 0.5) * 2;
            break;
        }

        result.push({
          id: `${point.id}-${i}`,
          x,
          y,
          vx,
          vy,
          size: 4 + point.value * 12,
          color: colors[Math.floor(seededRandom(seed + 4) * colors.length)],
          opacity: 0.4 + point.value * 0.6,
          value: point.value,
          birthFrame: Math.floor(seededRandom(seed + 5) * 60),
          lifespan: 180 + Math.floor(seededRandom(seed + 6) * 120),
        });
      }
    });

    return result;
  }, [data, mode, colors, density, width, height]);

  // Calculate particle positions for current frame
  const getParticleState = (particle: Particle, currentFrame: number) => {
    const age = currentFrame - particle.birthFrame;

    // Not born yet
    if (age < 0) {
      return { ...particle, opacity: 0 };
    }

    // Death fade
    const lifeProgress = age / particle.lifespan;
    const fadeIn = interpolate(age, [0, 20], [0, 1], { extrapolateRight: 'clamp' });
    const fadeOut = interpolate(lifeProgress, [0.8, 1], [1, 0], {
      extrapolateLeft: 'clamp',
      extrapolateRight: 'clamp',
    });
    const opacity = particle.opacity * fadeIn * fadeOut;

    // Position with noise-based organic movement
    const noiseScale = 0.01;
    const noiseStrength = 50;
    const nx = noise(particle.x * noiseScale, particle.y * noiseScale, currentFrame);
    const ny = noise(particle.x * noiseScale + 100, particle.y * noiseScale, currentFrame);

    let x = particle.x + particle.vx * age + (nx - 0.5) * noiseStrength;
    let y = particle.y + particle.vy * age + (ny - 0.5) * noiseStrength;

    // Mode-specific behaviors
    switch (mode) {
      case 'wave':
        y += Math.sin(currentFrame * 0.05 + particle.x * 0.01) * 30;
        break;
      case 'cluster':
        // Gravity toward center
        const centerX = width * 0.5;
        const centerY = height * 0.5;
        x += (centerX - x) * 0.001 * age;
        y += (centerY - y) * 0.001 * age;
        break;
      case 'explosion':
        // Add gravity
        y += 0.05 * age * age;
        break;
    }

    // Pulsing size based on value
    const pulse = 1 + Math.sin(currentFrame * 0.1 + particle.value * 10) * 0.2;
    const size = particle.size * pulse;

    return { ...particle, x, y, opacity, size };
  };

  // Introduction animation
  const introProgress = spring({
    frame,
    fps,
    config: { damping: 20, stiffness: 80 },
  });

  // Title animation
  const titleOpacity = interpolate(frame, [0, 30], [0, 1], {
    extrapolateRight: 'clamp',
  });

  // Stats calculation
  const activeParticles = particles.filter((p) => {
    const age = frame - p.birthFrame;
    return age >= 0 && age < p.lifespan;
  }).length;

  const avgValue =
    data.reduce((sum, d) => sum + d.value, 0) / data.length;

  return (
    <AbsoluteFill
      style={{
        backgroundColor: '#000',
        fontFamily:
          '-apple-system, BlinkMacSystemFont, "SF Pro Display", sans-serif',
      }}
    >
      {/* Background grid */}
      {showGrid && (
        <svg
          width={width}
          height={height}
          style={{
            position: 'absolute',
            opacity: 0.1,
          }}
        >
          <defs>
            <pattern
              id="grid"
              width={50}
              height={50}
              patternUnits="userSpaceOnUse"
            >
              <path
                d="M 50 0 L 0 0 0 50"
                fill="none"
                stroke="rgba(255, 255, 255, 0.3)"
                strokeWidth={0.5}
              />
            </pattern>
          </defs>
          <rect width={width} height={height} fill="url(#grid)" />
        </svg>
      )}

      {/* Particle layer */}
      <svg
        width={width}
        height={height}
        style={{
          position: 'absolute',
          transform: `scale(${introProgress})`,
        }}
      >
        <defs>
          {/* Glow filter for particles */}
          <filter id="particleGlow" x="-100%" y="-100%" width="300%" height="300%">
            <feGaussianBlur stdDeviation="3" result="blur" />
            <feMerge>
              <feMergeNode in="blur" />
              <feMergeNode in="SourceGraphic" />
            </feMerge>
          </filter>

          {/* Radial gradient for particles */}
          {colors.map((color, i) => (
            <radialGradient key={i} id={`particleGrad${i}`}>
              <stop offset="0%" stopColor={color} stopOpacity={1} />
              <stop offset="50%" stopColor={color} stopOpacity={0.6} />
              <stop offset="100%" stopColor={color} stopOpacity={0} />
            </radialGradient>
          ))}
        </defs>

        {/* Render particles */}
        {particles.map((particle) => {
          const state = getParticleState(particle, frame);
          if (state.opacity <= 0) return null;

          const colorIndex = colors.indexOf(particle.color);
          const gradId = colorIndex >= 0 ? `particleGrad${colorIndex}` : undefined;

          return (
            <g key={particle.id}>
              {/* Outer glow */}
              <circle
                cx={state.x}
                cy={state.y}
                r={state.size * 2}
                fill={gradId ? `url(#${gradId})` : particle.color}
                opacity={state.opacity * 0.3}
              />
              {/* Core particle */}
              <circle
                cx={state.x}
                cy={state.y}
                r={state.size}
                fill={particle.color}
                opacity={state.opacity}
                filter="url(#particleGlow)"
              />
              {/* Bright center */}
              <circle
                cx={state.x}
                cy={state.y}
                r={state.size * 0.3}
                fill="#fff"
                opacity={state.opacity * 0.8}
              />
            </g>
          );
        })}

        {/* Connection lines between nearby particles */}
        {mode === 'cluster' && (
          <g opacity={0.2}>
            {particles.slice(0, 20).map((p1, i) => {
              const state1 = getParticleState(p1, frame);
              if (state1.opacity <= 0) return null;

              return particles.slice(i + 1, i + 5).map((p2) => {
                const state2 = getParticleState(p2, frame);
                if (state2.opacity <= 0) return null;

                const dist = Math.sqrt(
                  Math.pow(state1.x - state2.x, 2) + Math.pow(state1.y - state2.y, 2)
                );

                if (dist > 200) return null;

                const lineOpacity = (1 - dist / 200) * Math.min(state1.opacity, state2.opacity);

                return (
                  <line
                    key={`${p1.id}-${p2.id}`}
                    x1={state1.x}
                    y1={state1.y}
                    x2={state2.x}
                    y2={state2.y}
                    stroke={p1.color}
                    strokeWidth={1}
                    opacity={lineOpacity}
                  />
                );
              });
            })}
          </g>
        )}
      </svg>

      {/* Title and stats overlay */}
      <div
        style={{
          position: 'absolute',
          top: 40,
          left: 40,
          opacity: titleOpacity,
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
        <div
          style={{
            display: 'flex',
            gap: 40,
            marginTop: 20,
          }}
        >
          <div>
            <div style={{ color: 'rgba(255, 255, 255, 0.5)', fontSize: 12 }}>
              ACTIVE PARTICLES
            </div>
            <div style={{ color: '#fff', fontSize: 24, fontWeight: 500 }}>
              {activeParticles}
            </div>
          </div>
          <div>
            <div style={{ color: 'rgba(255, 255, 255, 0.5)', fontSize: 12 }}>
              AVG INTENSITY
            </div>
            <div style={{ color: '#fff', fontSize: 24, fontWeight: 500 }}>
              {(avgValue * 100).toFixed(1)}%
            </div>
          </div>
          <div>
            <div style={{ color: 'rgba(255, 255, 255, 0.5)', fontSize: 12 }}>
              MODE
            </div>
            <div
              style={{
                color: colors[0],
                fontSize: 24,
                fontWeight: 500,
                textTransform: 'capitalize',
              }}
            >
              {mode}
            </div>
          </div>
        </div>
      </div>

      {/* Legend */}
      <div
        style={{
          position: 'absolute',
          bottom: 40,
          right: 40,
          opacity: titleOpacity,
        }}
      >
        <div
          style={{
            color: 'rgba(255, 255, 255, 0.5)',
            fontSize: 12,
            marginBottom: 12,
          }}
        >
          DATA CATEGORIES
        </div>
        <div style={{ display: 'flex', gap: 20 }}>
          {['sensor', 'network', 'system'].map((category, i) => (
            <div
              key={category}
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: 8,
              }}
            >
              <div
                style={{
                  width: 12,
                  height: 12,
                  borderRadius: '50%',
                  backgroundColor: colors[i % colors.length],
                  boxShadow: `0 0 10px ${colors[i % colors.length]}`,
                }}
              />
              <span
                style={{
                  color: 'rgba(255, 255, 255, 0.7)',
                  fontSize: 14,
                  textTransform: 'capitalize',
                }}
              >
                {category}
              </span>
            </div>
          ))}
        </div>
      </div>

      {/* Frame counter (debug/style element) */}
      <div
        style={{
          position: 'absolute',
          bottom: 40,
          left: 40,
          opacity: titleOpacity * 0.5,
        }}
      >
        <span
          style={{
            color: 'rgba(255, 255, 255, 0.3)',
            fontSize: 12,
            fontFamily: 'SF Mono, Monaco, monospace',
          }}
        >
          {String(frame).padStart(4, '0')} / {durationInFrames}
        </span>
      </div>

      {/* Vignette effect */}
      <div
        style={{
          position: 'absolute',
          width: '100%',
          height: '100%',
          background:
            'radial-gradient(circle at 50% 50%, transparent 30%, rgba(0, 0, 0, 0.4) 100%)',
          pointerEvents: 'none',
        }}
      />
    </AbsoluteFill>
  );
};

// Remotion composition configuration
// Register this in your Root.tsx like:
// <Composition
//   id="ParticleVisualization"
//   component={ParticleVisualization}
//   durationInFrames={300}
//   fps={30}
//   width={1920}
//   height={1080}
//   defaultProps={{
//     mode: "flow",
//     density: 1,
//   }}
// />

export default ParticleVisualization;

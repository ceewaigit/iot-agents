/**
 * Remotion Example Compositions Index
 *
 * This module exports all example compositions that demonstrate
 * different visualization patterns the IoT agent can generate.
 *
 * Each example showcases specific Remotion concepts:
 * - AnimatedLineChart: useCurrentFrame(), interpolate(), SVG path animation
 * - GaugeAnimation: spring() physics, color transitions, ring gauges
 * - DataStory: Sequence for multi-scene narratives, fade transitions
 * - ParticleVisualization: Procedural generation, creative non-standard visuals
 *
 * Usage:
 * Import these in your Remotion Root.tsx to register as compositions,
 * or use as reference patterns for the agent's code generation.
 */

export { AnimatedLineChart } from './animated-line-chart';
export { GaugeAnimation } from './gauge-animation';
export { DataStory } from './data-story';
export { ParticleVisualization } from './particle-visualization';

// Re-export default components
export { default as AnimatedLineChartDefault } from './animated-line-chart';
export { default as GaugeAnimationDefault } from './gauge-animation';
export { default as DataStoryDefault } from './data-story';
export { default as ParticleVisualizationDefault } from './particle-visualization';

/**
 * Composition metadata for programmatic registration
 */
export const EXAMPLE_COMPOSITIONS = [
  {
    id: 'AnimatedLineChart',
    component: 'AnimatedLineChart',
    description: 'Self-drawing line chart for sensor trends',
    durationInFrames: 300,
    fps: 30,
    width: 1920,
    height: 1080,
    concepts: ['useCurrentFrame', 'interpolate', 'SVG animation', 'stroke-dashoffset'],
  },
  {
    id: 'GaugeAnimation',
    component: 'GaugeAnimation',
    description: 'Apple Watch-style ring gauge with spring physics',
    durationInFrames: 150,
    fps: 30,
    width: 1920,
    height: 1080,
    concepts: ['spring', 'circular progress', 'color thresholds', 'pulse animation'],
  },
  {
    id: 'DataStory',
    component: 'DataStory',
    description: 'Multi-scene data narrative with transitions',
    durationInFrames: 480,
    fps: 30,
    width: 1920,
    height: 1080,
    concepts: ['Sequence', 'scene transitions', 'fade effects', 'storytelling'],
  },
  {
    id: 'ParticleVisualization',
    component: 'ParticleVisualization',
    description: 'Creative particle system for data representation',
    durationInFrames: 300,
    fps: 30,
    width: 1920,
    height: 1080,
    concepts: ['procedural animation', 'noise functions', 'particle systems', 'creative viz'],
  },
] as const;

/**
 * Type definitions for the agent to reference
 */
export type CompositionId = (typeof EXAMPLE_COMPOSITIONS)[number]['id'];
export type RemotionConcept = (typeof EXAMPLE_COMPOSITIONS)[number]['concepts'][number];

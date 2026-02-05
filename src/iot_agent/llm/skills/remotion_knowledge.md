# Remotion Quick Reference

## Core Imports

```tsx
import { AbsoluteFill, useCurrentFrame, useVideoConfig, interpolate, spring, Easing, Sequence } from 'remotion';
```

## Frame-Based Animation

```tsx
const frame = useCurrentFrame();  // 0, 1, 2... increments each frame
const { fps, width, height, durationInFrames } = useVideoConfig();
```

## interpolate()

Maps frame values to any output range:

```tsx
const opacity = interpolate(frame, [0, 30], [0, 1]);  // Fade in over 30 frames

// With clamping and easing
const scale = interpolate(frame, [0, 60], [0.5, 1], {
  extrapolateLeft: 'clamp',
  extrapolateRight: 'clamp',
  easing: Easing.out(Easing.cubic),
});
```

## spring()

Physics-based natural motion (returns 0 to ~1):

```tsx
const progress = spring({
  frame,
  fps,
  config: { damping: 15, stiffness: 100, mass: 1 },
});
```

## Easing Functions

```tsx
Easing.out(Easing.cubic)      // Fast start, slow end (entrances)
Easing.in(Easing.cubic)       // Slow start, fast end (exits)
Easing.inOut(Easing.cubic)    // Smooth both ends
Easing.out(Easing.back(1.5))  // Overshoots slightly
```

## Composition Components

```tsx
<AbsoluteFill style={{ backgroundColor: '#000' }}>
  <Sequence from={0} durationInFrames={90}><SceneOne /></Sequence>
  <Sequence from={90} durationInFrames={120}><SceneTwo /></Sequence>
</AbsoluteFill>
```

Note: `useCurrentFrame()` resets to 0 inside each Sequence.

## Staggered Animation

```tsx
{items.map((item, i) => {
  const delay = i * 5;
  const opacity = interpolate(frame, [delay, delay + 20], [0, 1], {
    extrapolateLeft: 'clamp', extrapolateRight: 'clamp',
  });
  return <div key={item} style={{ opacity }}>{item}</div>;
})}
```

## Minimal Complete Example

```tsx
import React from 'react';
import { AbsoluteFill, useCurrentFrame, useVideoConfig, interpolate, spring } from 'remotion';

export const DataViz: React.FC<{ data: { label: string; value: number }[] }> = ({ data }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const titleOpacity = interpolate(frame, [0, 30], [0, 1], { extrapolateRight: 'clamp' });

  return (
    <AbsoluteFill style={{ backgroundColor: '#000', padding: 60 }}>
      <h1 style={{ color: '#fff', fontSize: 48, opacity: titleOpacity }}>Data Overview</h1>
      <div style={{ display: 'flex', gap: 20, marginTop: 40 }}>
        {data.map((item, i) => {
          const barProgress = interpolate(frame, [i * 10 + 30, i * 10 + 60], [0, item.value / 100], {
            extrapolateLeft: 'clamp', extrapolateRight: 'clamp',
          });
          return (
            <div key={item.label} style={{ flex: 1 }}>
              <div style={{ height: 200, backgroundColor: '#0A84FF', transform: `scaleY(${barProgress})`, transformOrigin: 'bottom' }} />
              <div style={{ color: '#fff', marginTop: 10 }}>{item.label}</div>
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};
```

## Key Patterns

| Effect | Code |
|--------|------|
| Fade in | `interpolate(frame, [0, 30], [0, 1])` |
| Slide up | `translateY(${interpolate(frame, [0, 30], [50, 0])}px)` |
| Scale pop | `scale(${spring({ frame, fps })})` |
| Rotate | `rotate(${interpolate(frame, [0, 60], [0, 360])}deg)` |
| Pulse | `scale(${1 + Math.sin(frame / 10) * 0.1})` |
| Draw SVG | `strokeDashoffset={pathLength * (1 - progress)}` |

## Render Options

- `duration`: seconds (default 5), `fps`: 30
- Formats: 1080x1080 (square), 1080x1920 (vertical), 1920x1080 (landscape)

/**
 * Data Story - Remotion Composition
 *
 * A multi-scene data narrative using Sequence components.
 * Perfect for creating compelling stories from IoT sensor data.
 *
 * Key Animation Concepts:
 * - Sequence: Defines timed segments within the composition
 * - Scene transitions with fade effects
 * - Text annotations that appear/disappear
 * - Building a narrative arc from data
 *
 * Storytelling Structure:
 * Scene 1: Hook - Present the problem/question
 * Scene 2: Context - Show the baseline data
 * Scene 3: Discovery - Highlight the anomaly/insight
 * Scene 4: Conclusion - Summarize the finding
 */

import React from 'react';
import {
  AbsoluteFill,
  useCurrentFrame,
  useVideoConfig,
  interpolate,
  Sequence,
  Easing,
  spring,
} from 'remotion';

// Data types for the story
interface DataInsight {
  title: string;
  value: number;
  unit: string;
  change?: number;
  trend?: 'up' | 'down' | 'stable';
}

interface DataStoryProps {
  // Story metadata
  storyTitle?: string;
  storySubtitle?: string;
  // Key insights to present
  insights?: DataInsight[];
  // Timestamps for context
  timeRange?: string;
  // Data source label
  dataSource?: string;
}

// Default story data (simulating a temperature anomaly detection)
const DEFAULT_INSIGHTS: DataInsight[] = [
  { title: 'Peak Temperature', value: 89, unit: '°C', change: 23, trend: 'up' },
  { title: 'Duration', value: 47, unit: 'min', trend: 'stable' },
  { title: 'Affected Sensors', value: 12, unit: '', trend: 'up' },
  { title: 'System Impact', value: 15, unit: '%', change: -8, trend: 'down' },
];

// Reusable fade transition component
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

// Scene 1: The Hook
const HookScene: React.FC<{ title: string; subtitle: string }> = ({
  title,
  subtitle,
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Dramatic text reveal
  const titleProgress = spring({
    frame,
    fps,
    config: { damping: 20, stiffness: 100 },
  });

  const questionMarkScale = spring({
    frame: frame - 30,
    fps,
    config: { damping: 10, stiffness: 200 },
  });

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
      {/* Animated background gradient */}
      <div
        style={{
          position: 'absolute',
          width: '150%',
          height: '150%',
          background:
            'radial-gradient(circle at 50% 50%, rgba(255, 69, 58, 0.15) 0%, transparent 50%)',
          transform: `scale(${1 + Math.sin(frame / 30) * 0.1})`,
        }}
      />

      {/* Main question */}
      <div
        style={{
          textAlign: 'center',
          transform: `scale(${titleProgress})`,
        }}
      >
        <h1
          style={{
            color: '#fff',
            fontSize: 72,
            fontWeight: 700,
            margin: 0,
            letterSpacing: '-0.03em',
          }}
        >
          {title}
        </h1>

        {/* Animated question mark */}
        <div
          style={{
            fontSize: 120,
            color: '#FF453A',
            marginTop: 20,
            transform: `scale(${questionMarkScale})`,
            textShadow: '0 0 60px rgba(255, 69, 58, 0.6)',
          }}
        >
          ?
        </div>
      </div>

      <FadeIn delay={45} duration={20}>
        <p
          style={{
            color: 'rgba(255, 255, 255, 0.6)',
            fontSize: 28,
            fontWeight: 400,
            marginTop: 40,
            maxWidth: 600,
            textAlign: 'center',
            lineHeight: 1.5,
          }}
        >
          {subtitle}
        </p>
      </FadeIn>
    </AbsoluteFill>
  );
};

// Scene 2: Context/Baseline
const ContextScene: React.FC<{
  timeRange: string;
  dataSource: string;
}> = ({ timeRange, dataSource }) => {
  const frame = useCurrentFrame();

  // Simulated baseline data for visualization
  const baselineData = [40, 42, 41, 43, 42, 44, 43, 45, 44, 42];

  // Draw progress for the baseline chart
  const drawProgress = interpolate(frame, [0, 60], [0, 1], {
    extrapolateRight: 'clamp',
  });

  const chartWidth = 800;
  const chartHeight = 200;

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
      <FadeIn delay={0} duration={15}>
        <div style={{ textAlign: 'center', marginBottom: 60 }}>
          <h2
            style={{
              color: 'rgba(255, 255, 255, 0.5)',
              fontSize: 18,
              fontWeight: 500,
              textTransform: 'uppercase',
              letterSpacing: '0.2em',
              margin: 0,
            }}
          >
            Establishing Baseline
          </h2>
          <h1
            style={{
              color: '#fff',
              fontSize: 48,
              fontWeight: 600,
              margin: '16px 0 0 0',
            }}
          >
            Normal Operating Range
          </h1>
        </div>
      </FadeIn>

      {/* Baseline visualization */}
      <svg width={chartWidth} height={chartHeight} style={{ overflow: 'visible' }}>
        {/* Grid */}
        <line
          x1={0}
          y1={chartHeight}
          x2={chartWidth}
          y2={chartHeight}
          stroke="rgba(255, 255, 255, 0.2)"
          strokeWidth={1}
        />

        {/* Normal range band */}
        <rect
          x={0}
          y={chartHeight * 0.3}
          width={chartWidth * drawProgress}
          height={chartHeight * 0.4}
          fill="rgba(48, 209, 88, 0.1)"
        />

        {/* Baseline line */}
        <polyline
          points={baselineData
            .map((v, i) => {
              const x = (i / (baselineData.length - 1)) * chartWidth;
              const y = chartHeight - (v / 100) * chartHeight;
              return `${x},${y}`;
            })
            .join(' ')}
          fill="none"
          stroke="#30D158"
          strokeWidth={3}
          strokeDasharray={chartWidth * 2}
          strokeDashoffset={chartWidth * 2 * (1 - drawProgress)}
          strokeLinecap="round"
        />

        {/* Threshold line */}
        <line
          x1={0}
          y1={chartHeight * 0.3}
          x2={chartWidth * drawProgress}
          y2={chartHeight * 0.3}
          stroke="rgba(255, 159, 10, 0.5)"
          strokeWidth={2}
          strokeDasharray="8 4"
        />
      </svg>

      <FadeIn delay={30} duration={15}>
        <div
          style={{
            display: 'flex',
            gap: 60,
            marginTop: 40,
          }}
        >
          <div style={{ textAlign: 'center' }}>
            <div style={{ color: 'rgba(255, 255, 255, 0.5)', fontSize: 14 }}>
              Time Range
            </div>
            <div style={{ color: '#fff', fontSize: 20, marginTop: 4 }}>
              {timeRange}
            </div>
          </div>
          <div style={{ textAlign: 'center' }}>
            <div style={{ color: 'rgba(255, 255, 255, 0.5)', fontSize: 14 }}>
              Data Source
            </div>
            <div style={{ color: '#fff', fontSize: 20, marginTop: 4 }}>
              {dataSource}
            </div>
          </div>
          <div style={{ textAlign: 'center' }}>
            <div style={{ color: 'rgba(255, 255, 255, 0.5)', fontSize: 14 }}>
              Status
            </div>
            <div style={{ color: '#30D158', fontSize: 20, marginTop: 4 }}>
              Stable
            </div>
          </div>
        </div>
      </FadeIn>
    </AbsoluteFill>
  );
};

// Scene 3: Discovery/Insight
const DiscoveryScene: React.FC<{ insights: DataInsight[] }> = ({ insights }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  // Anomaly spike animation
  const spikeProgress = spring({
    frame: frame - 20,
    fps,
    config: { damping: 8, stiffness: 100 },
  });

  // Alert pulse
  const alertPulse = Math.sin((frame / fps) * Math.PI * 3);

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
      {/* Alert background effect */}
      <div
        style={{
          position: 'absolute',
          width: '100%',
          height: '100%',
          background: `radial-gradient(circle at 50% 30%, rgba(255, 69, 58, ${0.1 + alertPulse * 0.05}) 0%, transparent 50%)`,
        }}
      />

      <FadeIn delay={0} duration={15}>
        <div
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: 12,
            marginBottom: 20,
          }}
        >
          <div
            style={{
              width: 12,
              height: 12,
              borderRadius: '50%',
              backgroundColor: '#FF453A',
              boxShadow: `0 0 ${20 + alertPulse * 10}px rgba(255, 69, 58, 0.8)`,
            }}
          />
          <span
            style={{
              color: '#FF453A',
              fontSize: 16,
              fontWeight: 600,
              textTransform: 'uppercase',
              letterSpacing: '0.15em',
            }}
          >
            Anomaly Detected
          </span>
        </div>
      </FadeIn>

      <FadeIn delay={10} duration={15}>
        <h1
          style={{
            color: '#fff',
            fontSize: 56,
            fontWeight: 700,
            margin: 0,
            textAlign: 'center',
          }}
        >
          Temperature Spike Identified
        </h1>
      </FadeIn>

      {/* Insight cards */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(4, 1fr)',
          gap: 24,
          marginTop: 60,
          padding: '0 80px',
        }}
      >
        {insights.map((insight, index) => {
          const cardDelay = 30 + index * 10;
          const cardOpacity = interpolate(
            frame,
            [cardDelay, cardDelay + 15],
            [0, 1],
            { extrapolateLeft: 'clamp', extrapolateRight: 'clamp' }
          );
          const cardScale = spring({
            frame: frame - cardDelay,
            fps,
            config: { damping: 12, stiffness: 150 },
          });

          return (
            <div
              key={insight.title}
              style={{
                backgroundColor: 'rgba(255, 255, 255, 0.05)',
                borderRadius: 20,
                padding: 30,
                textAlign: 'center',
                opacity: cardOpacity,
                transform: `scale(${cardScale})`,
                border: '1px solid rgba(255, 255, 255, 0.1)',
              }}
            >
              <div
                style={{
                  color: 'rgba(255, 255, 255, 0.5)',
                  fontSize: 14,
                  fontWeight: 500,
                  marginBottom: 12,
                }}
              >
                {insight.title}
              </div>
              <div
                style={{
                  color: '#fff',
                  fontSize: 48,
                  fontWeight: 700,
                  letterSpacing: '-0.02em',
                }}
              >
                {insight.value}
                <span style={{ fontSize: 24, fontWeight: 400 }}>
                  {insight.unit}
                </span>
              </div>
              {insight.change !== undefined && (
                <div
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    marginTop: 12,
                    color:
                      insight.trend === 'up'
                        ? '#FF453A'
                        : insight.trend === 'down'
                          ? '#30D158'
                          : 'rgba(255, 255, 255, 0.5)',
                    fontSize: 16,
                  }}
                >
                  {insight.trend === 'up' ? '↑' : insight.trend === 'down' ? '↓' : '→'}
                  <span style={{ marginLeft: 4 }}>
                    {insight.change > 0 ? '+' : ''}
                    {insight.change}
                    {insight.unit}
                  </span>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

// Scene 4: Conclusion
const ConclusionScene: React.FC<{
  title: string;
  recommendation: string;
}> = ({ title, recommendation }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();

  const checkmarkProgress = spring({
    frame: frame - 30,
    fps,
    config: { damping: 15, stiffness: 100 },
  });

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
      {/* Success gradient */}
      <div
        style={{
          position: 'absolute',
          width: '100%',
          height: '100%',
          background:
            'radial-gradient(circle at 50% 50%, rgba(48, 209, 88, 0.1) 0%, transparent 50%)',
        }}
      />

      <FadeIn delay={0} duration={20}>
        <h2
          style={{
            color: 'rgba(255, 255, 255, 0.5)',
            fontSize: 18,
            fontWeight: 500,
            textTransform: 'uppercase',
            letterSpacing: '0.2em',
            margin: 0,
          }}
        >
          Analysis Complete
        </h2>
      </FadeIn>

      {/* Animated checkmark */}
      <div
        style={{
          width: 120,
          height: 120,
          borderRadius: '50%',
          backgroundColor: 'rgba(48, 209, 88, 0.2)',
          display: 'flex',
          justifyContent: 'center',
          alignItems: 'center',
          margin: '40px 0',
          transform: `scale(${checkmarkProgress})`,
        }}
      >
        <svg width={60} height={60} viewBox="0 0 24 24">
          <path
            d="M9 16.17L4.83 12l-1.42 1.41L9 19 21 7l-1.41-1.41z"
            fill="#30D158"
            style={{
              strokeDasharray: 100,
              strokeDashoffset: 100 * (1 - checkmarkProgress),
            }}
          />
        </svg>
      </div>

      <FadeIn delay={20} duration={20}>
        <h1
          style={{
            color: '#fff',
            fontSize: 52,
            fontWeight: 700,
            margin: 0,
            textAlign: 'center',
            maxWidth: 800,
          }}
        >
          {title}
        </h1>
      </FadeIn>

      <FadeIn delay={40} duration={20}>
        <div
          style={{
            backgroundColor: 'rgba(255, 255, 255, 0.05)',
            borderRadius: 16,
            padding: '24px 40px',
            marginTop: 40,
            border: '1px solid rgba(255, 255, 255, 0.1)',
          }}
        >
          <div
            style={{
              color: '#0A84FF',
              fontSize: 14,
              fontWeight: 600,
              textTransform: 'uppercase',
              letterSpacing: '0.1em',
              marginBottom: 8,
            }}
          >
            Recommended Action
          </div>
          <div
            style={{
              color: 'rgba(255, 255, 255, 0.8)',
              fontSize: 20,
              lineHeight: 1.5,
            }}
          >
            {recommendation}
          </div>
        </div>
      </FadeIn>

      {/* Timestamp footer */}
      <FadeIn delay={60} duration={15}>
        <div
          style={{
            position: 'absolute',
            bottom: 60,
            color: 'rgba(255, 255, 255, 0.3)',
            fontSize: 14,
          }}
        >
          Generated by IoT Analytics Agent • {new Date().toLocaleDateString()}
        </div>
      </FadeIn>
    </AbsoluteFill>
  );
};

// Main Data Story composition
export const DataStory: React.FC<DataStoryProps> = ({
  storyTitle = 'Temperature Anomaly',
  storySubtitle = 'Investigating unexpected thermal behavior in Zone B sensors',
  insights = DEFAULT_INSIGHTS,
  timeRange = 'Last 24 Hours',
  dataSource = 'Zone B Sensors',
}) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();

  // Scene durations (in frames at 30fps)
  const SCENE_DURATIONS = {
    hook: 90, // 3 seconds
    context: 120, // 4 seconds
    discovery: 150, // 5 seconds
    conclusion: 120, // 4 seconds
  };

  // Calculate scene start times
  const SCENE_STARTS = {
    hook: 0,
    context: SCENE_DURATIONS.hook,
    discovery: SCENE_DURATIONS.hook + SCENE_DURATIONS.context,
    conclusion:
      SCENE_DURATIONS.hook +
      SCENE_DURATIONS.context +
      SCENE_DURATIONS.discovery,
  };

  // Fade transition between scenes
  const getSceneOpacity = (sceneStart: number, sceneDuration: number) => {
    const fadeInEnd = sceneStart + 15;
    const fadeOutStart = sceneStart + sceneDuration - 15;

    if (frame < sceneStart) return 0;
    if (frame < fadeInEnd) {
      return interpolate(frame, [sceneStart, fadeInEnd], [0, 1]);
    }
    if (frame < fadeOutStart) return 1;
    return interpolate(frame, [fadeOutStart, sceneStart + sceneDuration], [1, 0], {
      extrapolateRight: 'clamp',
    });
  };

  return (
    <AbsoluteFill style={{ backgroundColor: '#000' }}>
      {/* Scene 1: Hook */}
      <Sequence from={SCENE_STARTS.hook} durationInFrames={SCENE_DURATIONS.hook}>
        <div style={{ opacity: getSceneOpacity(SCENE_STARTS.hook, SCENE_DURATIONS.hook) }}>
          <HookScene
            title={`What caused the ${storyTitle}?`}
            subtitle={storySubtitle}
          />
        </div>
      </Sequence>

      {/* Scene 2: Context */}
      <Sequence from={SCENE_STARTS.context} durationInFrames={SCENE_DURATIONS.context}>
        <div style={{ opacity: getSceneOpacity(SCENE_STARTS.context, SCENE_DURATIONS.context) }}>
          <ContextScene timeRange={timeRange} dataSource={dataSource} />
        </div>
      </Sequence>

      {/* Scene 3: Discovery */}
      <Sequence from={SCENE_STARTS.discovery} durationInFrames={SCENE_DURATIONS.discovery}>
        <div style={{ opacity: getSceneOpacity(SCENE_STARTS.discovery, SCENE_DURATIONS.discovery) }}>
          <DiscoveryScene insights={insights} />
        </div>
      </Sequence>

      {/* Scene 4: Conclusion */}
      <Sequence from={SCENE_STARTS.conclusion} durationInFrames={SCENE_DURATIONS.conclusion}>
        <div style={{ opacity: getSceneOpacity(SCENE_STARTS.conclusion, SCENE_DURATIONS.conclusion) }}>
          <ConclusionScene
            title="Cooling system malfunction identified in Sector 7"
            recommendation="Schedule immediate maintenance inspection and increase monitoring frequency"
          />
        </div>
      </Sequence>

      {/* Progress indicator */}
      <div
        style={{
          position: 'absolute',
          bottom: 20,
          left: '50%',
          transform: 'translateX(-50%)',
          display: 'flex',
          gap: 8,
        }}
      >
        {Object.keys(SCENE_DURATIONS).map((scene, index) => {
          const sceneStarts = Object.values(SCENE_STARTS);
          const sceneDurations = Object.values(SCENE_DURATIONS);
          const isActive =
            frame >= sceneStarts[index] &&
            frame < sceneStarts[index] + sceneDurations[index];
          const isPast = frame >= sceneStarts[index] + sceneDurations[index];

          return (
            <div
              key={scene}
              style={{
                width: isActive ? 30 : 8,
                height: 8,
                borderRadius: 4,
                backgroundColor: isPast || isActive ? '#0A84FF' : 'rgba(255, 255, 255, 0.2)',
                transition: 'width 0.3s ease',
              }}
            />
          );
        })}
      </div>
    </AbsoluteFill>
  );
};

// Remotion composition configuration
// Register this in your Root.tsx like:
// <Composition
//   id="DataStory"
//   component={DataStory}
//   durationInFrames={480}  // 16 seconds at 30fps
//   fps={30}
//   width={1920}
//   height={1080}
//   defaultProps={{
//     storyTitle: "Temperature Anomaly",
//     insights: [...],
//   }}
// />

export default DataStory;

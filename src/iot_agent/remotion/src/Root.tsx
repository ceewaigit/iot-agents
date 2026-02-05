/**
 * Remotion Root Component
 *
 * Registers a single dynamic composition that renders whatever code
 * the agent generates. The actual component is injected at runtime.
 */

import React from "react";
import { Composition } from "remotion";

// Placeholder component - replaced at runtime with agent-generated code
const DynamicVideo: React.FC = () => {
  return (
    <div style={{
      width: "100%",
      height: "100%",
      backgroundColor: "#000",
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      color: "#fff",
      fontFamily: "SF Pro Display, -apple-system, sans-serif",
    }}>
      Dynamic Video Placeholder
    </div>
  );
};

export const RemotionRoot: React.FC = () => {
  return (
    <>
      <Composition
        id="DynamicVideo"
        component={DynamicVideo}
        durationInFrames={150}
        fps={30}
        width={1080}
        height={1080}
      />
    </>
  );
};

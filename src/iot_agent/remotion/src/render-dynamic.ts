/**
 * Dynamic Remotion Renderer
 *
 * The core rendering engine that accepts arbitrary TSX code as input,
 * compiles it on the fly using esbuild, and renders it to video using
 * @remotion/renderer.
 *
 * This enables the IoT agent to generate completely custom video
 * compositions with full creative freedom.
 */

import { bundle } from "@remotion/bundler";
import { renderMedia, selectComposition } from "@remotion/renderer";
import * as fs from "fs";
import * as path from "path";
import * as os from "os";
import * as crypto from "crypto";
import { validateTsxCode, cleanupTempFiles } from "./utils/compile.js";

export interface RenderOptions {
  /** Frames per second (default: 30) */
  fps?: number;
  /** Duration in seconds (default: 5) */
  duration?: number;
  /** Video width in pixels (default: 1080) */
  width?: number;
  /** Video height in pixels (default: 1080) */
  height?: number;
  /** Output format (default: mp4) */
  format?: "mp4" | "webm" | "gif";
  /** Output directory (default: temp) */
  outputDir?: string;
  /** Custom output filename (without extension) */
  outputName?: string;
  /** Codec for mp4 (default: h264) */
  codec?: "h264" | "h265";
}

export interface RenderResult {
  success: boolean;
  videoPath?: string;
  error?: string;
  warnings?: string[];
  renderTimeMs?: number;
}

/**
 * Renders arbitrary TSX code to a video file.
 *
 * @param tsxCode - Complete TSX code with a default-exported React component
 * @param options - Render configuration options
 * @returns RenderResult with the path to the rendered video
 */
export async function renderDynamic(
  tsxCode: string,
  options: RenderOptions = {}
): Promise<RenderResult> {
  const startTime = Date.now();
  const warnings: string[] = [];

  // Set defaults
  const fps = options.fps || 30;
  const duration = options.duration || 5;
  const width = options.width || 1080;
  const height = options.height || 1080;
  const format = options.format || "mp4";
  const codec = options.codec || "h264";

  // Calculate duration in frames
  const durationInFrames = Math.ceil(fps * duration);

  // Generate unique identifiers
  const hash = crypto.createHash("md5").update(tsxCode).digest("hex").slice(0, 8);
  const timestamp = Date.now();
  const sessionId = `render-${hash}-${timestamp}`;

  // Set up directories
  const workDir = path.join(os.tmpdir(), "remotion-dynamic", sessionId);
  const outputDir = options.outputDir || path.join(os.tmpdir(), "remotion-output");
  const outputName = options.outputName || `video-${hash}-${timestamp}`;
  const outputPath = path.join(outputDir, `${outputName}.${format}`);

  try {
    // Ensure directories exist
    fs.mkdirSync(workDir, { recursive: true });
    fs.mkdirSync(outputDir, { recursive: true });

    // Validate the TSX code
    const validation = validateTsxCode(tsxCode);
    if (!validation.valid) {
      return {
        success: false,
        error: `Code validation failed:\n${validation.errors.join("\n")}`,
        warnings: validation.warnings,
      };
    }
    warnings.push(...validation.warnings);

    // Write the user's component to a separate file
    const componentPath = path.join(workDir, "DynamicComponent.tsx");
    fs.writeFileSync(componentPath, tsxCode, "utf-8");

    // Create the entry point that imports the dynamic component
    const entryCode = createEntryPoint({
      fps,
      durationInFrames,
      width,
      height,
    });

    // Write the entry point
    const entryPath = path.join(workDir, "index.tsx");
    fs.writeFileSync(entryPath, entryCode, "utf-8");

    // Write package.json for the temporary project
    const packageJson = {
      name: "dynamic-remotion-render",
      type: "module",
      dependencies: {},
    };
    fs.writeFileSync(
      path.join(workDir, "package.json"),
      JSON.stringify(packageJson, null, 2)
    );

    // Bundle the composition
    console.log(`[render-dynamic] Bundling composition...`);
    const bundleLocation = await bundle({
      entryPoint: entryPath,
      // Webpack override for better JSX handling
      webpackOverride: (config) => {
        return {
          ...config,
          resolve: {
            ...config.resolve,
            alias: {
              ...config.resolve?.alias,
            },
          },
        };
      },
    });

    console.log(`[render-dynamic] Bundle created at: ${bundleLocation}`);

    // Select the composition
    const composition = await selectComposition({
      serveUrl: bundleLocation,
      id: "DynamicVideo",
    });

    console.log(`[render-dynamic] Rendering video: ${width}x${height} @ ${fps}fps, ${durationInFrames} frames`);

    // Render the video
    await renderMedia({
      composition: {
        ...composition,
        width,
        height,
        fps,
        durationInFrames,
      },
      serveUrl: bundleLocation,
      codec: format === "mp4" ? (codec === "h265" ? "h265" : "h264") : format === "webm" ? "vp8" : "gif",
      outputLocation: outputPath,
      onProgress: ({ progress }) => {
        if (progress % 0.1 < 0.01) {
          console.log(`[render-dynamic] Progress: ${Math.round(progress * 100)}%`);
        }
      },
    });

    // Clean up work directory
    try {
      fs.rmSync(workDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup errors
    }

    const renderTimeMs = Date.now() - startTime;
    console.log(`[render-dynamic] Render complete in ${renderTimeMs}ms: ${outputPath}`);

    return {
      success: true,
      videoPath: outputPath,
      warnings: warnings.length > 0 ? warnings : undefined,
      renderTimeMs,
    };
  } catch (error) {
    // Clean up on error
    try {
      fs.rmSync(workDir, { recursive: true, force: true });
    } catch {
      // Ignore cleanup errors
    }

    const errorMessage = error instanceof Error ? error.message : String(error);
    console.error(`[render-dynamic] Render failed: ${errorMessage}`);

    return {
      success: false,
      error: `Render failed: ${errorMessage}`,
      warnings: warnings.length > 0 ? warnings : undefined,
      renderTimeMs: Date.now() - startTime,
    };
  }
}

/**
 * Creates a complete Remotion entry point that imports the user's component.
 * The user's component is written to DynamicComponent.tsx in the same directory.
 */
function createEntryPoint(config: {
  fps: number;
  durationInFrames: number;
  width: number;
  height: number;
}): string {
  return `
import { registerRoot, Composition } from "remotion";
import React from "react";
import DynamicComponent from "./DynamicComponent";

// Root component that registers the composition
const RemotionRoot: React.FC = () => {
  return (
    <Composition
      id="DynamicVideo"
      component={DynamicComponent}
      durationInFrames={${config.durationInFrames}}
      fps={${config.fps}}
      width={${config.width}}
      height={${config.height}}
    />
  );
};

registerRoot(RemotionRoot);
`;
}

/**
 * Convenience function to render with common presets
 */
export const presets = {
  /** Instagram/TikTok square format */
  square: (tsxCode: string, duration?: number): Promise<RenderResult> =>
    renderDynamic(tsxCode, {
      width: 1080,
      height: 1080,
      fps: 30,
      duration: duration || 5,
    }),

  /** Instagram Story / TikTok vertical format */
  vertical: (tsxCode: string, duration?: number): Promise<RenderResult> =>
    renderDynamic(tsxCode, {
      width: 1080,
      height: 1920,
      fps: 30,
      duration: duration || 5,
    }),

  /** YouTube / landscape format */
  landscape: (tsxCode: string, duration?: number): Promise<RenderResult> =>
    renderDynamic(tsxCode, {
      width: 1920,
      height: 1080,
      fps: 30,
      duration: duration || 5,
    }),

  /** Quick preview (lower quality, faster render) */
  preview: (tsxCode: string, duration?: number): Promise<RenderResult> =>
    renderDynamic(tsxCode, {
      width: 540,
      height: 540,
      fps: 15,
      duration: duration || 3,
    }),
};

/**
 * Performs periodic cleanup of temporary files.
 * Call this on server startup or on a schedule.
 */
export function performCleanup(): void {
  console.log("[render-dynamic] Cleaning up temporary files...");
  cleanupTempFiles(3600000); // 1 hour
}

// Export for use as module
export default renderDynamic;

/**
 * Remotion Render API Server
 *
 * A simple Express HTTP server that exposes the dynamic rendering
 * capabilities to the IoT agent. The agent sends TSX code and
 * receives back a path to the rendered video.
 *
 * POST /render - Render TSX code to video
 * GET /health - Health check endpoint
 * POST /validate - Validate TSX code without rendering
 */

import express, { Request, Response, NextFunction } from "express";
import { renderDynamic, presets, performCleanup } from "./render-dynamic.js";
import { validateTsxCode } from "./utils/compile.js";

const app = express();
const PORT = (() => {
  const raw = process.env.REMOTION_PORT;
  const parsed = raw ? Number(raw) : NaN;
  return Number.isFinite(parsed) && parsed > 0 ? parsed : 3456;
})();

// Middleware
app.use(express.json({ limit: "10mb" })); // Allow large TSX payloads
app.use(express.urlencoded({ extended: true }));

// Request logging middleware
app.use((req: Request, _res: Response, next: NextFunction) => {
  const timestamp = new Date().toISOString();
  console.log(`[${timestamp}] ${req.method} ${req.path}`);
  next();
});

// Track active renders for status endpoint
interface RenderInfo {
  startTime: number;
  status: string;
  codeLength: number;
}

const activeRenders = new Map<number, RenderInfo>();
let renderCounter = 0;

// Request body types
interface RenderRequestBody {
  code?: string;
  fps?: number;
  duration?: number;
  width?: number;
  height?: number;
  format?: string;
  preset?: string;
  outputDir?: string;
  outputName?: string;
}

interface ValidateRequestBody {
  code?: string;
}

/**
 * POST /render
 *
 * Main rendering endpoint. Accepts TSX code and render options,
 * returns the path to the rendered video.
 *
 * Request body:
 * {
 *   code: string,        // Required: TSX code with default export
 *   fps?: number,        // Optional: Frames per second (default: 30)
 *   duration?: number,   // Optional: Duration in seconds (default: 5)
 *   width?: number,      // Optional: Video width (default: 1080)
 *   height?: number,     // Optional: Video height (default: 1080)
 *   format?: string,     // Optional: 'mp4' | 'webm' | 'gif' (default: 'mp4')
 *   preset?: string,     // Optional: 'square' | 'vertical' | 'landscape' | 'preview'
 *   outputDir?: string,  // Optional: Custom output directory
 *   outputName?: string  // Optional: Custom output filename
 * }
 *
 * Response:
 * {
 *   success: boolean,
 *   video_path?: string,     // Path to rendered video (on success)
 *   error?: string,          // Error message (on failure)
 *   warnings?: string[],     // Any warnings during render
 *   render_time_ms?: number  // Time taken to render
 * }
 */
app.post("/render", async (req: Request<object, object, RenderRequestBody>, res: Response) => {
  const renderId = ++renderCounter;
  const startTime = Date.now();

  try {
    const { code, fps, duration, width, height, format, preset, outputDir, outputName } = req.body;

    // Validate required fields
    if (!code || typeof code !== "string") {
      res.status(400).json({
        success: false,
        error: "Missing required field: 'code' (string containing TSX)",
      });
      return;
    }

    if (code.trim().length === 0) {
      res.status(400).json({
        success: false,
        error: "Code cannot be empty",
      });
      return;
    }

    // STRICT VALIDATION: Check for animation hooks before rendering
    // This prevents wasting render time on code that will produce static videos
    const validation = validateTsxCode(code, { strictAnimationCheck: true });

    if (!validation.valid) {
      console.log(`[render-api] Render #${renderId} rejected: validation failed`);
      res.status(400).json({
        success: false,
        error: validation.errors.join("\n\n"),
        warnings: validation.warnings,
        validation_details: {
          has_animation_hooks: validation.animationValidation?.isValid ?? false,
          missing_hooks: validation.animationValidation?.missingHooks ?? [],
        },
      });
      return;
    }

    // Log any warnings even if validation passed
    if (validation.warnings.length > 0) {
      console.log(`[render-api] Render #${renderId} warnings: ${validation.warnings.join(", ")}`);
    }

    // Track this render
    activeRenders.set(renderId, {
      startTime,
      status: "rendering",
      codeLength: code.length,
    });

    console.log(`[render-api] Starting render #${renderId} (${code.length} chars)`);

    let result;

    // Use preset if specified
    if (preset && preset in presets) {
      const presetFn = presets[preset as keyof typeof presets];
      result = await presetFn(code, duration);
    } else {
      // Use custom options
      result = await renderDynamic(code, {
        fps: fps || 30,
        duration: duration || 5,
        width: width || 1080,
        height: height || 1080,
        format: (format as "mp4" | "webm" | "gif") || "mp4",
        outputDir,
        outputName,
      });
    }

    // Update tracking
    activeRenders.delete(renderId);

    if (result.success) {
      console.log(`[render-api] Render #${renderId} completed: ${result.videoPath}`);
      res.json({
        success: true,
        video_path: result.videoPath,
        warnings: result.warnings,
        render_time_ms: result.renderTimeMs,
      });
    } else {
      console.error(`[render-api] Render #${renderId} failed: ${result.error}`);
      res.status(500).json({
        success: false,
        error: result.error,
        warnings: result.warnings,
        render_time_ms: result.renderTimeMs,
      });
    }
  } catch (error) {
    activeRenders.delete(renderId);
    const errorMessage = error instanceof Error ? error.message : String(error);
    console.error(`[render-api] Render #${renderId} error: ${errorMessage}`);

    res.status(500).json({
      success: false,
      error: `Server error: ${errorMessage}`,
      render_time_ms: Date.now() - startTime,
    });
  }
});

/**
 * POST /validate
 *
 * Validates TSX code without rendering. Useful for checking
 * code before committing to a full render.
 *
 * Request body:
 * {
 *   code: string,              // TSX code to validate
 *   strict_animation?: boolean // If true (default), require animation hooks
 * }
 *
 * Response:
 * {
 *   valid: boolean,
 *   errors: string[],
 *   warnings: string[],
 *   animation_hooks: {
 *     has_use_current_frame: boolean,
 *     has_value_animation: boolean,  // interpolate or spring
 *     is_valid: boolean,
 *     missing_hooks: string[]
 *   }
 * }
 */
interface ValidateRequestBodyExtended extends ValidateRequestBody {
  strict_animation?: boolean;
}

app.post("/validate", (req: Request<object, object, ValidateRequestBodyExtended>, res: Response) => {
  try {
    const { code, strict_animation = true } = req.body;

    if (!code || typeof code !== "string") {
      res.status(400).json({
        valid: false,
        errors: ["Missing required field: 'code'"],
        warnings: [],
        animation_hooks: {
          has_use_current_frame: false,
          has_value_animation: false,
          is_valid: false,
          missing_hooks: ["useCurrentFrame", "interpolate or spring"],
        },
      });
      return;
    }

    const result = validateTsxCode(code, { strictAnimationCheck: strict_animation });

    res.json({
      valid: result.valid,
      errors: result.errors,
      warnings: result.warnings,
      animation_hooks: result.animationValidation
        ? {
            has_use_current_frame: result.animationValidation.hasUseCurrentFrame,
            has_value_animation: result.animationValidation.hasValueAnimation,
            is_valid: result.animationValidation.isValid,
            missing_hooks: result.animationValidation.missingHooks,
          }
        : {
            has_use_current_frame: false,
            has_value_animation: false,
            is_valid: false,
            missing_hooks: ["useCurrentFrame", "interpolate or spring"],
          },
    });
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : String(error);
    res.status(500).json({
      valid: false,
      errors: [`Validation error: ${errorMessage}`],
      warnings: [],
      animation_hooks: {
        has_use_current_frame: false,
        has_value_animation: false,
        is_valid: false,
        missing_hooks: [],
      },
    });
  }
});

/**
 * GET /health
 *
 * Health check endpoint for monitoring.
 *
 * Response:
 * {
 *   status: 'ok',
 *   uptime: number,
 *   active_renders: number,
 *   total_renders: number
 * }
 */
app.get("/health", (_req: Request, res: Response) => {
  res.json({
    status: "ok",
    uptime: process.uptime(),
    active_renders: activeRenders.size,
    total_renders: renderCounter,
  });
});

/**
 * GET /status
 *
 * Detailed status of the render server.
 */
app.get("/status", (_req: Request, res: Response) => {
  const activeRendersList = Array.from(activeRenders.entries()).map(
    ([id, info]) => ({
      id,
      status: info.status,
      elapsed_ms: Date.now() - info.startTime,
      code_length: info.codeLength,
    })
  );

  res.json({
    status: "ok",
    uptime_seconds: Math.round(process.uptime()),
    memory_usage_mb: Math.round(process.memoryUsage().heapUsed / 1024 / 1024),
    active_renders: activeRendersList,
    total_renders: renderCounter,
  });
});

/**
 * POST /cleanup
 *
 * Trigger cleanup of temporary files.
 */
app.post("/cleanup", (_req: Request, res: Response) => {
  try {
    performCleanup();
    res.json({ success: true, message: "Cleanup completed" });
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : String(error);
    res.status(500).json({ success: false, error: errorMessage });
  }
});

/**
 * GET /presets
 *
 * List available render presets.
 */
app.get("/presets", (_req: Request, res: Response) => {
  res.json({
    presets: {
      square: {
        description: "Instagram/TikTok square format",
        width: 1080,
        height: 1080,
        fps: 30,
      },
      vertical: {
        description: "Instagram Story / TikTok vertical format",
        width: 1080,
        height: 1920,
        fps: 30,
      },
      landscape: {
        description: "YouTube / landscape format",
        width: 1920,
        height: 1080,
        fps: 30,
      },
      preview: {
        description: "Quick preview (lower quality, faster render)",
        width: 540,
        height: 540,
        fps: 15,
      },
    },
  });
});

// Error handling middleware
app.use((err: Error, _req: Request, res: Response, _next: NextFunction) => {
  console.error(`[render-api] Unhandled error:`, err);
  res.status(500).json({
    success: false,
    error: "Internal server error",
  });
});

// 404 handler
app.use((req: Request, res: Response) => {
  res.status(404).json({
    success: false,
    error: `Unknown endpoint: ${req.method} ${req.path}`,
    available_endpoints: [
      "POST /render - Render TSX code to video",
      "POST /validate - Validate TSX code",
      "GET /health - Health check",
      "GET /status - Detailed status",
      "GET /presets - List render presets",
      "POST /cleanup - Trigger temp file cleanup",
    ],
  });
});

// Start server (bind to localhost only)
app.listen(PORT, "127.0.0.1", () => {
  console.log(`
========================================
  Remotion Render API Server
========================================
  Port: ${PORT}
  Time: ${new Date().toISOString()}

  Endpoints:
    POST /render   - Render TSX to video
    POST /validate - Validate TSX code
    GET  /health   - Health check
    GET  /status   - Server status
    GET  /presets  - Available presets
    POST /cleanup  - Clean temp files

  Ready for requests!
========================================
  `);

  // Perform initial cleanup
  performCleanup();

  // Schedule periodic cleanup (every hour)
  setInterval(() => {
    performCleanup();
  }, 3600000);
});

// Graceful shutdown
process.on("SIGTERM", () => {
  console.log("[render-api] Received SIGTERM, shutting down gracefully...");
  process.exit(0);
});

process.on("SIGINT", () => {
  console.log("[render-api] Received SIGINT, shutting down gracefully...");
  process.exit(0);
});

export default app;

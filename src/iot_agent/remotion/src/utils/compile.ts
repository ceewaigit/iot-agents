/**
 * TSX Compilation Utility
 *
 * Uses esbuild to compile TSX strings to JavaScript on the fly.
 * This enables the agent to generate arbitrary Remotion components
 * that get compiled and executed at runtime.
 */

import * as esbuild from "esbuild";
import * as fs from "fs";
import * as path from "path";
import * as os from "os";
import * as crypto from "crypto";

export interface CompileResult {
  success: boolean;
  outputPath?: string;
  error?: string;
}

/**
 * Compiles TSX code string to JavaScript using esbuild.
 *
 * @param tsxCode - The TSX source code as a string
 * @param outputDir - Optional output directory (defaults to temp dir)
 * @returns CompileResult with the path to the compiled JS file
 */
export async function compileTsx(
  tsxCode: string,
  outputDir?: string
): Promise<CompileResult> {
  // Generate unique filename based on code hash
  const hash = crypto.createHash("md5").update(tsxCode).digest("hex").slice(0, 12);
  const timestamp = Date.now();
  const filename = `dynamic-component-${hash}-${timestamp}`;

  // Use temp directory if no output dir specified
  const workDir = outputDir || path.join(os.tmpdir(), "remotion-dynamic");

  // Ensure directory exists
  if (!fs.existsSync(workDir)) {
    fs.mkdirSync(workDir, { recursive: true });
  }

  const inputPath = path.join(workDir, `${filename}.tsx`);
  const outputPath = path.join(workDir, `${filename}.js`);

  try {
    // Write TSX code to temporary file
    fs.writeFileSync(inputPath, tsxCode, "utf-8");

    // Compile with esbuild
    const result = await esbuild.build({
      entryPoints: [inputPath],
      outfile: outputPath,
      bundle: true,
      format: "esm",
      platform: "browser",
      target: "es2020",
      jsx: "automatic",
      jsxImportSource: "react",
      external: [
        "react",
        "react-dom",
        "remotion",
        "@remotion/renderer",
        "@remotion/cli",
        "d3",
      ],
      minify: false,
      sourcemap: false,
      logLevel: "error",
      // Handle common patterns
      define: {
        "process.env.NODE_ENV": '"production"',
      },
    });

    // Check for errors
    if (result.errors.length > 0) {
      const errorMessages = result.errors
        .map((e) => `${e.text} (${e.location?.file}:${e.location?.line})`)
        .join("\n");
      return {
        success: false,
        error: `Compilation errors:\n${errorMessages}`,
      };
    }

    // Clean up input file
    try {
      fs.unlinkSync(inputPath);
    } catch {
      // Ignore cleanup errors
    }

    return {
      success: true,
      outputPath,
    };
  } catch (error) {
    // Clean up on error
    try {
      if (fs.existsSync(inputPath)) fs.unlinkSync(inputPath);
      if (fs.existsSync(outputPath)) fs.unlinkSync(outputPath);
    } catch {
      // Ignore cleanup errors
    }

    const errorMessage =
      error instanceof Error ? error.message : String(error);
    return {
      success: false,
      error: `Compilation failed: ${errorMessage}`,
    };
  }
}

/**
 * Result of animation hook validation.
 */
export interface AnimationHookValidation {
  hasUseCurrentFrame: boolean;
  hasValueAnimation: boolean; // interpolate or spring
  isValid: boolean;
  missingHooks: string[];
}

/**
 * Validates that TSX code contains required Remotion animation hooks.
 * This is a strict check - code without animation hooks will produce static videos.
 *
 * Required hooks:
 * - useCurrentFrame: Essential for any animation (reads current frame number)
 * - interpolate OR spring: Required for animating values over time
 *
 * @param tsxCode - The TSX source code to validate
 * @returns Validation result with details about which hooks are present/missing
 */
export function validateAnimationHooks(tsxCode: string): AnimationHookValidation {
  const hasUseCurrentFrame = /\buseCurrentFrame\s*\(/.test(tsxCode);
  const hasInterpolate = /\binterpolate\s*\(/.test(tsxCode);
  const hasSpring = /\bspring\s*\(/.test(tsxCode);
  const hasValueAnimation = hasInterpolate || hasSpring;

  const missingHooks: string[] = [];

  if (!hasUseCurrentFrame) {
    missingHooks.push("useCurrentFrame");
  }

  if (!hasValueAnimation) {
    missingHooks.push("interpolate or spring");
  }

  return {
    hasUseCurrentFrame,
    hasValueAnimation,
    isValid: hasUseCurrentFrame && hasValueAnimation,
    missingHooks,
  };
}

/**
 * Generates a helpful error message for missing animation hooks.
 *
 * @param validation - The result from validateAnimationHooks
 * @returns A detailed error message with guidance on how to fix
 */
export function getAnimationHookErrorMessage(validation: AnimationHookValidation): string {
  if (validation.isValid) {
    return "";
  }

  const lines = [
    "ANIMATION HOOKS REQUIRED: Your code will render as a static video without proper animation hooks.",
    "",
    "Missing required hooks:",
  ];

  if (!validation.hasUseCurrentFrame) {
    lines.push(
      "  - useCurrentFrame(): Essential for reading the current frame number.",
      "    Example: const frame = useCurrentFrame();"
    );
  }

  if (!validation.hasValueAnimation) {
    lines.push(
      "  - interpolate() or spring(): Required for animating values over time.",
      "    Example: const opacity = interpolate(frame, [0, 30], [0, 1]);",
      "    Example: const scale = spring({ frame, fps: 30, from: 0, to: 1 });"
    );
  }

  lines.push(
    "",
    "Minimal animated component example:",
    "  import { useCurrentFrame, interpolate, AbsoluteFill } from 'remotion';",
    "  ",
    "  export default function MyComponent() {",
    "    const frame = useCurrentFrame();",
    "    const opacity = interpolate(frame, [0, 30], [0, 1]);",
    "    return <AbsoluteFill style={{ opacity }}>Content</AbsoluteFill>;",
    "  }"
  );

  return lines.join("\n");
}

/**
 * Validates that TSX code has required exports for Remotion.
 * Performs basic static analysis before compilation.
 *
 * STRICT MODE: This function now FAILS validation if no animation hooks are detected.
 * Videos without animation hooks will render as static content, which is rarely desired.
 *
 * @param tsxCode - The TSX source code to validate
 * @param options - Validation options
 * @param options.strictAnimationCheck - If true (default), fails when animation hooks are missing
 * @returns Object with validation result and any warnings
 */
export function validateTsxCode(
  tsxCode: string,
  options: { strictAnimationCheck?: boolean } = {}
): {
  valid: boolean;
  errors: string[];
  warnings: string[];
  animationValidation?: AnimationHookValidation;
} {
  const { strictAnimationCheck = true } = options;
  const errors: string[] = [];
  const warnings: string[] = [];

  // Check for default export (required for Remotion component)
  if (
    !tsxCode.includes("export default") &&
    !tsxCode.includes("export { default }")
  ) {
    errors.push("Missing default export. Remotion requires a default-exported component.");
  }

  // Check for React import (might be implicit with jsx runtime)
  if (!tsxCode.includes("react") && !tsxCode.includes("React")) {
    warnings.push("No explicit React import found. JSX automatic runtime will be used.");
  }

  // Check for potentially dangerous code patterns
  const dangerousPatterns = [
    { pattern: /eval\s*\(/, message: "Use of eval() detected" },
    { pattern: /Function\s*\(/, message: "Use of Function constructor detected" },
    { pattern: /require\s*\(/, message: "CommonJS require() detected - use ES imports" },
  ];

  for (const { pattern, message } of dangerousPatterns) {
    if (pattern.test(tsxCode)) {
      warnings.push(message);
    }
  }

  // STRICT ANIMATION VALIDATION
  // Check for required Remotion animation hooks
  const animationValidation = validateAnimationHooks(tsxCode);

  if (!animationValidation.isValid) {
    if (strictAnimationCheck) {
      // In strict mode, missing animation hooks is an error
      errors.push(getAnimationHookErrorMessage(animationValidation));
    } else {
      // In non-strict mode, it's just a warning
      warnings.push(
        `Missing animation hooks: ${animationValidation.missingHooks.join(", ")}. ` +
        "Your video may render as static content."
      );
    }
  }

  // Additional checks for common Remotion patterns (warnings only)
  const hasAbsoluteFill = tsxCode.includes("AbsoluteFill");
  const hasSequence = tsxCode.includes("Sequence");
  const hasUseVideoConfig = tsxCode.includes("useVideoConfig");

  if (!hasAbsoluteFill && !tsxCode.includes("style=")) {
    warnings.push(
      "Consider using AbsoluteFill for full-frame positioning, or add explicit styles."
    );
  }

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    animationValidation,
  };
}

/**
 * Cleans up old compiled files from the temp directory.
 * Call this periodically to prevent disk space issues.
 *
 * @param maxAgeMs - Maximum age of files to keep (default: 1 hour)
 */
export function cleanupTempFiles(maxAgeMs: number = 3600000): void {
  const workDir = path.join(os.tmpdir(), "remotion-dynamic");

  if (!fs.existsSync(workDir)) {
    return;
  }

  const now = Date.now();
  const files = fs.readdirSync(workDir);

  for (const file of files) {
    const filePath = path.join(workDir, file);
    try {
      const stats = fs.statSync(filePath);
      if (now - stats.mtimeMs > maxAgeMs) {
        fs.unlinkSync(filePath);
      }
    } catch {
      // Ignore errors for individual files
    }
  }
}

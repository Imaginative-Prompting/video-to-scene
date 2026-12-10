#!/usr/bin/env node
/**
 * Deterministic 4K / 1080p capture script for the v2s stage 8 three.js viewer.
 *
 * Uses quiet-browser.mjs (Chrome for Testing, silent, zero outside network) and encodes
 * PNG frames to mp4 via ffmpeg. Always run through the GPU queue (`gpu.py run`).
 *
 * Usage:
 *   node v2s/stages/s08_app/capture.mjs \
 *     --app <work/08-app/<id>> \
 *     --out <output dir> \
 *     --quiet-browser <path/to/quiet-browser.mjs> \
 *     [--width 3840] [--height 2160] [--fps 30] [--duration 10] \
 *     [--track <id>] [--sequence <id>] [--check-time <s>] \
 *     [--reverse] [--labels] [--check-only] [--keep-frames]
 */

import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { pathToFileURL } from "node:url";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".glb": "model/gltf-binary",
  ".gltf": "model/gltf+json",
  ".ply": "application/octet-stream",
  ".png": "image/png",
  ".txt": "text/plain; charset=utf-8",
};

function parseArgs(argv) {
  const opts = {
    app: null,
    out: null,
    quietBrowser: process.env.V2S_QUIET_BROWSER || null,
    width: 3840,
    height: 2160,
    fps: 30,
    duration: 10,
    durationExplicit: false,
    checkTime: null,
    track: null,
    sequence: null,
    reverse: false,
    labels: false,
    checkOnly: false,
    keepFrames: false,
  };
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--app") opts.app = argv[++i];
    else if (a === "--out") opts.out = argv[++i];
    else if (a === "--quiet-browser") opts.quietBrowser = argv[++i];
    else if (a === "--width") opts.width = Number(argv[++i]);
    else if (a === "--height") opts.height = Number(argv[++i]);
    else if (a === "--fps") opts.fps = Number(argv[++i]);
    else if (a === "--duration") { opts.duration = Number(argv[++i]); opts.durationExplicit = true; }
    else if (a === "--check-time") opts.checkTime = Number(argv[++i]);
    else if (a === "--track") opts.track = argv[++i];
    else if (a === "--sequence") opts.sequence = argv[++i];
    else if (a === "--reverse") opts.reverse = true;
    else if (a === "--labels") opts.labels = true;
    else if (a === "--check-only") opts.checkOnly = true;
    else if (a === "--keep-frames") opts.keepFrames = true;
    else throw new Error(`Unknown option: ${a}`);
  }
  if (!opts.app) throw new Error("--app <dir> is required");
  if (!opts.out) opts.out = opts.app;
  if (!opts.quietBrowser) {
    throw new Error("--quiet-browser <path/to/quiet-browser.mjs> (or V2S_QUIET_BROWSER) is required");
  }
  return opts;
}

/** Start a minimal static server bound strictly to 127.0.0.1 on an ephemeral port. */
function startLocalServer(rootDir) {
  const root = path.resolve(rootDir);
  return new Promise((resolve, reject) => {
    const server = http.createServer((req, res) => {
      const urlPath = (req.url || "/").split("?")[0];
      const rel = urlPath === "/" ? "index.html" : decodeURIComponent(urlPath.replace(/^\/+/, ""));
      const filePath = path.resolve(root, rel);
      if (!filePath.startsWith(root) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
        res.writeHead(404);
        res.end("Not found");
        return;
      }
      const ext = path.extname(filePath).toLowerCase();
      res.writeHead(200, {
        "Content-Type": MIME[ext] || "application/octet-stream",
        "Cache-Control": "no-store",
      });
      if (req.method === "HEAD") {
        res.end();
        return;
      }
      fs.createReadStream(filePath).pipe(res);
    });
    server.on("error", reject);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({ server, port: addr.port });
    });
  });
}

function sha256Buf(buf) {
  return createHash("sha256").update(buf).digest("hex");
}

function buildUrl(port, t, opts) {
  const q = new URLSearchParams();
  q.set("t", String(t));
  q.set("capture", "1");
  if (opts.sequence) q.set("sequence", opts.sequence);
  if (opts.track) q.set("track", opts.track);
  if (opts.reverse) q.set("reverse", "1");
  if (opts.labels) q.set("labels", "1");
  return `http://127.0.0.1:${port}/?${q.toString()}`;
}

async function main() {
  const tStart = performance.now();
  const opts = parseArgs(process.argv);
  const appDir = path.resolve(opts.app);
  const outDir = path.resolve(opts.out);
  fs.mkdirSync(outDir, { recursive: true });

  const qb = await import(pathToFileURL(path.resolve(opts.quietBrowser)).href);
  const { server, port } = await startLocalServer(appDir);

  const browser = await qb.chromium.launch({
    headless: true,
    args: ["--enable-webgl", "--ignore-gpu-blocklist"],
  });

  const pageErrors = [];
  const consoleErrs = [];

  try {
    const context = await browser.newContext({
      viewport: { width: opts.width, height: opts.height },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    page.on("pageerror", (err) => pageErrors.push(String(err)));
    page.on("console", (msg) => {
      if (msg.type() === "error") consoleErrs.push(msg.text());
    });

    // 1. Load at t = 0 and inspect gate
    await page.goto(buildUrl(port, 0, opts), { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => window.__v2sReady === true || Boolean(window.__v2sError), { timeout: 60_000 });
    const bootError = await page.evaluate(() => window.__v2sError || null);
    if (bootError) throw new Error(`Viewer failed to boot: ${bootError}`);

    const info = await page.evaluate(() => window.__v2s.inspect());
    if (!opts.durationExplicit && (opts.sequence || info.activeSequenceId) && info.duration > 0) {
      opts.duration = info.duration;
    }

    // 2. Determinism check: capture t_check via seek(), then reload fresh ?t=t_check&capture=1 and compare PNG SHA-256
    const tCheck = opts.checkTime !== null ? Number(opts.checkTime.toFixed(4)) : Number((0.5 * opts.duration).toFixed(4));
    await page.evaluate((t) => window.__v2s.seek(t), tCheck);
    const pngA = await page.screenshot({ type: "png" });
    const hashA = sha256Buf(pngA);

    await page.goto(buildUrl(port, tCheck, opts), { waitUntil: "domcontentloaded" });
    await page.waitForFunction(() => window.__v2sReady === true, { timeout: 60_000 });
    const pngB = await page.screenshot({ type: "png" });
    const hashB = sha256Buf(pngB);
    const determinismMatch = hashA === hashB;

    // Save deterministic check still + part-ID/lit pass + cast-shadow mask pass for color gate
    fs.writeFileSync(path.join(outDir, "check_frame.png"), pngB);
    const partIdOrder = await page.evaluate(() => window.__v2s.enterIdPass());
    const idPng = await page.screenshot({ type: "png" });
    fs.writeFileSync(path.join(outDir, "id_frame.png"), idPng);
    await page.evaluate(() => window.__v2s.exitIdPass());
    await page.evaluate(() => window.__v2s.enterShadowPass());
    const shadowPng = await page.screenshot({ type: "png" });
    fs.writeFileSync(path.join(outDir, "shadow_frame.png"), shadowPng);
    await page.evaluate(() => window.__v2s.exitShadowPass());

    let totalFrames = 0;
    let mp4Path = null;
    let mp4Bytes = 0;

    if (!opts.checkOnly) {
      const framesDir = path.join(outDir, "frames");
      fs.rmSync(framesDir, { recursive: true, force: true });
      fs.mkdirSync(framesDir, { recursive: true });

      totalFrames = Math.max(1, Math.round(opts.duration * opts.fps));
      // Reload clean at t=0 before stepping sequentially 0..totalFrames-1
      await page.goto(buildUrl(port, 0, opts), { waitUntil: "domcontentloaded" });
      await page.waitForFunction(() => window.__v2sReady === true, { timeout: 60_000 });

      for (let f = 0; f < totalFrames; f++) {
        const t = f / opts.fps;
        await page.evaluate((ts) => window.__v2s.seek(ts), t);
        const fname = path.join(framesDir, `frame_${String(f).padStart(5, "0")}.png`);
        await page.screenshot({ path: fname, type: "png" });
      }

      mp4Path = path.join(outDir, "capture.mp4");
      execFileSync(
        "ffmpeg",
        [
          "-y",
          "-framerate", String(opts.fps),
          "-i", path.join(framesDir, "frame_%05d.png"),
          "-c:v", "libx264",
          "-pix_fmt", "yuv420p",
          "-crf", "18",
          "-movflags", "+faststart",
          mp4Path,
        ],
        { stdio: "pipe" }
      );
      mp4Bytes = fs.statSync(mp4Path).size;

      if (!opts.keepFrames) {
        fs.rmSync(framesDir, { recursive: true, force: true });
      }
    }

    const allConsoleErrors = [...consoleErrs, ...pageErrors, ...(info.consoleErrors || [])];
    const ok =
      allConsoleErrors.length === 0 &&
      info.missingParts.length === 0 &&
      determinismMatch &&
      (opts.checkOnly || mp4Bytes > 1000);

    const elapsedS = Number(((performance.now() - tStart) / 1000).toFixed(2));
    const report = {
      ok,
      width: opts.width,
      height: opts.height,
      fps: opts.fps,
      duration: opts.duration,
      frames: totalFrames,
      track: opts.track,
      sequence: opts.sequence || info.activeSequenceId || null,
      reverse: opts.reverse,
      partsInJson: info.partsInJson.length,
      partsInScene: info.partsInScene.length,
      missingParts: info.missingParts,
      consoleErrors: allConsoleErrors,
      determinismTimeS: tCheck,
      determinismHashA: hashA,
      determinismHashB: hashB,
      determinismMatch,
      partIdOrder,
      toneMapping: info.toneMapping || null,
      outputColorSpace: info.outputColorSpace || null,
      mp4: mp4Path ? path.basename(mp4Path) : null,
      mp4Bytes,
      elapsedS,
    };

    fs.writeFileSync(path.join(outDir, "capture.json"), JSON.stringify(report, null, 2) + "\n");
    console.log(JSON.stringify(report, null, 2));
    if (!ok) process.exitCode = 1;
  } finally {
    await browser.close();
    server.close();
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

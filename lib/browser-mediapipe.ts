import type { FaceLandmarker } from "@mediapipe/tasks-vision";

export type BrowserMpState = "idle" | "loading" | "ready" | "failed";

export interface BrowserFaceBox {
  cx: number;
  cy: number;
  width: number;
  height: number;
}

export interface BrowserMpResult {
  head_yaw_deg: number;
  head_pitch_deg: number;
  gaze_x: number | null;
  smile: number | null;
  tension: number | null;
  distress_bs: number | null;
  brow_stress: number | null;
  pose_ok: boolean;
  blendshapes: Record<string, number>;
  face_box?: BrowserFaceBox;
}

const TASKS_VISION_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0/wasm";
const FACE_LANDMARKER_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task";

const BS_TENSION = [
  "browDownLeft",
  "browDownRight",
  "noseSneerLeft",
  "noseSneerRight",
  "mouthPressLeft",
  "mouthPressRight",
  "mouthTightenerLeft",
  "mouthTightenerRight",
  "jawForward",
  "eyeSquintLeft",
  "eyeSquintRight",
] as const;

const BS_DISTRESS_OTHER = [
  "mouthFrownLeft",
  "mouthFrownRight",
  "eyeWideLeft",
  "eyeWideRight",
] as const;

const GAZE_BLENDSHAPES = [
  "eyeLookOutLeft",
  "eyeLookInRight",
  "eyeLookInLeft",
  "eyeLookOutRight",
  "eyeLookDownLeft",
  "eyeLookDownRight",
  "eyeLookUpLeft",
  "eyeLookUpRight",
] as const;

const IRIS_RIGHT = 468;
const IRIS_LEFT = 473;

let landmarker: FaceLandmarker | null = null;
let state: BrowserMpState = "idle";
let initPromise: Promise<boolean> | null = null;
let lastVideoTsMs = 0;

/** Temporarily suppresses MediaPipe WASM `INFO:` messages routed to console.error. */
function pushMpInfoFilter(): () => void {
  const orig = console.error;
  console.error = (...args: unknown[]) => {
    const first = args[0];
    if (typeof first === "string" && first.startsWith("INFO:")) {
      return;
    }
    orig.apply(console, args);
  };
  return () => {
    console.error = orig;
  };
}

/** Returns the current initialization state of the browser FaceLandmarker. */
export function getBrowserFaceLandmarkerState(): BrowserMpState {
  return state;
}

/** Lazily loads MediaPipe FaceLandmarker in the browser (GPU first, CPU fallback). */
export async function initBrowserFaceLandmarker(): Promise<boolean> {
  if (typeof window === "undefined") return false;
  if (state === "ready" && landmarker) return true;
  if (state === "failed") return false;
  if (initPromise) return initPromise;

  state = "loading";
  initPromise = (async () => {
    try {
      const { FaceLandmarker: MpFaceLandmarker, FilesetResolver } = await import(
        "@mediapipe/tasks-vision"
      );
      const vision = await FilesetResolver.forVisionTasks(TASKS_VISION_WASM_URL);

      const createWithDelegate = async (delegate: "GPU" | "CPU") => {
        const restore = pushMpInfoFilter();
        try {
          return await MpFaceLandmarker.createFromOptions(vision, {
            baseOptions: {
              modelAssetPath: FACE_LANDMARKER_MODEL_URL,
              delegate,
            },
            runningMode: "VIDEO",
            numFaces: 1,
            outputFaceBlendshapes: true,
            outputFacialTransformationMatrixes: true,
          });
        } finally {
          restore();
        }
      };

      try {
        landmarker = await createWithDelegate("GPU");
      } catch {
        landmarker = await createWithDelegate("CPU");
      }
      state = "ready";
      return true;
    } catch {
      landmarker = null;
      state = "failed";
      return false;
    } finally {
      initPromise = null;
    }
  })();

  return initPromise;
}

/**
 * Extracts 3D gaze, head pose, and facial expression signals from a mirrored
 * video canvas on-device, matching MediaPipeFaceDetector.detect() in video/detectors.py.
 */
export function detectBrowserFaceSignals(
  canvas: HTMLCanvasElement
): BrowserMpResult | null {
  if (state !== "ready" || !landmarker) return null;
  if (!canvas || canvas.width === 0 || canvas.height === 0) return null;

  const nowMs = Math.round(performance.now());
  lastVideoTsMs = nowMs > lastVideoTsMs ? nowMs : lastVideoTsMs + 1;

  let result;
  const restore = pushMpInfoFilter();
  try {
    result = landmarker.detectForVideo(canvas, lastVideoTsMs);
  } catch {
    return null;
  } finally {
    restore();
  }

  const lms = result.faceLandmarks?.[0];
  if (!lms || lms.length === 0) {
    return null;
  }

  let minX = 1;
  let maxX = 0;
  let minY = 1;
  let maxY = 0;
  for (const pt of lms) {
    const x = Math.max(0, Math.min(1, pt.x));
    const y = Math.max(0, Math.min(1, pt.y));
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const faceBox: BrowserFaceBox = {
    cx: (minX + maxX) / 2,
    cy: (minY + maxY) / 2,
    width: Math.max(0, maxX - minX),
    height: Math.max(0, maxY - minY),
  };

  let yaw = 0;
  let pitch = 0;
  const matData = result.facialTransformationMatrixes?.[0]?.data;
  if (matData && matData.length >= 16) {
    // Auto-detect column-major vs row-major 4x4 matrix layout.
    const isColMajor = Math.abs(matData[14]) > 1.0 && Math.abs(matData[11]) < 1e-3;
    const r20 = isColMajor ? matData[2] : matData[8];
    const r21 = isColMajor ? matData[6] : matData[9];
    const r22 = isColMajor ? matData[10] : matData[10];
    pitch = (Math.asin(Math.max(-1, Math.min(1, -r21))) * 180) / Math.PI;
    yaw = (Math.atan2(r20, r22) * 180) / Math.PI;
  }

  const w = canvas.width || 640;
  const irisOffset = (
    irisIdx: number,
    lCorner: number,
    rCorner: number
  ): number | null => {
    const iris = lms[irisIdx];
    const lc = lms[lCorner];
    const rc = lms[rCorner];
    if (!iris || !lc || !rc) return null;
    const span = (rc.x - lc.x) * w;
    if (Math.abs(span) < 1) return null;
    const midX = ((lc.x + rc.x) * w) / 2;
    return (iris.x * w - midX) / (span / 2);
  };

  const right = irisOffset(IRIS_RIGHT, 33, 133);
  const left = irisOffset(IRIS_LEFT, 362, 263);
  const irisVals = [right, left].filter((v): v is number => v !== null);
  const gazeX =
    irisVals.length > 0
      ? irisVals.reduce((a, b) => a + b, 0) / irisVals.length
      : null;

  const rawCats = result.faceBlendshapes?.[0]?.categories ?? [];
  const bsAll: Record<string, number> = {};
  for (const cat of rawCats) {
    bsAll[cat.categoryName] = cat.score;
  }

  const gazeBlendshapes: Record<string, number> = {};
  for (const key of GAZE_BLENDSHAPES) {
    gazeBlendshapes[key] = bsAll[key] ?? 0;
  }

  if (rawCats.length === 0) {
    return {
      head_yaw_deg: yaw,
      head_pitch_deg: pitch,
      gaze_x: gazeX,
      smile: null,
      tension: null,
      distress_bs: null,
      brow_stress: null,
      pose_ok: false,
      blendshapes: gazeBlendshapes,
      face_box: faceBox,
    };
  }

  const getScore = (name: string) => bsAll[name] ?? 0;
  const smileMouth = Math.max(getScore("mouthSmileLeft"), getScore("mouthSmileRight"));
  const smileUp = Math.max(getScore("mouthUpperUpLeft"), getScore("mouthUpperUpRight"));
  let smileRaw = Math.max(smileMouth, smileUp * 0.5);

  const frown = Math.max(getScore("browDownLeft"), getScore("browDownRight"));
  const frownV = getScore("mouthFrownLeft") + getScore("mouthFrownRight");
  const sneer = (getScore("noseSneerLeft") + getScore("noseSneerRight")) * 0.5;
  const suppress = Math.max(frown * 1.2, frownV * 0.9, sneer * 1.0);
  smileRaw = Math.max(0, smileRaw - suppress);

  const browStress = Math.max(
    getScore("browInnerUp"),
    Math.max(getScore("browDownLeft"), getScore("browDownRight"))
  );
  const tension =
    BS_TENSION.reduce((sum, name) => sum + getScore(name), 0) / BS_TENSION.length;
  const distressOther =
    BS_DISTRESS_OTHER.reduce((sum, name) => sum + getScore(name), 0) /
    BS_DISTRESS_OTHER.length;
  const distressBs =
    0.45 * browStress + 0.3 * frownV + 0.25 * Math.max(sneer, distressOther);
  const poseOk = Math.abs(yaw) < 25 && Math.abs(pitch) < 25;

  return {
    head_yaw_deg: yaw,
    head_pitch_deg: pitch,
    gaze_x: gazeX,
    smile: smileRaw,
    tension,
    distress_bs: distressBs,
    brow_stress: browStress,
    pose_ok: poseOk,
    blendshapes: gazeBlendshapes,
    face_box: faceBox,
  };
}

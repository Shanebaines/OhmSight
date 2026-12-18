/**
 * The camera's rules, apart from React: what to ask the browser for, and
 * what each way of failing means to the user.
 */

/**
 * Why the camera is not running:
 * - insecure: the page is not https:// or localhost, so the browser hides
 *   the camera API.
 * - unsupported: the browser has no camera API at all.
 * - denied: the user or a policy said no.
 * - no-camera: there is no camera, or the one chosen is gone.
 * - in-use: another app holds the camera, or it failed to start.
 * - ended: it stopped while in use (unplugged, or turned off).
 * - unknown: anything else; the browser's message is shown.
 */
export type CameraErrorKind =
  | 'insecure'
  | 'unsupported'
  | 'denied'
  | 'no-camera'
  | 'in-use'
  | 'ended'
  | 'unknown';

export interface CameraError {
  kind: CameraErrorKind;
  /** The browser's own message, for the unknown case and for the log. */
  detail: string;
}

/** The parts of the page's environment the camera depends on. */
export interface CameraEnvironment {
  isSecureContext: boolean;
  mediaDevices: Pick<MediaDevices, 'getUserMedia'> | undefined;
}

export function currentEnvironment(): CameraEnvironment {
  return {
    isSecureContext: window.isSecureContext,
    mediaDevices: navigator.mediaDevices,
  };
}

/**
 * Why the camera cannot even be asked for, or null if it can. Browsers
 * leave navigator.mediaDevices out of pages that are not secure, so that
 * case comes first: "use https" helps more than "use another browser".
 */
export function unavailableReason(env: CameraEnvironment): CameraError | null {
  if (!env.isSecureContext) {
    return { kind: 'insecure', detail: 'the page is not a secure context' };
  }
  if (typeof env.mediaDevices?.getUserMedia !== 'function') {
    return { kind: 'unsupported', detail: 'navigator.mediaDevices is missing' };
  }
  return null;
}

function errorName(error: unknown): string {
  if (typeof error === 'object' && error !== null && 'name' in error) {
    return String(error.name);
  }
  return '';
}

function errorMessage(error: unknown): string {
  if (error instanceof Error || error instanceof DOMException) {
    return error.message;
  }
  return String(error);
}

/**
 * What a getUserMedia failure means. The names are the standard ones, plus
 * the older ones some browsers still use (PermissionDeniedError,
 * DevicesNotFoundError, TrackStartError).
 */
export function cameraErrorOf(error: unknown): CameraError {
  const detail = errorMessage(error);
  switch (errorName(error)) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
    case 'SecurityError':
      return { kind: 'denied', detail };
    case 'NotFoundError':
    case 'DevicesNotFoundError':
    case 'OverconstrainedError':
    case 'ConstraintNotSatisfiedError':
      return { kind: 'no-camera', detail };
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return { kind: 'in-use', detail };
    default:
      return { kind: 'unknown', detail };
  }
}

/** The size asked for: 1280 × 720 if the camera has it, else the nearest. */
export const IDEAL_WIDTH = 1280;
export const IDEAL_HEIGHT = 720;

/**
 * What to ask getUserMedia for: video only, ideally 1280 × 720. A chosen
 * camera is asked for exactly; without one, the back camera of a phone is
 * preferred (a laptop has only one, and ignores the preference).
 */
export function constraintsFor(
  deviceId: string | null,
): MediaStreamConstraints {
  const video: MediaTrackConstraints = {
    width: { ideal: IDEAL_WIDTH },
    height: { ideal: IDEAL_HEIGHT },
  };
  if (deviceId !== null) video.deviceId = { exact: deviceId };
  else video.facingMode = { ideal: 'environment' };
  return { video, audio: false };
}

/** A camera the user can pick. */
export interface CameraDevice {
  id: string;
  label: string;
}

/**
 * The cameras among the devices, named. Browsers give no labels before the
 * camera is allowed, so a camera without one is "Camera 1", "Camera 2", ...
 */
export function camerasOf(devices: readonly MediaDeviceInfo[]): CameraDevice[] {
  return devices
    .filter((device) => device.kind === 'videoinput' && device.deviceId !== '')
    .map((device, index) => ({
      id: device.deviceId,
      label: device.label.trim() || `Camera ${index + 1}`,
    }));
}

/**
 * Whether the view should start mirrored: yes for a camera facing the user
 * (a webcam, a phone's front camera), as people expect a mirror there; no
 * for a phone's back camera. A webcam often does not say which way it faces.
 */
export function mirrorByDefault(facingMode: string | undefined): boolean {
  return facingMode !== 'environment';
}

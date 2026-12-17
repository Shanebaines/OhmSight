/**
 * A small client for the OhmSight API (a stub: the scanning screens will
 * build on it).
 *
 * In development the Vite server forwards /api to the service
 * (vite.config.ts), so the default base is the page's own origin. Set
 * VITE_API_BASE to call a service elsewhere; it must allow the page's
 * origin (OHMSIGHT_API_CORS_ORIGINS).
 */
import type {
  ErrorCode,
  ErrorResponse,
  HealthResponse,
  ModelInfoResponse,
  PredictResponse,
} from './types.ts';

const BASE = import.meta.env.VITE_API_BASE ?? '';

/** A request the service refused, or that did not reach it. */
export class ApiError extends Error {
  readonly status: number;
  readonly code: ErrorCode | 'network_error' | 'unexpected_response';
  readonly requestId: string | null;

  constructor(
    status: number,
    code: ApiError['code'],
    message: string,
    requestId: string | null = null,
  ) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

function isErrorResponse(body: unknown): body is ErrorResponse {
  if (typeof body !== 'object' || body === null) return false;
  const error = (body as { error?: unknown }).error;
  return (
    typeof error === 'object' &&
    error !== null &&
    typeof (error as { code?: unknown }).code === 'string' &&
    typeof (error as { message?: unknown }).message === 'string'
  );
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${BASE}${path}`, init);
  } catch (error) {
    if (error instanceof DOMException && error.name === 'AbortError')
      throw error;
    throw new ApiError(0, 'network_error', 'the service cannot be reached');
  }
  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    if (isErrorResponse(body)) {
      throw new ApiError(
        response.status,
        body.error.code,
        body.error.message,
        body.request_id,
      );
    }
    throw new ApiError(
      response.status,
      'unexpected_response',
      `the service answered HTTP ${response.status}`,
    );
  }
  if (body === null) {
    throw new ApiError(
      response.status,
      'unexpected_response',
      'the answer is not JSON',
    );
  }
  return body as T;
}

/**
 * Read a resistor in a photo (POST /api/predict).
 *
 * A photo that was read but gave no value is not an error: the answer has
 * ok false and error.code says why (no_resistor, low_confidence, ...).
 * Throws ApiError when the service refuses the upload or cannot be reached.
 */
export function predict(
  photo: Blob,
  options: { signal?: AbortSignal; fileName?: string } = {},
): Promise<PredictResponse> {
  const form = new FormData();
  form.append('image', photo, options.fileName ?? 'photo');
  return request<PredictResponse>('/api/predict', {
    method: 'POST',
    body: form,
    signal: options.signal,
  });
}

/** Whether the service is up (GET /api/health). */
export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>('/api/health', { signal });
}

/** The models served and their measured metrics (GET /api/model-info). */
export function getModelInfo(signal?: AbortSignal): Promise<ModelInfoResponse> {
  return request<ModelInfoResponse>('/api/model-info', { signal });
}

/** The URL of the live stream (WS /api/stream) for a page at `location`. */
export function streamUrl(
  location: Pick<Location, 'protocol' | 'host'> = window.location,
  base: string = BASE,
): string {
  if (base) return `${base.replace(/^http/, 'ws')}/api/stream`;
  const scheme = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${scheme}//${location.host}/api/stream`;
}

import { describe, expect, it, vi } from 'vitest';

import {
  ApiError,
  getHealth,
  getModelInfo,
  predict,
  streamUrl,
} from './client.ts';

function answer(status: number, body: unknown) {
  return new Response(typeof body === 'string' ? body : JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json' },
  });
}

/** Make fetch answer with `response`, or fail with any other value. */
function stubFetch(response: Response | Error) {
  const fetch = vi.fn(() =>
    response instanceof Response
      ? Promise.resolve(response)
      : Promise.reject(response),
  );
  vi.stubGlobal('fetch', fetch);
  return fetch;
}

describe('predict', () => {
  it('sends the photo as the multipart field image', async () => {
    const body = { request_id: 'r1', ok: true };
    const fetch = stubFetch(answer(200, body));
    const photo = new Blob(['jpeg bytes'], { type: 'image/jpeg' });

    await expect(predict(photo, { fileName: 'frame.jpg' })).resolves.toEqual(
      body,
    );

    const [url, init] = fetch.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe('/api/predict');
    expect(init.method).toBe('POST');
    const form = init.body as FormData;
    expect((form.get('image') as File).name).toBe('frame.jpg');
  });

  it("turns the service's refusal into an ApiError with its code", async () => {
    stubFetch(
      answer(413, {
        request_id: 'r2',
        ok: false,
        error: { code: 'too_large', message: 'the photo is larger than 8 MB' },
      }),
    );

    const error = await predict(new Blob(['x'])).catch((e: unknown) => e);

    expect(error).toBeInstanceOf(ApiError);
    expect(error).toMatchObject({
      status: 413,
      code: 'too_large',
      message: 'the photo is larger than 8 MB',
      requestId: 'r2',
    });
  });
});

describe('errors', () => {
  it('reports an answer that is not the service’s', async () => {
    stubFetch(answer(502, '<html>Bad gateway</html>'));
    await expect(getHealth()).rejects.toMatchObject({
      status: 502,
      code: 'unexpected_response',
    });

    stubFetch(answer(200, 'not json'));
    await expect(getModelInfo()).rejects.toMatchObject({
      code: 'unexpected_response',
      message: 'the answer is not JSON',
    });
  });

  it('reports a service that cannot be reached, and lets an abort through', async () => {
    stubFetch(new TypeError('Failed to fetch'));
    await expect(getHealth()).rejects.toMatchObject({
      status: 0,
      code: 'network_error',
    });

    const abort = new DOMException('aborted', 'AbortError');
    stubFetch(abort);
    await expect(getHealth()).rejects.toBe(abort);
  });
});

it('finds the stream next to the page, or next to the API base', () => {
  expect(streamUrl({ protocol: 'http:', host: 'localhost:5173' })).toBe(
    'ws://localhost:5173/api/stream',
  );
  expect(streamUrl({ protocol: 'https:', host: 'ohmsight.example' })).toBe(
    'wss://ohmsight.example/api/stream',
  );
  expect(
    streamUrl({ protocol: 'http:', host: 'x' }, 'https://api.example'),
  ).toBe('wss://api.example/api/stream');
});

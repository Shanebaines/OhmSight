import { describe, expect, it } from 'vitest';

import {
  cameraErrorOf,
  camerasOf,
  constraintsFor,
  mirrorByDefault,
  unavailableReason,
} from './camera.ts';

const media = { getUserMedia: () => Promise.reject(new Error('unused')) };

describe('cameraErrorOf', () => {
  it.each([
    ['NotAllowedError', 'denied'],
    ['PermissionDeniedError', 'denied'],
    ['SecurityError', 'denied'],
    ['NotFoundError', 'no-camera'],
    ['DevicesNotFoundError', 'no-camera'],
    ['OverconstrainedError', 'no-camera'],
    ['NotReadableError', 'in-use'],
    ['TrackStartError', 'in-use'],
    ['AbortError', 'in-use'],
    ['TypeError', 'unknown'],
  ])('maps %s to %s', (name, kind) => {
    const error = new DOMException('the browser’s words', name);
    expect(cameraErrorOf(error)).toEqual({
      kind,
      detail: 'the browser’s words',
    });
  });

  it('copes with something that is not an error', () => {
    expect(cameraErrorOf('nope')).toEqual({ kind: 'unknown', detail: 'nope' });
  });
});

describe('unavailableReason', () => {
  it('says a page that is not secure first: the camera API is hidden there', () => {
    expect(
      unavailableReason({ isSecureContext: false, mediaDevices: undefined })
        ?.kind,
    ).toBe('insecure');
  });

  it('says the browser has no camera API', () => {
    expect(
      unavailableReason({ isSecureContext: true, mediaDevices: undefined })
        ?.kind,
    ).toBe('unsupported');
  });

  it('lets a secure page with the API ask', () => {
    expect(
      unavailableReason({ isSecureContext: true, mediaDevices: media }),
    ).toBeNull();
  });
});

describe('constraintsFor', () => {
  it('asks for video only, ideally 1280 × 720, the back camera of a phone by default', () => {
    expect(constraintsFor(null)).toEqual({
      audio: false,
      video: {
        width: { ideal: 1280 },
        height: { ideal: 720 },
        facingMode: { ideal: 'environment' },
      },
    });
  });

  it('asks for a chosen camera exactly', () => {
    expect(constraintsFor('cam-2').video).toEqual({
      width: { ideal: 1280 },
      height: { ideal: 720 },
      deviceId: { exact: 'cam-2' },
    });
  });
});

describe('camerasOf', () => {
  it('lists the cameras, naming those the browser leaves unlabelled', () => {
    const devices = [
      { kind: 'audioinput', deviceId: 'mic', label: 'Microphone' },
      { kind: 'videoinput', deviceId: 'cam-1', label: 'Integrated Webcam' },
      { kind: 'videoinput', deviceId: 'cam-2', label: '' },
      { kind: 'videoinput', deviceId: '', label: '' },
    ] as MediaDeviceInfo[];
    expect(camerasOf(devices)).toEqual([
      { id: 'cam-1', label: 'Integrated Webcam' },
      { id: 'cam-2', label: 'Camera 2' },
    ]);
  });
});

describe('mirrorByDefault', () => {
  it('mirrors a camera facing the user, or one that does not say, but not a back camera', () => {
    expect(mirrorByDefault('user')).toBe(true);
    expect(mirrorByDefault(undefined)).toBe(true);
    expect(mirrorByDefault('environment')).toBe(false);
  });
});

import { useCallback, useEffect, useRef, useState } from 'react';

import { predict } from '../api/client.ts';
import type { PredictResponse } from '../api/types.ts';
import { checkPhoto } from './checks.ts';
import { problemOf, type Problem } from './outcome.ts';
import type { Sample } from './samples.ts';

/** The photo being read: kept in memory only, as an object URL for the preview. */
export interface Photo {
  url: string;
  name: string;
  blob: Blob;
  /** Set when the photo is one of the samples. */
  sample?: Sample;
}

export type ScanState =
  | { kind: 'empty' }
  | { kind: 'reading'; photo: Photo }
  | { kind: 'done'; photo: Photo; answer: PredictResponse }
  | { kind: 'failed'; photo: Photo; problem: Problem };

export interface Scan {
  state: ScanState;
  /** Why the last file was not sent (a client-side check); null if it was. */
  notice: string | null;
  /** Check a photo and send it; false (with a notice) if it was not sent. */
  read: (photo: Blob, name: string, sample?: Sample) => boolean;
  readSample: (sample: Sample) => Promise<void>;
  /** Stop the request under way and go back to the start. */
  cancel: () => void;
  /** Send the same photo again. */
  retry: () => void;
  /** Show a notice without sending anything. */
  warn: (notice: string) => void;
}

/**
 * The Scan page's upload flow. The photo stays in memory: it is sent to the
 * service and shown from an object URL, which is freed when another photo
 * replaces it or the page goes. Nothing is stored.
 */
export function useScan(): Scan {
  const [state, setState] = useState<ScanState>({ kind: 'empty' });
  const [notice, setNotice] = useState<string | null>(null);
  const request = useRef<AbortController | null>(null);
  const photoUrl = useRef<string | null>(null);

  useEffect(
    () => () => {
      request.current?.abort();
      if (photoUrl.current !== null) URL.revokeObjectURL(photoUrl.current);
    },
    [],
  );

  const send = useCallback(async (photo: Photo) => {
    request.current?.abort();
    if (!navigator.onLine) {
      request.current = null;
      setState({ kind: 'failed', photo, problem: { kind: 'offline' } });
      return;
    }
    const controller = new AbortController();
    request.current = controller;
    setState({ kind: 'reading', photo });
    try {
      const answer = await predict(photo.blob, {
        signal: controller.signal,
        fileName: photo.name,
      });
      if (!controller.signal.aborted) {
        setState({ kind: 'done', photo, answer });
      }
    } catch (error) {
      if (!controller.signal.aborted) {
        setState({
          kind: 'failed',
          photo,
          problem: problemOf(error, navigator.onLine),
        });
      }
    } finally {
      if (request.current === controller) request.current = null;
    }
  }, []);

  const read = useCallback(
    (blob: Blob, name: string, sample?: Sample) => {
      const file =
        blob instanceof File
          ? blob
          : new File([blob], name, { type: blob.type });
      const problem = checkPhoto(file);
      if (problem !== null) {
        setNotice(problem);
        return false;
      }
      setNotice(null);
      if (photoUrl.current !== null) URL.revokeObjectURL(photoUrl.current);
      const url = URL.createObjectURL(blob);
      photoUrl.current = url;
      void send({ url, name, blob, sample });
      return true;
    },
    [send],
  );

  const readSample = useCallback(
    async (sample: Sample) => {
      try {
        const response = await fetch(sample.url);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        read(await response.blob(), sample.file, sample);
      } catch {
        setNotice(
          'The sample photo could not be loaded. Reload the page, then try again.',
        );
      }
    },
    [read],
  );

  const cancel = useCallback(() => {
    request.current?.abort();
    request.current = null;
    if (photoUrl.current !== null) URL.revokeObjectURL(photoUrl.current);
    photoUrl.current = null;
    setNotice(null);
    setState({ kind: 'empty' });
  }, []);

  const retry = useCallback(() => {
    if (state.kind === 'empty') return;
    setNotice(null);
    void send(state.photo);
  }, [send, state]);

  const warn = useCallback((text: string) => setNotice(text), []);

  return { state, notice, read, readSample, cancel, retry, warn };
}

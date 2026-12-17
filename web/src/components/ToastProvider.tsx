import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from 'react';

import { cx } from '../lib/cx.ts';
import { CloseIcon } from './icons.tsx';
import { ToastContext, type ToastInput } from './toastContext.ts';
import { TONES } from './tones.ts';

const DEFAULT_DURATION = 6000;
/** More than this and the oldest goes first. */
const MAX_TOASTS = 4;

interface ToastEntry extends Required<Omit<ToastInput, 'message'>> {
  id: number;
  message?: string;
}

/**
 * Toasts: short messages at the bottom of the screen that go by themselves.
 * The region is always on the page, so screen readers announce each new
 * toast politely; anything the user must act on belongs in a Banner instead.
 */
export function ToastProvider({ children }: { children: ReactNode }) {
  const [toasts, setToasts] = useState<ToastEntry[]>([]);
  const nextId = useRef(1);

  const dismiss = useCallback((id: number) => {
    setToasts((current) => current.filter((toast) => toast.id !== id));
  }, []);

  const notify = useCallback((input: ToastInput) => {
    const id = nextId.current++;
    const toast: ToastEntry = {
      id,
      tone: input.tone ?? 'info',
      title: input.title,
      message: input.message,
      duration: input.duration ?? DEFAULT_DURATION,
    };
    setToasts((current) => [...current, toast].slice(-MAX_TOASTS));
    return id;
  }, []);

  const api = useMemo(() => ({ notify, dismiss }), [notify, dismiss]);

  return (
    <ToastContext value={api}>
      {children}
      <section
        aria-label="Notifications"
        aria-live="polite"
        className="pointer-events-none fixed inset-x-4 bottom-4 z-50 flex flex-col items-stretch gap-2 sm:inset-x-auto sm:right-6 sm:bottom-6 sm:w-96"
      >
        {toasts.map((toast) => (
          <ToastItem key={toast.id} toast={toast} onClose={dismiss} />
        ))}
      </section>
    </ToastContext>
  );
}

function ToastItem({
  toast,
  onClose,
}: {
  toast: ToastEntry;
  onClose: (id: number) => void;
}) {
  const [paused, setPaused] = useState(false);
  const style = TONES[toast.tone];

  useEffect(() => {
    if (paused) return;
    const timer = window.setTimeout(() => onClose(toast.id), toast.duration);
    return () => window.clearTimeout(timer);
  }, [paused, toast.id, toast.duration, onClose]);

  return (
    <div
      className={cx(
        'pointer-events-auto flex enter gap-3 rounded-xl border border-l-4 border-line p-4 text-ink shadow-card',
        style.box,
      )}
      onMouseEnter={() => setPaused(true)}
      onMouseLeave={() => setPaused(false)}
      onFocus={() => setPaused(true)}
      onBlur={() => setPaused(false)}
    >
      <style.Icon className={cx('mt-0.5 size-5 shrink-0', style.icon)} />
      <div className="min-w-0 flex-1 text-sm">
        <p>
          <span className="label-mono">{style.word}</span>
          <span className="sr-only">: </span>
        </p>
        <p className="mt-1 font-bold">{toast.title}</p>
        {toast.message !== undefined && <p className="mt-1">{toast.message}</p>}
      </div>
      <button
        type="button"
        onClick={() => onClose(toast.id)}
        className="-m-1 grid size-8 shrink-0 place-items-center rounded-md text-ink hover:bg-surface"
      >
        <CloseIcon className="size-4" />
        <span className="sr-only">Dismiss</span>
      </button>
    </div>
  );
}

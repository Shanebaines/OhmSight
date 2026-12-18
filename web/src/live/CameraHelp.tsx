import { useId, type ComponentType, type Ref, type SVGProps } from 'react';

import { Button } from '../components/Button.tsx';
import {
  BlockIcon,
  CameraOffIcon,
  PlugIcon,
  RotateIcon,
  ShieldIcon,
  UploadIcon,
  WarningIcon,
} from '../components/icons.tsx';
import type { CameraError, CameraErrorKind } from './camera.ts';

interface Help {
  Icon: ComponentType<SVGProps<SVGSVGElement>>;
  title: string;
  lead: string;
  steps: string[];
  /** Whether trying again can help without leaving the page. */
  retry: boolean;
}

function helpFor(error: CameraError): Help {
  const help: Record<CameraErrorKind, Help> = {
    denied: {
      Icon: BlockIcon,
      title: 'The camera is blocked',
      lead: 'The browser has been told not to let this page use the camera.',
      steps: [
        'Click the camera or padlock icon at the left of the address bar.',
        'Set Camera to Allow for this site.',
        'Press Try again. On a phone, also check that the browser may use the camera in the phone’s settings.',
      ],
      retry: true,
    },
    'no-camera': {
      Icon: CameraOffIcon,
      title: 'No camera was found',
      lead: 'The browser found no camera it can use.',
      steps: [
        'Connect a webcam, or check that the laptop’s camera is on: some have a switch, a shutter or a key that turns it off.',
        'Press Try again.',
      ],
      retry: true,
    },
    'in-use': {
      Icon: WarningIcon,
      title: 'The camera is in use',
      lead: 'Another app or tab is using the camera, or it could not start.',
      steps: [
        'Close video calls, the Camera app and other tabs that use the camera.',
        'Press Try again.',
      ],
      retry: true,
    },
    insecure: {
      Icon: ShieldIcon,
      title: 'The camera needs a secure page',
      lead: 'Browsers let a page use the camera only over https:// or on the computer itself (localhost).',
      steps: [
        'Open OhmSight at an https:// address, or at http://localhost:5173 on the computer that runs it.',
      ],
      retry: false,
    },
    unsupported: {
      Icon: CameraOffIcon,
      title: 'This browser cannot use a camera',
      lead: 'It gives web pages no access to cameras.',
      steps: ['Use a recent version of Edge, Chrome, Firefox or Safari.'],
      retry: false,
    },
    ended: {
      Icon: PlugIcon,
      title: 'The camera stopped',
      lead: 'It was unplugged, turned off, or taken by another app.',
      steps: ['Check the camera, then press Try again.'],
      retry: true,
    },
    unknown: {
      Icon: WarningIcon,
      title: 'The camera did not start',
      lead: error.detail
        ? `The browser said: “${error.detail}”`
        : 'The browser gave no reason.',
      steps: ['Press Try again, or reload the page.'],
      retry: true,
    },
  };
  return help[error.kind];
}

interface CameraHelpProps {
  error: CameraError;
  headingRef: Ref<HTMLHeadingElement>;
  onRetry: () => void;
  onUseUpload: () => void;
}

/** Why the camera is not running, and what to do: a card in place of the view. */
export function CameraHelp({
  error,
  headingRef,
  onRetry,
  onUseUpload,
}: CameraHelpProps) {
  const { Icon, title, lead, steps, retry } = helpFor(error);
  const titleId = useId();
  return (
    <section
      aria-labelledby={titleId}
      className="rounded-2xl border border-line bg-surface p-6 shadow-card sm:p-8"
    >
      <span className="grid size-12 place-items-center rounded-full bg-accent-tint text-accent-ink">
        <Icon className="size-6" />
      </span>
      <h2
        id={titleId}
        ref={headingRef}
        tabIndex={-1}
        className="mt-4 scroll-mt-24 text-2xl font-extrabold tracking-tight"
      >
        {title}
      </h2>
      <p className="mt-2 max-w-prose text-ink-muted">{lead}</p>
      <ol className="mt-4 max-w-prose list-decimal space-y-1.5 pl-5">
        {steps.map((step) => (
          <li key={step}>{step}</li>
        ))}
      </ol>
      <div className="mt-6 flex flex-wrap gap-3">
        {retry && (
          <Button icon={<RotateIcon className="size-4" />} onClick={onRetry}>
            Try again
          </Button>
        )}
        <Button
          variant={retry ? 'secondary' : 'primary'}
          icon={<UploadIcon className="size-4" />}
          onClick={onUseUpload}
        >
          Use Upload instead
        </Button>
      </div>
    </section>
  );
}

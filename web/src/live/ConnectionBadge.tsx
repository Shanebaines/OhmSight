import type { ComponentType, SVGProps } from 'react';

import {
  CameraIcon,
  CheckIcon,
  OfflineIcon,
  RotateIcon,
  StopIcon,
  WarningIcon,
} from '../components/icons.tsx';
import type { ConnectionStatus, DropReason } from './connection.ts';

/** Why frames are not being sent while the camera is on. */
export type PauseReason = 'picture' | 'hidden';

const DROPPED: Record<DropReason, string> = {
  unreachable: 'The OhmSight service is not answering (is make serve running?)',
  busy: 'The service has too many live streams open',
  failed: 'The service failed while reading',
  closed: 'The connection closed',
};

interface Shown {
  Icon: ComponentType<SVGProps<SVGSVGElement>>;
  text: string;
}

function connectionText(
  status: ConnectionStatus,
  paused: PauseReason | null,
): Shown {
  if (paused === 'picture') {
    return { Icon: CameraIcon, text: 'Paused: a picture was taken' };
  }
  if (paused === 'hidden') {
    return { Icon: StopIcon, text: 'Paused while the tab is hidden' };
  }
  switch (status.kind) {
    case 'idle':
      return { Icon: StopIcon, text: 'Not connected' };
    case 'connecting':
      return {
        Icon: RotateIcon,
        text:
          status.attempt > 1
            ? `Connecting again (try ${status.attempt})…`
            : 'Connecting to the service…',
      };
    case 'open':
      return { Icon: CheckIcon, text: 'Connected: reading live' };
    case 'waiting':
      return {
        Icon: WarningIcon,
        text: `${DROPPED[status.reason]}. Trying again in ${Math.max(1, Math.round(status.delayMs / 1000))} s (try ${status.attempt}).`,
      };
    case 'offline':
      return {
        Icon: OfflineIcon,
        text: 'You are offline. The stream goes on when you reconnect.',
      };
  }
}

/**
 * The stream's connection in words, with an icon. It is a status region,
 * so screen readers hear when it drops or comes back.
 */
export function ConnectionBadge({
  status,
  paused,
}: {
  status: ConnectionStatus;
  paused: PauseReason | null;
}) {
  const { Icon, text } = connectionText(status, paused);
  return (
    <p
      role="status"
      className="flex items-start gap-2 text-sm"
      data-connection={paused ?? status.kind}
    >
      <Icon className="mt-px size-4 shrink-0 text-ink-muted" />
      <span>{text}</span>
    </p>
  );
}

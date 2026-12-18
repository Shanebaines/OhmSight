/** The lock UI: what the live readout shows before and after the lock. */
import { render, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import { ToastProvider } from '../components/ToastProvider.tsx';
import { LiveReadout, type LiveReadoutProps } from './LiveReadout.tsx';
import type { LiveReadoutData } from './reading.ts';

const READING: LiveReadoutData = {
  text: '5.23 kΩ ±0.5%',
  confidence: 0.84,
  unsure: false,
  colors: ['green', 'red', 'orange', 'brown', 'green'],
  locked: false,
  streak: 5,
  lockAfter: 8,
};

function renderReadout(props: Partial<LiveReadoutProps> = {}) {
  const handlers = { onSnapshot: vi.fn(), onScanAgain: vi.fn() };
  render(
    <ToastProvider>
      <LiveReadout
        data={READING}
        cameraOn
        headingRef={{ current: null }}
        {...handlers}
        {...props}
      />
    </ToastProvider>,
  );
  return handlers;
}

describe('LiveReadout', () => {
  it('asks for a resistor while nothing is read', () => {
    renderReadout({ data: null });
    expect(
      screen.getByText(/Hold one resistor up to the camera/),
    ).toBeInTheDocument();
    expect(screen.queryByText('Locked')).not.toBeInTheDocument();
  });

  it('shows the reading and how close it is to locking, with no lock actions', () => {
    renderReadout();

    const readout = screen.getByRole('region', { name: 'Reading' });
    expect(readout).toHaveTextContent('5.23 kΩ±0.5%');
    expect(readout).toHaveTextContent('Green, red, orange, brown, green');
    expect(
      screen.getByRole('meter', { name: 'Holding steady' }),
    ).toHaveAttribute('aria-valuetext', '5 of 8 readings in a row agree');
    expect(screen.queryByText('Locked')).not.toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: 'Capture snapshot' }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole('button', { name: 'Scan again' }),
    ).not.toBeInTheDocument();
  });

  it('when locked: a "Locked" badge in words with an icon, the snapshot, scan again and copy', async () => {
    const handlers = renderReadout({ data: { ...READING, locked: true } });

    const badge = screen.getByText('Locked');
    expect(badge.querySelector('svg')).not.toBeNull();
    expect(
      screen.getByRole('region', { name: 'Locked reading' }),
    ).toHaveTextContent('5.23 kΩ');
    expect(screen.queryByRole('meter', { name: 'Holding steady' })).toBeNull();
    expect(
      within(screen.getByRole('region', { name: 'Locked reading' })).getByRole(
        'button',
        { name: 'Copy value' },
      ),
    ).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'Capture snapshot' }));
    await user.click(screen.getByRole('button', { name: 'Scan again' }));
    expect(handlers.onSnapshot).toHaveBeenCalledOnce();
    expect(handlers.onScanAgain).toHaveBeenCalledOnce();
  });

  it('disables the snapshot when there is no frame to save', () => {
    renderReadout({
      data: { ...READING, locked: true },
      snapshotDisabled: true,
    });
    expect(
      screen.getByRole('button', { name: 'Capture snapshot' }),
    ).toBeDisabled();
  });
});

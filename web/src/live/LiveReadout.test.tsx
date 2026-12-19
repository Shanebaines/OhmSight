/** The live readout: the preview value and how close the picture is. */
import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { LiveReadout, type LiveReadoutProps } from './LiveReadout.tsx';
import type { LiveReadoutData } from './reading.ts';

const READING: LiveReadoutData = {
  text: '5.23 kΩ ±0.5%',
  confidence: 0.84,
  unsure: false,
  colors: ['green', 'red', 'orange', 'brown', 'green'],
};

function renderReadout(props: Partial<LiveReadoutProps> = {}) {
  render(
    <LiveReadout
      data={READING}
      found={5}
      cameraOn
      headingRef={{ current: null }}
      {...props}
    />,
  );
}

describe('LiveReadout', () => {
  it('asks to start the camera while it is off, with no meter', () => {
    renderReadout({ data: null, cameraOn: false, found: 0 });
    expect(
      screen.getByText('Start the camera to read a resistor live.'),
    ).toBeInTheDocument();
    expect(screen.queryByRole('meter')).toBeNull();
  });

  it('asks for a resistor while nothing is read', () => {
    renderReadout({ data: null, found: 0 });
    expect(
      screen.getByText(/Hold one resistor up to the camera/),
    ).toBeInTheDocument();
    expect(
      screen.getByRole('meter', { name: 'Finding the resistor' }),
    ).toHaveAttribute('aria-valuenow', '0');
  });

  it('shows the preview value and how close the picture is, in words', () => {
    renderReadout();

    const readout = screen.getByRole('region', { name: 'Reading' });
    expect(readout).toHaveTextContent('5.23 kΩ±0.5%');
    expect(readout).toHaveTextContent('Green, red, orange, brown, green');
    expect(
      screen.getByRole('meter', { name: 'Finding the resistor' }),
    ).toHaveAttribute(
      'aria-valuetext',
      'Found in the same place in 5 of 8 frames in a row',
    );
    expect(screen.getByText('5 of 8 in a row')).toBeInTheDocument();
    expect(screen.queryByRole('button')).toBeNull();
  });

  it('counts the resistor found even before a value is voted', () => {
    renderReadout({ data: null, found: 3 });
    expect(
      screen.getByRole('meter', { name: 'Finding the resistor' }),
    ).toHaveAttribute('aria-valuenow', '3');
  });
});

import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';

import { Readout } from './Readout.tsx';

it('shows the value, the tolerance and the confidence in words and as a meter', () => {
  render(
    <Readout
      value="4.7 kΩ"
      tolerance="±5%"
      confidence={0.92}
      caption="Yellow, violet, red, gold"
    />,
  );

  const readout = screen.getByRole('region', { name: 'Resistance' });
  expect(readout).toHaveTextContent('4.7 kΩ');
  expect(readout).toHaveTextContent('±5%');
  expect(readout).toHaveTextContent('Yellow, violet, red, gold');
  expect(screen.getByText('92% · High')).toBeInTheDocument();

  const meter = screen.getByRole('meter', { name: 'Confidence' });
  expect(meter).toHaveAttribute('aria-valuenow', '92');
  expect(meter).toHaveAttribute('aria-valuemin', '0');
  expect(meter).toHaveAttribute('aria-valuemax', '100');
  expect(meter).toHaveAttribute('aria-valuetext', '92%, high');
  expect(screen.queryByText(/Unsure/)).not.toBeInTheDocument();
});

it('says when the reading is unsure, in words', () => {
  render(
    <Readout
      label="Best guess"
      value="10 kΩ"
      tolerance="±5%"
      confidence={0.41}
      unsure
    />,
  );

  expect(
    screen.getByRole('region', { name: 'Best guess' }),
  ).toBeInTheDocument();
  expect(screen.getByText('41% · Low')).toBeInTheDocument();
  expect(
    screen.getByText('Unsure: check the bands before you use this value.'),
  ).toBeInTheDocument();
});

it.each([
  [0.5, '50% · Medium', '50'],
  [0.8, '80% · High', '80'],
  [1.4, '100% · High', '100'],
  [-0.2, '0% · Low', '0'],
])('shows a confidence of %s as %s', (confidence, text, now) => {
  render(<Readout value="1 kΩ" confidence={confidence} />);

  expect(screen.getByText(text)).toBeInTheDocument();
  expect(screen.getByRole('meter')).toHaveAttribute('aria-valuenow', now);
});

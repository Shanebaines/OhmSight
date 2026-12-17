import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';

import { DecodeCard } from './DecodeCard.tsx';

it('shows the band, its color, its digit and its role', () => {
  const { container } = render(
    <DecodeCard band={1} color="yellow" role="digit" digitIndex={1} />,
  );

  expect(screen.getByText('Band 1')).toBeInTheDocument();
  expect(screen.getByText('Yellow')).toBeInTheDocument();
  expect(screen.getByText('4')).toBeInTheDocument();
  expect(screen.getByText('1st digit')).toBeInTheDocument();
  expect(container.querySelector('[data-swatch="yellow"]')).toHaveAttribute(
    'aria-hidden',
    'true',
  );
});

it.each([
  ['violet', 'digit', 2, '7', '2nd digit'],
  ['red', 'multiplier', undefined, '×100', 'Multiplier'],
  ['gold', 'tolerance', undefined, '±5%', 'Tolerance'],
  ['brown', 'tempco', undefined, '100 ppm/K', 'Temp. coefficient'],
] as const)(
  'reads %s as a %s band',
  (color, role, digitIndex, meaning, roleText) => {
    render(
      <DecodeCard band={2} color={color} role={role} digitIndex={digitIndex} />,
    );

    expect(screen.getByText(meaning)).toBeInTheDocument();
    expect(screen.getByText(roleText)).toBeInTheDocument();
  },
);

it("shows the decoder's meaning and the color's probability when given", () => {
  render(
    <DecodeCard
      band={3}
      color="red"
      role="multiplier"
      meaning="× 100"
      probability={0.953}
    />,
  );

  expect(screen.getByText('× 100')).toBeInTheDocument();
  expect(screen.getByText('p = 0.95')).toBeInTheDocument();
});

it('shows a dash for a color with no meaning in its role', () => {
  render(<DecodeCard band={1} color="gold" role="digit" digitIndex={1} />);

  expect(screen.getByText('–')).toBeInTheDocument();
  expect(screen.getByText('Gold')).toBeInTheDocument();
});

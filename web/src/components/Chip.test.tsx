import { render, screen } from '@testing-library/react';
import { expect, it } from 'vitest';

import { BAND_COLORS, COLOR_ORDER } from '../design/resistorColors.ts';
import { Chip } from './Chip.tsx';

it('names the color next to its swatch', () => {
  const { container } = render(<Chip color="yellow" />);

  expect(screen.getByText('Yellow')).toBeInTheDocument();
  const swatch = container.querySelector('[data-swatch="yellow"]');
  expect(swatch).toHaveAttribute('aria-hidden', 'true');
  expect(swatch).toHaveStyle({ background: BAND_COLORS.yellow.swatch });
});

it('shows a label and a detail instead', () => {
  const { container } = render(
    <Chip color="gold" label="Tolerance" detail="±5%" />,
  );

  expect(container).toHaveTextContent('Tolerance±5%');
  expect(screen.queryByText('Gold')).not.toBeInTheDocument();
  expect(container.querySelector('[data-swatch="gold"]')).toBeInTheDocument();
});

it('has a name and a swatch for each of the twelve colors', () => {
  for (const color of COLOR_ORDER) {
    const { container, unmount } = render(<Chip color={color} />);
    expect(container).toHaveTextContent(BAND_COLORS[color].name);
    expect(container.querySelector(`[data-swatch="${color}"]`)).not.toBeNull();
    unmount();
  }
  expect(COLOR_ORDER).toHaveLength(12);
});

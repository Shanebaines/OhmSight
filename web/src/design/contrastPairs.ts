import type { ContrastPair } from './contrast.ts';

/**
 * Every foreground and background the components put together, checked in
 * both themes (contrast.test.ts; npm run contrast for the report). Text
 * needs 4.5:1 (WCAG 1.4.3); control outlines, focus rings, icons and
 * meters need 3:1 (WCAG 1.4.11); decoration needs none and is listed so
 * its contrast is on record. Add a pair here when a component uses a new
 * combination.
 */
export const CONTRAST_PAIRS: readonly ContrastPair[] = [
  // Text
  { fg: '--ink', bg: '--ground', min: 4.5, use: 'Body text on the page' },
  { fg: '--ink', bg: '--surface', min: 4.5, use: 'Body text on a card' },
  {
    fg: '--ink',
    bg: ['--ground', '--grid-strong'],
    min: 4.5,
    use: 'Body text over a strong grid line',
  },
  {
    fg: '--ink-muted',
    bg: '--ground',
    min: 4.5,
    use: 'Secondary text on the page',
  },
  {
    fg: '--ink-muted',
    bg: '--surface',
    min: 4.5,
    use: 'Secondary text on a card',
  },
  {
    fg: '--ink-muted',
    bg: ['--ground', '--grid-strong'],
    min: 4.5,
    use: 'Secondary text over a strong grid line',
  },
  {
    fg: '--main',
    bg: '--ground',
    min: 4.5,
    use: 'Links and the current page in the nav',
  },
  { fg: '--main', bg: '--surface', min: 4.5, use: 'Links on a card' },
  {
    fg: '--accent-ink',
    bg: '--ground',
    min: 4.5,
    use: 'Copper labels on the page',
  },
  {
    fg: '--accent-ink',
    bg: '--surface',
    min: 4.5,
    use: 'Copper labels on a card',
  },
  {
    fg: '--on-main',
    bg: '--main',
    min: 4.5,
    use: 'Primary button; selected segment',
  },
  {
    fg: '--on-main',
    bg: '--main-hover',
    min: 4.5,
    use: 'Primary button, hovered',
  },
  { fg: '--on-accent', bg: '--accent', min: 4.5, use: 'Accent button' },
  {
    fg: '--on-accent',
    bg: '--accent-hover',
    min: 4.5,
    use: 'Accent button, hovered',
  },
  {
    fg: '--ink',
    bg: '--main-tint',
    min: 4.5,
    use: 'Info banner; hovered ghost button',
  },
  { fg: '--ink', bg: '--accent-tint', min: 4.5, use: 'Warning banner' },
  { fg: '--ink', bg: '--danger-tint', min: 4.5, use: 'Error banner' },
  {
    fg: '--ink-muted',
    bg: '--main-tint',
    min: 4.5,
    use: 'Secondary text in an info banner',
  },
  {
    fg: '--danger',
    bg: '--surface',
    min: 4.5,
    use: 'Error text on a card',
  },
  // Controls, focus rings, icons and meters
  {
    fg: '--focus',
    bg: '--ground',
    min: 3,
    use: 'Focus ring on the page',
  },
  { fg: '--focus', bg: '--surface', min: 3, use: 'Focus ring on a card' },
  {
    fg: '--line-strong',
    bg: '--surface',
    min: 3,
    use: 'Outline of a control on a card',
  },
  {
    fg: '--line-strong',
    bg: '--ground',
    min: 3,
    use: 'Outline of a control on the page',
  },
  {
    fg: '--main',
    bg: '--surface',
    min: 3,
    use: 'Selected segment; confidence meter fill',
  },
  { fg: '--main', bg: '--main-tint', min: 3, use: 'Info banner icon' },
  {
    fg: '--accent-ink',
    bg: '--accent-tint',
    min: 3,
    use: 'Warning banner icon',
  },
  { fg: '--danger', bg: '--danger-tint', min: 3, use: 'Error banner icon' },
  // Decoration: reported, no minimum. Copper itself is never text or a
  // control's only outline; --accent-ink is the copper for text.
  {
    fg: '--accent',
    bg: '--ground',
    min: null,
    use: 'Viewfinder corners (decoration)',
  },
  {
    fg: '--accent',
    bg: '--surface',
    min: null,
    use: 'Viewfinder corners on a card (decoration)',
  },
];

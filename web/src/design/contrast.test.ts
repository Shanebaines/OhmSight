import { describe, expect, it } from 'vitest';

import indexCss from '../index.css?raw';
import tokensCss from '../styles/tokens.css?raw';
import {
  checkContrast,
  contrastRatio,
  formatRatio,
  luminance,
  mixOklab,
  over,
  parseHex,
  parseTokens,
  resolveBackground,
  resolveToken,
  resolveValue,
  toHex,
} from './contrast.ts';
import { CONTRAST_PAIRS } from './contrastPairs.ts';

const WHITE = parseHex('#ffffff');
const BLACK = parseHex('#000');

describe('color math', () => {
  it('reads and writes hex colors', () => {
    expect(parseHex('#e0762b')).toEqual({
      r: 224 / 255,
      g: 118 / 255,
      b: 43 / 255,
      a: 1,
    });
    expect(parseHex('#fff')).toEqual(WHITE);
    expect(parseHex('#00000080').a).toBeCloseTo(128 / 255);
    expect(toHex(parseHex('#12355b'))).toBe('#12355b');
    expect(() => parseHex('#12345')).toThrow('not a hex color');
  });

  it('computes WCAG contrast ratios', () => {
    expect(contrastRatio(BLACK, WHITE)).toBeCloseTo(21);
    expect(contrastRatio(WHITE, BLACK)).toBeCloseTo(21);
    expect(contrastRatio(WHITE, WHITE)).toBe(1);
    // A classic: #777 on white just misses 4.5:1.
    expect(contrastRatio(parseHex('#777777'), WHITE)).toBeCloseTo(4.48, 2);
    expect(luminance(WHITE)).toBeCloseTo(1);
    expect(() => contrastRatio(BLACK, { ...WHITE, a: 0.5 })).toThrow('opaque');
  });

  it('mixes in oklab as the browser does', () => {
    // color-mix(in oklab, white, black) is rgb(99 99 99) in browsers.
    expect(toHex(mixOklab(WHITE, undefined, BLACK, undefined))).toBe('#636363');
    expect(toHex(mixOklab(WHITE, 100, BLACK, undefined))).toBe('#ffffff');
    expect(toHex(mixOklab(WHITE, undefined, BLACK, 100))).toBe('#000000');
  });

  it('mixes with transparent into a translucent color, painted over the background', () => {
    const transparent = { r: 0, g: 0, b: 0, a: 0 };
    const faint = mixOklab(BLACK, 10, transparent, undefined);
    expect(faint.a).toBeCloseTo(0.1);
    expect(toHex(faint)).toBe('#000000'); // premultiplied: the color stays black
    expect(toHex(over(faint, WHITE))).toBe('#e6e6e6');
    // Percentages under 100% in all make the result translucent.
    expect(mixOklab(WHITE, 30, BLACK, 30).a).toBeCloseTo(0.6);
    expect(() => mixOklab(WHITE, 0, BLACK, 0)).toThrow('add up to 0');
  });

  it('never rounds a ratio up', () => {
    expect(formatRatio(4.499)).toBe('4.49:1');
    expect(formatRatio(21)).toBe('21.00:1');
  });
});

describe('reading tokens.css', () => {
  const css = `
    /* comment { --ignored: #fff; } */
    :root { --ground: #ffffff; --ink: #000000; --text: var(--ink);
            --tint: color-mix(in oklab, var(--ink) 50%, var(--ground)); }
    :root[data-theme="dark"] { --ground: #000000; --ink: #ffffff; }
    .other { --ground: #ff0000; }
  `;
  const themes = parseTokens(css);

  it('takes the plain :root blocks as light, with dark on top', () => {
    expect(themes.light.get('--ground')).toBe('#ffffff');
    expect(themes.dark.get('--ground')).toBe('#000000');
    expect(themes.dark.get('--text')).toBe('var(--ink)');
    expect(themes.light.has('--ignored')).toBe(false);
  });

  it('works out var() and color-mix() per theme', () => {
    expect(toHex(resolveToken('--text', themes.light))).toBe('#000000');
    expect(toHex(resolveToken('--text', themes.dark))).toBe('#ffffff');
    expect(toHex(resolveToken('--tint', themes.light))).toBe('#636363');
  });

  it('refuses what it cannot work out', () => {
    const loop = new Map([
      ['--a', 'var(--b)'],
      ['--b', 'var(--a)'],
    ]);
    expect(() => resolveToken('--a', loop)).toThrow('loop: --a -> --b -> --a');
    expect(() => resolveToken('--missing', themes.light)).toThrow('no token');
    expect(() => resolveValue('rgb(0 0 0)', themes.light)).toThrow(
      'unsupported',
    );
    expect(() =>
      resolveValue('color-mix(in srgb, white, black)', themes.light),
    ).toThrow('in oklab');
    expect(() => resolveBackground([], themes.light)).toThrow('needs a token');
    const translucent = new Map([
      ['--glass', 'color-mix(in oklab, white 50%, transparent)'],
    ]);
    expect(() => resolveBackground('--glass', translucent)).toThrow('opaque');
  });
});

describe('the design tokens', () => {
  const results = checkContrast(tokensCss, CONTRAST_PAIRS);

  it('keep every pair at its minimum contrast in both themes', () => {
    const failing = results
      .filter((result) => !result.pass)
      .map(
        (r) =>
          `${r.theme}: ${r.fg} on ${String(r.bg)} is ${formatRatio(r.ratio)}, needs ${r.min}:1 (${r.use})`,
      );
    expect(failing).toEqual([]);
    expect(results).toHaveLength(CONTRAST_PAIRS.length * 2);
  });

  it('hold text pairs to 4.5:1', () => {
    const text = results.filter((r) => r.min === 4.5);
    expect(text.length).toBeGreaterThan(0);
    for (const result of text) expect(result.ratio).toBeGreaterThanOrEqual(4.5);
  });

  it('keep the four colors of the intro video', () => {
    const { light, dark } = parseTokens(tokensCss);
    expect(
      ['--ground', '--main', '--ink', '--accent'].map((t) => light.get(t)),
    ).toEqual(['#eef1f4', '#12355b', '#14202e', '#e0762b']);
    expect(
      ['--ground', '--main', '--ink', '--accent'].map((t) => dark.get(t)),
    ).toEqual(['#0f1e2e', '#3fa7a0', '#e6f0f2', '#f2a541']);
  });

  it("define every token Tailwind's colors use", () => {
    const { light, dark } = parseTokens(tokensCss);
    const used = [
      ...indexCss.matchAll(/--color-[\w-]+:\s*var\((--[\w-]+)\)/g),
    ].map((match) => match[1]!);
    expect(used.length).toBeGreaterThan(10);
    for (const token of used) {
      expect(() => resolveToken(token, light), token).not.toThrow();
      expect(() => resolveToken(token, dark), token).not.toThrow();
    }
  });
});

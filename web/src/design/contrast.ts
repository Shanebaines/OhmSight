/**
 * Contrast of the design tokens, computed from src/styles/tokens.css itself.
 *
 * It reads the CSS variables of each theme, works out each color as the
 * browser does (hex, white/black/transparent, var() and color-mix() in
 * oklab), and computes the WCAG 2.2 contrast ratio of each pair in
 * contrastPairs.ts. A color with transparency is laid over the one beneath
 * it first, as the browser paints it.
 *
 * Used by the tests (contrast.test.ts) and by npm run contrast
 * (scripts/contrast.ts), which writes reports/web_contrast.md. It imports
 * nothing, so Node can run it as it is.
 */

/** A color in sRGB, each channel 0 to 1, with its alpha. */
export interface Rgba {
  r: number;
  g: number;
  b: number;
  a: number;
}

export type Theme = 'light' | 'dark';

/** A pair of tokens to check: text (or a control) on a background. */
export interface ContrastPair {
  /** The foreground token, such as "--ink". */
  fg: string;
  /** The background token; a list is painted bottom first. */
  bg: string | readonly string[];
  /**
   * 4.5 for text, 3 for controls, focus rings and graphics; null for
   * decoration, which is reported but needs no minimum.
   */
  min: 4.5 | 3 | null;
  /** Where the pair appears. */
  use: string;
}

export interface ContrastResult extends ContrastPair {
  theme: Theme;
  ratio: number;
  pass: boolean;
}

const NAMED: Record<string, Rgba> = {
  white: { r: 1, g: 1, b: 1, a: 1 },
  black: { r: 0, g: 0, b: 0, a: 1 },
  transparent: { r: 0, g: 0, b: 0, a: 0 },
};

// ---- Color math ------------------------------------------------------------

/** Parse #rgb, #rrggbb or #rrggbbaa. */
export function parseHex(text: string): Rgba {
  const hex = text.trim().replace(/^#/, '');
  const full =
    hex.length === 3
      ? hex
          .split('')
          .map((c) => c + c)
          .join('')
      : hex;
  if (!/^[0-9a-f]{6}([0-9a-f]{2})?$/i.test(full)) {
    throw new Error(`not a hex color: ${text}`);
  }
  const channel = (i: number) => parseInt(full.slice(i, i + 2), 16) / 255;
  return {
    r: channel(0),
    g: channel(2),
    b: channel(4),
    a: full.length === 8 ? channel(6) : 1,
  };
}

/** Format an opaque color as #rrggbb. */
export function toHex(color: Rgba): string {
  const channel = (v: number) =>
    Math.round(clamp(v) * 255)
      .toString(16)
      .padStart(2, '0');
  return `#${channel(color.r)}${channel(color.g)}${channel(color.b)}`;
}

function clamp(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function toLinear(v: number): number {
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
}

function fromLinear(v: number): number {
  return v <= 0.0031308 ? v * 12.92 : 1.055 * v ** (1 / 2.4) - 0.055;
}

type Lab = [number, number, number];

/** sRGB to OKLab (Björn Ottosson's matrices, as in CSS Color 4). */
export function toOklab(color: Rgba): Lab {
  const r = toLinear(color.r);
  const g = toLinear(color.g);
  const b = toLinear(color.b);
  const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
  const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
  const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
  return [
    0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
    1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
    0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s,
  ];
}

/** OKLab to sRGB, clamped to the sRGB gamut. */
export function fromOklab([L, A, B]: Lab, alpha = 1): Rgba {
  const l = (L + 0.3963377774 * A + 0.2158037573 * B) ** 3;
  const m = (L - 0.1055613458 * A - 0.0638541728 * B) ** 3;
  const s = (L - 0.0894841775 * A - 1.291485548 * B) ** 3;
  return {
    r: clamp(
      fromLinear(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
    ),
    g: clamp(
      fromLinear(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
    ),
    b: clamp(
      fromLinear(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s),
    ),
    a: alpha,
  };
}

/**
 * CSS color-mix() in oklab: `first` at `p1` percent and `second` at `p2`
 * (either may be omitted), with premultiplied alpha, as in CSS Color 5.
 */
export function mixOklab(
  first: Rgba,
  p1: number | undefined,
  second: Rgba,
  p2: number | undefined,
): Rgba {
  let w1 = p1 ?? (p2 === undefined ? 50 : 100 - p2);
  let w2 = p2 ?? 100 - w1;
  const sum = w1 + w2;
  if (sum <= 0) throw new Error('color-mix() percentages add up to 0');
  const alphaScale = Math.min(sum, 100) / 100;
  w1 /= sum;
  w2 /= sum;
  const alpha = first.a * w1 + second.a * w2;
  if (alpha === 0) return { ...NAMED.transparent!, a: 0 };
  const a = toOklab(first);
  const b = toOklab(second);
  const lab = [0, 1, 2].map(
    (i) => (a[i]! * first.a * w1 + b[i]! * second.a * w2) / alpha,
  ) as Lab;
  return fromOklab(lab, alpha * alphaScale);
}

/** Paint `top` over an opaque `bottom`, in sRGB as browsers do. */
export function over(top: Rgba, bottom: Rgba): Rgba {
  const blend = (t: number, b: number) => t * top.a + b * (1 - top.a);
  return {
    r: blend(top.r, bottom.r),
    g: blend(top.g, bottom.g),
    b: blend(top.b, bottom.b),
    a: 1,
  };
}

/** WCAG relative luminance of an opaque color. */
export function luminance(color: Rgba): number {
  return (
    0.2126 * toLinear(color.r) +
    0.7152 * toLinear(color.g) +
    0.0722 * toLinear(color.b)
  );
}

/** WCAG contrast ratio, 1 to 21. A translucent foreground is laid over the background. */
export function contrastRatio(fg: Rgba, bg: Rgba): number {
  if (bg.a < 1) throw new Error('the background must be opaque');
  const front = fg.a < 1 ? over(fg, bg) : fg;
  const [hi, lo] = [luminance(front), luminance(bg)].sort((x, y) => y - x) as [
    number,
    number,
  ];
  return (hi + 0.05) / (lo + 0.05);
}

// ---- tokens.css ------------------------------------------------------------

export type Variables = Map<string, string>;

/**
 * Read the variables of each theme from tokens.css: light is every plain
 * `:root` block; dark is light with the `:root[data-theme='dark']` block on
 * top, as its selector wins in the browser.
 */
export function parseTokens(css: string): Record<Theme, Variables> {
  const text = css.replace(/\/\*[\s\S]*?\*\//g, '');
  const light: Variables = new Map();
  const darkOnly: Variables = new Map();
  for (const block of text.matchAll(/([^{}]+)\{([^{}]*)\}/g)) {
    const selector = block[1]!.trim().replace(/"/g, "'");
    const target =
      selector === ':root'
        ? light
        : selector === ":root[data-theme='dark']"
          ? darkOnly
          : null;
    if (target === null) continue;
    for (const declaration of block[2]!.matchAll(
      /(--[\w-]+)\s*:\s*([^;]+);/g,
    )) {
      target.set(declaration[1]!, declaration[2]!.trim());
    }
  }
  return { light, dark: new Map([...light, ...darkOnly]) };
}

/** Split a function's arguments at the commas that are not nested. */
function splitArguments(text: string): string[] {
  const parts: string[] = [];
  let depth = 0;
  let start = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (c === '(') depth++;
    else if (c === ')') depth--;
    else if (c === ',' && depth === 0) {
      parts.push(text.slice(start, i).trim());
      start = i + 1;
    }
  }
  parts.push(text.slice(start).trim());
  return parts;
}

/** Work out a CSS color value: hex, a named color, var() or color-mix(). */
export function resolveValue(
  value: string,
  variables: Variables,
  seen: readonly string[] = [],
): Rgba {
  const text = value.trim();
  const named = NAMED[text.toLowerCase()];
  if (named) return named;
  if (text.startsWith('#')) return parseHex(text);
  const reference = /^var\(\s*(--[\w-]+)\s*\)$/.exec(text);
  if (reference) return resolveToken(reference[1]!, variables, seen);
  const mix = /^color-mix\(([\s\S]*)\)$/.exec(text);
  if (mix) {
    const [space, ...colors] = splitArguments(mix[1]!);
    if (space !== 'in oklab' || colors.length !== 2) {
      throw new Error(`only color-mix(in oklab, a, b) is supported: ${text}`);
    }
    const [first, second] = colors.map((part) => {
      const match = /^([\s\S]*?)(?:\s+(\d+(?:\.\d+)?)%)?$/.exec(part)!;
      return {
        color: resolveValue(match[1]!, variables, seen),
        percent: match[2] === undefined ? undefined : Number(match[2]),
      };
    }) as [
      { color: Rgba; percent?: number },
      { color: Rgba; percent?: number },
    ];
    return mixOklab(first.color, first.percent, second.color, second.percent);
  }
  throw new Error(`unsupported color: ${text}`);
}

/** Work out a token's color, such as resolveToken('--ink', variables). */
export function resolveToken(
  name: string,
  variables: Variables,
  seen: readonly string[] = [],
): Rgba {
  if (seen.includes(name)) {
    throw new Error(
      `the tokens refer to each other in a loop: ${[...seen, name].join(' -> ')}`,
    );
  }
  const value = variables.get(name);
  if (value === undefined) throw new Error(`no token ${name}`);
  return resolveValue(value, variables, [...seen, name]);
}

/** The color of a background: one token, or layers painted bottom first. */
export function resolveBackground(
  bg: string | readonly string[],
  variables: Variables,
): Rgba {
  const layers = typeof bg === 'string' ? [bg] : bg;
  const [bottom, ...rest] = layers.map((name) => resolveToken(name, variables));
  if (bottom === undefined) throw new Error('a background needs a token');
  if (bottom.a < 1)
    throw new Error(`the bottom layer ${layers[0]} must be opaque`);
  return rest.reduce((below, layer) => over(layer, below), bottom);
}

/** Check each pair in both themes. */
export function checkContrast(
  css: string,
  pairs: readonly ContrastPair[],
): ContrastResult[] {
  const themes = parseTokens(css);
  return (['light', 'dark'] as const).flatMap((theme) =>
    pairs.map((pair) => {
      const variables = themes[theme];
      const ratio = contrastRatio(
        resolveToken(pair.fg, variables),
        resolveBackground(pair.bg, variables),
      );
      return {
        ...pair,
        theme,
        ratio,
        pass: pair.min === null || ratio >= pair.min,
      };
    }),
  );
}

/** A ratio as WCAG reads it: never rounded up, so 4.499 shows as 4.49:1. */
export function formatRatio(ratio: number): string {
  return `${(Math.floor(ratio * 100) / 100).toFixed(2)}:1`;
}

import { useState } from 'react';

import type { Color, Role } from '../api/types.ts';
import { Banner } from '../components/Banner.tsx';
import { Button } from '../components/Button.tsx';
import { Card } from '../components/Card.tsx';
import { Chip } from '../components/Chip.tsx';
import { DecodeCard } from '../components/DecodeCard.tsx';
import { CameraIcon, CheckIcon } from '../components/icons.tsx';
import { Readout } from '../components/Readout.tsx';
import { SegmentedControl } from '../components/SegmentedControl.tsx';
import { Skeleton } from '../components/Skeleton.tsx';
import { useToast } from '../components/useToast.ts';
import {
  ViewfinderCorners,
  type ViewfinderState,
} from '../components/ViewfinderCorners.tsx';
import { stagger } from '../design/motion.ts';
import { BAND_COLORS, COLOR_ORDER } from '../design/resistorColors.ts';
import { ThemeToggle } from '../theme/ThemeToggle.tsx';
import { useTheme } from '../theme/useTheme.ts';

const TOKENS = [
  { name: '--ground', use: 'Page' },
  { name: '--surface', use: 'Cards' },
  { name: '--ink', use: 'Text' },
  { name: '--ink-muted', use: 'Secondary text' },
  { name: '--main', use: 'Main color' },
  { name: '--accent', use: 'Copper accent' },
  { name: '--accent-ink', use: 'Copper text' },
  { name: '--danger', use: 'Errors' },
  { name: '--main-tint', use: 'Info' },
  { name: '--accent-tint', use: 'Warning' },
  { name: '--danger-tint', use: 'Error' },
  { name: '--line-strong', use: 'Control outlines' },
] as const;

/** The example of CLAUDE.md: yellow, violet, red, gold = 4.7 kΩ ±5%. */
const EXAMPLE: {
  color: Color;
  role: Role;
  digitIndex?: number;
  probability: number;
}[] = [
  { color: 'yellow', role: 'digit', digitIndex: 1, probability: 0.97 },
  { color: 'violet', role: 'digit', digitIndex: 2, probability: 0.93 },
  { color: 'red', role: 'multiplier', probability: 0.95 },
  { color: 'gold', role: 'tolerance', probability: 0.98 },
];

const STATE_WORDS: Record<ViewfinderState, string> = {
  idle: 'Ready',
  searching: 'Looking for a resistor…',
  locked: 'Locked: 4.7 kΩ ±5%',
};

/** The design system: every token and component, with a small demo of each. */
export function DesignPage() {
  const { theme, choice } = useTheme();
  const { notify } = useToast();
  const [bands, setBands] = useState<'3' | '4' | '5' | '6'>('4');
  const [finder, setFinder] = useState<ViewfinderState>('searching');
  const [replay, setReplay] = useState(0);
  const [showBanner, setShowBanner] = useState(true);

  return (
    <>
      <title>Design system · OhmSight</title>
      <header className="max-w-3xl">
        <p className="enter label-mono text-accent-ink">Design system</p>
        <h1
          className="mt-3 enter text-4xl leading-[1.05] font-black tracking-tighter sm:text-6xl"
          style={stagger(1)}
        >
          The bench, the copper and the readout.
        </h1>
        <p className="mt-5 enter text-lg text-ink-muted" style={stagger(2)}>
          The tokens and components the app is built from. Everything here
          follows the theme: now{' '}
          <span className="font-mono text-ink">{theme}</span>
          {choice === 'system' && ' (the system’s)'}.
        </p>
      </header>

      <div className="mt-12 grid gap-6 lg:grid-cols-2">
        <Card
          eyebrow="Tokens"
          title="Color"
          headingLevel={2}
          description="The intro video’s four colors per theme, and tints mixed from them. Text pairs keep 4.5:1, controls 3:1: see reports/web_contrast.md."
          className="enter lg:col-span-2"
          style={stagger(3)}
        >
          <ul className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            {TOKENS.map((token) => (
              <li key={token.name} className="min-w-0">
                <span
                  aria-hidden="true"
                  className="block h-14 rounded-lg border border-line"
                  style={{ background: `var(${token.name})` }}
                />
                <p className="mt-2 truncate font-mono text-xs text-ink">
                  {token.name}
                </p>
                <p className="text-xs text-ink-muted">{token.use}</p>
              </li>
            ))}
          </ul>
        </Card>

        <Card
          eyebrow="Type"
          title="Inter and DM Mono"
          headingLevel={2}
          className="enter"
          style={stagger(4)}
        >
          <p className="text-3xl font-black tracking-tighter sm:text-4xl">
            Heavy, tight headings
          </p>
          <p className="mt-3 text-ink-muted">
            Body text in Inter at a comfortable size, for reading steps and
            explanations.
          </p>
          <p className="mt-4 label-mono text-accent-ink">Labels in DM Mono</p>
          <p className="mt-2 font-mono text-4xl font-medium tracking-tight">
            4.7 kΩ ±5%
          </p>
        </Card>

        <Card
          eyebrow="Actions"
          title="Buttons"
          headingLevel={2}
          className="enter"
          style={stagger(5)}
        >
          <div className="flex flex-wrap items-center gap-3">
            <Button>Primary</Button>
            <Button variant="accent" icon={<CameraIcon className="size-4" />}>
              Start camera
            </Button>
            <Button variant="secondary">Secondary</Button>
            <Button variant="ghost">Ghost</Button>
          </div>
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <Button size="sm">Small</Button>
            <Button size="lg">Large</Button>
            <Button variant="secondary" disabled>
              Disabled
            </Button>
          </div>
        </Card>

        <Card
          eyebrow="Choices"
          title="Segmented control"
          headingLevel={2}
          className="enter"
          style={stagger(6)}
        >
          <SegmentedControl
            legend="Bands on the resistor"
            options={[
              { value: '3', label: '3' },
              { value: '4', label: '4' },
              { value: '5', label: '5' },
              { value: '6', label: '6' },
            ]}
            value={bands}
            onChange={setBands}
          />
          <p className="mt-3 text-sm text-ink-muted">
            Chosen: <span className="font-mono text-ink">{bands} bands</span>.
            Arrow keys move the choice.
          </p>
          <div className="mt-6">
            <span className="mb-2 block label-mono text-ink-muted">Theme</span>
            <ThemeToggle />
          </div>
        </Card>

        <Card
          eyebrow="Colors"
          title="Band chips"
          headingLevel={2}
          className="enter"
          style={stagger(7)}
        >
          <ul className="flex flex-wrap gap-2">
            {COLOR_ORDER.map((color) => {
              const digit = BAND_COLORS[color].digit;
              return (
                <li key={color}>
                  <Chip
                    color={color}
                    detail={digit === null ? undefined : String(digit)}
                  />
                </li>
              );
            })}
          </ul>
          <p className="mt-4 text-sm text-ink-muted">
            A swatch never stands alone: the color is always named.
          </p>
        </Card>

        <Card
          eyebrow="Signature"
          title="Viewfinder corners"
          headingLevel={2}
          className="enter lg:col-span-2"
          style={stagger(8)}
        >
          <div className="grid items-center gap-6 md:grid-cols-[1fr_auto]">
            <ViewfinderCorners state={finder} className="h-56 sm:h-64">
              <div className="grid h-full place-items-center rounded-xl bench-grid">
                <ResistorDrawing />
              </div>
            </ViewfinderCorners>
            <div>
              <SegmentedControl
                legend="State"
                options={[
                  { value: 'idle', label: 'Idle' },
                  { value: 'searching', label: 'Searching' },
                  { value: 'locked', label: 'Locked' },
                ]}
                value={finder}
                onChange={setFinder}
              />
              <p
                className="mt-3 flex items-center gap-2 text-sm font-semibold"
                aria-live="polite"
              >
                {finder === 'locked' && (
                  <CheckIcon className="size-4 text-main" />
                )}
                {STATE_WORDS[finder]}
              </p>
            </div>
          </div>
        </Card>

        <Card
          eyebrow="Reading"
          title="Decode cards"
          headingLevel={2}
          description="Each band: its swatch, color, what it means and its role."
          actions={
            <Button
              variant="secondary"
              size="sm"
              onClick={() => setReplay((n) => n + 1)}
            >
              Replay entrance
            </Button>
          }
          className="enter lg:col-span-2"
          style={stagger(9)}
        >
          <ol key={replay} className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            {EXAMPLE.map((band, index) => (
              <li key={band.color} className="enter" style={stagger(index)}>
                <DecodeCard band={index + 1} {...band} />
              </li>
            ))}
          </ol>
          <p className="mt-5 font-mono text-sm text-ink-muted">
            <span className="text-ink">47</span> × 100 ={' '}
            <span className="text-ink">4.7 kΩ</span>, tolerance{' '}
            <span className="text-ink">±5%</span>
          </p>
        </Card>

        <Readout
          className="enter"
          style={stagger(10)}
          value="4.7 kΩ"
          tolerance="±5%"
          confidence={0.92}
          caption="Yellow, violet, red, gold"
        />
        <Readout
          className="enter"
          style={stagger(11)}
          label="Best guess"
          value="10 kΩ"
          tolerance="±5%"
          confidence={0.41}
          unsure
          caption="Brown, black, orange, gold"
        />

        <Card
          eyebrow="Messages"
          title="Banners"
          headingLevel={2}
          className="enter"
          style={stagger(12)}
        >
          <div className="space-y-3">
            <Banner title="Hold the resistor level.">
              The bands read best side on.
            </Banner>
            <Banner tone="warning" title="Low light.">
              Colors may be misread: add light or move closer.
            </Banner>
            {showBanner && (
              <Banner
                tone="error"
                title="The camera is blocked."
                onDismiss={() => setShowBanner(false)}
              >
                Allow camera access in the browser&rsquo;s settings.
              </Banner>
            )}
          </div>
        </Card>

        <Card
          eyebrow="Messages"
          title="Toasts and loading"
          headingLevel={2}
          className="enter"
          style={stagger(13)}
        >
          <div className="flex flex-wrap gap-2">
            <Button
              variant="secondary"
              size="sm"
              onClick={() =>
                notify({
                  title: 'Saved to history.',
                  message: 'On this device only.',
                })
              }
            >
              Info toast
            </Button>
            <Button
              variant="secondary"
              size="sm"
              onClick={() =>
                notify({
                  tone: 'warning',
                  title: 'Unsure reading.',
                  message: 'Check the bands.',
                })
              }
            >
              Warning toast
            </Button>
            <Button
              variant="secondary"
              size="sm"
              onClick={() =>
                notify({
                  tone: 'error',
                  title: 'The service cannot be reached.',
                })
              }
            >
              Error toast
            </Button>
          </div>
          <div role="status" className="mt-6 rounded-xl border border-line p-4">
            <span className="sr-only">Loading</span>
            <div className="flex items-center gap-3">
              <Skeleton shape="circle" className="size-10" />
              <div className="flex-1 space-y-2">
                <Skeleton className="w-2/5" />
                <Skeleton className="w-3/5" />
              </div>
            </div>
            <Skeleton shape="block" className="mt-4 h-20" />
          </div>
        </Card>

        <Card
          eyebrow="Motion and access"
          title="Rules every component keeps"
          headingLevel={2}
          className="enter lg:col-span-2"
          style={stagger(14)}
        >
          <ul className="grid gap-x-8 gap-y-3 text-sm sm:grid-cols-2">
            <li>
              Entrances ease out over 200 to 400 ms, a step of 60 ms apart.
            </li>
            <li>
              With reduced motion, nothing moves: entrances end at once and
              loops stop.
            </li>
            <li>
              Nothing flashes: the slowest loop, the viewfinder, breathes once
              every 2.4 s.
            </li>
            <li>
              Every control shows a 2 px focus ring; a skip link leads to the
              content.
            </li>
            <li>
              Text keeps 4.5:1 contrast and controls 3:1, in both themes,
              checked by the tests.
            </li>
            <li>
              State is never color alone: words, icons and shapes carry it too.
            </li>
          </ul>
        </Card>
      </div>
    </>
  );
}

/** A level resistor on the bench: yellow, violet, red, gold. */
function ResistorDrawing() {
  const bands = [
    { x: 92, color: BAND_COLORS.yellow.swatch },
    { x: 116, color: BAND_COLORS.violet.swatch },
    { x: 140, color: BAND_COLORS.red.swatch },
    { x: 184, color: '#c39a36' },
  ];
  return (
    <svg
      viewBox="0 0 300 80"
      className="w-64 max-w-full sm:w-80"
      aria-hidden="true"
    >
      <path
        d="M8 40h64M228 40h64"
        stroke="#9aa3ad"
        strokeWidth="4"
        strokeLinecap="round"
      />
      <rect x="66" y="18" width="168" height="44" rx="20" fill="#dcc79c" />
      {bands.map((band) => (
        <rect
          key={band.x}
          x={band.x}
          y="18"
          width="14"
          height="44"
          fill={band.color}
        />
      ))}
      <rect
        x="66"
        y="18"
        width="168"
        height="44"
        rx="20"
        fill="none"
        stroke="#14202e"
        strokeOpacity=".15"
      />
    </svg>
  );
}

import { Banner } from '../components/Banner.tsx';
import { CameraIcon } from '../components/icons.tsx';
import { ViewfinderCorners } from '../components/ViewfinderCorners.tsx';
import { stagger } from '../design/motion.ts';

/** The home page. Scanning comes in a later step; for now it shows where it will be. */
export function ScanPage() {
  return (
    <>
      <title>Scan · OhmSight</title>
      <div className="grid items-center gap-12 lg:grid-cols-[1.1fr_1fr]">
        <div>
          <p className="enter label-mono text-accent-ink">Scan</p>
          <h1
            className="mt-3 enter text-4xl leading-[1.05] font-black tracking-tighter sm:text-6xl"
            style={stagger(1)}
          >
            Point the camera at a resistor.
          </h1>
          <p
            className="mt-5 max-w-prose enter text-lg text-ink-muted"
            style={stagger(2)}
          >
            OhmSight finds the resistor, reads its color bands and tells you its
            value: yellow, violet, red, gold is{' '}
            <span className="font-mono text-ink">4.7&nbsp;kΩ ±5%</span>.
          </p>
          <Banner
            className="mt-8 enter"
            style={stagger(3)}
            title="The camera comes in a later step."
          >
            This page shows where scanning will be.
          </Banner>
        </div>
        <ViewfinderCorners
          state="searching"
          className="aspect-[4/3] enter"
          size={36}
        >
          <div className="grid h-full place-items-center rounded-2xl border border-line bg-surface/70 p-8 text-center">
            <div>
              <CameraIcon className="mx-auto size-8 text-ink-muted" />
              <p className="mt-3 label-mono text-ink-muted">Camera preview</p>
            </div>
          </div>
        </ViewfinderCorners>
      </div>
    </>
  );
}

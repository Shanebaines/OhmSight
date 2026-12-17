import { PlaceholderPage } from './PlaceholderPage.tsx';

export function HowItWorksPage() {
  return (
    <PlaceholderPage
      eyebrow="How it works"
      title="From photo to value, step by step."
    >
      <p>
        A detector finds the resistor, a band localizer finds its color bands, a
        classifier names each color, and a decoder turns the colors into a
        value, with its tolerance and how sure it is.
      </p>
    </PlaceholderPage>
  );
}

export function ModelPage() {
  return (
    <PlaceholderPage eyebrow="Model" title="The models, and how well they do.">
      <p>
        The models served and the metrics measured on the frozen test set will
        be shown here, from the service&rsquo;s model information.
      </p>
    </PlaceholderPage>
  );
}

export function HistoryPage() {
  return (
    <PlaceholderPage eyebrow="History" title="Your recent readings.">
      <p>
        Readings will be kept on this device only, never sent anywhere, and you
        will be able to clear them.
      </p>
    </PlaceholderPage>
  );
}

export function NotFoundPage() {
  return (
    <>
      <title>Not found · OhmSight</title>
      <div className="max-w-3xl enter">
        <p className="label-mono text-accent-ink">404</p>
        <h1 className="mt-3 text-4xl font-black tracking-tighter sm:text-5xl">
          There is no page here.
        </h1>
        <p className="mt-4 text-lg text-ink-muted">
          Check the address, or pick a page from the menu above.
        </p>
      </div>
    </>
  );
}

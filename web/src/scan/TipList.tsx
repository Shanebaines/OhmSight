import { cx } from '../lib/cx.ts';

/** A short list of tips, as bullet points. */
export function TipList({
  tips,
  className,
}: {
  tips: readonly string[];
  className?: string;
}) {
  return (
    <ul className={cx('list-disc space-y-1 pl-5', className)}>
      {tips.map((tip) => (
        <li key={tip}>{tip}</li>
      ))}
    </ul>
  );
}

import { useEffect, useState } from 'react';

import { Button } from '../components/Button.tsx';
import { CheckIcon, CopyIcon } from '../components/icons.tsx';
import { useToast } from '../components/useToast.ts';

/** Copy a value to the clipboard; says so in a toast, and on the button for 2 s. */
export function CopyButton({ text }: { text: string }) {
  const toast = useToast();
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    if (!copied) return undefined;
    const timer = window.setTimeout(() => setCopied(false), 2000);
    return () => window.clearTimeout(timer);
  }, [copied]);

  async function copy() {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      toast.notify({ title: 'Copied', message: text, duration: 3000 });
    } catch {
      toast.notify({
        tone: 'error',
        title: 'The value was not copied',
        message:
          'The browser did not allow the clipboard. Select the value and copy it instead.',
      });
    }
  }

  return (
    <Button
      variant="secondary"
      size="sm"
      icon={
        copied ? (
          <CheckIcon className="size-4" />
        ) : (
          <CopyIcon className="size-4" />
        )
      }
      onClick={() => void copy()}
    >
      {copied ? 'Copied' : 'Copy value'}
    </Button>
  );
}

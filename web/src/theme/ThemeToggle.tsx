import { MonitorIcon, MoonIcon, SunIcon } from '../components/icons.tsx';
import {
  SegmentedControl,
  type SegmentOption,
} from '../components/SegmentedControl.tsx';
import type { ThemeChoice } from './theme.ts';
import { useTheme } from './useTheme.ts';

const OPTIONS: readonly SegmentOption<ThemeChoice>[] = [
  { value: 'light', label: 'Light', icon: <SunIcon className="size-4" /> },
  { value: 'dark', label: 'Dark', icon: <MoonIcon className="size-4" /> },
  {
    value: 'system',
    label: 'System',
    icon: <MonitorIcon className="size-4" />,
  },
];

/** Light, dark or the system's theme; remembered on this device. */
export function ThemeToggle({ className }: { className?: string }) {
  const { choice, setChoice } = useTheme();
  return (
    <SegmentedControl
      legend="Theme"
      hideLegend
      options={OPTIONS}
      value={choice}
      onChange={setChoice}
      labelClassName="max-md:sr-only"
      className={className}
    />
  );
}

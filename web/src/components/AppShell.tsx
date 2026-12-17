import { useEffect, useRef } from 'react';
import {
  Link,
  NavLink,
  Outlet,
  ScrollRestoration,
  useLocation,
} from 'react-router';

import { cx } from '../lib/cx.ts';
import { ThemeToggle } from '../theme/ThemeToggle.tsx';
import { Logo } from './Logo.tsx';

const NAV_ITEMS = [
  { to: '/', label: 'Scan' },
  { to: '/how-it-works', label: 'How it works' },
  { to: '/model', label: 'Model' },
  { to: '/history', label: 'History' },
] as const;

/**
 * The frame of every page: a skip link, the header (wordmark, main nav,
 * theme toggle), the page in <main>, and the footer, on the bench mat.
 * After a navigation, focus moves to <main>, so keyboard and screen reader
 * users start at the new page's content.
 */
export function AppShell() {
  const main = useRef<HTMLElement>(null);
  const { pathname } = useLocation();
  const firstPath = useRef(pathname);

  useEffect(() => {
    if (pathname !== firstPath.current) {
      firstPath.current = '';
      main.current?.focus({ preventScroll: true });
    }
  }, [pathname]);

  return (
    <div className="flex min-h-dvh flex-col bench-grid">
      <a
        href="#main"
        className="sr-only rounded-lg bg-main px-4 py-2 font-semibold text-on-main focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50"
      >
        Skip to content
      </a>
      <header className="sticky top-0 z-40 border-b border-line bg-ground/85 backdrop-blur-md">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-1 px-4 py-3 sm:px-6">
          <Link to="/" className="rounded-md" aria-label="OhmSight, home">
            <Logo />
          </Link>
          <nav
            aria-label="Main"
            className="order-last -mx-2 w-full md:order-none md:mx-0 md:w-auto md:flex-1"
          >
            <ul className="flex gap-1 overflow-x-auto">
              {NAV_ITEMS.map((item) => (
                <li key={item.to}>
                  <NavLink
                    to={item.to}
                    end={item.to === '/'}
                    className={({ isActive }) =>
                      cx(
                        'relative block rounded-lg px-3 py-2 text-sm font-semibold whitespace-nowrap',
                        'transition-colors duration-200',
                        isActive
                          ? 'text-main'
                          : 'text-ink-muted hover:text-ink',
                      )
                    }
                  >
                    {({ isActive }) => (
                      <>
                        {item.label}
                        {/* The current page is underlined, not only colored. */}
                        {isActive && (
                          <span
                            aria-hidden="true"
                            className="absolute inset-x-3 bottom-0.5 h-0.5 rounded-full bg-accent"
                          />
                        )}
                      </>
                    )}
                  </NavLink>
                </li>
              ))}
            </ul>
          </nav>
          <ThemeToggle className="ml-auto md:ml-0" />
        </div>
      </header>
      <main
        id="main"
        ref={main}
        tabIndex={-1}
        className="mx-auto w-full max-w-6xl flex-1 px-4 py-10 outline-none sm:px-6 sm:py-14"
      >
        <Outlet />
      </main>
      <footer className="border-t border-line">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-6 text-sm text-ink-muted sm:px-6">
          <p>OhmSight reads a resistor&rsquo;s color bands.</p>
          <Link
            to="/design"
            className="font-semibold text-main underline-offset-4 hover:underline"
          >
            Design system
          </Link>
        </div>
      </footer>
      <ScrollRestoration />
    </div>
  );
}

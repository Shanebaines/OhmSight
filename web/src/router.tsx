import { createBrowserRouter, type RouteObject } from 'react-router';

import { AppShell } from './components/AppShell.tsx';
import { DesignPage } from './pages/DesignPage.tsx';
import {
  HistoryPage,
  HowItWorksPage,
  ModelPage,
  NotFoundPage,
} from './pages/placeholders.tsx';
import { ScanPage } from './pages/ScanPage.tsx';

export const routes: RouteObject[] = [
  {
    path: '/',
    element: <AppShell />,
    children: [
      { index: true, element: <ScanPage /> },
      { path: 'how-it-works', element: <HowItWorksPage /> },
      { path: 'model', element: <ModelPage /> },
      { path: 'history', element: <HistoryPage /> },
      { path: 'design', element: <DesignPage /> },
      { path: '*', element: <NotFoundPage /> },
    ],
  },
];

export const router = createBrowserRouter(routes);

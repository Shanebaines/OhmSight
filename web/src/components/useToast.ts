import { useContext } from 'react';

import { ToastContext, type ToastApi } from './toastContext.ts';

/** Show short messages that go by themselves; needs a ToastProvider above. */
export function useToast(): ToastApi {
  const api = useContext(ToastContext);
  if (api === null) throw new Error('useToast needs a ToastProvider above it');
  return api;
}

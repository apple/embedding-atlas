// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { flushSync, mount, unmount, untrack, type Component } from "svelte";
import { createSubscriber } from "svelte/reactivity";

// NOTE: this module is shared as *source* (the "./svelte" export in package.json, not part of the tsc
// build), so each package compiles it against its own Svelte runtime. It must use the same runtime as the
// components it mounts, so it must not be marked as external when building a package.

export interface MountedComponent<Props> {
  /** Update some of the props. Props that aren't listed keep their current values. */
  update(props: Partial<Props>): void;
  destroy(): void;
}

class Signal<T> {
  value: T = $state.raw() as T;
  constructor(value: T) {
    this.value = value;
  }
}

/**
 * Mount a Svelte component with props that can be updated imperatively from outside Svelte.
 *
 * Each prop is backed by its own `$state.raw` signal, so:
 * - values are passed through as-is (no deep `$state` proxy, so the component sees the exact objects
 *   it was given, and large arrays / objects aren't wrapped);
 * - updating a prop only re-runs the code that reads that prop, and setting a prop to the value it
 *   already has (`===`) does nothing.
 *
 * The initial render is flushed synchronously; later updates are applied with Svelte's normal batching.
 */
export function mountComponent<Props extends Record<string, any>>(
  component: Component<Props>,
  target: Element | ShadowRoot,
  props: Props,
): MountedComponent<Props> {
  let signals = new Map<string | symbol, Signal<any>>();
  // Bumped when a prop is added, for the reads of the list of props (ownKeys).
  let keysVersion = new Signal(0);
  // The readers of each prop that isn't given (yet): notified when that prop is added, so they re-run and
  // pick up its signal, and adding a prop doesn't re-run the readers of other missing props. (A `$state`
  // signal created lazily on read wouldn't work: Svelte doesn't track a `$state` signal in the reaction that
  // created it. createSubscriber's version signal is tracked.)
  let waiting = new Map<string | symbol, { subscribe: () => void; notify: () => void }>();

  for (let key of Object.keys(props)) {
    signals.set(key, new Signal(props[key]));
  }

  let read = (key: string | symbol): Signal<any> | undefined => {
    let signal = signals.get(key);
    if (signal == null) {
      let entry = waiting.get(key);
      if (entry == null) {
        let notify = () => {};
        let subscribe = createSubscriber((update) => {
          notify = update;
          return () => {
            notify = () => {};
          };
        });
        entry = { subscribe, notify: () => notify() };
        waiting.set(key, entry);
      }
      entry.subscribe();
    }
    return signal;
  };

  let proxy = new Proxy({} as Props, {
    get: (_, key) => read(key)?.value,
    has: (_, key) => {
      let signal = read(key);
      signal?.value;
      return signal != null;
    },
    ownKeys: () => {
      keysVersion.value;
      return [...signals.keys()];
    },
    getOwnPropertyDescriptor: (_, key) => {
      let signal = read(key);
      return signal != null ? { enumerable: true, configurable: true, value: signal.value } : undefined;
    },
  });

  // No intro transitions on mount (like svelte/legacy's createClassComponent).
  let instance = mount(component, { target: target, props: proxy, intro: false });
  flushSync();

  return {
    update: (updates) => {
      let added = false;
      for (let key of Object.keys(updates)) {
        let value = (updates as any)[key];
        let signal = signals.get(key);
        if (signal != null) {
          signal.value = value;
        } else {
          signals.set(key, new Signal(value));
          waiting.get(key)?.notify();
          waiting.delete(key);
          added = true;
        }
      }
      if (added) {
        // Read untracked: when called in an effect (e.g., a wrapper component's), the effect must not depend on
        // keysVersion, or it would re-run after its own write. (Only the read: untracking the writes would also
        // skip Svelte's check for writes in a derived.)
        keysVersion.value = untrack(() => keysVersion.value) + 1;
      }
    },
    destroy: () => {
      unmount(instance);
    },
  };
}

// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { mountComponent, type MountedComponent } from "@embedding-atlas/utils/svelte";
import type { Component } from "svelte";

export function createCustomComponentClass<Props extends Record<string, any>>(Component: Component<Props>): any {
  return class {
    private component: MountedComponent<Props>;

    constructor(target: HTMLDivElement, props: Props) {
      this.component = mountComponent(Component, target, props);
    }

    update(props: Partial<Props>) {
      this.component.update(props);
    }

    destroy() {
      this.component.destroy();
    }
  };
}

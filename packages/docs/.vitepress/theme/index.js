// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import DefaultTheme from "vitepress/theme";
import { defineAsyncComponent } from "vue";
import "./custom.css";

import ExampleItem from "./ExampleItem.vue";

export default {
  extends: DefaultTheme,
  enhanceApp(ctx) {
    ctx.app.component("ExampleItem", ExampleItem);
    // Loaded on demand, so the demo and its dataset generators stay out of the other pages.
    ctx.app.component(
      "UmapDemo",
      defineAsyncComponent(() => import("./UmapDemo.vue")),
    );
  },
};

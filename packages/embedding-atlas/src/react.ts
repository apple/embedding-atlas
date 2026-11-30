// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import { createElement, useEffect, useRef } from "react";

import {
  EmbeddingView as EmbeddingViewComponent,
  EmbeddingViewMosaic as EmbeddingViewMosaicComponent,
  type EmbeddingViewMosaicProps,
  type EmbeddingViewProps,
} from "./component.js";
import { EmbeddingAtlas as EmbeddingAtlasComponent, type EmbeddingAtlasProps } from "./viewer.js";

function makeReactWrapper<Props extends {}>(
  ComponentClass: any,
  tag: string = "div",
  style: any = { display: "flex" },
): (props: Props) => any {
  return (props) => {
    const container = useRef<any>(null);
    const component = useRef<any>(null);
    // The keys of the props from the last update. A prop that is no longer given is reset to undefined
    // (so it falls back to its default), instead of keeping its last value.
    const lastKeys = useRef<string[]>([]);
    useEffect(() => {
      let c = new ComponentClass(container.current!, props);
      component.current = c;
      lastKeys.current = Object.keys(props);
      return () => {
        c.destroy();
        component.current = null;
      };
    }, []);
    useEffect(() => {
      let updates: Record<string, any> = { ...props };
      for (let key of lastKeys.current) {
        if (!(key in updates)) {
          updates[key] = undefined;
        }
      }
      lastKeys.current = Object.keys(props);
      component.current?.update(updates);
    }, [props]);
    return createElement(tag, { ref: container, style: style });
  };
}

// Create wrappers
const EmbeddingAtlas = makeReactWrapper<EmbeddingAtlasProps>(EmbeddingAtlasComponent, "div", {
  display: "flex",
  width: "100%",
  height: "100%",
});

const EmbeddingView = makeReactWrapper<EmbeddingViewProps>(EmbeddingViewComponent);
const EmbeddingViewMosaic = makeReactWrapper<EmbeddingViewMosaicProps>(EmbeddingViewMosaicComponent);

export * from "./index.js";
export { EmbeddingAtlas, EmbeddingView, EmbeddingViewMosaic };

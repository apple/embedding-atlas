<!-- Copyright (c) 2025 Apple Inc. Licensed under MIT License. -->
<script lang="ts">
  import { MosaicClient, type Selection } from "@uwdata/mosaic-core";
  import * as SQL from "@uwdata/mosaic-sql";

  import type { ChartViewProps } from "../chart.js";

  interface Item {
    label: string;
    color: string;
    count: number;
    predicate: any;
  }

  interface Props {
    items: Item[];
  }

  interface State {
    selection?: string[];
  }

  let {
    filter,
    spec,
    state: chartState,
    onStateChange,
  }: Omit<ChartViewProps<Props, State>, "width" | "height"> & { filter: Selection } = $props();

  let selectedItems = $derived.by(() => {
    let set = new Set(chartState.selection ?? []);
    return new Set(spec.items.filter((x) => set.has(x.label)));
  });

  class Client extends MosaicClient {
    reset() {
      onStateChange((draft) => {
        delete draft.selection;
      });
    }
  }

  const client = new Client();

  function onClickItem(item: Item, event: MouseEvent) {
    let newSelection = new Set(chartState.selection ?? []);
    if (event.shiftKey || event.metaKey) {
      if (newSelection.has(item.label)) {
        newSelection.delete(item.label);
      } else {
        newSelection.add(item.label);
      }
      onStateChange((draft) => {
        draft.selection = Array.from(newSelection);
      });
    } else {
      if (newSelection.has(item.label) && newSelection.size == 1) {
        onStateChange((draft) => {
          delete draft.selection;
        });
      } else {
        onStateChange((draft) => {
          draft.selection = [item.label];
        });
      }
    }
  }

  $effect.pre(() => {
    let f = filter;

    $effect.pre(() => {
      let set = new Set(chartState.selection ?? []);
      let items = spec.items.filter((x) => set.has(x.label));

      let predicate = items.length != 0 ? SQL.or(items.map((x) => x.predicate)) : null;
      let clause = {
        source: client,
        clients: new Set([client]),
        fields: [],
        value: items.length == 0 ? null : items,
        predicate: predicate,
      };
      f.update(clause);
    });

    return () => {
      f.update({ source: client, clients: new Set([client]), fields: [], value: null, predicate: null });
    };
  });
</script>

<table>
  <tbody>
    {#each spec.items as item}
      {@const selected = selectedItems.has(item) || selectedItems.size == 0}
      <tr
        class="hover:bg-slate-200 dark:hover:bg-slate-700 select-none leading-7"
        class:opacity-20={!selected}
        onclick={(e) => {
          onClickItem(item, e);
        }}
      >
        <td class="first:rounded-tl-md first:rounded-bl-md">
          <div class="block w-4 h-4 mx-2 rounded-full" style:background-color={item.color}></div>
        </td>
        <td>
          <div class="whitespace-nowrap nowrap max-w-72 text-ellipsis overflow-hidden" title={item.label}>
            {item.label}
          </div>
        </td>
        <td class="text-slate-400 px-2 text-xs text-right last:rounded-tr-md last:rounded-br-md" title="Count">
          {item.count.toLocaleString()}
        </td>
      </tr>
    {/each}
  </tbody>
</table>

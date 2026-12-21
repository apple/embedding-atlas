<!-- Copyright (c) 2025 Apple Inc. Licensed under MIT License. -->
<script lang="ts">
  import type { UMAPOptions } from "@embedding-atlas/umap-wasm";
  import { untrack } from "svelte";
  import { get } from "svelte/store";

  import ModelNameInput from "../../views/ModelNameInput.svelte";
  import ProviderConfigForm from "../../views/ProviderConfigForm.svelte";
  import Button from "../../widgets/Button.svelte";
  import CheckBox from "../../widgets/CheckBox.svelte";
  import DisclosureButton from "../../widgets/DisclosureButton.svelte";
  import Input from "../../widgets/Input.svelte";
  import NumberInput from "../../widgets/NumberInput.svelte";
  import SegmentedControl from "../../widgets/SegmentedControl.svelte";
  import Select from "../../widgets/Select.svelte";

  import { EMBEDDING_ATLAS_VERSION } from "../../constants.js";
  import { defaultModels } from "../../inference/model_config_store.js";
  import { inferProvider } from "../../inference/resolve.js";
  import { jsTypeFromDBType } from "../../utils/database.js";
  import { embeddingInputKind } from "../../utils/db_types.js";
  import type { BlockKind } from "../block_scaling.js";
  import { DEFAULT_UMAP_OPTIMIZER, type UMAPOptimizer } from "../umap_optimizer.js";

  // Fallbacks when the user clears the model field on confirm.
  const DEFAULT_TEXT_MODEL = "Xenova/all-MiniLM-L6-v2";
  const DEFAULT_IMAGE_MODEL = "Xenova/dinov2-small";

  export interface Settings {
    version: string;
    text?: string;
    embedding?:
      | {
          precomputed: { x: string; y: string; neighbors?: string };
        }
      | {
          compute:
            | {
                column: string;
                type: "text" | "image";
                model: string;
                umapOptions?: UMAPOptions;
              }
            | {
                columns: { name: string; kind: BlockKind }[];
                type: "vector";
                umapOptions?: UMAPOptions;
              };
        };
  }

  interface Props {
    columns: { column_name: string; column_type: string }[];
    detectContentType: (column: string) => Promise<"text" | "image">;
    onConfirm: (value: Settings) => void;
  }

  let { columns, detectContentType, onConfirm }: Props = $props();

  let embeddingMode = $state<"precomputed" | "from-content" | "from-embedding" | "none">("precomputed");

  let textColumn: string | undefined = $state(undefined);

  let embeddingXColumn: string | undefined = $state(undefined);
  let embeddingYColumn: string | undefined = $state(undefined);
  let embeddingNeighborsColumn: string | undefined = $state(undefined);
  let embeddingContentColumn: string | undefined = $state(undefined);
  let embeddingContentType = $state<"text" | "image">("text");
  let embeddingVectorColumns: string[] = $state([]);
  let vectorColumnFilter = $state("");

  // Per-file model picks. Initialised once from the global default; edits stay local —
  // we don't want a per-file pick to silently overwrite the user's saved default.
  let embeddingTextModel: string = $state(get(defaultModels).embedding);
  let embeddingImageModel: string = $state(DEFAULT_IMAGE_MODEL);

  let umapMinDist = $state(0.1);
  let umapNNeighbors = $state(15);
  let umapRepulsionStrength = $state(1);
  let umapGpu = $state(true);
  let umapOptimizer: UMAPOptimizer = $state(DEFAULT_UMAP_OPTIMIZER);

  let umapOptions = $derived<UMAPOptions>({
    minDist: umapMinDist,
    nNeighbors: umapNNeighbors,
    repulsionStrength: umapRepulsionStrength,
    gpu: umapGpu,
    optimizer: umapOptimizer,
  });

  let numericalColumns = $derived(columns.filter((x) => jsTypeFromDBType(x.column_type) == "number"));
  let stringColumns = $derived(columns.filter((x) => jsTypeFromDBType(x.column_type) == "string"));
  let vectorColumns = $derived(columns.filter((x) => embeddingInputKind(x.column_type) != null));
  let filteredVectorColumns = $derived(
    vectorColumns.filter((x) => x.column_name.toLowerCase().includes(vectorColumnFilter.trim().toLowerCase())),
  );
  let contentColumns = $derived(columns.filter((x) => embeddingInputKind(x.column_type) == null));

  // Provider that the currently selected embedding model routes to, so we can surface
  // the relevant connection settings (e.g. OpenAI endpoint / API key) inline.
  let activeModel = $derived(embeddingContentType === "image" ? embeddingImageModel : embeddingTextModel);
  let activeProvider = $derived(activeModel.trim() === "" ? null : inferProvider(activeModel.trim()));

  function setContentColumn(column: string | undefined) {
    embeddingContentColumn = column;
    if (column != undefined) {
      detectContentType(column).then((type) => {
        if (embeddingContentColumn == column) {
          embeddingContentType = type;
        }
      });
    }
  }

  $effect.pre(() => {
    let c = textColumn;
    if (untrack(() => embeddingContentColumn == undefined)) {
      setContentColumn(c);
    }
  });

  function confirm() {
    let value: Settings = { version: EMBEDDING_ATLAS_VERSION, text: textColumn };
    if (embeddingMode == "precomputed" && embeddingXColumn != undefined && embeddingYColumn != undefined) {
      value.embedding = {
        precomputed: {
          x: embeddingXColumn,
          y: embeddingYColumn,
          neighbors: embeddingNeighborsColumn != undefined ? embeddingNeighborsColumn : undefined,
        },
      };
    }
    if (embeddingMode == "from-content" && embeddingContentColumn != undefined) {
      let type = embeddingContentType;
      let model = activeModel.trim() || (type == "text" ? DEFAULT_TEXT_MODEL : DEFAULT_IMAGE_MODEL);
      value.embedding = { compute: { column: embeddingContentColumn, type, model, umapOptions } };
    }
    if (embeddingMode == "from-embedding" && embeddingVectorColumns.length > 0) {
      let kinds = new Map(vectorColumns.map((x) => [x.column_name, embeddingInputKind(x.column_type)!]));
      let selected = embeddingVectorColumns.map((name) => ({ name, kind: kinds.get(name)! }));
      value.embedding = { compute: { columns: selected, type: "vector", umapOptions } };
    }
    onConfirm?.(value);
  }
</script>

<div
  class="flex flex-col p-4 w-[40rem] border rounded-md bg-slate-50 border-slate-300 dark:bg-slate-900 dark:border-slate-700"
>
  <div class="flex flex-col gap-2 pb-4">
    <!-- Text column -->
    <h2 class="text-slate-500 dark:text-slate-500">Search and Tooltip (optional)</h2>
    <p class="text-sm text-slate-400 dark:text-slate-600">
      The selected column, if any, will be used for full-text search and tooltips. Choose a column with freeform text,
      such as a description, chat messages, or a summary.
    </p>
    <div class="w-full flex flex-row items-center">
      <div class="w-[6rem] dark:text-slate-400">Text</div>
      <Select
        class="flex-1 min-w-0"
        value={textColumn}
        onChange={(v) => (textColumn = v)}
        options={[
          { value: undefined, label: "(none)" },
          ...stringColumns.map((x) => ({ value: x.column_name, label: `${x.column_name} (${x.column_type})` })),
        ]}
      />
    </div>
    <div class="my-2"></div>
    <!-- Embedding Config -->
    <h2 class="text-slate-500 dark:text-slate-500">Embedding View (optional)</h2>
    <p class="text-sm text-slate-400 dark:text-slate-600">
      To enable the embedding view, pick (a) a pair of pre-computed X and Y columns; (b) a text or image column to embed
      in the browser; or (c) one or more embedding or numeric columns to project. Several columns are scaled so that
      each has an equal share of the distances. For large data, it's recommended to pre-compute the embedding and its 2D
      projection.
    </p>
    <div class="flex items-start">
      <SegmentedControl
        value={embeddingMode}
        onChange={(v) => (embeddingMode = v as any)}
        options={[
          { value: "precomputed", label: "Pre-computed" },
          { value: "from-content", label: "From Text/Image" },
          { value: "from-embedding", label: "From Embedding" },
          { value: "none", label: "None" },
        ]}
      />
    </div>
    {#if embeddingMode == "precomputed"}
      <div class="w-full flex flex-row items-center">
        <div class="w-[6rem] dark:text-slate-400">X</div>
        <Select
          class="flex-1 min-w-0"
          value={embeddingXColumn}
          onChange={(v) => (embeddingXColumn = v)}
          options={[
            { value: undefined, label: "(none)" },
            ...numericalColumns.map((x) => ({ value: x.column_name, label: `${x.column_name} (${x.column_type})` })),
          ]}
        />
      </div>
      <div class="w-full flex flex-row items-center">
        <div class="w-[6rem] dark:text-slate-400">Y</div>
        <Select
          class="flex-1 min-w-0"
          value={embeddingYColumn}
          onChange={(v) => (embeddingYColumn = v)}
          options={[
            { value: undefined, label: "(none)" },
            ...numericalColumns.map((x) => ({ value: x.column_name, label: `${x.column_name} (${x.column_type})` })),
          ]}
        />
      </div>
      <div class="w-full flex flex-row items-center">
        <div class="w-[6rem] dark:text-slate-400">Neighbors</div>
        <Select
          class="flex-1 min-w-0"
          value={embeddingNeighborsColumn}
          onChange={(v) => (embeddingNeighborsColumn = v)}
          options={[
            { value: undefined, label: "(none)" },
            ...columns.map((x) => ({ value: x.column_name, label: `${x.column_name} (${x.column_type})` })),
          ]}
        />
      </div>
      <p class="text-sm text-slate-400 dark:text-slate-600">
        Neighbors column should contain pre-computed nearest neighbors in format: <code>
          {`{ "ids": [n1, n2, ...], "distances": [d1, d2, ...] }`}
        </code>. IDs should be zero-based row indices.
      </p>
    {:else if embeddingMode == "from-content"}
      <div class="w-full flex flex-row items-center">
        <div class="w-[6rem] dark:text-slate-400">Column</div>
        <Select
          class="flex-1 min-w-0"
          value={embeddingContentColumn}
          onChange={setContentColumn}
          options={[
            { value: undefined, label: "(none)" },
            ...contentColumns.map((x) => ({ value: x.column_name, label: `${x.column_name} (${x.column_type})` })),
          ]}
        />
      </div>
      <div class="w-full flex flex-row items-center">
        <div class="w-[6rem] dark:text-slate-400">Type</div>
        <Select
          class="flex-1 min-w-0"
          value={embeddingContentType}
          onChange={(v) => (embeddingContentType = v)}
          options={[
            { value: "text", label: "Text" },
            { value: "image", label: "Image" },
          ]}
        />
      </div>
      <!-- Model -->
      <div class="w-full flex flex-row items-start">
        <div class="w-[6rem] dark:text-slate-400 mt-1">Model</div>
        <div class="flex-1 min-w-0">
          {#if embeddingContentType == "text"}
            <ModelNameInput bind:value={embeddingTextModel} modality="text" />
          {:else}
            <ModelNameInput bind:value={embeddingImageModel} modality="image" />
          {/if}
        </div>
      </div>
      <!-- Provider connection / inference settings for the selected model -->
      {#if activeProvider != null}
        <ProviderConfigForm providerType={activeProvider} />
      {/if}
    {:else if embeddingMode == "from-embedding"}
      <div class="w-full flex flex-row items-start">
        <div class="w-[6rem] dark:text-slate-400 mt-1">Columns</div>
        <div class="flex-1 min-w-0 flex flex-col gap-1">
          {#if vectorColumns.length > 8}
            <div class="flex flex-row items-center gap-2">
              <Input
                type="search"
                className="flex-1 min-w-0"
                placeholder="Filter columns"
                bind:value={vectorColumnFilter}
              />
              <span class="text-sm text-slate-400 dark:text-slate-500 whitespace-nowrap">
                {embeddingVectorColumns.length} of {vectorColumns.length} selected
              </span>
            </div>
          {/if}
          <div class="max-h-48 overflow-y-auto">
            {#each filteredVectorColumns as x (x.column_name)}
              <CheckBox
                label="{x.column_name} ({x.column_type})"
                bind:checked={
                  () => embeddingVectorColumns.includes(x.column_name),
                  (checked) =>
                    (embeddingVectorColumns = checked
                      ? [...embeddingVectorColumns, x.column_name]
                      : embeddingVectorColumns.filter((name) => name != x.column_name))
                }
              />
            {:else}
              <div class="mt-1 text-slate-400 dark:text-slate-500">
                {vectorColumns.length == 0 ? "No numeric or vector columns" : "No matching columns"}
              </div>
            {/each}
          </div>
        </div>
      </div>
    {/if}
    {#if embeddingMode == "from-content" || embeddingMode == "from-embedding"}
      <!-- UMAP settings -->
      <DisclosureButton label="UMAP Settings" class="mt-1">
        <div class="w-full flex flex-row items-center">
          <div class="w-[6rem] dark:text-slate-400">Min Dist</div>
          <NumberInput className="flex-1 min-w-0" bind:value={umapMinDist} min={0} max={1} step={0.01} />
        </div>
        <div class="w-full flex flex-row items-center">
          <div class="w-[6rem] dark:text-slate-400">Neighbors</div>
          <NumberInput className="flex-1 min-w-0" bind:value={umapNNeighbors} min={2} max={200} step={1} />
        </div>
        <div class="w-full flex flex-row items-center">
          <div class="w-[6rem] dark:text-slate-400">Repulsion</div>
          <NumberInput className="flex-1 min-w-0" bind:value={umapRepulsionStrength} min={0.1} max={64} step={0.5} />
        </div>
        <div class="w-full flex flex-row items-center">
          <div class="w-[6rem] dark:text-slate-400">Optimizer</div>
          <Select
            class="flex-1 min-w-0"
            value={umapOptimizer}
            onChange={(v) => (umapOptimizer = v)}
            options={[
              { value: "adam", label: "Adam" },
              { value: "momentum", label: "Momentum" },
              { value: "sgd", label: "SGD" },
            ]}
          />
        </div>
        <div class="w-full flex flex-row items-center">
          <div class="w-[6rem] dark:text-slate-400">GPU</div>
          <CheckBox bind:checked={umapGpu} label="Use WebGPU if available" />
        </div>
      </DisclosureButton>
    {/if}
  </div>
  <div class="w-full flex flex-row items-center mt-4">
    <div class="flex-1"></div>
    <Button
      label="Confirm"
      class="w-40 justify-center"
      onClick={() => {
        confirm();
      }}
    />
  </div>
</div>

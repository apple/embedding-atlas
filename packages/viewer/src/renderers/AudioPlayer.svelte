<!-- Copyright (c) 2025 Apple Inc. Licensed under MIT License. -->
<script lang="ts" module>
  let currentlyPlaying: HTMLAudioElement | null = null;
</script>

<script lang="ts">
  import { interactionHandler, type CursorValue } from "@embedding-atlas/utils";

  import { IconPause, IconPlay } from "../assets/icons.js";
  import {
    audioSeekTarget,
    computeWaveformPeaks,
    contentLengthExceedsLimit,
    formatAudioLabel,
    formatAudioValueText,
    resampleWaveformPeaks,
    shouldBuildWaveform,
    WAVEFORM_BAR_COUNT,
    waveformBarCountForWidth,
  } from "./audio_utils.js";

  interface Props {
    src?: string | null;
  }

  let { src }: Props = $props();

  let audio: HTMLAudioElement | undefined = $state();
  let progressBar: HTMLDivElement | undefined = $state();
  let paused = $state(true);
  let currentTime = $state(0);
  let duration = $state(0);
  let dragging = $state(false);
  let trackWidth = $state(0);
  let playerWidth = $state(0);
  let peaks = $state<number[] | null>(null);

  let hasDuration = $derived(isFinite(duration) && duration > 0);
  let progress = $derived(hasDuration ? (currentTime / duration) * 100 : 0);
  let waveformBars = $derived(
    peaks == null ? null : resampleWaveformPeaks(peaks, waveformBarCountForWidth(trackWidth)),
  );

  function togglePlay() {
    if (!audio) return;
    if (paused || audio.ended) {
      if (audio.ended || (hasDuration && audio.currentTime >= duration)) {
        audio.currentTime = 0;
        currentTime = 0;
      }
      if (currentlyPlaying && currentlyPlaying !== audio) {
        currentlyPlaying.pause();
        currentlyPlaying.currentTime = 0;
      }
      currentlyPlaying = audio;
      audio.play();
    } else {
      audio.pause();
    }
  }

  function seekTo(time: number) {
    if (!audio || !hasDuration) return;
    let target = Math.max(0, Math.min(duration, time));
    audio.currentTime = target;
    currentTime = target;
  }

  function seekFromCursor(cursor: CursorValue) {
    if (!progressBar || !audio || !hasDuration) return;
    let rect = progressBar.getBoundingClientRect();
    if (rect.width <= 0) return;
    let ratio = Math.max(0, Math.min(1, (cursor.clientX - rect.left) / rect.width));
    seekTo(ratio * duration);
  }

  function handleSeekClick(cursor: CursorValue) {
    seekFromCursor(cursor);
    progressBar?.focus();
  }

  function startDrag(e: CursorValue) {
    dragging = true;
    progressBar?.focus();
    seekFromCursor(e);
    return {
      move: (e: CursorValue) => seekFromCursor(e),
      up: () => {
        dragging = false;
      },
    };
  }

  function onKeyDown(e: KeyboardEvent) {
    if (e.key == " " || e.key == "Spacebar") {
      e.preventDefault();
      if (!e.repeat) togglePlay();
      return;
    }
    let target = audioSeekTarget(e.key, currentTime, duration);
    if (target != null) {
      e.preventDefault();
      seekTo(target);
    }
  }

  // Decode the source in the browser to draw a waveform.
  // Long or unreadable sources keep the plain progress bar.
  $effect(() => {
    let source = src;
    let controller = new AbortController();
    let cancelled = false;
    peaks = null;
    if (!source) return;
    (async () => {
      try {
        // For HTTP(S) sources, ask for headers first so a large file can be skipped before
        // its body is downloaded. Servers may reject HEAD or omit Content-Length; in those
        // cases fall through to the GET and check its Content-Length and actual size.
        if (/^https?:\/\//i.test(source)) {
          try {
            let head = await fetch(source, { method: "HEAD", signal: controller.signal });
            if (cancelled) return;
            if (head.ok && contentLengthExceedsLimit(head.headers.get("content-length"))) {
              return;
            }
          } catch (_) {
            if (cancelled) return;
          }
        }
        let response = await fetch(source, { signal: controller.signal });
        if (!response.ok || cancelled) return;
        if (contentLengthExceedsLimit(response.headers.get("content-length"))) {
          try {
            await response.body?.cancel();
          } catch (_) {}
          return;
        }
        let data = await response.arrayBuffer();
        if (cancelled || !shouldBuildWaveform(data.byteLength)) return;
        let context = new OfflineAudioContext(1, 1, 44100);
        let buffer = await context.decodeAudioData(data);
        if (cancelled) return;
        let channels: Float32Array[] = [];
        for (let i = 0; i < buffer.numberOfChannels; i++) {
          channels.push(buffer.getChannelData(i));
        }
        peaks = computeWaveformPeaks(channels, WAVEFORM_BAR_COUNT);
      } catch (_) {
        if (!cancelled) peaks = null;
      }
    })();
    return () => {
      cancelled = true;
      controller.abort();
    };
  });
</script>

<audio
  bind:this={audio}
  src={src}
  bind:paused={paused}
  bind:currentTime={currentTime}
  bind:duration={duration}
  class="hidden"
></audio>

<div
  bind:clientWidth={playerWidth}
  class="flex items-center gap-2 h-10 px-2 rounded-md bg-slate-100 dark:bg-slate-800 select-none min-w-40"
>
  <!-- Play / Pause button -->
  <button
    onclick={togglePlay}
    class="flex-none flex items-center justify-center p-1.5 rounded-full bg-slate-700 dark:bg-slate-200 text-white dark:text-slate-800 hover:bg-slate-600 dark:hover:bg-slate-300 transition-colors"
    aria-label={paused ? "Play" : "Pause"}
  >
    {#if paused}
      <IconPlay class="w-4 h-4" />
    {:else}
      <IconPause class="w-4 h-4" />
    {/if}
  </button>

  <!-- Progress bar / waveform -->
  <!-- svelte-ignore a11y_no_static_element_interactions -->
  <div
    bind:this={progressBar}
    bind:clientWidth={trackWidth}
    class="relative flex-1 min-w-0 h-full flex items-center rounded focus-visible:outline-2 outline-blue-600 -outline-offset-1"
    use:interactionHandler={{ click: handleSeekClick, drag: startDrag }}
    role="slider"
    aria-label="Audio progress"
    aria-valuenow={hasDuration && isFinite(currentTime) ? Math.max(0, Math.min(duration, currentTime)) : 0}
    aria-valuemin={0}
    aria-valuemax={hasDuration ? duration : 0}
    aria-valuetext={formatAudioValueText(currentTime, duration)}
    tabindex={0}
    onkeydown={onKeyDown}
  >
    {#if waveformBars != null}
      <div class="w-full h-6 flex items-center gap-[1px]" data-waveform aria-hidden="true">
        {#each waveformBars as peak, index}
          <div
            class="flex-1 rounded-full {index / waveformBars.length < progress / 100
              ? 'bg-slate-700 dark:bg-slate-200'
              : 'bg-slate-300 dark:bg-slate-600'}"
            style:height="{Math.max(8, Math.round(peak * 100))}%"
            data-waveform-bar
          ></div>
        {/each}
      </div>
    {:else}
      <div class="relative w-full h-1.5 rounded-full bg-slate-300 dark:bg-slate-600">
        <div
          class="absolute inset-y-0 left-0 rounded-full bg-slate-700 dark:bg-slate-200 transition-[width] {dragging
            ? 'duration-0'
            : 'duration-100'}"
          style:width="calc({progress / 100} * (100% - 0.75rem) + 0.375rem)"
        ></div>
        <div
          class="absolute top-1/2 -translate-y-1/2 w-3 h-3 rounded-full bg-slate-700 dark:bg-slate-200 transition-[left] {dragging
            ? 'duration-0'
            : 'duration-100'}"
          style:left="calc({progress / 100} * (100% - 0.75rem))"
        ></div>
      </div>
    {/if}
  </div>

  <!-- Time -->
  <span class="flex-none text-xs text-slate-500 dark:text-slate-400 tabular-nums">
    {formatAudioLabel(currentTime, duration, playerWidth)}
  </span>
</div>

// Copyright (c) 2026 Apple Inc. Licensed under MIT License.

/** Sources larger than this are not decoded for a waveform; the player keeps the plain progress bar. */
export const MAX_WAVEFORM_BYTES = 5 * 1024 * 1024;

/** Maximum number of loudness bars, and the resolution at which waveform peaks are computed. */
export const WAVEFORM_BAR_COUNT = 32;

/** Clips shorter than this show tenths of a second in the time label and value text. */
export const SHORT_CLIP_SECONDS = 10;

/** Players narrower than this show only the current time so the slider keeps usable width. */
export const NARROW_PLAYER_WIDTH = 200;

/** Number of bars used until the track width is measured. */
const DEFAULT_WAVEFORM_BAR_COUNT = 16;

/** Minimum number of bars, even in very narrow columns. */
const MIN_WAVEFORM_BAR_COUNT = 8;

/** Target width of one bar plus its gap, in CSS pixels. */
const TARGET_BAR_WIDTH = 4;

function formatAudioClock(seconds: number): string {
  if (!isFinite(seconds) || seconds < 0) return "0:00";
  let m = Math.floor(seconds / 60);
  let s = Math.floor(seconds % 60);
  return `${m}:${s.toString().padStart(2, "0")}`;
}

function formatAudioTenths(seconds: number): string {
  if (!isFinite(seconds) || seconds < 0) return "0:00.0";
  let tenths = Math.round(seconds * 10);
  let m = Math.floor(tenths / 600);
  let s = (tenths % 600) / 10;
  return `${m}:${s.toFixed(1).padStart(4, "0")}`;
}

/**
 * Format a time for the visible label and screen readers.
 * Clips shorter than 10 s show tenths of a second (e.g. "0:01.2") so short clips
 * stay distinguishable; longer clips use whole seconds as "m:ss".
 */
export function formatAudioTime(seconds: number, duration?: number): string {
  if (duration != null && duration > 0 && duration < SHORT_CLIP_SECONDS) {
    return formatAudioTenths(seconds);
  }
  return formatAudioClock(seconds);
}

/** Value text announced for the seek slider, e.g. "0:01.2 of 0:02.0" or "0:01 of 0:30". */
export function formatAudioValueText(currentTime: number, duration: number): string {
  return `${formatAudioTime(currentTime, duration)} of ${formatAudioTime(duration, duration)}`;
}

/**
 * Format the visible time label. Narrow players show only the current time so
 * tenths of a second for short clips do not squeeze the seek slider; wider
 * players show "current / duration". An unmeasured width keeps the full label.
 */
export function formatAudioLabel(currentTime: number, duration: number, playerWidth: number): string {
  let current = formatAudioTime(currentTime, duration);
  if (playerWidth > 0 && playerWidth < NARROW_PLAYER_WIDTH) {
    return current;
  }
  return `${current} / ${formatAudioTime(duration, duration)}`;
}

/** Target time for a slider key press, or null if the key is not handled. */
export function audioSeekTarget(key: string, currentTime: number, duration: number): number | null {
  if (!isFinite(duration) || duration <= 0) return null;
  let current = isFinite(currentTime) ? Math.max(0, Math.min(duration, currentTime)) : 0;
  let step = Math.min(duration / 10, 5);
  let target: number;
  if (key == "ArrowLeft" || key == "ArrowDown") {
    target = current - step;
  } else if (key == "ArrowRight" || key == "ArrowUp") {
    target = current + step;
  } else if (key == "Home") {
    target = 0;
  } else if (key == "End") {
    target = duration;
  } else {
    return null;
  }
  return Math.max(0, Math.min(duration, target));
}

/** Whether a source of the given size is small enough to decode for a waveform. */
export function shouldBuildWaveform(byteLength: number): boolean {
  return Number.isFinite(byteLength) && byteLength > 0 && byteLength <= MAX_WAVEFORM_BYTES;
}

/** Whether a Content-Length header is present and already above the waveform size limit. */
export function contentLengthExceedsLimit(header: string | null): boolean {
  if (header == null || header.trim() == "") return false;
  let length = Number(header);
  return Number.isFinite(length) && length > MAX_WAVEFORM_BYTES;
}

/**
 * Pick a bar count for the measured track width. Narrow columns get fewer bars
 * instead of overflowing; wide layouts keep the full 32-bar waveform.
 */
export function waveformBarCountForWidth(width: number): number {
  if (!Number.isFinite(width) || width <= 0) return DEFAULT_WAVEFORM_BAR_COUNT;
  return Math.max(MIN_WAVEFORM_BAR_COUNT, Math.min(WAVEFORM_BAR_COUNT, Math.round(width / TARGET_BAR_WIDTH)));
}

/**
 * Reduce computed peaks to the number of bars that fit. Each output bar keeps
 * the loudest peak in its slice; returns a copy unchanged when barCount >= peaks.length.
 */
export function resampleWaveformPeaks(peaks: number[], barCount: number): number[] {
  let count = Number.isFinite(barCount) ? Math.max(0, Math.floor(barCount)) : 0;
  if (count == 0 || peaks.length == 0) return new Array<number>(count).fill(0);
  if (count >= peaks.length) return peaks.slice();
  let result = new Array<number>(count).fill(0);
  for (let bar = 0; bar < count; bar++) {
    let start = Math.floor((bar * peaks.length) / count);
    let end = Math.max(start + 1, Math.floor(((bar + 1) * peaks.length) / count));
    let value = 0;
    for (let i = start; i < end && i < peaks.length; i++) {
      value = Math.max(value, peaks[i]);
    }
    result[bar] = value;
  }
  return result;
}

/**
 * Compute normalized loudness bars (0..1) from decoded audio channel data.
 * Each bar is the RMS amplitude of a slice, normalized to the loudest slice.
 */
export function computeWaveformPeaks(channels: Float32Array[], barCount = WAVEFORM_BAR_COUNT): number[] {
  let count = Number.isFinite(barCount) ? Math.max(0, Math.floor(barCount)) : 0;
  let peaks = new Array<number>(count).fill(0);
  if (channels.length == 0 || count == 0) return peaks;
  let sampleCount = 0;
  for (let channel of channels) {
    sampleCount = Math.max(sampleCount, channel.length);
  }
  if (sampleCount == 0) return peaks;

  let rms = new Array<number>(count).fill(0);
  let maxRms = 0;
  for (let bar = 0; bar < count; bar++) {
    let start = Math.floor((bar * sampleCount) / count);
    let end = Math.floor(((bar + 1) * sampleCount) / count);
    let sampleTotal = (end - start) * channels.length;
    if (sampleTotal <= 0) continue;
    let sumSquares = 0;
    for (let channel of channels) {
      for (let i = start; i < end; i++) {
        let sample = channel[i] ?? 0;
        sumSquares += sample * sample;
      }
    }
    rms[bar] = Math.sqrt(sumSquares / sampleTotal);
    maxRms = Math.max(maxRms, rms[bar]);
  }
  if (!(maxRms > 0)) return peaks;
  return rms.map((value) => Math.min(1, value / maxRms));
}

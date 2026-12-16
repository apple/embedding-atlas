// Copyright (c) 2026 Apple Inc. Licensed under MIT License.

import { describe, expect, it } from "vitest";

import {
  MAX_WAVEFORM_BYTES,
  NARROW_PLAYER_WIDTH,
  SHORT_CLIP_SECONDS,
  WAVEFORM_BAR_COUNT,
  audioSeekTarget,
  computeWaveformPeaks,
  contentLengthExceedsLimit,
  formatAudioLabel,
  formatAudioTime,
  formatAudioValueText,
  resampleWaveformPeaks,
  shouldBuildWaveform,
  waveformBarCountForWidth,
} from "../src/renderers/audio_utils.js";

describe("formatAudioTime", () => {
  it("formats seconds as minutes and zero-padded seconds", () => {
    expect(formatAudioTime(0)).toBe("0:00");
    expect(formatAudioTime(1.9)).toBe("0:01");
    expect(formatAudioTime(59.99)).toBe("0:59");
    expect(formatAudioTime(60)).toBe("1:00");
    expect(formatAudioTime(61.5)).toBe("1:01");
    expect(formatAudioTime(600)).toBe("10:00");
  });

  it("uses tenths of a second for clips shorter than 10 seconds", () => {
    expect(SHORT_CLIP_SECONDS).toBe(10);
    expect(formatAudioTime(0, 2)).toBe("0:00.0");
    expect(formatAudioTime(0.2, 2)).toBe("0:00.2");
    expect(formatAudioTime(1, 2)).toBe("0:01.0");
    expect(formatAudioTime(2, 2)).toBe("0:02.0");
    // Round to the nearest tenth so the first arrow step of a sub-second clip is visible.
    expect(formatAudioTime(0.08, 0.8)).toBe("0:00.1");
    expect(formatAudioTime(0.8, 0.8)).toBe("0:00.8");
    expect(formatAudioTime(9.5, 9.5)).toBe("0:09.5");
  });

  it("keeps whole seconds from 10 seconds on", () => {
    expect(formatAudioTime(9.5, 10)).toBe("0:09");
    expect(formatAudioTime(10, 10)).toBe("0:10");
    expect(formatAudioTime(65, 120)).toBe("1:05");
  });

  it("falls back to 0:00 for invalid input", () => {
    expect(formatAudioTime(NaN)).toBe("0:00");
    expect(formatAudioTime(Infinity)).toBe("0:00");
    expect(formatAudioTime(-1)).toBe("0:00");
    expect(formatAudioTime(NaN, 2)).toBe("0:00.0");
    expect(formatAudioTime(-1, 2)).toBe("0:00.0");
  });
});

describe("formatAudioValueText", () => {
  it("describes the current position and duration", () => {
    expect(formatAudioValueText(1.2, 3)).toBe("0:01.2 of 0:03.0");
    expect(formatAudioValueText(0.2, 2)).toBe("0:00.2 of 0:02.0");
    expect(formatAudioValueText(0.08, 0.8)).toBe("0:00.1 of 0:00.8");
    expect(formatAudioValueText(0.8, 0.8)).toBe("0:00.8 of 0:00.8");
    expect(formatAudioValueText(1.2, 30)).toBe("0:01 of 0:30");
    expect(formatAudioValueText(65, 120)).toBe("1:05 of 2:00");
    expect(formatAudioValueText(0, 0)).toBe("0:00 of 0:00");
  });
});

describe("formatAudioLabel", () => {
  it("shows only the current time in narrow players", () => {
    expect(NARROW_PLAYER_WIDTH).toBe(200);
    expect(formatAudioLabel(0.2, 2, 160)).toBe("0:00.2");
    expect(formatAudioLabel(65, 120, 160)).toBe("1:05");
    expect(formatAudioLabel(0.2, 2, 199)).toBe("0:00.2");
  });

  it("shows the current and total time once the player is wide enough", () => {
    expect(formatAudioLabel(0.2, 2, 200)).toBe("0:00.2 / 0:02.0");
    expect(formatAudioLabel(65, 120, 200)).toBe("1:05 / 2:00");
  });

  it("keeps the full label when the player width is not measured", () => {
    expect(formatAudioLabel(1.2, 3, 0)).toBe("0:01.2 / 0:03.0");
    expect(formatAudioLabel(1.2, 3, NaN)).toBe("0:01.2 / 0:03.0");
    expect(formatAudioLabel(1.2, 3, -1)).toBe("0:01.2 / 0:03.0");
  });
});

describe("audioSeekTarget", () => {
  it("moves by a tenth of the clip, capped at 5 seconds", () => {
    expect(audioSeekTarget("ArrowRight", 0, 30)).toBeCloseTo(3);
    expect(audioSeekTarget("ArrowLeft", 10, 30)).toBeCloseTo(7);
    expect(audioSeekTarget("ArrowRight", 0, 60)).toBeCloseTo(5);
    expect(audioSeekTarget("ArrowDown", 10, 60)).toBeCloseTo(5);
    expect(audioSeekTarget("ArrowUp", 10, 60)).toBeCloseTo(15);
    expect(audioSeekTarget("ArrowRight", 1, 3)).toBeCloseTo(1.3);
  });

  it("jumps to the ends with Home and End", () => {
    expect(audioSeekTarget("Home", 12, 60)).toBe(0);
    expect(audioSeekTarget("End", 12, 60)).toBe(60);
  });

  it("clamps within the clip", () => {
    expect(audioSeekTarget("ArrowLeft", 0, 30)).toBe(0);
    expect(audioSeekTarget("ArrowRight", 29, 30)).toBe(30);
  });

  it("ignores unhandled keys and unknown durations", () => {
    expect(audioSeekTarget("Enter", 5, 30)).toBeNull();
    expect(audioSeekTarget("ArrowRight", 0, 0)).toBeNull();
    expect(audioSeekTarget("ArrowRight", 0, NaN)).toBeNull();
    expect(audioSeekTarget("End", 0, Infinity)).toBeNull();
  });
});

describe("shouldBuildWaveform", () => {
  it("accepts non-empty sources up to the size limit", () => {
    expect(shouldBuildWaveform(1)).toBe(true);
    expect(shouldBuildWaveform(MAX_WAVEFORM_BYTES)).toBe(true);
    expect(shouldBuildWaveform(MAX_WAVEFORM_BYTES + 1)).toBe(false);
    expect(shouldBuildWaveform(0)).toBe(false);
    expect(shouldBuildWaveform(-1)).toBe(false);
    expect(shouldBuildWaveform(NaN)).toBe(false);
  });
});

describe("contentLengthExceedsLimit", () => {
  it("rejects large Content-Length headers and ignores missing or invalid ones", () => {
    expect(contentLengthExceedsLimit(String(MAX_WAVEFORM_BYTES))).toBe(false);
    expect(contentLengthExceedsLimit(String(MAX_WAVEFORM_BYTES + 1))).toBe(true);
    expect(contentLengthExceedsLimit("4096")).toBe(false);
    expect(contentLengthExceedsLimit("0")).toBe(false);
    expect(contentLengthExceedsLimit(null)).toBe(false);
    expect(contentLengthExceedsLimit("")).toBe(false);
    expect(contentLengthExceedsLimit("   ")).toBe(false);
    expect(contentLengthExceedsLimit("not-a-number")).toBe(false);
    expect(contentLengthExceedsLimit("-1")).toBe(false);
  });
});

describe("waveformBarCountForWidth", () => {
  it("adapts the bar count to the track width without going below 8 or above 32", () => {
    expect(waveformBarCountForWidth(0)).toBe(16);
    expect(waveformBarCountForWidth(-10)).toBe(16);
    expect(waveformBarCountForWidth(NaN)).toBe(16);
    expect(waveformBarCountForWidth(20)).toBe(8);
    expect(waveformBarCountForWidth(40)).toBe(10);
    expect(waveformBarCountForWidth(120)).toBe(30);
    expect(waveformBarCountForWidth(128)).toBe(WAVEFORM_BAR_COUNT);
    expect(waveformBarCountForWidth(195)).toBe(WAVEFORM_BAR_COUNT);
    expect(waveformBarCountForWidth(500)).toBe(WAVEFORM_BAR_COUNT);
  });
});

describe("resampleWaveformPeaks", () => {
  it("keeps the loudest peak when downsampling", () => {
    let peaks = [0.1, 0.9, 0.2, 0.8, 0.3, 0.7];
    expect(resampleWaveformPeaks(peaks, 3)).toEqual([0.9, 0.8, 0.7]);
    expect(resampleWaveformPeaks([0, 1, 0.5, 0.25], 2)).toEqual([1, 0.5]);
  });

  it("returns a copy unchanged when no downsampling is needed", () => {
    let peaks = [0.2, 0.8, 0.4];
    let result = resampleWaveformPeaks(peaks, 3);
    expect(result).toEqual(peaks);
    expect(result).not.toBe(peaks);
    expect(resampleWaveformPeaks(peaks, 8)).toEqual(peaks);
  });

  it("handles empty peaks and invalid bar counts", () => {
    expect(resampleWaveformPeaks([], 2)).toEqual([0, 0]);
    expect(resampleWaveformPeaks([0.5, 1], 0)).toEqual([]);
    expect(resampleWaveformPeaks([0.5, 1], NaN)).toEqual([]);
  });
});

describe("computeWaveformPeaks", () => {
  it("computes normalized RMS per bar", () => {
    let peaks = computeWaveformPeaks([new Float32Array([0.1, 0.1, 0.2, 0.2])], 2);
    expect(peaks[0]).toBeCloseTo(0.5);
    expect(peaks[1]).toBeCloseTo(1);
  });

  it("combines all channels and normalizes to the loudest bar", () => {
    let left = new Float32Array([1, 1, 0, 0]);
    let right = new Float32Array([0, 0, 1, 1]);
    let peaks = computeWaveformPeaks([left, right], 2);
    expect(peaks).toEqual([1, 1]);
  });

  it("uses RMS over the whole slice", () => {
    let peaks = computeWaveformPeaks([new Float32Array([-0.5, 0.5, -1, 1])], 2);
    expect(peaks[0]).toBeCloseTo(0.5);
    expect(peaks[1]).toBeCloseTo(1);
  });

  it("handles silence, empty audio, and custom bar counts", () => {
    expect(computeWaveformPeaks([new Float32Array(64)], 8)).toEqual(new Array(8).fill(0));
    expect(computeWaveformPeaks([], 8)).toEqual(new Array(8).fill(0));
    expect(computeWaveformPeaks([new Float32Array(0)], 8)).toEqual(new Array(8).fill(0));
    expect(computeWaveformPeaks([new Float32Array([1, 1])], 0)).toEqual([]);
    expect(computeWaveformPeaks([new Float32Array([1, 1])], NaN)).toEqual([]);
    expect(computeWaveformPeaks([new Float32Array([1, 1])], -4)).toEqual([]);
    expect(computeWaveformPeaks([new Float32Array(64)]).length).toBe(WAVEFORM_BAR_COUNT);
  });
});

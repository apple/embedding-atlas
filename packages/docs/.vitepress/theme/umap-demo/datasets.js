// Copyright (c) 2025 Apple Inc. Licensed under MIT License.

// Seeded synthetic datasets for the real-time UMAP demo. Each generator returns
// row-major `data` (count * dim) plus a per-point category and its colors.

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeRandom(seed) {
  const uniform = mulberry32(seed);
  let spare = null;
  const normal = () => {
    if (spare != null) {
      const v = spare;
      spare = null;
      return v;
    }
    let u = 0;
    while (u === 0) u = uniform();
    const r = Math.sqrt(-2 * Math.log(u));
    const theta = 2 * Math.PI * uniform();
    spare = r * Math.sin(theta);
    return r * Math.cos(theta);
  };
  const unitVector = (dim) => {
    const v = new Float64Array(dim);
    let norm = 0;
    for (let i = 0; i < dim; i++) {
      v[i] = normal();
      norm += v[i] * v[i];
    }
    norm = Math.sqrt(norm);
    for (let i = 0; i < dim; i++) v[i] /= norm;
    return v;
  };
  const exponential = () => -Math.log(1 - uniform());
  return { uniform, normal, unitVector, exponential };
}

/** A random `dim x k` matrix with orthonormal columns (Gram-Schmidt). */
function randomFrame(rng, dim, k) {
  const cols = [];
  while (cols.length < k) {
    const v = rng.unitVector(dim);
    for (const c of cols) {
      let dot = 0;
      for (let i = 0; i < dim; i++) dot += v[i] * c[i];
      for (let i = 0; i < dim; i++) v[i] -= dot * c[i];
    }
    let norm = 0;
    for (let i = 0; i < dim; i++) norm += v[i] * v[i];
    norm = Math.sqrt(norm);
    if (norm < 1e-6) continue;
    for (let i = 0; i < dim; i++) v[i] /= norm;
    cols.push(v);
  }
  return cols;
}

/** Map low-dimensional points into `dim` dimensions with a random rotation and isotropic noise. */
function embedInto(rng, points, lowDim, count, dim, noise) {
  const frame = randomFrame(rng, dim, lowDim);
  const data = new Float32Array(count * dim);
  for (let p = 0; p < count; p++) {
    for (let i = 0; i < dim; i++) {
      let v = 0;
      for (let j = 0; j < lowDim; j++) v += frame[j][i] * points[p * lowDim + j];
      data[p * dim + i] = v + noise * rng.normal();
    }
  }
  return data;
}

// Colors

// Colors are hex strings: the view parses them with d3-color, which doesn't
// support the space-separated `rgb(r g b)` / `hsl(h s l)` CSS syntax.

function hex(r, g, b) {
  return (
    "#" +
    [r, g, b]
      .map((v) =>
        Math.round(Math.max(0, Math.min(255, v)))
          .toString(16)
          .padStart(2, "0"),
      )
      .join("")
  );
}

/** HSL (hue in degrees, saturation and lightness in percent) to a hex color. */
function hsl(h, s, l) {
  h = (((h % 360) + 360) % 360) / 360;
  s /= 100;
  l /= 100;
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s;
  const p = 2 * l - q;
  const channel = (t) => {
    t = (t + 1) % 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };
  return hex(channel(h + 1 / 3) * 255, channel(h) * 255, channel(h - 1 / 3) * 255);
}

/** Evenly spaced hues, with alternating lightness so neighbors stay distinguishable. */
function categorical(n, offset = 0) {
  return Array.from({ length: n }, (_, i) => hsl(offset + (360 * i) / n, 70, i % 2 == 0 ? 58 : 48));
}

// Stops of a viridis-like sequential palette.
const SEQUENTIAL = [
  [68, 1, 84],
  [65, 68, 135],
  [42, 120, 142],
  [34, 168, 132],
  [122, 209, 81],
  [253, 231, 37],
];

function sequential(n) {
  return Array.from({ length: n }, (_, i) => {
    const t = n == 1 ? 0 : (i / (n - 1)) * (SEQUENTIAL.length - 1);
    const k = Math.min(SEQUENTIAL.length - 2, Math.floor(t));
    const f = t - k;
    const c = SEQUENTIAL[k].map((v, j) => v + (SEQUENTIAL[k + 1][j] - v) * f);
    return hex(c[0], c[1], c[2]);
  });
}

function bin(t, n) {
  return Math.max(0, Math.min(n - 1, Math.floor(t * n)));
}

// Generators

function swissRoll(count, seed) {
  const rng = makeRandom(seed);
  const bands = 16;
  const dim = 3;
  const data = new Float32Array(count * dim);
  const category = new Uint8Array(count);
  for (let p = 0; p < count; p++) {
    const u = rng.uniform();
    const t = 1.5 * Math.PI * (1 + 2 * u);
    const h = 8 * rng.uniform();
    data[p * 3 + 0] = t * Math.cos(t) + 0.1 * rng.normal();
    data[p * 3 + 1] = h + 0.1 * rng.normal();
    data[p * 3 + 2] = t * Math.sin(t) + 0.1 * rng.normal();
    category[p] = bin(u, bands);
  }
  return { data, dim, category, categoryColors: sequential(bands) };
}

function linkedRings(count, seed) {
  // Two interlocked rings in 3D, rotated into 20D. Each ring is colored by angle
  // in its own hue family, so you can check that the loops stay closed.
  const rng = makeRandom(seed);
  const segments = 10;
  const points = new Float64Array(count * 3);
  const category = new Uint8Array(count);
  for (let p = 0; p < count; p++) {
    const ring = p % 2;
    const a = 2 * Math.PI * rng.uniform();
    const r = 1 + 0.06 * rng.normal();
    const c = r * Math.cos(a);
    const s = r * Math.sin(a);
    if (ring == 0) {
      points[p * 3 + 0] = c;
      points[p * 3 + 1] = s;
      points[p * 3 + 2] = 0.06 * rng.normal();
    } else {
      points[p * 3 + 0] = 1 + c;
      points[p * 3 + 1] = 0.06 * rng.normal();
      points[p * 3 + 2] = s;
    }
    category[p] = ring * segments + bin(a / (2 * Math.PI), segments);
  }
  const ramp = (hue) =>
    Array.from({ length: segments }, (_, i) => {
      const t = Math.sin((Math.PI * i) / segments);
      return hsl(hue + 30 * t, 75, 40 + 25 * t);
    });
  return {
    data: embedInto(rng, points, 3, count, 20, 0.01),
    dim: 20,
    category,
    categoryColors: [...ramp(200), ...ramp(10)],
  };
}

function nestedClusters(count, seed) {
  // 6 groups of 4 sub-clusters in 50D. Sub-clusters share their group's hue.
  const rng = makeRandom(seed);
  const dim = 50;
  const groups = 6;
  const subs = 4;
  const centers = [];
  for (let g = 0; g < groups; g++) {
    const gc = Array.from({ length: dim }, () => 3 * rng.normal());
    for (let s = 0; s < subs; s++) {
      centers.push(gc.map((v) => v + 0.6 * rng.normal()));
    }
  }
  const data = new Float32Array(count * dim);
  const category = new Uint8Array(count);
  for (let p = 0; p < count; p++) {
    const k = Math.floor(rng.uniform() * centers.length);
    const c = centers[k];
    for (let i = 0; i < dim; i++) data[p * dim + i] = c[i] + rng.normal();
    category[p] = k;
  }
  const categoryColors = [];
  for (let g = 0; g < groups; g++) {
    for (let s = 0; s < subs; s++) {
      categoryColors.push(hsl((360 * g) / groups + 12 * s, 70, 38 + 10 * s));
    }
  }
  return { data, dim, category, categoryColors };
}

function branchingTree(count, seed) {
  // A trajectory that splits in two at every level, like cells differentiating
  // over time. Each branch bends away from its parent; colored by branch.
  const rng = makeRandom(seed);
  const dim = 30;
  const depth = 4;
  const length = 4;
  const segments = [];
  const grow = (start, dir, level) => {
    const end = start.map((v, i) => v + length * dir[i]);
    segments.push({ start, end });
    if (level + 1 >= depth) return;
    for (let k = 0; k < 2; k++) {
      const turn = rng.unitVector(dim);
      const d = dir.map((v, i) => v + 1.1 * turn[i]);
      const norm = Math.hypot(...d);
      grow(
        end,
        d.map((v) => v / norm),
        level + 1,
      );
    }
  };
  grow(new Float64Array(dim), rng.unitVector(dim), 0);

  const data = new Float32Array(count * dim);
  const category = new Uint8Array(count);
  for (let p = 0; p < count; p++) {
    const k = Math.floor(rng.uniform() * segments.length);
    const { start, end } = segments[k];
    const t = rng.uniform();
    for (let i = 0; i < dim; i++) {
      data[p * dim + i] = start[i] + (end[i] - start[i]) * t + 0.12 * rng.normal();
    }
    category[p] = k;
  }
  return { data, dim, category, categoryColors: categorical(segments.length, 20) };
}

function clustersAndBridges(count, seed) {
  // Dense clusters connected by thin filaments along a random spanning tree.
  const rng = makeRandom(seed);
  const dim = 20;
  const n = 6;
  const centers = Array.from({ length: n }, () => Array.from({ length: dim }, () => 3 * rng.normal()));
  const edges = [];
  for (let i = 1; i < n; i++) edges.push([Math.floor(rng.uniform() * i), i]);
  // One extra edge closes a loop somewhere in the tree.
  edges.push([0, n - 1]);

  const data = new Float32Array(count * dim);
  const category = new Uint8Array(count);
  const scale = Array.from({ length: n }, () => 0.6 + 0.4 * rng.uniform());
  for (let p = 0; p < count; p++) {
    if (rng.uniform() < 0.5) {
      const k = Math.floor(rng.uniform() * n);
      for (let i = 0; i < dim; i++) data[p * dim + i] = centers[k][i] + scale[k] * rng.normal();
      category[p] = k;
    } else {
      const [a, b] = edges[Math.floor(rng.uniform() * edges.length)];
      const t = rng.uniform();
      for (let i = 0; i < dim; i++) {
        data[p * dim + i] = centers[a][i] + (centers[b][i] - centers[a][i]) * t + 0.25 * rng.normal();
      }
      category[p] = n;
    }
  }
  return { data, dim, category, categoryColors: [...categorical(n, 200), "#999999"] };
}

/** A sampler over 0..n-1 (or `items`) with P(i) ∝ (i + 1)^-alpha. */
function zipf(rng, n, alpha, items = null) {
  const cdf = new Float64Array(n);
  let sum = 0;
  for (let i = 0; i < n; i++) {
    sum += Math.pow(i + 1, -alpha);
    cdf[i] = sum;
  }
  return () => {
    const u = rng.uniform() * sum;
    let lo = 0;
    let hi = n - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (cdf[mid] < u) lo = mid + 1;
      else hi = mid;
    }
    return items ? items[lo] : lo;
  };
}

function shuffled(rng, n) {
  const a = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rng.uniform() * (i + 1));
    [a[i], a[j]] = [a[j], a[i]];
  }
  return a;
}

function syntheticEmbeddings(count, seed) {
  // Mimics the output of an embedding model with superposition: many more feature
  // directions than dimensions, with power-law frequencies (a few common features,
  // many rare ones). Each point is a weighted sum of 15 features, normalized to unit
  // length. Features come from the point's subtopic, its topic, and a global pool;
  // a few points mix two topics. Colored by topic.
  const rng = makeRandom(seed);
  const dim = 50;
  const nFeatures = 2000;
  const nTopics = 12;
  const nSubtopics = 6;
  const topicFeatures = 120;
  const subtopicFeatures = 25;
  const featuresPerPoint = 15;
  // Shares of the features from the subtopic, the topic, and the global pool.
  const subtopicShare = 0.45;
  const topicShare = 0.4;
  const mixProbability = 0.1;

  const directions = new Float32Array(nFeatures * dim);
  for (let f = 0; f < nFeatures; f++) directions.set(rng.unitVector(dim), f * dim);
  const global = zipf(rng, nFeatures, 1.1, shuffled(rng, nFeatures));
  const topics = Array.from({ length: nTopics }, () => {
    const own = shuffled(rng, nFeatures).slice(0, topicFeatures);
    const subtopics = Array.from({ length: nSubtopics }, () =>
      zipf(
        rng,
        subtopicFeatures,
        1.0,
        shuffled(rng, topicFeatures)
          .slice(0, subtopicFeatures)
          .map((i) => own[i]),
      ),
    );
    return { sample: zipf(rng, topicFeatures, 1.0, own), subtopics, pickSubtopic: zipf(rng, nSubtopics, 0.8) };
  });
  const pickTopic = zipf(rng, nTopics, 0.6);

  const data = new Float32Array(count * dim);
  const category = new Uint8Array(count);
  for (let p = 0; p < count; p++) {
    const t1 = pickTopic();
    let t2 = t1;
    let mix = 0;
    if (rng.uniform() < mixProbability) {
      t2 = pickTopic();
      mix = 0.2 + 0.3 * rng.uniform();
    }
    const subtopics = [
      topics[t1].subtopics[topics[t1].pickSubtopic()],
      topics[t2].subtopics[topics[t2].pickSubtopic()],
    ];
    const o = p * dim;
    for (let i = 0; i < dim; i++) data[o + i] = 0.05 * rng.normal();
    for (let k = 0; k < featuresPerPoint; k++) {
      const which = rng.uniform() < mix ? 1 : 0;
      const u = rng.uniform();
      const f =
        u < subtopicShare
          ? subtopics[which]()
          : u < subtopicShare + topicShare
            ? topics[which ? t2 : t1].sample()
            : global();
      const w = rng.exponential();
      for (let i = 0; i < dim; i++) data[o + i] += w * directions[f * dim + i];
    }
    let norm = 0;
    for (let i = 0; i < dim; i++) norm += data[o + i] * data[o + i];
    norm = Math.sqrt(norm) || 1;
    for (let i = 0; i < dim; i++) data[o + i] /= norm;
    category[p] = t1;
  }
  return { data, dim, category, categoryColors: categorical(nTopics, 20) };
}

export const DATASETS = [
  { id: "synthetic-embeddings", label: "Synthetic embeddings (50D)", generate: syntheticEmbeddings },
  { id: "branching-tree", label: "Branching tree (30D)", generate: branchingTree },
  { id: "linked-rings", label: "Linked rings (20D)", generate: linkedRings },
  { id: "nested-clusters", label: "Nested clusters (50D)", generate: nestedClusters },
  { id: "clusters-and-bridges", label: "Clusters and bridges (20D)", generate: clustersAndBridges },
  { id: "swiss-roll", label: "Swiss roll (3D)", generate: swissRoll },
];

export function generateDataset(id, count, seed) {
  const dataset = DATASETS.find((d) => d.id == id) ?? DATASETS[0];
  return dataset.generate(count, seed);
}

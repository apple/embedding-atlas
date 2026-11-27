# UMAP

This package provides a WebAssembly implementation of [UMAP (Uniform Manifold Approximation and Projection for Dimension Reduction)](https://umap-learn.readthedocs.io/en/latest/) and [approximate nearest neighbor search](./nndescent.md).

The implementation is based on the original Python libraries [umap-learn](https://github.com/lmcinnes/umap) and [pynndescent](https://github.com/lmcinnes/pynndescent) by Leland McInnes, ported to Rust and compiled to WebAssembly.

## Demo

The demo below runs UMAP in your browser, on synthetic data generated on this page.
Change the parameters while it runs to see how the layout responds.

<ClientOnly>
  <UmapDemo />
</ClientOnly>

## Usage

To initialize the UMAP algorithm, use `createUMAP`:

```js
import { createUMAP } from "embedding-atlas";

let count = 2000;
let inputDim = 100;
let outputDim = 2;

// The data must be a Float32Array with count * inputDim elements.
let data = new Float32Array(count * inputDim);
// ... fill in the data

let options = {
  metric: "cosine",
};

// Use `createUMAP` to initialize the algorithm.
let umap = await createUMAP(count, inputDim, outputDim, data, options);
```

After initialization, use the `run` method to update the embedding coordinates:

```js
// Run the algorithm to completion.
await umap.run();
```

At any time, you can get the current embedding by reading the `embedding` property.

```js
// The result is a Float32Array with count * outputDim elements.
let embedding = umap.embedding;
```

After you are done with the instance, use the `destroy` method to release resources.

```js
umap.destroy();
```

## Real-time Updates

`run` runs the whole schedule of the optimizer. To show the layout while it changes, call `step` instead.
`step(n)` runs `n` epochs at the current learning rate and holds that rate constant, so you control the decay with `setParameters`:

```js
// Anneal the learning rate from 1 to 0.001 over 200 epochs and draw after every epoch.
while (umap.epoch < 200) {
  umap.setParameters({ learningRate: Math.pow(0.001, umap.epoch / 200) });
  await umap.step(1);
  draw(umap.embedding); // `embedding` is a reused buffer: copy it if you keep it.
}
```

`setParameters` also changes `minDist`, `spread`, `repulsionStrength`, and `negativeSampleRate` while the algorithm runs.
After the layout has converged, start the learning rate again to make a parameter change visible.
`setOptimizer` switches the optimizer, and `reset` re-initializes the layout.
To start again from a layout you supply, for example an edited map, use `resetEmbedding(embedding)`.
By default the layout is jittered and rescaled like `initEmbedding`. With `{ rescale: false }` it is used as given.
If the new layout is already close to the result, `setGoodInitialization(true)` selects the shorter warm-up of the Adam and momentum optimizers.

The [demo](#demo) at the top of this page runs UMAP this way in a web worker.

To animate a standard run instead, call `stepScheduled(n)`. It follows the optimizer's own learning-rate schedule over the `nEpochs` horizon and stops there, so stepping to the horizon gives the same layout as `run`.
`setNEpochs` changes the horizon.

```js
while (umap.epoch < umap.nEpochs) {
  await umap.stepScheduled(1);
  draw(umap.embedding);
}
```

## Pipelines

`createUMAP` can run two versions of the umap-learn pipeline:

|                | umap-learn 0.5 | umap-learn 0.6                                                       |
| -------------- | -------------- | -------------------------------------------------------------------- |
| Initialization | Spectral       | Recursive                                                            |
| Optimizer      | SGD            | Adam or momentum                                                     |
| Selected by    | Default        | `optimizer: "adam"` or `"momentum"`, or `compatibilityLayout: false` |

With no options, `createUMAP` uses the 0.5 pipeline, like umap-learn.
To use the 0.6 pipeline, set the optimizer:

```js
let umap = await createUMAP(count, inputDim, outputDim, data, { optimizer: "adam" });
```

The 0.6 pipeline also updates parameters of the spectral initialization and the nearest neighbor search.
You can override each part separately with the [options](#options) below, for example `initializeMethod` and `optimizer`.
The Embedding Atlas viewer uses the 0.6 pipeline with Adam.

## Precomputed Neighbors

If you already have the nearest neighbors, use `createUMAPFromKNN`.
It does not need the input vectors and accepts the same options except `metric` and `nNeighbors`.
`knnIndices` and `knnDistances` have `count * k` elements, and row `i` lists the neighbors of point `i` sorted by distance.

```js
import { createUMAPFromKNN } from "embedding-atlas";

let umap = await createUMAPFromKNN(count, outputDim, knnIndices, knnDistances, options);
```

## Options

`createUMAP` and `createUMAPFromKNN` accept the following options:

<!-- @doc(ts): UMAPOptions -->

## Instance

The UMAP instance has the following properties and methods:

<!-- @doc(ts,no-required): UMAP -->

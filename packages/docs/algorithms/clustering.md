# Density Clustering

This package provides a WebAssembly implementation of a density map clustering algorithm.
To run the algorithm, use `findClusters`.

```js
import { findClusters } from "embedding-atlas";

// A density map of width * height floating point numbers.
let densityMap: Float32Array;

let clusters = await findClusters(densityMap, width, height);
```

`findClusters` returns an array of clusters, as described below:

<!-- @doc(ts,no-required): Cluster -->

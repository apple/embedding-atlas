# Nearest Neighbor Search

This package provides a WebAssembly implementation of the NNDescent algorithm for approximate nearest neighbor search, ported from [pynndescent](https://github.com/lmcinnes/pynndescent). [UMAP](./umap.md) uses it to find the nearest neighbors of the input.

You can use the `createNNDescent` function to perform approximate nearest neighbor search:

```js
import { createNNDescent } from "embedding-atlas";

let count = 2000;
let inputDim = 100;

// The data must be a Float32Array with count * inputDim elements.
let data = new Float32Array(count * inputDim);
// ... fill in the data

let options = {
  metric: "cosine",
};

// Create the NNDescent index
let index = await createNNDescent(count, inputDim, data, options);

// Perform queries
let query = new Float32Array(inputDim);
index.queryByVector(query, k);

// Destroy the instance
index.destroy();
```

## Options

`createNNDescent` accepts the following options:

<!-- @doc(ts): NNDescentOptions -->

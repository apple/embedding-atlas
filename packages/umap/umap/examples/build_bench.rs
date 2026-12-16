//! Times building a UMAP optimizer from a precomputed kNN graph with a custom
//! initial embedding (the re-embedding path), per stage.
//!
//!   cargo run --release --example build_bench -- IDX.bin DIST.bin N K

use std::sync::{Arc, Mutex};
use std::time::Instant;

use ndarray::Array2;
use umap::{Init, Optimizer, Umap};

fn read_bin<T: Copy>(path: &str, len: usize, parse: fn([u8; 4]) -> T) -> Vec<T> {
    let bytes = std::fs::read(path).expect("read input");
    assert_eq!(bytes.len(), len * 4, "unexpected size for {path}");
    bytes.as_chunks::<4>().0.iter().map(|&c| parse(c)).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (n, k): (usize, usize) = (args[3].parse().unwrap(), args[4].parse().unwrap());
    let idx =
        Array2::from_shape_vec((n, k), read_bin(&args[1], n * k, i32::from_le_bytes)).unwrap();
    let dist =
        Array2::from_shape_vec((n, k), read_bin(&args[2], n * k, f32::from_le_bytes)).unwrap();
    let init = Array2::from_shape_fn((n, 2), |(i, j)| ((i * 2 + j) as f32 * 12.9898).sin() * 10.0);

    let t0 = Instant::now();
    let stages: Arc<Mutex<Vec<(String, f64)>>> = Arc::default();
    let log = stages.clone();
    let umap = pollster::block_on(
        Umap::builder_from_knn(idx, dist)
            .init_method(Init::Custom(init))
            .optimizer(Optimizer::Adam)
            .compatibility_layout(false)
            .n_epochs(120)
            .random_state(1)
            .progress(Box::new(move |_, stage: &str| {
                let mut s = log.lock().unwrap();
                if s.last().map(|(name, _)| name.as_str()) != Some(stage) {
                    s.push((stage.to_string(), t0.elapsed().as_secs_f64()));
                }
            }))
            .setup_async(),
    )
    .expect("build");
    let total = t0.elapsed().as_secs_f64();
    drop(umap);
    let stages = stages.lock().unwrap();
    let parts: Vec<String> = stages.iter().map(|(s, t)| format!("{s}@{t:.2}s")).collect();
    println!("n={n} total={total:.2}s  {}", parts.join("  "));
}

# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import narwhals as nw
import numpy as np
from narwhals.typing import IntoDataFrameT

from .cache import async_file_cache_value
from .embedding import create_embedder
from .utils import logger

DEFAULT_MAX_CONCURRENCY = 8


def compute_projection(
    data_frame: IntoDataFrameT,
    *,
    inputs: str | list[str],
    modality: str | list[str] = "auto",
    x: str = "projection_x",
    y: str = "projection_y",
    neighbors: str | None = "neighbors",
    embedder: str | Callable | None = None,
    model: str | None = None,
    batch_size: int | None = None,
    max_concurrency: int | None = None,
    embedder_args: dict | None = None,
    umap_args: dict | None = None,
    cache_root: str | Path | None = None,
) -> IntoDataFrameT:
    """
    Compute embeddings and generate 2D projections for one or more DataFrame columns.

    This is a unified entry point that auto-detects the modality of the input
    data (text, image, audio, vector, or scalar) and delegates to the
    appropriate projection function.

    With more than one input column (or a single scalar column), each column
    becomes one block: text, image, and audio columns are embedded, vector rows
    are L2-normalized, and scalars are clipped to their 1st-99th percentile.
    Each block is then centered and scaled to unit total variance, so that
    every column contributes equally to the distances, and the blocks are
    concatenated. UMAP runs on the result with the Euclidean metric unless
    ``umap_args`` sets another metric. For custom weighting, concatenate the
    columns yourself and pass the result as a single vector column.

    Note: This function cannot be called from within a running async event loop
    (e.g. Jupyter notebooks). Use ``async_compute_projection`` instead.

    Args:
        data_frame: DataFrame containing the data to process. Accepts any
            narwhals-compatible frame (pandas, Polars, cuDF, Modin, etc.).
        inputs: str or list of str, the column(s) containing the data to
            embed/project.
        modality: str or list of str, the type of data in the input column(s).
            One of 'text', 'image', 'audio', 'vector', 'scalar', or 'auto'
            (auto-detect). A list gives one modality per input column.
        x: str, column name where the UMAP X coordinates will be stored.
        y: str, column name where the UMAP Y coordinates will be stored.
        neighbors: str or None, column name where nearest neighbor indices
            will be stored. Set to None to skip.
        embedder: the embedding backend to use. Can be:
            - A string: 'sentence-transformers', 'transformers', or 'litellm'
              to use a built-in embedder.
            - An async callable with signature
              ``async def(batch: list[Any], *, model, embedder_args) -> np.ndarray``
              to use a custom embedder. The function receives a list of canonical
              items (strings for text, ``{"bytes": bytes}`` dicts for image/audio)
              and must return an ndarray of shape ``(batch_size, embedding_dim)``.
            - None (default): auto-selects 'sentence-transformers' for text,
              'transformers' for image/audio.
            An explicit embedder or model requires that all embedded columns
            have the same modality.
        model: str or None, name of the embedding model.
        batch_size: int or None, batch size for processing.
        max_concurrency: int or None, maximum number of concurrent batches.
        embedder_args: dict, embedder-specific arguments (e.g., api_key, api_base).
        umap_args: dict, arguments for the UMAP algorithm. The projection uses the
            umap-learn 0.6 pipeline by default; pass ``compatibility_layout=True``
            for the 0.5 pipeline.
        cache_root: str or Path or None, root directory for caching results.

    Returns:
        A new DataFrame (same type as input) with projection columns added.
    """
    return asyncio.run(
        async_compute_projection(
            data_frame,
            inputs=inputs,
            modality=modality,
            x=x,
            y=y,
            neighbors=neighbors,
            embedder=embedder,
            model=model,
            batch_size=batch_size,
            max_concurrency=max_concurrency,
            embedder_args=embedder_args,
            umap_args=umap_args,
            cache_root=cache_root,
        )
    )


EMBEDDED_MODALITIES = ("text", "image", "audio")
MODALITIES = (*EMBEDDED_MODALITIES, "vector", "scalar")


@dataclass
class _Input:
    column: str
    modality: str
    canonical: list | np.ndarray


async def async_compute_projection(
    data_frame: IntoDataFrameT,
    *,
    inputs: str | list[str],
    modality: str | list[str] = "auto",
    x: str = "projection_x",
    y: str = "projection_y",
    neighbors: str | None = "neighbors",
    embedder: str | Callable | None = None,
    model: str | None = None,
    batch_size: int | None = None,
    max_concurrency: int | None = None,
    embedder_args: dict | None = None,
    umap_args: dict | None = None,
    cache_root: str | Path | None = None,
) -> IntoDataFrameT:
    """
    Async version of ``compute_projection``.

    Use this when calling from within a running async event loop (e.g. Jupyter
    notebooks)::

        df = await async_compute_projection(df, inputs="text")

    See ``compute_projection`` for full argument documentation.
    """
    nw_frame = nw.from_native(data_frame, eager_only=True)
    columns = [inputs] if isinstance(inputs, str) else list(inputs)
    if len(columns) == 0:
        raise ValueError("inputs must name at least one column")
    modalities = [modality] * len(columns) if isinstance(modality, str) else modality
    if len(modalities) != len(columns):
        raise ValueError(
            f"Got {len(modalities)} modalities for {len(columns)} input columns"
        )

    sources = [
        _resolve_input(column, nw_frame[column], m)
        for column, m in zip(columns, modalities)
    ]
    embed = _EmbedOptions(
        embedder=embedder,
        model=model,
        batch_size=batch_size,
        max_concurrency=max_concurrency,
        embedder_args=embedder_args or {},
    )
    umap_args = umap_args or {}

    if len(sources) == 1 and sources[0].modality != "scalar":
        proj = await _project_single(
            sources[0],
            embed=embed,
            umap_args=umap_args,
            cache_root=cache_root,
        )
    else:
        embedded_modalities = {
            s.modality for s in sources if s.modality in EMBEDDED_MODALITIES
        }
        if len(embedded_modalities) > 1 and (embedder is not None or model is not None):
            raise ValueError(
                "An explicit embedder or model needs all embedded input columns to "
                f"have one modality, got: {', '.join(sorted(embedded_modalities))}"
            )
        proj = await _project_blocks(
            sources,
            embed=embed,
            umap_args=umap_args,
            cache_root=cache_root,
        )

    # Create a new data frame with the columns from the original, and add proj columns to it.
    backend = nw.get_native_namespace(nw_frame)
    new_columns = [
        nw.new_series(x, proj.projection[:, 0].tolist(), nw.Float64, backend=backend),
        nw.new_series(y, proj.projection[:, 1].tolist(), nw.Float64, backend=backend),
    ]
    if neighbors is not None:
        new_columns.append(
            nw.new_series(
                neighbors,
                [
                    {"distances": b, "ids": a}
                    for a, b in zip(proj.knn_indices, proj.knn_distances)
                ],
                backend=backend,
            )
        )
    return nw.to_native(nw_frame.with_columns(new_columns))


def _resolve_input(column: str, series: nw.Series, modality: str) -> _Input:
    if modality == "auto":
        modality = _infer_modality(series)
        logger.info("Auto-detected modality of %s: %s", column, modality)

    if modality == "text":
        canonical = _to_canonical_text(series)
    elif modality in ("image", "audio"):
        canonical = _to_canonical_binary(series)
    elif modality == "vector":
        canonical = _to_canonical_vector(series)
    elif modality == "scalar":
        canonical = series.cast(nw.Float64).to_numpy().astype(np.float64)
    else:
        raise ValueError(
            f"Unknown modality: {modality}. Must be one of: "
            f"{', '.join(MODALITIES)}, auto"
        )
    return _Input(column=column, modality=modality, canonical=canonical)


@dataclass
class _EmbedOptions:
    embedder: str | Callable | None
    model: str | None
    batch_size: int | None
    max_concurrency: int | None
    embedder_args: dict

    def embedder_name(self, modality: str) -> str:
        if callable(self.embedder):
            return getattr(self.embedder, "__name__", type(self.embedder).__name__)
        if self.embedder is None:
            return _default_embedder(modality)
        if self.embedder == "sentence_transformers":
            return "sentence-transformers"
        return self.embedder

    def cache_key(self, modality: str) -> dict:
        return {
            "embedder": self.embedder_name(modality),
            "model": self.model,
            "embedder_args": _caching_embedder_args(self.embedder_args),
        }

    async def __call__(self, canonical: list, modality: str) -> np.ndarray:
        name = self.embedder_name(modality)
        max_concurrency = self.max_concurrency or DEFAULT_MAX_CONCURRENCY
        if callable(self.embedder):
            fn = self.embedder
        else:
            fn = create_embedder(
                name,
                modality=modality,
                model=self.model,
                embedder_args=self.embedder_args,
            )
            if name in ("sentence-transformers", "transformers"):
                max_concurrency = 1
        return await _run_embedding(
            fn,
            canonical,
            model=self.model,
            embedder_args=self.embedder_args,
            batch_size=self.batch_size,
            max_concurrency=max_concurrency,
        )


async def _project_single(
    source: _Input,
    *,
    embed: _EmbedOptions,
    umap_args: dict,
    cache_root: str | Path | None,
) -> "Projection":
    is_vector = source.modality == "vector"
    cache_key = {
        "version": 2,
        "inputs": source.canonical,
        "modality": source.modality,
        **embed.cache_key(source.modality),
        "umap_args": umap_args,
    }
    if is_vector:
        cache_key["embedder"] = None

    async def run() -> Projection:
        if is_vector:
            embedding = np.array(source.canonical).astype(np.float32)
        else:
            embedding = await embed(source.canonical, source.modality)
        return _run_umap(embedding, umap_args=umap_args)

    return await _cached_projection(cache_key, run, cache_root=cache_root)


async def _project_blocks(
    sources: list[_Input],
    *,
    embed: _EmbedOptions,
    umap_args: dict,
    cache_root: str | Path | None,
) -> "Projection":
    blocks = []
    for source in sources:
        values = await _block_values(source, embed=embed, cache_root=cache_root)
        scaled = _scale_block(values, source.modality)
        if scaled is None:
            logger.warning(
                "Skipping input column %s because it has no variance", source.column
            )
            continue
        blocks.append(scaled)
    if sum(block.shape[1] for block in blocks) < 2:
        raise ValueError(
            "The non-constant input columns have fewer than two dimensions; "
            "add more columns or chart a single scalar column directly"
        )
    combined = np.concatenate(blocks, axis=1).astype(np.float32)
    umap_args = {"metric": "euclidean", **umap_args}
    cache_key = {"version": 1, "combined": combined, "umap_args": umap_args}

    async def run() -> Projection:
        return _run_umap(combined, umap_args=umap_args)

    return await _cached_projection(cache_key, run, cache_root=cache_root)


async def _block_values(
    source: _Input,
    *,
    embed: _EmbedOptions,
    cache_root: str | Path | None,
) -> np.ndarray:
    if source.modality == "scalar":
        return np.asarray(source.canonical).reshape(-1, 1)
    if source.modality == "vector":
        return np.array(source.canonical, dtype=np.float32)

    cache_key = {
        "version": 1,
        "inputs": source.canonical,
        "modality": source.modality,
        **embed.cache_key(source.modality),
    }
    return await async_file_cache_value(
        cache_key,
        lambda: embed(source.canonical, source.modality),
        scope="compute_embedding",
        serializer=lambda value, fd: np.save(fd, value),
        deserializer=lambda fd: np.load(fd),
        cache_root=cache_root,
    )


def _scale_block(values: np.ndarray, modality: str) -> np.ndarray | None:
    """Scale one input block to unit total variance, or return None if it is constant.

    Missing values are set to the column mean. Scalars are clipped to their
    1st-99th percentile so that one outlier does not compress all other rows;
    vector rows are L2-normalized so that Euclidean distance ranks neighbors
    like cosine distance does within the block.
    """
    values = values.astype(np.float64)
    missing = np.isnan(values)
    if missing.all(axis=0).any():
        return None
    if missing.any():
        logger.warning(
            "Replacing %d missing values with the column mean", missing.sum()
        )
        values = np.where(missing, np.nanmean(values, axis=0), values)

    if modality == "scalar":
        low, high = np.percentile(values, [1, 99], axis=0)
        values = np.clip(values, low, high)
    else:
        norms = np.linalg.norm(values, axis=1, keepdims=True)
        values = values / np.where(norms > 0, norms, 1)

    values = values - values.mean(axis=0)
    total_variance = values.var(axis=0).sum()
    if total_variance < 1e-12:
        return None
    return values / np.sqrt(total_variance)


async def _cached_projection(
    cache_key: dict, run: Callable, *, cache_root: str | Path | None
) -> "Projection":
    return await async_file_cache_value(
        cache_key,
        run,
        scope="compute_projection",
        serializer=Projection.serialize,
        deserializer=Projection.deserialize,
        callback=lambda cache_path: print(
            "Using cached projection from " + str(cache_path)
        ),
        cache_root=cache_root,
    )


# Brands of ISO BMFF (`ftyp`) containers that hold still images rather than
# audio/video: HEIF/HEIC (as produced by iPhones) and AVIF.
_HEIF_IMAGE_BRANDS = {
    b"heic",
    b"heix",
    b"hevc",
    b"hevx",
    b"heim",
    b"heis",
    b"hevm",
    b"hevs",
    b"mif1",
    b"msf1",
    b"avif",
    b"avis",
}


def _ftyp_brands(data: bytes) -> set[bytes]:
    """Return the major and compatible brands of a leading ISO BMFF `ftyp` box."""
    if len(data) < 12 or data[4:8] != b"ftyp":
        return set()
    box_size = int.from_bytes(data[:4], "big")
    end = min(len(data), box_size) if box_size >= 16 else len(data)
    brands = {data[8:12]}
    # Compatible brands follow the 4-byte minor version at offset 12.
    for offset in range(16, end - 3, 4):
        brands.add(data[offset : offset + 4])
    return brands


_AVIF_BRANDS = {b"avif", b"avis"}
_HEIC_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"hevm", b"hevs"}


# MPEG audio and AAC ADTS frames have no magic bytes, only a sync word at the
# start of each frame. 0xFF padding and other binary data can start with the
# same bits, so the rest of the header must also be valid.
def _is_adts_header(data: bytes) -> bool:
    # 12-bit sync word, layer 00, and a sampling frequency index below 13.
    return (
        len(data) >= 3
        and data[0] == 0xFF
        and (data[1] & 0xF6) == 0xF0
        and (data[2] >> 2) & 0x0F < 13
    )


def _is_mpeg_audio_header(data: bytes) -> bool:
    # 11-bit sync word, then no reserved version, layer, bitrate or sample rate.
    if len(data) < 3 or data[0] != 0xFF or (data[1] & 0xE0) != 0xE0:
        return False
    version = (data[1] >> 3) & 0x03
    layer = (data[1] >> 1) & 0x03
    bitrate = data[2] >> 4
    sample_rate = (data[2] >> 2) & 0x03
    return version != 0b01 and layer != 0b00 and bitrate != 0x0F and sample_rate != 0b11


def _detect_mime_type(data: bytes) -> str | None:
    """Return the MIME type of image or audio bytes based on magic bytes, or None if unknown."""
    # Image formats
    if data[:8] == b"\x89PNG\r\n\x1a\n":  # PNG
        return "image/png"
    if data[:2] == b"\xff\xd8":  # JPEG
        return "image/jpeg"
    if data[:4] == b"GIF8":  # GIF87a / GIF89a
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":  # WebP
        return "image/webp"
    if data[:4] == b"\x00\x00\x01\x00":  # ICO
        return "image/vnd.microsoft.icon"
    if data[:2] in (b"BM",):  # BMP
        return "image/bmp"
    if data[:4] in (b"II\x2a\x00", b"MM\x00\x2a"):  # TIFF
        return "image/tiff"
    brands = _ftyp_brands(data)
    if brands & _HEIF_IMAGE_BRANDS:  # HEIF / HEIC / AVIF
        if brands & _AVIF_BRANDS:
            return "image/avif"
        if brands & _HEIC_BRANDS:
            return "image/heic"
        return "image/heif"

    # Audio formats
    if data[:4] == b"RIFF" and data[8:12] == b"WAVE":  # WAV
        return "audio/wav"
    if data[:4] == b"fLaC":  # FLAC
        return "audio/flac"
    if data[:4] == b"OggS":  # OGG (Vorbis/Opus)
        return "audio/ogg"
    if data[:3] == b"ID3":  # MP3 with an ID3v2 tag
        return "audio/mpeg"
    if _is_adts_header(data):  # AAC without a container
        return "audio/aac"
    if _is_mpeg_audio_header(data):  # MP3/MP2/MP1 without an ID3 tag
        return "audio/mpeg"
    if len(data) >= 12 and data[4:8] == b"ftyp":  # MP4/M4A container (non-image brands)
        return "audio/mp4"
    if data[:4] == b".snd":  # AU
        return "audio/basic"
    if data[:4] in (b"FORM",) and data[8:12] == b"AIFF":  # AIFF
        return "audio/aiff"

    return None


def _detect_binary_modality(data: bytes) -> str:
    """Detect whether binary data is an image or audio based on magic bytes."""
    mime_type = _detect_mime_type(data)
    if mime_type is not None and mime_type.startswith("audio/"):
        return "audio"
    # Default to image for unrecognized binary data
    return "image"


def _infer_modality(series: nw.Series) -> str:
    """Infer the modality by inspecting the first non-null value in the series."""
    # Typed list/array columns (e.g. polars) don't return a Python list per value
    dtype = series.dtype
    if isinstance(dtype, (nw.List, nw.Array)) and dtype.inner.is_numeric():
        return "vector"

    non_null = series.drop_nulls()
    if len(non_null) == 0:
        return "text"
    if dtype.is_numeric():
        return "scalar"
    sample = non_null[0]

    # Check for vector: list[float] or 1-dimensional ndarray
    if isinstance(sample, np.ndarray) and sample.ndim == 1:
        return "vector"
    if (
        isinstance(sample, list)
        and len(sample) > 0
        and isinstance(sample[0], (int, float, np.number))
    ):
        return "vector"

    # Check for image/audio: bytes or {"bytes": ...}
    if isinstance(sample, bytes):
        return _detect_binary_modality(sample)
    if isinstance(sample, dict) and "bytes" in sample:
        raw = sample["bytes"]
        if isinstance(raw, list):
            raw = bytes(raw)
        return _detect_binary_modality(raw)

    # Default to text
    return "text"


def _to_canonical_text(series: nw.Series) -> list[str]:
    """Convert series to canonical text format: list[str] with nulls as 'null'."""
    return series.fill_null("null").cast(nw.String).to_list()


def _to_canonical_binary(series: nw.Series) -> list[dict]:
    """Convert series to canonical image format: list[{"bytes": bytes}]."""
    result = []
    for value in series.to_list():
        if isinstance(value, bytes):
            result.append({"bytes": value})
        elif isinstance(value, dict) and "bytes" in value:
            raw = value["bytes"]
            if isinstance(raw, list):
                raw = bytes(raw)
            result.append({"bytes": raw})
        else:
            raise ValueError(
                f"Cannot convert value of type {type(value)} to image/audio format"
            )
    return result


def _to_canonical_vector(series: nw.Series) -> list[np.ndarray]:
    """Convert series to canonical vector format: list[ndarray[float32]]."""
    result = []
    for value in series.to_list():
        if isinstance(value, np.ndarray):
            result.append(value.astype(np.float32))
        else:
            result.append(np.array(value, dtype=np.float32))
    return result


@dataclass
class Projection:
    # Array with shape (N, embedding_dim), the high-dimensional embedding
    projection: np.ndarray

    knn_indices: np.ndarray
    knn_distances: np.ndarray

    @staticmethod
    def serialize(value: "Projection", fd: IO[bytes]) -> None:
        np.savez(
            fd,
            projection=value.projection,
            knn_indices=value.knn_indices,
            knn_distances=value.knn_distances,
        )

    @staticmethod
    def deserialize(fd: IO[bytes]) -> "Projection":
        d = np.load(fd, allow_pickle=False)
        return Projection(
            projection=d["projection"],
            knn_indices=d["knn_indices"],
            knn_distances=d["knn_distances"],
        )


def _run_umap(
    hidden_vectors: np.ndarray,
    *,
    umap_args: dict | None = None,
) -> Projection:
    umap_args = {"compatibility_layout": False, **(umap_args or {})}

    logger.info("Running UMAP for input with shape %s...", str(hidden_vectors.shape))  # type: ignore

    import umap
    from umap.umap_ import nearest_neighbors

    metric = umap_args.get("metric", "cosine")
    n_neighbors = umap_args.get("n_neighbors", 15)

    knn = nearest_neighbors(
        hidden_vectors,
        n_neighbors=n_neighbors,
        metric=metric,
        metric_kwds=None,
        angular=False,
        random_state=umap_args.get("random_state"),
        compatibility_layout=umap_args["compatibility_layout"] is not False,
    )

    kwargs = {k: v for k, v in umap_args.items() if k != "metric"}
    proj = umap.UMAP(**kwargs, precomputed_knn=knn, metric=metric)
    result: np.ndarray = proj.fit_transform(hidden_vectors)  # type: ignore

    return Projection(projection=result, knn_indices=knn[0], knn_distances=knn[1])


async def _run_embedding(
    fn: Callable,
    data: list,
    *,
    model: str | None,
    embedder_args: dict,
    batch_size: int | None,
    max_concurrency: int | None,
) -> np.ndarray:
    """Run an embedder function over *data* in batches, return concatenated result."""
    batch_size = batch_size or 32
    batches = [data[i : i + batch_size] for i in range(0, len(data), batch_size)]

    logger.info(
        "Running embedding for %d items in %d batches (batch_size=%d)...",
        len(data),
        len(batches),
        batch_size,
    )

    from .async_map import async_map

    results = await async_map(
        batches,
        lambda b: fn(b, model=model, embedder_args=embedder_args),
        concurrency=max_concurrency or 1,
        max_retry=10,
        description="Embedding",
    )
    return np.concatenate(results, axis=0)


def _default_embedder(modality: str):
    if modality == "text":
        return "sentence-transformers"
    else:
        return "transformers"


def _caching_embedder_args(embedder_args: dict) -> dict:
    IGNORED_KEYS = ["api_key", "api_base"]
    return {
        key: value for key, value in embedder_args.items() if key not in IGNORED_KEYS
    }

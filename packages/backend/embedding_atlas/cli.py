# Copyright (c) 2025 Apple Inc. Licensed under MIT License.

"""Command line interface."""

import importlib
import json
import logging
import socket
from pathlib import Path

import click
import inquirer
import numpy as np
import pandas as pd
import uvicorn

from .cache import sha256_hexdigest
from .data_source import DataSource
from .options import LABELS_KEYWORDS, make_embedding_atlas_props
from .server import make_server
from .utils import (
    apply_logging_config,
    load_huggingface_data,
    load_pandas_data,
    logger,
    parse_kv,
)
from .version import __version__


class JSONParamType(click.ParamType):
    """Accepts a JSON string or a path to a JSON file."""

    name = "JSON"

    def convert(self, value, param, ctx):
        if value is None:
            return None
        try:
            if value.strip().startswith("{"):
                return json.loads(value)
            with open(value) as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            self.fail(f"Invalid JSON: {e}", param, ctx)
        except (FileNotFoundError, OSError) as e:
            self.fail(f"Could not read file: {e}", param, ctx)


def find_column_name(existing_names, candidate):
    if candidate not in existing_names:
        return candidate
    else:
        index = 1
        while True:
            s = f"{candidate}_{index}"
            if s not in existing_names:
                return s
            index += 1


def determine_and_load_data(filename: str, splits: list[str] | None = None):
    hf_prefix = "hf://datasets/"
    if filename.startswith(hf_prefix):
        return load_huggingface_data(filename[len(hf_prefix) :], splits)

    # Remote URLs (http://, s3://, ...), pandas handle these.
    if "://" in filename:
        return load_pandas_data(filename)

    p = Path(filename).expanduser()
    if p.is_file():
        return load_pandas_data(filename)
    if p.is_dir():
        return load_huggingface_data(filename, splits)

    # Not on disk. Only fall through to HF if the input looks like a Hub
    # name (no extension and contains at most one '/'); otherwise surface the missing-file
    # error so typos don't quietly hit the network.
    if Path(filename).suffix == "" and len(filename.split("/")) <= 2:
        return load_huggingface_data(filename, splits)

    raise FileNotFoundError(f"No such file or directory: {filename!r}")


def query_dataframe(query: str, data: pd.DataFrame) -> pd.DataFrame:
    import duckdb

    _ = data  # used in query
    return duckdb.sql(query).df()


def dataframe_fingerprint(df: pd.DataFrame) -> list:
    """Identify the contents of a data frame, regardless of the order of its rows."""
    import duckdb

    _ = df  # used in query
    # Add the hashes up, since repeated rows would cancel out in bit_xor.
    query = "SELECT sum(hash(*COLUMNS(*)))::VARCHAR FROM df"
    [(rows_hash,)] = duckdb.execute(query).fetchall()
    return [[str(c) for c in df.columns], len(df), rows_hash]


def load_datasets(
    inputs: list[str],
    splits: list[str] | None = None,
    query: str | None = None,
    sample: int | None = None,
) -> pd.DataFrame:
    existing_column_names = set()
    dataframes = []
    for fn in inputs:
        print("Loading data from " + fn)
        df = determine_and_load_data(fn, splits=splits)
        dataframes.append(df)
        for c in df.columns:
            existing_column_names.add(c)

    file_name_column = find_column_name(existing_column_names, "FILE_NAME")
    for df, fn in zip(dataframes, inputs):
        df[file_name_column] = fn

    df = pd.concat(dataframes)

    if query is not None:
        df = query_dataframe(query, df)

    if sample:
        df = df.sample(n=sample, axis=0, random_state=np.random.RandomState(42))

    return df


def prompt_for_column(df: pd.DataFrame, message: str) -> str | None:
    question = [
        inquirer.List(
            "arg",
            message=message,
            choices=sorted(["(none)"] + [str(c) for c in df.columns]),
        ),
    ]
    r = inquirer.prompt(question)
    if r is None:
        return None
    text = r["arg"]  # type: ignore
    if text == "(none)":
        text = None
    return text


def find_available_port(start_port: int, max_attempts: int = 10, host="localhost"):
    """Find the next available port starting from start_port."""
    for port in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((host, port)) != 0:
                return port
    raise RuntimeError("No available ports found in the given range")


def import_modules(names: list[str]):
    """Import the given list of modules."""
    for name in names:
        importlib.import_module(name)


@click.command()
@click.argument("inputs", nargs=-1, required=True)
@click.option("--text", default=None, help="Column containing text data.")
@click.option("--image", default=None, help="Column containing image data.")
@click.option("--audio", default=None, help="Column containing audio data.")
@click.option(
    "--vector", default=None, help="Column containing pre-computed vector embeddings."
)
@click.option(
    "--features",
    default=None,
    help="Column containing features. If specified, a features list view will be created. "
    "The column should be a list of feature strings, or a list of structs, one per feature, "
    "each with a 'feature' field and optional 'source' and 'index' fields.",
)
@click.option(
    "--split",
    default=[],
    multiple=True,
    help="Dataset split name(s) to load from Hugging Face datasets. Can be specified multiple times for multiple splits.",
)
@click.option(
    "--enable-projection/--disable-projection",
    "enable_projection",
    default=True,
    help="Compute embedding projections from text/image/vector data. If disabled without pre-computed projections, the embedding view will be unavailable.",
)
@click.option(
    "--model",
    default=None,
    help="Model name for generating embeddings (e.g., 'all-MiniLM-L6-v2').",
)
@click.option(
    "--trust-remote-code",
    is_flag=True,
    default=False,
    help="Allow execution of remote code when loading models from Hugging Face Hub.",
)
@click.option(
    "--batch-size",
    type=int,
    default=None,
    help="Batch size for processing embeddings (default: 32 for text, 16 for images). Larger values use more memory but may be faster.",
)
@click.option(
    "--embedder",
    type=str,
    default=None,
    help="Embedding backend: 'sentence-transformers' (default for text), 'transformers' (default for image/audio), or 'litellm' (API-based).",
)
@click.option(
    "--api-key",
    type=str,
    default=None,
    help="API key for litellm embedding provider.",
)
@click.option(
    "--api-base",
    type=str,
    default=None,
    help="API endpoint for litellm embedding provider.",
)
@click.option(
    "--dimensions",
    type=int,
    default=None,
    help="Number of dimensions for output embeddings (litellm only, supported by OpenAI text-embedding-3+).",
)
@click.option(
    "--max-concurrency",
    type=int,
    default=None,
    help="Maximum number of concurrent embedding batches. Use 1 for local servers like Ollama to avoid memory issues.",
)
@click.option(
    "--x",
    "x_column",
    help="Column containing pre-computed X coordinates for the embedding view.",
)
@click.option(
    "--y",
    "y_column",
    help="Column containing pre-computed Y coordinates for the embedding view.",
)
@click.option(
    "--neighbors",
    "neighbors_column",
    help='Column containing pre-computed nearest neighbors in format: {"ids": [n1, n2, ...], "distances": [d1, d2, ...]}. IDs should be zero-based row indices.',
)
@click.option(
    "--pagerank",
    "pagerank_column",
    default=None,
    is_flag=False,
    flag_value="__compute__",
    help="Compute PageRank scores from the neighbor graph, or specify a column containing pre-computed scores. Automatically computed when --image is specified.",
)
@click.option(
    "--degree",
    "compute_degree",
    is_flag=True,
    default=False,
    help="Compute degree centrality from the neighbor graph (adds in_degree, out_degree, and degree columns).",
)
@click.option(
    "--kcore",
    "compute_kcore",
    is_flag=True,
    default=False,
    help="Compute k-core (in-degree core) numbers from the neighbor graph (adds a kcore column).",
)
@click.option(
    "--clustering",
    "compute_clustering",
    is_flag=True,
    default=False,
    help="Compute the local clustering coefficient from the neighbor graph (adds a clustering column).",
)
@click.option(
    "--query",
    default=None,
    type=str,
    help="Use the result of the given SQL query as input data. In the query, you may refer to the original data as 'data'.",
)
@click.option(
    "--sample",
    default=None,
    type=int,
    help="Number of random samples to draw from the dataset. Useful for large datasets. If query is specified, sampling applies after the query.",
)
@click.option(
    "--umap-n-neighbors",
    type=int,
    help="Number of neighbors to consider for UMAP dimensionality reduction (default: 15).",
)
@click.option(
    "--umap-min-dist",
    type=float,
    help="The min_dist parameter for UMAP.",
)
@click.option(
    "--umap-metric",
    default="cosine",
    help="Distance metric for UMAP computation (default: 'cosine').",
)
@click.option(
    "--umap-random-state", type=int, help="Random seed for reproducible UMAP results."
)
@click.option(
    "--table",
    "extra_tables",
    type=(str, str),
    multiple=True,
    help="Load an additional table. Format: --table NAME PATH (e.g., --table topics topics.parquet). Can be specified multiple times.",
)
@click.option(
    "--table-relation",
    "table_relations",
    type=(str, str),
    multiple=True,
    help="Declare how an additional table joins to the main table, for cross-table filtering. "
    "Format: --table-relation NAME 'KV', where KV is semicolon-separated key=value pairs describing "
    "the relation: mainKey (join expression over the main table), key (join column on this table). "
    "Wrap an expression in UNNEST(...) when the key is list-valued (e.g. a list/struct-list column). "
    "NAME must match a --table NAME. "
    "Example: --table-relation features "
    "'mainKey=UNNEST(list_transform(features, lambda __el: __el.feature));key=feature'. "
    "Can be specified multiple times.",
)
@click.option(
    "--duckdb",
    type=str,
    default="server",
    help="DuckDB connection mode: 'wasm' (run in browser), 'server' (run on this server), or the URI of a remote server that accepts Mosaic REST queries (starting with 'http://' or 'https://').",
)
@click.option(
    "--host",
    default="localhost",
    help="Host address for the web server (default: localhost).",
)
@click.option(
    "--port", default=5055, help="Port number for the web server (default: 5055)."
)
@click.option(
    "--auto-port/--no-auto-port",
    "enable_auto_port",
    default=True,
    help="Automatically find an available port if the specified port is in use.",
)
@click.option(
    "--cors",
    default=None,
    is_flag=False,
    flag_value="",
    help="Allow cross-origin requests. Use --cors to allow all origins, or --cors http://example.com for a specific domain (or a comma-separated list of domains).",
)
@click.option(
    "--static", type=str, help="Custom path to frontend static files directory."
)
@click.option(
    "--export-application",
    type=str,
    help="Export the visualization as a standalone web application to the specified path. "
    "Use a .zip extension for a ZIP archive, or any other path to export to a folder.",
)
@click.option(
    "--export-metadata",
    type=JSONParamType(),
    default=None,
    help="Custom metadata to merge into the exported metadata.json. "
    'Pass a JSON string (e.g., \'{"database": {"datasetUrl": "https://..."}}\') '
    "or a path to a JSON file.",
)
@click.option(
    "--with",
    "with_modules",
    default=[],
    multiple=True,
    help="Import the given Python module before loading data. For example, you can use this to import fsspec filesystems. Can be specified multiple times to import multiple modules.",
)
@click.option(
    "--point-size",
    type=float,
    default=None,
    help="Size of points in the embedding view (default: automatically calculated based on density).",
)
@click.option(
    "--category",
    type=str,
    default=None,
    help="Column name to color points by category in the default embedding view.",
)
@click.option(
    "--stop-words",
    type=str,
    default=None,
    help="Path to a file containing stop words to exclude from the text embedding. The file should be a table with column 'word'",
)
@click.option(
    "--labels",
    type=str,
    default=None,
    help="Labels for the embedding view: 'automatic' (default) to generate labels automatically, 'disabled' to disable automatic labels, "
    "or a path to a file containing labels. The file should be a table with columns 'x', 'y', 'content' (the label text), and optionally 'level' and 'priority'; "
    'the embedding view shows these labels instead of automatically generated labels. This determines the labels of embedding views without explicit layers, and of the default labels layer (e.g., in the layer presets); labels layers can refer to the provided labels as "$labels".',
)
@click.option(
    "--state",
    "initial_state",
    type=JSONParamType(),
    default=None,
    help="Initial app state (charts, layouts, column styles, ...), as exported from the app. "
    "Pass a JSON string or a path to a JSON file. If the state contains charts, "
    "they replace the default charts.",
)
@click.option(
    "--mcp/--no-mcp",
    "enable_mcp",
    default=False,
    help="Enable MCP (Model Context Protocol) server endpoints for external tool integration.",
)
@click.version_option(version=__version__, package_name="embedding_atlas")
def main(
    inputs,
    text: str | None,
    image: str | None,
    audio: str | None,
    vector: str | None,
    features: str | None,
    split: list[str] | None,
    enable_projection: bool,
    model: str | None,
    trust_remote_code: bool,
    batch_size: int | None,
    embedder: str | None,
    api_key: str | None,
    api_base: str | None,
    dimensions: int | None,
    max_concurrency: int | None,
    x_column: str | None,
    y_column: str | None,
    neighbors_column: str | None,
    pagerank_column: str | None,
    compute_degree: bool,
    compute_kcore: bool,
    compute_clustering: bool,
    query: str | None,
    sample: int | None,
    umap_n_neighbors: int | None,
    umap_min_dist: float | None,
    umap_metric: str | None,
    umap_random_state: int | None,
    extra_tables: list[tuple[str, str]] | None,
    table_relations: list[tuple[str, str]] | None,
    static: str | None,
    duckdb: str,
    host: str,
    port: int,
    enable_auto_port: bool,
    cors: str | None,
    export_application: str | None,
    export_metadata: dict | None,
    with_modules: list[str] | None,
    point_size: float | None,
    category: str | None,
    stop_words: str | None,
    labels: str | None,
    initial_state: dict | None,
    enable_mcp: bool,
):
    apply_logging_config()

    if with_modules is not None:
        import_modules(with_modules)

    df = load_datasets(inputs, splits=split, query=query, sample=sample)

    print(df)

    additional_tables = {}

    if extra_tables is not None:
        for name, path in extra_tables:
            additional_tables[name] = load_datasets([path])

    # Give every additional table a synthetic row id (mirroring the main table)
    # so it can be registered in the UI even without a declared relation. Then
    # attach any --table-relation, whose KV maps directly to the join relation.
    additional_tables_meta = {}
    for name, adf in additional_tables.items():
        aux_id = find_column_name(adf.columns, "__row_index__")
        adf[aux_id] = range(adf.shape[0])
        additional_tables_meta[name] = {"id": aux_id}
    if table_relations is not None:
        for name, kv in table_relations:
            if name not in additional_tables:
                raise click.BadParameter(
                    f"--table-relation {name!r} has no matching --table {name!r}"
                )
            # Validate keys/values in parse_kv so a typo (e.g. `mainkey`) or a
            # blank value fails loudly instead of silently falling back to the
            # id-column join (a wrong but non-erroring cross-table filter).
            try:
                relation = parse_kv(
                    kv, allowed_keys={"mainKey", "key"}, allow_empty_values=False
                )
            except ValueError as e:
                raise click.BadParameter(f"--table-relation {name!r}: {e}")
            additional_tables_meta[name]["relation"] = relation

    if enable_projection and (x_column is None or y_column is None):
        # No x, y column selected, first see if text/image/vectors column is specified, if not, ask for it
        if text is None and image is None and audio is None and vector is None:
            selected_column = prompt_for_column(
                df, "Select a column you want to run the embedding on"
            )
        else:
            selected_column = None
        umap_args = {}
        if umap_min_dist is not None:
            umap_args["min_dist"] = umap_min_dist
        if umap_n_neighbors is not None:
            umap_args["n_neighbors"] = umap_n_neighbors
        if umap_random_state is not None:
            umap_args["random_state"] = umap_random_state
        if umap_metric is not None:
            umap_args["metric"] = umap_metric
        # Run embedding and projection
        if (
            text is not None
            or image is not None
            or audio is not None
            or vector is not None
            or selected_column is not None
        ):
            from .projection import compute_projection

            x_column = find_column_name(df.columns, "projection_x")
            y_column = find_column_name(df.columns, "projection_y")
            if neighbors_column is None:
                neighbors_column = find_column_name(df.columns, "__neighbors")
                new_neighbors_column = neighbors_column
            else:
                # If neighbors_column is already specified, don't overwrite it.
                new_neighbors_column = None

            # Determine modality and input column
            if vector is not None:
                modality = "vector"
                input_column = vector
            elif image is not None:
                modality = "image"
                input_column = image
            elif audio is not None:
                modality = "audio"
                input_column = audio
            elif text is not None:
                modality = "text"
                input_column = text
            elif selected_column is not None:
                modality = "auto"
                input_column = selected_column
            else:
                raise RuntimeError("unreachable")

            # Build embedder_args from CLI options
            embedder_args = {}
            if trust_remote_code:
                embedder_args["trust_remote_code"] = True
            if api_key is not None:
                embedder_args["api_key"] = api_key
            if api_base is not None:
                embedder_args["api_base"] = api_base
            if dimensions is not None:
                embedder_args["dimensions"] = dimensions
            # Pass embedder directly; compute_projection handles defaults and validation
            df = compute_projection(
                df,
                inputs=input_column,
                modality=modality,
                x=x_column,
                y=y_column,
                neighbors=new_neighbors_column,
                embedder=embedder,
                model=model,
                batch_size=batch_size,
                max_concurrency=max_concurrency,
                embedder_args=embedder_args or None,
                umap_args=umap_args or None,
            )

    id_column = find_column_name(df.columns, "__row_index__")
    df[id_column] = range(df.shape[0])

    stop_words_resolved = None
    if stop_words is not None:
        stop_words_df = load_pandas_data(stop_words)
        stop_words_resolved = stop_words_df["word"].to_list()

    labels_resolved = None
    if labels in LABELS_KEYWORDS:
        labels_resolved = labels
    elif labels is not None:
        labels_df = load_pandas_data(labels)
        labels_resolved = labels_df.to_dict("records")

    # Compute PageRank from neighbor graph when requested or when --image is specified
    should_compute_pagerank = (pagerank_column == "__compute__") or (
        image is not None and pagerank_column is None
    )
    if (
        should_compute_pagerank
        and neighbors_column is not None
        and neighbors_column in df.columns
    ):
        from embedding_atlas.graph_metrics import compute_pagerank_column

        logger.info("Computing PageRank scores from neighbor graph...")
        pagerank_column = find_column_name(df.columns, "pagerank")
        df[pagerank_column] = compute_pagerank_column(df, neighbors=neighbors_column)
    elif pagerank_column == "__compute__":
        logger.warning("Cannot compute PageRank: no neighbor data available.")
        pagerank_column = None

    # Compute optional per-point graph metrics from the neighbor graph.
    requested_metrics = [
        name
        for name, enabled in {
            "degree": compute_degree,
            "kcore": compute_kcore,
            "clustering": compute_clustering,
        }.items()
        if enabled
    ]
    if requested_metrics:
        if neighbors_column is not None and neighbors_column in df.columns:
            from .graph_metrics import (
                compute_clustering_column,
                compute_degree_columns,
                compute_kcore_column,
            )

            # Each metric maps to the column name(s) it produces and a thunk
            # returning that many per-row arrays (degree yields three).
            metric_specs = {
                "degree": (
                    ["in_degree", "out_degree", "degree"],
                    lambda: compute_degree_columns(df, neighbors=neighbors_column),
                ),
                "kcore": (
                    ["kcore"],
                    lambda: (compute_kcore_column(df, neighbors=neighbors_column),),
                ),
                "clustering": (
                    ["clustering"],
                    lambda: (
                        compute_clustering_column(df, neighbors=neighbors_column),
                    ),
                ),
            }
            for name in requested_metrics:
                bases, compute = metric_specs[name]
                logger.info(f"Computing {name} from neighbor graph...")
                for base, values in zip(bases, compute()):
                    df[find_column_name(df.columns, base)] = values
        else:
            logger.warning(
                f"Cannot compute graph metrics ({', '.join(requested_metrics)}): "
                "no neighbor data available."
            )

    props = make_embedding_atlas_props(
        row_id=id_column,
        x=x_column,
        y=y_column,
        neighbors=neighbors_column,
        importance=pagerank_column,
        text=text,
        image=image,
        features=features,
        point_size=point_size,
        category=category,
        stop_words=stop_words_resolved,
        labels=labels_resolved,
        initial_state=initial_state,
        additional_tables=additional_tables_meta or None,
    )

    metadata = {
        "props": props,
    }

    # The identifier scopes the cache of the viewer (e.g., automatic labels), whose keys
    # don't include the data, so it must change when the data does. Skip the vectors and
    # neighbors: they are slow to hash, and labels are not generated from them.
    fingerprints = [
        dataframe_fingerprint(
            df.drop(columns=[vector, neighbors_column], errors="ignore")
        ),
        {name: dataframe_fingerprint(adf) for name, adf in additional_tables.items()},
    ]
    identifier = sha256_hexdigest(
        [__version__, inputs, metadata, fingerprints], scope="DataSource"
    )
    dataset = DataSource(identifier, df, metadata, additional_tables=additional_tables)

    if static is None:
        static = (Path(__file__).parent / "static").resolve().as_posix()

    if export_application is not None:
        if export_application.endswith(".zip"):
            with open(export_application, "wb") as f:
                f.write(dataset.make_archive(static, export_metadata))
        else:
            dataset.export_to_folder(static, export_application, export_metadata)
        return

    # Parse CORS configuration
    cors_config = False
    if cors is not None:
        if cors == "":
            # --cors flag without value means allow all origins
            cors_config = True
        else:
            # --cors=domain1.com,domain2.com means specific domains
            cors_config = [
                domain.strip() for domain in cors.split(",") if domain.strip()
            ]

    app = make_server(
        dataset,
        static_path=static,
        duckdb_uri=duckdb,
        mcp=enable_mcp,
        cors=cors_config,
    )

    if enable_auto_port:
        new_port = find_available_port(port, max_attempts=10, host=host)
        if new_port != port:
            logger.info(f"Port {port} is not available, using {new_port}")
    else:
        new_port = port

    print()
    print(click.style("-" * 79, dim=True))
    print()
    print(
        f"  {click.style('🚀 Embedding Atlas', fg='green', bold=True)}  {click.style('v' + __version__, fg='green')}"
    )
    print()
    print(f"  ➜ URL: {click.style(f'http://{host}:{new_port}', fg='cyan', bold=True)}")
    print(
        click.style(
            "  ➜ Network: use --host to expose, use --cors to enable cross-origin requests",
            dim=True,
        )
    )
    if enable_mcp:
        print(
            f"  ➜ MCP server: {click.style(f'http://{host}:{new_port}/mcp', fg='blue')}"
        )
    else:
        print(click.style("  ➜ MCP server: use --mcp to enable", dim=True))
    print(click.style("  ➜ Press CTRL+C to quit", dim=True))
    print()
    print(click.style("-" * 79, dim=True))

    uvicorn.run(
        app, port=new_port, host=host, access_log=False, log_level=logging.ERROR
    )


if __name__ == "__main__":
    main()

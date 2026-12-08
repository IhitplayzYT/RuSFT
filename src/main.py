from __future__ import annotations
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from loguru import logger
SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
import helper
from data_pipeline import DATA_DIR
from config import Config

def _moe_main():
    import moe_main
    return moe_main

def _rag_data_loader():
    from RAG import RAGDataLoader
    return RAGDataLoader


def _add_collection_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--sources",nargs="+",choices=["linux", "rust", "go", "networking", "books", "all"],default=["all"],help="Sources to download (default: all)")
    parser.add_argument("--rfc-count", type=int, default=50, help="Number of recent RFCs to download")
    parser.add_argument("--external-books", type=Path, default=None, help="Directory containing PDF books")
    parser.add_argument("--skip-pull", action="store_true", help="Use data already on disk")
    parser.add_argument("--skip-ingest", action="store_true", help="Do not rebuild the corpus JSONL")
    parser.add_argument("--output",type=Path,default=DATA_DIR / "training_dataset.jsonl",help="Output corpus JSONL path")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RuSFT data and Mixture-of-Experts pipeline",
        epilog=("Stages: collect source files, index a corpus into topic vector databases, ""train selected models, then run inference. The legacy '--sources ...' form ""still runs the collection stage."),
    )
    commands = parser.add_subparsers(dest="command")

    collect = commands.add_parser("collect", help="Download and ingest source documents")
    _add_collection_arguments(collect)

    index = commands.add_parser("index", help="Chunk a corpus and write topic vector databases")
    index.add_argument("--config", default="./config/moe_config.toml")
    index.add_argument("--data", required=True, help="Corpus JSONL file or document directory")
    index.add_argument("--topic", help="Force all documents into this enabled topic")
    index.add_argument("--chunk-size", type=int, default=500)
    index.add_argument("--chunk-overlap", type=int, default=50)

    setup = commands.add_parser("setup", help="Create config and output directories")
    setup.add_argument("--config", default="./config/moe_config.toml")
    setup.add_argument("--create-config", action="store_true")

    train = commands.add_parser("train", help="Train experts, router, and/or PPO policy")
    _add_training_arguments(train)

    infer = commands.add_parser("infer", help="Run routed inference with optional RAG")
    infer.add_argument("--config", default="./config/moe_config.toml")
    infer.add_argument("--query", required=True)
    rag_group = infer.add_mutually_exclusive_group()
    rag_group.add_argument("--use-rag", dest="use_rag", action="store_true")
    rag_group.add_argument("--no-rag", dest="use_rag", action="store_false")
    infer.set_defaults(use_rag=True)
    infer.add_argument("--output")

    pipeline = commands.add_parser(
        "pipeline",
        help="Collect documents, index them, and optionally train the MoE system",
    )
    _add_collection_arguments(pipeline)
    pipeline.add_argument("--config", default="./config/moe_config.toml")
    pipeline.add_argument("--skip-index", action="store_true", help="Do not add the corpus to vector databases")
    pipeline.add_argument("--topic", help="Force all indexed corpus records into this enabled topic")
    pipeline.add_argument("--chunk-size", type=int, default=500)
    pipeline.add_argument("--chunk-overlap", type=int, default=50)
    pipeline.add_argument("--train", action="store_true", help="Train the router after indexing")
    pipeline.add_argument("--train-sft", action="store_true", help="Also run SFT from --sft-data-dir")
    pipeline.add_argument("--train-ppo", action="store_true", help="Also run PPO from --ppo-data-dir")
    pipeline.add_argument("--sft-data-dir", default="./data/training/sft")
    pipeline.add_argument("--ppo-data-dir", default="./data/training/ppo")
    pipeline.add_argument("--skip-router", action="store_true", help="Skip router training")

    return parser


def _add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default="./config/moe_config.toml")
    parser.add_argument("--sft-only", action="store_true")
    parser.add_argument("--ppo-only", action="store_true")
    parser.add_argument("--router-only", action="store_true")
    parser.add_argument("--skip-sft", action="store_true")
    parser.add_argument("--skip-ppo", action="store_true")
    parser.add_argument("--skip-router", action="store_true")
    parser.add_argument("--sft-data-dir", default="./data/training/sft")
    parser.add_argument("--ppo-data-dir", default="./data/training/ppo")


def _load_config(config_path: str) -> Any:
    path = Path(config_path)
    if path.exists(): return Config.from_toml(str(path))
    logger.warning(f"Config file not found at {path}; using defaults")
    return Config.get_default_config()


def collect_data(args: Any) -> Path:
    sources = list(args.sources)
    if "all" in sources: sources = ["linux", "rust", "go", "networking", "books"]
    if not args.skip_pull:
        if "linux" in sources: helper.pull_linux_data()
        if "rust" in sources: helper.pull_rust_data()
        if "go" in sources: helper.pull_go_data()
        if "networking" in sources: helper.pull_networking_data(rfc_count=args.rfc_count)
        if "books" in sources or args.external_books: helper.process_external_books(args.external_books)
    output_path = Path(args.output)
    if not args.skip_ingest:
        data_sources = helper.ingest_all_data()
        if not data_sources: raise RuntimeError("No source data was found to ingest")
        dataset_path = helper.create_training_dataset(data_sources, output_path)
        if dataset_path is None: raise RuntimeError(f"Failed to create corpus at {output_path}")
        output_path = Path(dataset_path)
    elif not output_path.is_file(): raise FileNotFoundError(f"--skip-ingest was used but corpus does not exist: {output_path}")
    logger.info(f"Corpus ready: {output_path}")
    return output_path

def _topic_for_source(source: str, topic_names: list[str]) -> str:
    key = Path(source).stem.lower()
    normalized_names = {name.lower(): name for name in topic_names}
    if key in normalized_names:
        return normalized_names[key]

    aliases = {"linux": "coding","rust": "coding","go": "coding","networking": "networking","books": "general"}
    preferred = aliases.get(key)
    if preferred and preferred in normalized_names: return normalized_names[preferred]
    if "general" in normalized_names: return normalized_names["general"]
    if "coding" in normalized_names: return normalized_names["coding"]
    return topic_names[0]

def index_corpus(data_path: str | Path,config_path: str,topic: str | None = None,chunk_size: int = 500,chunk_overlap: int = 50) -> dict[str, int]:
    config = _load_config(config_path)
    vector_db = _moe_main().create_vector_wrangler(config)
    enabled_topics = vector_db.topic_names
    if topic and topic not in enabled_topics: raise ValueError(f"Topic {topic!r} is not enabled. Enabled topics: {', '.join(enabled_topics)}")

    source_path = Path(data_path)
    loader = _rag_data_loader()()
    if source_path.is_file() and source_path.suffix.lower() == ".jsonl": documents = loader.load_documents_from_jsonl(str(source_path))
    elif source_path.is_dir(): documents = loader.load_documents_from_directory(str(source_path))
    else: raise FileNotFoundError(f"Corpus must be a JSONL file or directory: {source_path}")
    if not documents: raise ValueError(f"No indexable documents found in {source_path}")

    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in enabled_topics}
    for position, document in enumerate(documents):
        metadata = dict(document.get("metadata") or {})
        source = str(document.get("source") or metadata.get("source") or "general")
        target_topic = topic or _topic_for_source(source, enabled_topics)
        metadata.setdefault("source", source)
        if document.get("file_path"):
            metadata.setdefault("file_path", document["file_path"])
        if document.get("source"):
            metadata.setdefault("source_family", document["source"])
        document_id = document.get("id") or document.get("file_path") or f"{source}_{position}"
        grouped[target_topic].append({"id": str(document_id), "text": document["text"], "metadata": metadata})
    indexed: dict[str, int] = {}
    for topic_name, topic_documents in grouped.items():
        if not topic_documents: continue
        chunks = loader.chunk_documents(topic_documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for chunk in chunks: vector_db.add_topic_db(topic_name,chunk["text"],metadata=chunk.get("metadata"),entry_id=chunk.get("id"))
        indexed[topic_name] = len(chunks)
    vector_db.save_all()
    logger.info(f"Indexed chunks by topic: {indexed}")
    return indexed


def _training_namespace(args: Any) -> SimpleNamespace: return SimpleNamespace(config=args.config,sft_data_dir=args.sft_data_dir,ppo_data_dir=args.ppo_data_dir,sft_only=False,ppo_only=False,router_only=False,skip_sft=getattr(args, "skip_sft", True),skip_ppo=getattr(args, "skip_ppo", True),skip_router=getattr(args, "skip_router", False))

def run_pipeline(args: Any) -> None:
    corpus_path = collect_data(args)
    if not args.skip_index: index_corpus(data_path=corpus_path,config_path=args.config,topic=args.topic,chunk_size=args.chunk_size,chunk_overlap=args.chunk_overlap)
    should_train = args.train or args.train_sft or args.train_ppo
    if should_train:
        train_args = _training_namespace(args)
        train_args.skip_sft = not args.train_sft
        train_args.skip_ppo = not args.train_ppo
        _moe_main().train_system(train_args)
    logger.info("Pipeline stages completed")

def main(argv: list[str] | None = None) -> None:
    helper.setup_logging()
    input_args = list(sys.argv[1:] if argv is None else argv)
    commands = {"collect", "index", "setup", "train", "infer", "pipeline", "-h", "--help"}
    if not input_args or input_args[0] not in commands: input_args.insert(0, "collect")
    args = build_parser().parse_args(input_args)

    if args.command == "collect": collect_data(args)
    elif args.command == "index": index_corpus(args.data, args.config, args.topic, args.chunk_size, args.chunk_overlap)
    elif args.command == "setup": _moe_main().setup_system_command(args)
    elif args.command == "train": _moe_main().train_system(args)
    elif args.command == "infer": _moe_main().run_inference(args)
    elif args.command == "pipeline": run_pipeline(args)
    else: build_parser().print_help()

if __name__ == "__main__": main()
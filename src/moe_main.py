import sys
import argparse
import csv
import json
from pathlib import Path
from loguru import logger
import torch
sys.path.insert(0, str(Path(__file__).parent))
from model import MoEModel, TopicConfig 
from vectors import VectorDBWrangler
from train import MoETrainer, SFTConfig, PPOConfig, create_router_training_data
from RAG import RAGConfig, create_rag_system, RAGDataLoader
from config import Config, create_default_config_file

def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="MoE System Training and Inference")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    train_parser = subparsers.add_parser("train", help="Train the MoE system")
    train_parser.add_argument("--config", type=str, default="./config/moe_config.toml",help="Path to configuration file")
    train_parser.add_argument("--sft-only", action="store_true",help="Only run SFT training")
    train_parser.add_argument("--ppo-only", action="store_true",help="Only run PPO training")
    train_parser.add_argument("--router-only", action="store_true",help="Only train router")
    train_parser.add_argument("--skip-sft", action="store_true",help="Skip SFT training")
    train_parser.add_argument("--skip-ppo", action="store_true",help="Skip PPO training")
    train_parser.add_argument("--skip-router", action="store_true",help="Skip router training")
    train_parser.add_argument("--sft-data-dir", type=str, default="./data/training/sft", help="Training data directory; supports per-topic JSON, JSONL, or CSV files")
    train_parser.add_argument("--ppo-data-dir", type=str, default="./data/training/ppo", help="PPO prompt data directory; supports per-topic JSON, JSONL, or CSV files")
    infer_parser = subparsers.add_parser("infer", help="Run inference")
    infer_parser.add_argument("--config", type=str, default="./config/moe_config.toml",help="Path to configuration file")
    infer_parser.add_argument("--query", type=str, required=True,help="Query to process")
    infer_parser.add_argument("--use-rag", action="store_true", default=True,help="Use RAG for inference")
    infer_parser.add_argument("--output", type=str, default=None,help="Output file for results")
    setup_parser = subparsers.add_parser("setup", help="Setup the MoE system")
    setup_parser.add_argument("--config", type=str, default="./config/moe_config.toml",help="Path to configuration file")
    setup_parser.add_argument("--create-config", action="store_true",help="Create default configuration file")
    data_parser = subparsers.add_parser("load-data", help="Load data into vector DBs")
    data_parser.add_argument("--config", type=str, default="./config/moe_config.toml",help="Path to configuration file")
    data_parser.add_argument("--topic", type=str, required=True,help="Topic to load data for")
    data_parser.add_argument("--data-dir", type=str, required=True,help="Directory containing documents")
    data_parser.add_argument("--chunk-size", type=int, default=500,help="Chunk size for document splitting")
    data_parser.add_argument("--chunk-overlap", type=int, default=50, help="Character overlap between neighboring chunks")
    return parser.parse_args(argv)

def load_config(config_path: str) -> Config:
    path = Path(config_path)
    if path.exists(): return Config.from_toml(str(path))
    logger.warning(f"Config file not found: {path}, using defaults")
    return Config.get_default_config()

def create_vector_wrangler(config: Config) -> VectorDBWrangler:
    enabled_topics = [topic for topic in config.topics if topic.enabled]
    if not enabled_topics: raise ValueError("At least one topic must be enabled in the configuration")
    return VectorDBWrangler(topic_names=[topic.name for topic in enabled_topics],embed_dim=config.vector_db.embed_dim,base_db_path=config.vector_db.db_path,embedding_model=config.vector_db.embed_model,router_promotion_threshold=config.vector_db.promote_thresh,router_promotion_window=config.vector_db.promote_window)

def setup_system(config: Config) -> tuple[MoEModel, VectorDBWrangler]:
    logger.info("MoE setup started")
    if config.model.in_8bit and config.model.in_4bit: raise ValueError("Choose either 8 or 4 bit quantise not both")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using dev: {dev}")
    topic_configs = []
    for topic_config in config.topics:
        if not topic_config.enabled: continue
        topic_configs.append(TopicConfig(name=topic_config.name,model_path=topic_config.model_path or config.model.model,lora_path=topic_config.lora_path,vector_db_path=topic_config.db_path,enabled=True,weight=topic_config.weight))
    if not topic_configs: raise ValueError("Atleast 1 topic must be in config")
    model = MoEModel(topic_configs=topic_configs,embedding_dim=config.router.embed_dim,hidden_dim=config.router.hidden_dim,max_selected_experts=config.router.mx_experts,device=dev,load_8bit=config.model.in_8bit,load_4bit=config.model.in_4bit,lora_options={"rank": config.lora.rank,"alpha": config.lora.alpha,"target_modules": config.lora.trgt_mods,"dropout": config.lora.dropout,"bias": config.lora.bias})
    vdb = create_vector_wrangler(config)
    logger.info("MoE setup done")
    return model,vdb 

def _normalise_record(record: dict, source: Path) -> dict:
    q = record.get("prompt", record.get("instruction", record.get("query", record.get("input"))))
    resp = record.get("response", record.get("completion", record.get("output", record.get("answer"))))
    if q is None: raise ValueError(f"No query provided for training from {source}")
    norm = {"prompt": str(q)}
    if resp is not None: norm["response"] = str(resp)
    elif "context" in record: norm["response"] = str(record["context"])
    return norm

def load_training_data(data_dir: str, topics: list[str]) -> dict[str, list[dict[str, str]]]:
    """ Load training records from json/jsonl/csv """
    root = Path(data_dir)
    ret = {}
    for topic in topics:
        files = []
        topic_dir = root / topic
        if topic_dir.is_dir(): files.extend(p for p in topic_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl", ".csv"})
        for suffix in (".jsonl", ".json", ".csv"):
            candidate = root / f"{topic}{suffix}"
            if candidate.is_file(): files.append(candidate)
        records = []
        for src in sorted(set(files)):
            if src.suffix.lower() == ".jsonl":
                with src.open(encoding="utf-8") as stream:
                    for i, line in enumerate(stream, 1):
                        if not line.strip(): continue
                        try: row = json.loads(line)
                        except json.JSONDecodeError as exc: raise ValueError(f"Invalid JSON in JSONL file: {src} at line: {i} Error: {exc}")
                        records.append(_normalise_record(row, src))
            elif src.suffix.lower() == ".json":
                txt = json.loads(src.read_text(encoding="utf-8"))
                if isinstance(txt, dict): txt = txt.get("data", txt.get("examples", [txt]))
                if not isinstance(txt, list): raise ValueError(f"Expected list of records: {src}")
                records.extend(_normalise_record(row, src) for row in txt)
            else:
                with src.open(encoding="utf-8", newline="") as stream: records.extend(_normalise_record(row, src) for row in csv.DictReader(stream))
        if records: ret[topic] = records
    return ret

def train_system(args):
    logger.info("Starting MoE training")
    if Path(args.config).exists():
        config = Config.from_toml(args.config)
        logger.info(f"Loaded config: {args.config}")
    else:
        config = Config.get_default_config()
        logger.warning(f"Config: {args.config} not found, using defaults")

    topics = [topic.name for topic in config.topics if topic.enabled]
    sft_data = load_training_data(args.sft_data_dir, topics)
    ppo_data = load_training_data(args.ppo_data_dir, topics)
    do_sft = not args.skip_sft and not args.ppo_only and not args.router_only
    do_ppo = not args.skip_ppo and not args.sft_only and not args.router_only
    do_router = not args.skip_router and not args.sft_only and not args.ppo_only
    if do_sft and not sft_data: raise FileNotFoundError(f"No SFT records found: {args.sft_data_dir}")
    if do_sft and any("response" not in item for rows in sft_data.values() for item in rows): raise ValueError("Every SFT record must have response field")
    if do_ppo and not ppo_data: raise FileNotFoundError(f"No PPO records found: {args.ppo_data_dir}")
    if do_ppo and not config.ppo.reward_model_path: raise ValueError("PPO training requires reward_model_path to a checkpoint")
    sft_config = SFTConfig(output_dir=config.sft.output_dir,num_train_epochs=config.sft.n_epochs,per_device_train_batch_size=config.sft.per_dev_train_batch_sz,per_device_eval_batch_size=config.sft.per_dev_eval_batch_sz,gradient_accumulation_steps=config.sft.grad_accum_steps,learning_rate=config.sft.lr,warmup_steps=config.sft.warmup_steps,logging_steps=config.sft.log_freq,save_steps=config.sft.save_freq,eval_steps=config.sft.eval_steps,max_seq_length=config.sft.max_seq_len,fp16=config.sft.fp16,bf16=config.sft.bf16,gradient_checkpointing=config.sft.grad_checkpoint,lr_scheduler_type=config.sft.lr_scheduler,weight_decay=config.sft.w_decay,save_total_limit=config.sft.mx_saves)
    ppo_config = PPOConfig(output_dir=config.ppo.output_dir,learning_rate=config.ppo.lr,batch_size=config.ppo.batch_sz,mini_batch_size=config.ppo.mini_batch_sz,gradient_accumulation_steps=config.ppo.grad_accum_steps,ppo_epochs=config.ppo.ppo_epochs,kl_coef=config.ppo.kl_coef,cliprange=config.ppo.clip,max_grad_norm=config.ppo.max_grad_norm,reward_model_path=config.ppo.reward_model_path,max_length=config.ppo.max_length,generation_kwargs=config.ppo.generation_kwargs)
    router_config = {"learning_rate": config.router.lr,"weight_decay": config.router.w_decay,"scheduler_type": "cosine","warmup_steps": config.sft.warmup_steps}
    model, vdb = setup_system(config)
    trainer = MoETrainer(moe_model=model,vector_wrangler=vdb,sft_config=sft_config,ppo_config=ppo_config,router_config=router_config,device="cuda" if torch.cuda.is_available() else "cpu")
    router_data = create_router_training_data(vector_wrangler=vdb,moe_model=model,num_samples=100)
    if do_router and not router_data: raise ValueError("Router training needs VDB entries")
    trainer.train_full_pipeline(sft_data=sft_data,router_data=router_data,ppo_data=ppo_data,do_sft=do_sft,do_router=do_router,do_ppo=do_ppo)
    logger.info("Training completed")

def run_inference(args):
    logger.info("Started inference")
    config = load_config(args.config)
    model, vdb = setup_system(config)
    adapter_dir = Path(config.sft.output_dir) / "final"
    router_path = Path(config.sft.output_dir) / "router_final.pt"
    loaded = model.load_checkpoints(str(adapter_dir), str(router_path))
    logger.info(f"Loaded checkpoints: adapters={loaded['adapters']}, router={loaded['router']}")
    rag_sys = create_rag_system(moe_model=model,vector_wrangler=vdb,config=RAGConfig(top_k=config.rag.top_k,sim_thresh=config.rag.similarity_thresh,mx_ctx_l=config.rag.mx_ctx_len,use_rerank=config.rag.rerank,rerank_top_k=config.rag.rerank_top_k,mx_ctx_per=config.rag.mx_ctx_per_expert,fusion=config.rag.response_fusion))
    result = rag_sys.query(query=args.query,use_rag=args.use_rag)
    logger.info(f"Query: {args.query}")
    logger.info(f"Response: {result['combined_response']}")
    if args.output:
        with open(args.output, 'w') as f:
            f.write(f"Query: {args.query}\n")
            f.write(f"Response: {result['combined_response']}\n")
            f.write(f"\nExpert responses:\n")
            for expert_resp in result['expert_responses']: f.write(f"  - {expert_resp['expert_name']} (weight={expert_resp['weight']}): {expert_resp['response']}\n")
        logger.info(f"Results saved to {args.output}")
    return result

def setup_system_command(args):
    logger.info("Setting up MoE")
    if args.create_config:
        cfg = args.config
        create_default_config_file(cfg)
        logger.info(f"Created config at {cfg}")
    cfg = load_config(args.config)
    Path(cfg.vector_db.db_path).mkdir(parents=True, exist_ok=True)
    Path(cfg.sft.output_dir).mkdir(parents=True, exist_ok=True)
    Path(cfg.ppo.output_dir).mkdir(parents=True, exist_ok=True)
    logger.info("Setup complete")

def load_data_command(args):
    logger.info(f"Loading data for topic: {args.topic}")
    config = load_config(args.config)
    vdb = create_vector_wrangler(config)
    if args.topic not in vdb.topic_names: raise ValueError(f"Topic {args.topic!r} is not enabled in the config. Enabled topics: {', '.join(vdb.topic_names)}")
    loader = RAGDataLoader()
    data_path = Path(args.data_dir)
    if data_path.is_file() and data_path.suffix.lower() == ".jsonl": documents = loader.load_documents_from_jsonl(str(data_path))
    elif data_path.is_dir(): documents = loader.load_documents_from_directory(str(data_path))
    else: raise FileNotFoundError(f"Data path is not a directory or JSONL file: {data_path}")
    chunked_docs = loader.chunk_documents(documents=documents,chunk_size=args.chunk_size,chunk_overlap=args.chunk_overlap)
    ids = [vdb.add_topic_db(args.topic,doc["text"],metadata=doc.get("metadata"),entry_id=doc.get("id")) for doc in chunked_docs]
    logger.info(f"Loaded {len(ids)} chunks for topic {args.topic}")
    vdb.save_all()
    logger.info("Data loading complete")

if __name__ == "__main__":
    args = parse_args()
    if args.command == "train": train_system(args)
    elif args.command == "infer": run_inference(args)
    elif args.command == "setup": setup_system_command(args)
    elif args.command == "load-data": load_data_command(args)
    else:
        logger.error("No command specified. Use --help for usage information.")
        sys.exit(1)

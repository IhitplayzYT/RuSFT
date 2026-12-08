from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import json
from pathlib import Path
try: import toml
except ImportError:
    toml = None
    try: import tomllib
    except ImportError: import tomli as tomllib

@dataclass
class ModelConfig:
    model: str = "Qwen/Qwen3.5-8B-Instruct"
    in_8bit: bool = True
    in_4bit: bool = False
    dev: str = "cuda"

@dataclass
class LoRAConfig:
    rank: int = 16  
    alpha: int = 32   # alpha = 2 * rank
    dropout: float = 0.05
    trgt_mods: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    bias: str = "none"

@dataclass
class RouterConfig:
    embed_dim: int = 384
    hidden_dim: int = 256
    mx_experts: int = 3 # 3 max experts per request
    dropout: float = 0.1
    lr: float = 0.001
    w_decay: float = 0.01


@dataclass
class VectorDBConfig:
    embed_dim: int = 384
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    db_path: str = "./data/vector_dbs"
    idx_type: str = "flat"
    promote_thresh: int = 10  # Min references to be promoted
    promote_window: int = 100 # The window in which min ref shoudl happen for promotion
    mx_router_entries: int = 10000


@dataclass
class RAGConfig:
    top_k: int = 20
    similarity_thresh: float = 0.7
    mx_ctx_len: int = 10000
    rerank: bool = True
    rerank_top_k: int = 8
    ctx_template: str = "Context: {context}\n\nQuestion: {question}"
    combine_ctxs: bool = True
    mx_ctx_per_expert: int = 3
    response_fusion: str = "synthesize"

@dataclass
class SFTConfig:
    output_dir: str = "./outputs/sft"
    n_epochs: int = 20
    per_dev_train_batch_sz: int = 4
    per_dev_eval_batch_sz: int = 4
    grad_accum_steps: int = 4
    lr: float = 0.0001
    warmup_steps: int = 100
    log_freq: int = 60 # Log after every 60s
    save_freq: int = 100
    eval_steps: int = 100
    max_seq_len: int = 512
    fp16: bool = True
    bf16: bool = False
    grad_checkpoint: bool = True
    lr_scheduler: str = "cosine"
    w_decay: float = 0.001
    mx_saves: int = 10


@dataclass
class PPOConfig:
    output_dir: str = "./outputs/ppo"
    lr: float = 0.000015
    batch_sz: int = 128
    mini_batch_sz: int = 16
    grad_accum_steps: int = 4
    ppo_epochs: int = 4
    kl_coef: float = 0.1
    clip: float = 0.2
    max_grad_norm: float = 1.0
    reward_model_path: Optional[str] = None
    max_length: int = 512
    generation_kwargs: Dict[str, Any] = field(default_factory=lambda: {"max_new_tokens": 2048,"temperature": 0.7,"top_p": 0.9,"do_sample": True})


@dataclass
class TopicConfig:
    name: str
    model_path: Optional[str] = None
    lora_path: Optional[str] = None
    db_path: Optional[str] = None
    enabled: bool = True
    weight: float = 1.0


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)
    rag: RAGConfig = field(default_factory=RAGConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    topics: List[TopicConfig] = field(default_factory=list)
    
    @classmethod
    def from_toml(cls, config_path: str) -> "Config":
        config_path = Path(config_path)
        if not config_path.exists(): raise FileNotFoundError(f"Config file not found: {config_path}")
        if toml is not None: data = toml.load(config_path)
        else:
            with config_path.open("rb") as stream: data = tomllib.load(stream)
        def aliases(section, mapping):
            values = dict(data.get(section, {}))
            for old, new in mapping.items():
                if old in values:
                    if new not in values: values[new] = values[old]
                    values.pop(old)
            return values
        model = aliases("model", {"base_model": "model", "load_in_8bit": "in_8bit", "load_in_4bit": "in_4bit", "device": "dev"})
        lora = aliases("lora", {"r": "rank", "lora_alpha": "alpha", "target_modules": "trgt_mods", "lora_dropout": "dropout"})
        router = aliases("router", {"embedding_dim": "embed_dim", "max_selected_experts": "mx_experts", "learning_rate": "lr", "weight_decay": "w_decay"})
        vector_db = aliases("vector_db", {"embedding_dim": "embed_dim", "embedding_model": "embed_model", "base_db_path": "db_path", "index_type": "idx_type", "promotion_threshold": "promote_thresh", "promotion_window": "promote_window", "max_router_entries": "mx_router_entries"})
        rag = aliases("rag", {"similarity_threshold": "similarity_thresh", "max_context_length": "mx_ctx_len", "use_reranking": "rerank", "max_context_per_expert": "mx_ctx_per_expert"})
        sft = aliases("sft", {"num_train_epochs": "n_epochs", "per_device_train_batch_size": "per_dev_train_batch_sz", "per_device_eval_batch_size": "per_dev_eval_batch_sz", "gradient_accumulation_steps": "grad_accum_steps", "learning_rate": "lr", "max_seq_length": "max_seq_len", "gradient_checkpointing": "grad_checkpoint", "lr_scheduler_type": "lr_scheduler", "weight_decay": "w_decay", "save_total_limit": "mx_saves"})
        ppo = aliases("ppo", {"learning_rate": "lr", "batch_size": "batch_sz", "mini_batch_size": "mini_batch_sz", "gradient_accumulation_steps": "grad_accum_steps", "cliprange": "clip"})
        topics = []
        for raw in data.get("topics", []):
            table = dict(raw)
            if "vector_db_path" in table:
                if "db_path" not in table: table["db_path"] = table["vector_db_path"]
                table.pop("vector_db_path")
            topics.append(TopicConfig(**table))
        return cls(model=ModelConfig(**model),lora=LoRAConfig(**lora),router=RouterConfig(**router),vector_db=VectorDBConfig(**vector_db),rag=RAGConfig(**rag),sft=SFTConfig(**sft),ppo=PPOConfig(**ppo),topics=topics)

    def to_toml(self, save_path: str):
        pth = Path(save_path)
        pth.parent.mkdir(parents=True, exist_ok=True)
        data = {"model": self.model.__dict__,"lora": self.lora.__dict__,"router": self.router.__dict__,"vector_db": self.vector_db.__dict__,"rag": self.rag.__dict__,"sft": self.sft.__dict__,"ppo": self.ppo.__dict__,"topics": [topic.__dict__ for topic in self.topics]}
        if toml is not None:
            with open(pth, "w", encoding="utf-8") as f: toml.dump(data, f)
            return
            
    @classmethod
    def get_default_config(cls) -> "Config":
        cfg = cls()
        cfg.topics = [TopicConfig(name="coding"),TopicConfig(name="mathematics"),TopicConfig(name="science"),TopicConfig(name="general")]
        for topic in cfg.topics:
            if topic.model_path is None: topic.model_path = cfg.model.model
        return cfg

def create_default_config_file(save_path: str = "./config/moe_config.toml"):
    ret = Config.get_default_config()
    ret.to_toml(save_path)
    return ret 

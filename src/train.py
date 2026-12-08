import torch
import torch.nn as nn
import inspect
from torch.utils.data import Dataset, DataLoader
from transformers import (AutoTokenizer,TrainingArguments,Trainer,DataCollatorForLanguageModeling, PreTrainedModel, AutoModelForSequenceClassification, AutoModelForCausalLM, get_scheduler)
from peft import PeftModel
from datasets import Dataset as HFDataset
from typing import Dict, List, Optional, Any 
from dataclasses import dataclass, field
from loguru import logger
from tqdm import tqdm
from model import MoEModel, QwenExpert, Router
from vectors import VectorDBWrangler
import math
import os

try:
    from trl import PPOTrainer, PPOConfig as TRLPPOConfig, AutoModelForCausalLMWithValueHead
    _LEGACY_TRL_PPO = True
except ImportError:
    from trl.experimental.ppo import PPOTrainer, PPOConfig as TRLPPOConfig
    AutoModelForCausalLMWithValueHead = None
    _LEGACY_TRL_PPO = False

@dataclass
class SFTConfig:
    output_dir: str = "./outputs/sft"
    num_train_epochs: int = 3
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    warmup_steps: int = 100
    logging_steps: int = 10
    save_steps: int = 500
    eval_steps: int = 500
    max_seq_length: int = 512
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = True
    lr_scheduler_type: str = "cosine"
    weight_decay: float = 0.01
    save_total_limit: int = 3

@dataclass
class PPOConfig:
    output_dir: str = "./outputs/ppo"
    learning_rate: float = 1.41e-5
    batch_size: int = 128
    mini_batch_size: int = 16
    gradient_accumulation_steps: int = 4
    ppo_epochs: int = 4
    kl_coef: float = 0.1
    cliprange: float = 0.2
    max_grad_norm: float = 1.0
    reward_model_path: Optional[str] = None
    max_length: int = 512
    generation_kwargs: Dict[str, Any] = field(default_factory=lambda: {"max_new_tokens": 128,"temperature": 0.7,"top_p": 0.9,"do_sample": True})

class SFTDataset(Dataset):
    def __init__(self,data: List[Dict[str, str]],tokenizer: AutoTokenizer,max_seq_length: int = 512,topic: str = "general"):
        self.data = data
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.topic = topic
        self._preproc_data()
    
    def _preproc_data(self):
        self.processed_data = []
        for x in self.data:
            fmt = f"User: {x.get("prompt", "")}\nAssistant: {x.get("response", "")}"
            enc = self.tokenizer(fmt,truncation=True,max_length=self.max_seq_length,padding="max_length",return_tensors=None)
            self.processed_data.append({"input_ids": enc["input_ids"],"attention_mask": enc["attention_mask"],"labels": enc["input_ids"].copy() })
    def __len__(self): return len(self.processed_data)
    def __getitem__(self, idx): return self.processed_data[idx]

class PPODataset(Dataset):
    def __init__(self,data: List[Dict[str, str]],tokenizer: AutoTokenizer,max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        prompt = item.get("prompt", "")
        encodings = self.tokenizer(prompt,truncation=True,max_length=self.max_length,padding="max_length",return_tensors=None)
        return {"query": prompt,"input_ids": encodings["input_ids"],"attention_mask": encodings["attention_mask"]}

class SFTTrainer:
    def __init__(self,expert: QwenExpert,config: SFTConfig,topic: str):
        self.expert = expert
        self.config = config
        self.topic = topic
        self.model = expert.get_model()
        self.tokenizer = expert.get_tokenizer()
        self.trainer = None
        self.training_args = None
        self._setup_args()
    
    def _setup_args(self): 
        args = {"output_dir": f"{self.config.output_dir}/{self.topic}","num_train_epochs": self.config.num_train_epochs,"per_device_train_batch_size": self.config.per_device_train_batch_size,"per_device_eval_batch_size": self.config.per_device_eval_batch_size,"gradient_accumulation_steps": self.config.gradient_accumulation_steps,"learning_rate": self.config.learning_rate,"warmup_steps": self.config.warmup_steps,"logging_steps": self.config.logging_steps,"save_steps": self.config.save_steps,"eval_steps": self.config.eval_steps,"fp16": self.config.fp16 and torch.cuda.is_available(),"bf16": self.config.bf16 and torch.cuda.is_available(),"gradient_checkpointing": self.config.gradient_checkpointing,"lr_scheduler_type": self.config.lr_scheduler_type,"weight_decay": self.config.weight_decay,"save_total_limit": self.config.save_total_limit,"report_to": ["tensorboard"],"dataloader_num_workers": 0,"remove_unused_columns": False}
        # Suggested by AI due to the diff sig of TrainingArguments across version
        self._eval_strategy_arg = "eval_strategy" if "eval_strategy" in inspect.signature(TrainingArguments.__init__).parameters else "evaluation_strategy"
        args[self._eval_strategy_arg] = "no"
        self.training_args = TrainingArguments(**args)
    
    def train(self,train_data: List[Dict[str, str]],eval_data: Optional[List[Dict[str, str]]] = None):
        logger.info(f"Starting SFT for topic: {self.topic}")
        pth = f"{self.config.output_dir}/{self.topic}/final"
        train_df = SFTDataset(data=train_data,tokenizer=self.tokenizer,max_seq_length=self.config.max_seq_length,topic=self.topic)
        eval_df = None if not eval_data else SFTDataset(data=eval_data,tokenizer=self.tokenizer,max_seq_length=self.config.max_seq_length,topic=self.topic)
        collator = DataCollatorForLanguageModeling(tokenizer=self.tokenizer,mlm=False)
        if eval_df is not None: setattr(self.training_args, self._eval_strategy_arg, "steps")
        tok_member = "processing_class" if "processing_class" in inspect.signature(Trainer.__init__).parameters else "tokenizer"
        self.trainer = Trainer(**{"model": self.model,"args": self.training_args,"train_dataset": train_df,"eval_dataset": eval_df,"data_collator":collator,tok_member: self.tokenizer})
        self.trainer.train()
        logger.info(f"SFT training completed for topic {self.topic}")
        self.expert.save_lora(pth)
        logger.info(f"Saved SFT model to {pth}")
    
    def evaluate(self, eval_data: List[Dict[str, str]]):
        if not self.trainer: raise ValueError("SFTTrainer not inited")
        eval = SFTDataset(data=eval_data,tokenizer=self.tokenizer,max_seq_length=self.config.max_seq_length,topic=self.topic)
        res = self.trainer.evaluate(eval_dataset=eval)
        logger.info(f"Evaluation results({self.topic}): {res}")
        return res

class RouterTrainer:
    def __init__(self,router: Router,config: Dict[str, Any],device: str = "cuda"):
        self.router = router
        self.config = config
        self.device = device
        self.optimizer = self.scheduler = None
        self._setup_optimizer()
    
    def _setup_optimizer(self):
        learning_rate = self.config.get("learning_rate", 1e-3)
        weight_decay = self.config.get("weight_decay", 0.01)
        self.optimizer = torch.optim.AdamW(self.router.parameters(),lr=learning_rate,weight_decay=weight_decay)
        self.scheduler = None
    
    def train_epoch(self,train_loader: DataLoader,epoch: int) -> Dict[str, float]:
        self.router.train()
        t_loss = 0.0
        n_batches = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            q = batch["query_embedding"].to(self.device)
            i = batch["target_indices"].to(self.device)
            w = batch.get("target_weights")
            if w is not None: w = w.to(self.device)
            self.optimizer.zero_grad()
            loss = self.router.compute_router_loss(q,i,w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.router.parameters(), 1.0)
            self.optimizer.step()
            if self.scheduler is not None: self.scheduler.step()
            t_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({"loss": loss.item()})
        return {"loss": (t_loss / n_batches) if n_batches > 0 else 0.0}
    
    def evaluate(self,eval_loader: DataLoader) -> Dict[str, float]:
        self.router.eval()
        t_loss = 0.0
        n_batches = correct = t_pred = 0
        with torch.no_grad():
            for batch in eval_loader:
                q = batch["query_embedding"].to(self.device)
                i = batch["target_indices"].to(self.device)
                w = batch.get("target_weights")
                if w is not None: w = w.to(self.device)
                loss = self.router.compute_router_loss(q,i,w)
                t_loss += loss.item()
                n_batches += 1
                output = self.router(q)
                pred = output["expert_indices"]
                for idx in range(pred.shape[0]):
                    if pred[idx][0] in i[idx]: correct += 1
                    t_pred += 1
        return {"loss": t_loss / n_batches if n_batches > 0 else 0.0, "accuracy": correct / t_pred if t_pred > 0 else 0.0}
    
    def train(self,train_loader: DataLoader,eval_loader: Optional[DataLoader] = None,num_epochs: int = 10,save_path: Optional[str] = None):
        logger.info("Starting router training")
        t_steps = max(1, len(train_loader) * num_epochs)
        warmup_steps = max(0, int(self.config.get("warmup_steps", 0)))
        scheduler = self.config.get("scheduler_type", "cosine")
        self.scheduler = get_scheduler(name=scheduler,optimizer=self.optimizer,num_warmup_steps=min(warmup_steps, t_steps),num_training_steps=t_steps)
        best_loss = float("inf")
        for epoch in range(num_epochs):
            metrics = self.train_epoch(train_loader, epoch)
            logger.info(f"Epoch {epoch} - Train: {metrics}")
            if eval_loader:
                eval_metrics = self.evaluate(eval_loader)
                logger.info(f"Epoch {epoch} - Eval: {eval_metrics}")
                if eval_metrics["loss"] < best_loss:
                    best_loss = eval_metrics["loss"]
                    if save_path:
                        torch.save({"epoch": epoch,"router_state_dict": self.router.state_dict(),"optimizer_state_dict": self.optimizer.state_dict(),"loss": best_loss}, save_path)
                        logger.info(f"Saved router to {save_path}")
        logger.info("Router training completed")

class PPOTrainerWrapper:
    def __init__(self,expert: QwenExpert,config: PPOConfig,reward_model: Optional[nn.Module] = None,ref_model: Optional[PreTrainedModel] = None,device: str = "cuda",reward_tokenizer: Optional[Any] = None):
        self.expert = expert
        self.config = config
        self.reward_model = reward_model
        self.reward_tokenizer = reward_tokenizer
        self.device = device
        self.tokenizer = expert.get_tokenizer()
        if _LEGACY_TRL_PPO:
            self.ppo_model = AutoModelForCausalLMWithValueHead.from_pretrained(expert.config.model_path,trust_remote_code=True)
            if expert.config.lora_path: self.ppo_model = PeftModel.from_pretrained(self.ppo_model,expert.config.lora_path)
            if ref_model is None:
                self.ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(expert.config.model_path,trust_remote_code=True)
                if expert.config.lora_path: self.ref_model = PeftModel.from_pretrained(self.ref_model,expert.config.lora_path)
            else: self.ref_model = ref_model
            self.value_model = None
        else:
            self.ppo_model = expert.get_model()
            self.ref_model = ref_model
            if self.ref_model is None and not isinstance(self.ppo_model, PeftModel): self.ref_model = AutoModelForCausalLM.from_pretrained(expert.config.model_path,trust_remote_code=True)
            self.value_model = AutoModelForSequenceClassification.from_pretrained(expert.config.model_path, num_labels=1, ignore_mismatched_sizes=True, trust_remote_code=True)
            self._load_reward_model()
        self.ppo_trainer = None
        self._setup_ppo_trainer()
    
    def _setup_ppo_trainer(self):
        if _LEGACY_TRL_PPO:
            ppo_config = TRLPPOConfig(learning_rate=self.config.learning_rate,batch_size=self.config.batch_size,mini_batch_size=self.config.mini_batch_size,gradient_accumulation_steps=self.config.gradient_accumulation_steps,num_ppo_epochs=self.config.ppo_epochs,kl_coef=self.config.kl_coef,cliprange=self.config.cliprange,max_grad_norm=self.config.max_grad_norm)
            trainer_args: Dict[str, Any] = {"config": ppo_config,"model": self.ppo_model,"ref_model": self.ref_model,"tokenizer": self.tokenizer}
            self.ppo_trainer = PPOTrainer(**trainer_args)

    def _load_reward_model(self):
        if not self.config.reward_model_path: raise ValueError("PPO training requires ppo.reward_model_path to a reward model checkpoint")
        if self.reward_model is not None:
            if self.reward_tokenizer is None:
                if not self.config.reward_model_path: raise ValueError("reward_tokenizer or ppo.reward_model_path with a reward model is required for training")
                self.reward_tokenizer = AutoTokenizer.from_pretrained(self.config.reward_model_path, trust_remote_code=True)
            self.reward_model.to(self.device)
            self.reward_model.eval()
            return self.reward_model
        reward_tokenizer = AutoTokenizer.from_pretrained(self.config.reward_model_path, trust_remote_code=True)
        reward_model = AutoModelForSequenceClassification.from_pretrained(self.config.reward_model_path, trust_remote_code=True)
        reward_model.to(self.device)
        reward_model.eval()
        self.reward_tokenizer = reward_tokenizer
        self.reward_model = reward_model
        return reward_model
    
    def compute_reward(self,prompt: str,response: str) -> float:
        model = self._load_reward_model()
        inputs = self.reward_tokenizer(prompt, response, truncation=True, max_length=self.config.max_length, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.no_grad(): logits = model(**inputs).logits
        if logits.shape[-1] == 1: return float(logits.reshape(-1)[0].item())
        return float((logits[..., -1] - logits[..., 0]).reshape(-1)[0].item())
    
    def train(self,train_data: List[Dict[str, str]],num_iterations: int = 10):
        logger.info("Starting PPO training")
        if not train_data: raise ValueError("PPO training data is empty")
        self._load_reward_model()
        dataset = HFDataset.from_list(train_data)
        dataset = dataset.map(lambda examples: self.tokenizer(examples["prompt"],truncation=True,max_length=self.config.max_length,padding="max_length" if _LEGACY_TRL_PPO else False,return_tensors=None) , batched=True, remove_columns=dataset.column_names if not _LEGACY_TRL_PPO else None)
        if not _LEGACY_TRL_PPO:
            batch = min(self.config.batch_size, len(dataset))
            grad_steps = math.gcd(max(1, batch), max(1, self.config.gradient_accumulation_steps))
            mini_batch = math.gcd(max(1, batch), max(1, self.config.mini_batch_size))
            per_device_batch = max(1, batch // grad_steps)
            self.ppo_trainer = PPOTrainer(args= TRLPPOConfig(output_dir=f"{self.config.output_dir}/ppo_final",learning_rate=self.config.learning_rate,bf16=False,fp16=torch.cuda.is_available(),use_cpu=not torch.cuda.is_available(),per_device_train_batch_size=per_device_batch,gradient_accumulation_steps=grad_steps,num_mini_batches=max(1, batch // mini_batch),num_ppo_epochs=self.config.ppo_epochs,total_episodes=max(1, num_iterations) * batch,num_sample_generations=0,response_length=int(self.config.generation_kwargs.get("max_new_tokens", 128)),temperature=float(self.config.generation_kwargs.get("temperature", 0.7)),kl_coef=self.config.kl_coef,cliprange=self.config.cliprange,max_grad_norm=self.config.max_grad_norm,reward_model_path=self.config.reward_model_path,report_to="none"),processing_class=self.tokenizer,model=self.ppo_model,ref_model=self.ref_model,reward_model=self.reward_model,train_dataset=dataset,eval_dataset=dataset,value_model=self.value_model)
            self.ppo_trainer.train()
        else:
            for i in range(num_iterations):
                batch = [dataset[i] for i in  torch.randperm(len(dataset))[:min(self.config.batch_size, len(dataset))].tolist()]
                q = [torch.tensor(item["input_ids"]) for item in batch]
                resp = self.ppo_trainer.generate(q,**self.config.generation_kwargs.copy())
                batch_resp = [ self.tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in resp]
                rewards = []
                for i, item in enumerate(batch): rewards.append(torch.tensor(self.compute_reward(item["prompt"],batch_resp[i]), device=self.device))
                stats = self.ppo_trainer.step(q,resp,rewards)
        logger.info("PPO training completed")
        pth = f"{self.config.output_dir}/ppo_final"
        os.makedirs(pth, exist_ok=True)
        self.ppo_model.save_pretrained(pth)
        self.tokenizer.save_pretrained(pth)
        logger.info(f"Saved PPO model to {pth}")

class MoETrainer:
    def __init__(self,moe_model: MoEModel,vector_wrangler: VectorDBWrangler,sft_config: Optional[SFTConfig] = None,ppo_config: Optional[PPOConfig] = None,router_config: Optional[Dict[str, Any]] = None,device: str = "cuda"):
        self.moe_model = moe_model
        self.vector_wrangler = vector_wrangler
        self.device = device
        self.sft_config = sft_config or SFTConfig()
        self.ppo_config = ppo_config or PPOConfig()
        self.router_config = router_config or {"learning_rate": 1e-3,"weight_decay": 0.01}
        self.sft_trainers: Dict[str, SFTTrainer] = {}
        self.ppo_trainers: Dict[str, PPOTrainerWrapper] = {}
        self.router_trainer: Optional[RouterTrainer] = None
        self.init_trainer()
    
    def init_trainer(self):
        for expert in self.moe_model.expert_list: self.sft_trainers[expert.config.name] = SFTTrainer(expert=expert,config=self.sft_config,topic=expert.config.name)
        self.router_trainer = RouterTrainer(router=self.moe_model.router,config=self.router_config,device=self.device)
    
    def train_sft(self,topic_data: Dict[str, List[Dict[str, str]]],eval_data: Optional[Dict[str, List[Dict[str, str]]]] = None):
        logger.info("Starting SFT training")
        for topic, trainer in self.sft_trainers.items():
            if topic not in topic_data:
                logger.warning(f"No training data for topic: {topic}")
                continue
            trainer.train(topic_data[topic], eval_data.get(topic) if eval_data else None)
        logger.info("SFT training completed")
    
    def train_ppo(self,topic_data: Dict[str, List[Dict[str, str]]],num_iterations: int = 10):
        logger.info("Starting PPO training")
        for topic, expert in self.moe_model.experts.items():
            if topic not in topic_data:
                logger.warning(f"No training data for topic: {topic}")
                continue
            ppo_trainer = PPOTrainerWrapper(expert=expert,config=self.ppo_config,device=self.device)
            ppo_trainer.train(topic_data[topic], num_iterations)
            self.ppo_trainers[topic] = ppo_trainer
        logger.info("PPO training completed")
    
    def train_router(self,train_data: List[Dict[str, Any]],eval_data: Optional[List[Dict[str, Any]]] = None,num_epochs: int = 10,save_path: Optional[str] = None):
        logger.info("Starting router training")
        train_loader = DataLoader(RouterDataset(train_data),batch_size=32,shuffle=True,num_workers=0,collate_fn=RouterDataset.collate_fn)
        eval_loader = None
        if eval_data: eval_loader = DataLoader(RouterDataset(eval_data),batch_size=32,shuffle=False,num_workers=0,collate_fn=RouterDataset.collate_fn)
        self.router_trainer.train(train_loader=train_loader,eval_loader=eval_loader,num_epochs=num_epochs,save_path=save_path)
        logger.info("Router training completed")
    
    def train_full_pipeline(self,sft_data: Dict[str, List[Dict[str, str]]],router_data: List[Dict[str, Any]],ppo_data: Optional[Dict[str, List[Dict[str, str]]]] = None,do_sft: bool = True,do_router: bool = True,do_ppo: bool = False):
        logger.info("Train pipeline started")
        if do_sft: self.train_sft(sft_data)
        if do_ppo: raise ValueError("No PPO data provided") if not ppo_data else self.train_ppo(ppo_data)
        self.moe_model.save_all_loras(f"{self.sft_config.output_dir}/final")
        if do_router: self.train_router(router_data)
        if do_router: self.moe_model.save_router(f"{self.sft_config.output_dir}/router_final.pt")
        logger.info("Full train pipeline complete")


class RouterDataset(Dataset):
    def __init__(self, data: List[Dict[str, Any]]): self.data = data
    def __len__(self): return len(self.data)
    def __getitem__(self, idx):
        item = self.data[idx]
        return {"query_embedding": torch.tensor(item["query_embedding"], dtype=torch.float32),"target_indices":  torch.tensor(item["target_indices"], dtype=torch.long),"target_weights": torch.tensor(item.get("target_weights", [1.0] * len(item)),dtype=torch.float32)}

    @staticmethod
    def collate_fn(batch):
        mx = max(item["target_indices"].numel() for item in batch)
        i = torch.full((len(batch), mx), -1, dtype=torch.long)
        w = torch.zeros((len(batch), mx), dtype=torch.float32)
        for idx, x in enumerate(batch):
            count = x["target_indices"].numel()
            i[idx, :count] = x["target_indices"]
            w[idx, :count] = x[""]
        return {"query_embedding": torch.stack([item["query_embedding"] for item in batch]),"target_indices": i,"target_weights": w}

def create_router_training_data(vector_wrangler: VectorDBWrangler,moe_model: MoEModel,num_samples: int = 1000) -> List[Dict[str, Any]]:
    ret = []
    for topic in vector_wrangler.topic_names:
        tdb = vector_wrangler.get_topic_db(topic)
        ent = tdb.get_all_entries()
        n_samples = min(len(ent), num_samples // len(vector_wrangler.topic_names))
        samples = ent[:n_samples]
        for x in samples:
            i = moe_model.expert_name_to_idx.get(topic, 0)
            ret.append({"query_embedding": x.vector.tolist(),"target_indices": [i],"target_weights": [1.0]})
    logger.info(f"Created {len(ret)} router training samples")
    return ret 
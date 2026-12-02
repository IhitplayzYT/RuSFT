import torch
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, field
from pathlib import Path
import json
from loguru import logger
from sentence_transformers import SentenceTransformer
from model import QwenExpert, MoEModel
from vectors import VectorDBWrangler, TopicVectorDB, RouterVectorDB, VectorEntry


@dataclass
class RAGConfig:
    top_k: int = 5
    sim_thresh: float = 0.7
    mx_ctx_l: int = 2000
    use_rerank: bool = True
    rerank_top_k: int = 3
    template: str = "Context: {context}\n\nQuestion: {question}"
    combine_ctx: bool = True
    mx_ctx_per: int = 2


class RAGRetriever:
    def __init__(self,vector_db: Union[TopicVectorDB, RouterVectorDB],embedder: SentenceTransformer,config: RAGConfig):
        self.vector_db = vector_db
        self.embedder = embedder
        self.config = config
    
    def retrieve(self,query: str,k: Optional[int] = None,update_access: bool = True) -> List[Tuple[VectorEntry, float]]:
        k = k or self.config.top_k
        q = self.embedder.encode(query, convert_to_numpy=True)
        ret = self.vector_db.search(query_vector=q,k=k,update_access=update_access)
        return [(e, d) for e, d in ret if d <= (1.0 - self.config.sim_thresh) ]
    
    def format_context(self,ret: List[Tuple[VectorEntry, float]],query: str) -> str:
        if not ret: return ""
        ctxs = []
        tot_l = 0
        for entry, dist in ret:
            context = entry.text
            if tot_l + len(context) > self.config.mx_ctx_l:
                rem = self.config.mx_ctx_l - tot_l
                context = context[:rem] + "..."
            ctxs.append(context)
            tot_l += len(context)            
            if tot_l >= self.config.mx_ctx_l: break
        full_ctx = "\n\n".join(ctxs)
        return self.config.template.format(context=full_ctx,question=query)


class ExpertRAGContainer:
    """ RAG container for a single model and handles for single topic """
    def __init__(self,expert: QwenExpert,vector_db: TopicVectorDB,embedder: SentenceTransformer,config: RAGConfig):
        self.expert = expert
        self.vector_db = vector_db
        self.embedder = embedder
        self.config = config
        self.retriever = RAGRetriever(vector_db=vector_db,embedder=embedder,config=config)
        logger.info(f"Initialized RAG container for expert {expert.config.name}")
    
    def retrieve_and_generate(self,query: str,max_new_tokens: int = 512,temperature: float = 0.7,use_rag: bool = True,k: Optional[int] = None) -> Dict[str, Any]:
        info = {"used_rag": use_rag,"retrieved_docs": [],"context": ""}
        if use_rag:
            ret = self.retriever.retrieve(query=query,k=k,update_access=True)
            info["retrieved_docs"] = [{"text": entry.text,"distance": dist,"metadata": entry.metadata} for entry, dist in ret ]
            if ret:
                context = self.retriever.format_context(ret, query)
                info["context"] = context
                prompt = context
            else: prompt = query
        else: prompt = query
        response = self.expert.generate(prompt=prompt,max_new_tokens=max_new_tokens,temperature=temperature)
        return {"response": response,"retrieval_info": info,"expert_name": self.expert.config.name}
    
    def batch_retrieve_and_generate(self,queries: List[str],max_new_tokens: int = 512,temperature: float = 0.7,use_rag: bool = True) -> List[Dict[str, Any]]:
        ret = []
        for q in queries: ret.append(self.retrieve_and_generate(query=q,max_new_tokens=max_new_tokens,temperature=temperature,use_rag=use_rag))
        return ret
    
    def add_document(self,text: str,metadata: Optional[Dict[str, Any]] = None,entry_id: Optional[str] = None) -> str:
        vector = self.embedder.encode(text, convert_to_numpy=True)
        return self.vector_db.add_entry(vector=vector,text=text,metadata=metadata,entry_id=entry_id)
    
    def add_documents_batch(self,documents: List[Dict[str, Any]]) -> List[str]:
        entry_ids = []
        for doc in documents: entry_ids.append(self.add_document(text=doc["text"],metadata=doc.get("metadata"),entry_id=doc.get("id")))
        return entry_ids
    
    def get_statistics(self) -> Dict[str, Any]: return {"expert_name": self.expert.config.name,"total_documents": len(self.vector_db.entries),"frequent_documents": len(self.vector_db.get_frequent_entries(threshold=5)),"total_accesses": sum(e.access_count for e in self.vector_db.entries.values())}

class RouterRAGContainer:
    """ RAG container for the router to decide routing """
    def __init__(self,router_vector_db: RouterVectorDB,embedder: SentenceTransformer,moe_model: MoEModel,config: RAGConfig):
        self.router_vector_db = router_vector_db
        self.embedder = embedder
        self.moe_model = moe_model
        self.config = config
        self.retriever = RAGRetriever(vector_db=router_vector_db,embedder=embedder,config=config)
        logger.info("Initialized Router RAG container")
    
    def retrieve_routing_context(self,query: str,k: Optional[int] = None) -> Dict[str, Any]:
        ret = self.retriever.retrieve(query=query,k=k,update_access=True)
        ctx = {"query": query,"retrieved_docs": [],"suggested_topics": []}
        for entry, dist in ret:
            ctx["retrieved_docs"].append({"text": entry.text,"distance": dist,"metadata": entry.metadata})
            source_topic = entry.metadata.get("source_topic")
            if source_topic: ctx["suggested_topics"].append(source_topic)
        return ctx
    
    def augment_routing(self,q: torch.Tensor,query: str) -> torch.Tensor:
        ctx = self.retrieve_routing_context(query)
        if not ctx["retrieved_docs"]: return q
        context_texts = [doc["text"] for doc in ctx["retrieved_docs"]]
        full_ctx = " ".join(context_texts)
        ctx_embed = self.embedder.encode(full_ctx, convert_to_numpy=True)
        ctx_embed = torch.tensor(ctx_embed, dtype=torch.float32).to(q.device)
        q_w = 0.7 
        c_w = 0.3 
        return q_w * q + c_w * ctx_embed

class MoERAGSystem:
    """ Complete RAG system """
    def __init__(self,moe_model: MoEModel,vector_wrangler: VectorDBWrangler,config: RAGConfig):
        self.moe_model = moe_model
        self.vector_wrangler = vector_wrangler
        self.config = config
        self.expert_rags: Dict[str, ExpertRAGContainer] = {}
        for expert in moe_model.expert_list:
            topic = expert.config.name
            vector_db = vector_wrangler.get_topic_db(topic)
            if vector_db: self.expert_rags[topic] = ExpertRAGContainer(expert=expert,vector_db=vector_db,embedder=vector_wrangler.embedder,config=config)
        self.router_rag = RouterRAGContainer(router_vector_db=vector_wrangler.get_router_db(),embedder=vector_wrangler.embedder,moe_model=moe_model,config=config)
        logger.info(f"Initialized with {len(self.expert_rags)} expert containers")
    
    def query(self,query: str,max_new_tokens: int = 512,temperature: float = 0.7,use_rag: bool = True,use_router_rag: bool = True,k: Optional[int] = None) -> Dict[str, Any]:
        k = self.vector_wrangler.embed_text(query)
        q = torch.tensor(k, dtype=torch.float32).unsqueeze(0)
        if use_router_rag: q = self.router_rag.augment_routing(q=q,query=query)
        routing_result = self.moe_model.route_query(q)
        selected_experts = routing_result["selected_experts"][0]
        expert_responses = []
        for expert_info in selected_experts:
            expert = expert_info["expert"]
            weight = expert_info["weight"]
            topic = expert.config.name
            if topic in self.expert_rags: response = self.expert_rags[topic].retrieve_and_generate(query=query,max_new_tokens=max_new_tokens,temperature=temperature,use_rag=use_rag,k=k)
            else: response = {"response": expert.generate(query,max_new_tokens=max_new_tokens,temperature=temperature),"retrieval_info": {"used_rag": False},"expert_name": topic}
            expert_responses.append({**response,"weight": weight})
        if len(expert_responses) == 1: combined_response = expert_responses[0]["response"]
        else:
            # TODO: Add better fusion
            combined_response = max(expert_responses,key=lambda x: x["weight"])["response"]
        return {"combined_response": combined_response,"expert_responses": expert_responses,"routing_info": routing_result["router_output"],"query": query}
    
    def batch_query(self,queries: List[str],max_new_tokens: int = 512,temperature: float = 0.7,use_rag: bool = True,use_router_rag: bool = True) -> List[Dict[str, Any]]:
        ret = []
        for q in queries: ret.append(self.query(query=q,max_new_tokens=max_new_tokens,temperature=temperature,use_rag=use_rag,use_router_rag=use_router_rag))
        return ret
    
    def add_document_to_expert(self,topic: str,text: str,metadata: Optional[Dict[str, Any]] = None,entry_id: Optional[str] = None) -> str:
        if topic not in self.expert_rags: raise ValueError(f"No RAG container for topic {topic}")
        return self.expert_rags[topic].add_document(text=text,metadata=metadata,entry_id=entry_id)
    
    def add_documents_to_expert_batch(self,topic: str,documents: List[Dict[str, Any]]) -> List[str]:
        if topic not in self.expert_rags: raise ValueError(f"No RAG container for topic {topic}")
        return self.expert_rags[topic].add_documents_batch(documents)
    
    def get_system_statistics(self) -> Dict[str, Any]:
        stats = {"expert_containers": {},"router_container": {"total_documents": len(self.router_rag.router_vector_db.entries),"promotion_history_length": len(self.router_rag.router_vector_db.promotion_history)}}        
        for topic, rag in self.expert_rags.items(): stats["expert_containers"][topic] = rag.get_statistics()
        return stats
    
    def autoreg(self,num_promotions: int = 5) -> Dict[str, Any]:
        """ Promote frequently accessed vectors to router DB """
        return self.vector_wrangler.autoregress(interval=100,num_promotions=num_promotions)

class RAGDataLoader:
    """ Utility to load and prepare data for RAG """
    @staticmethod
    def load_documents_from_directory(directory: str,file_extensions: List[str] = [".txt", ".md", ".json"]) -> List[Dict[str, Any]]:
        ret = []
        dir_path = Path(directory)
        for ext in file_extensions:
            for file_path in dir_path.glob(f"**/*{ext}"):
                with open(file_path, 'r', encoding='utf-8') as f: text = f.read()
                ret.append({"text": text,"metadata": {"source": str(file_path),"extension": ext},"id": file_path.stem})
        logger.info(f"Loaded {len(ret)} documents from {directory}")
        return ret
    
    @staticmethod
    def load_documents_from_jsonl(file_path: str) -> List[Dict[str, Any]]:
        ret = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line.strip())
                ret.append(data)
        logger.info(f"Loaded {len(ret)} documents from {file_path}")
        return ret
    
    @staticmethod
    def chunk_documents(documents: List[Dict[str, Any]],chunk_size: int = 500,chunk_overlap: int = 50) -> List[Dict[str, Any]]:
        chunked_docs = []
        for doc in documents:
            text = doc["text"]
            meta = doc.get("metadata", {})
            # TODO: Implement better file aware chunking
            for i in range(0, len(text), chunk_size - chunk_overlap):
                chunk_text = text[i:i + chunk_size]
                chunked_docs.append({"text": chunk_text,"metadata": {**meta,"chunk_index": i // (chunk_size - chunk_overlap)},"id": f"{doc.get('id', 'doc')}_{i // (chunk_size - chunk_overlap)}"})
        logger.info(f"Chunked {len(documents)} documents into {len(chunked_docs)} chunks")
        return chunked_docs

def create_rag_system(moe_model: MoEModel,vector_wrangler: VectorDBWrangler,config: Optional[RAGConfig] = None) -> MoERAGSystem:
    config = config or RAGConfig()
    rag_system = MoERAGSystem(moe_model=moe_model,vector_wrangler=vector_wrangler,config=config)
    return rag_system
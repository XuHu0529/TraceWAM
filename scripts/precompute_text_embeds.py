import hashlib
import json
import logging
import os
import re
import sys
import uuid
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import hydra
import torch
import torch.distributed as dist
from omegaconf import DictConfig, ListConfig
from tqdm import tqdm

from tracewam.models.wan22.helpers.loader import _load_registered_model, _resolve_configs
from tracewam.models.wan22.wan_video_text_encoder import HuggingfaceTokenizer
from tracewam.utils.config_resolvers import register_default_resolvers
from tracewam.utils.logging_config import get_logger, setup_logging

register_default_resolvers()
logger = get_logger(__name__)

DEFAULT_MODEL_ID = "Wan-AI/Wan2.2-TI2V-5B"
DEFAULT_TOKENIZER_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B"
DEFAULT_BATCH_SIZE = 16
DEFAULT_PROMPT = "A video recorded from a robot's point of view executing the following instruction: {task}"


def _init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return False, 0, 1, 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        dist.init_process_group(backend=backend, init_method="env://")
    return True, dist.get_rank(), dist.get_world_size(), local_rank


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _iter_dataset_nodes(node: Any, path: str = "data"):
    if isinstance(node, DictConfig):
        if "dataset_dirs" in node and node.get("dataset_dirs") is not None:
            yield path, node
        for key, value in node.items():
            yield from _iter_dataset_nodes(value, f"{path}.{key}")
    elif isinstance(node, ListConfig):
        for idx, value in enumerate(node):
            yield from _iter_dataset_nodes(value, f"{path}[{idx}]")


def _collect_dataset_settings(data_cfg: DictConfig):
    dataset_dirs: list[str] = []
    dataset_prompt_sources: dict[str, tuple[str, str]] = {}
    cache_dirs: list[Path] = []
    context_lens = set()

    for node_path, node in _iter_dataset_nodes(data_cfg, path="data"):
        raw_dirs = node.get("dataset_dirs")
        if raw_dirs is None:
            continue
        cache_dir = node.get("text_embedding_cache_dir")
        if cache_dir is None or not str(cache_dir).strip():
            raise ValueError(f"Missing `text_embedding_cache_dir` for `{node_path}`.")
        for ds in raw_dirs:
            ds_str = str(ds)
            if ds_str not in dataset_dirs:
                dataset_dirs.append(ds_str)
            source = (
                str(node.get("prompt_metadata_file", "meta/tasks.jsonl")),
                str(node.get("prompt_field", "task")),
            )
            previous = dataset_prompt_sources.get(ds_str)
            if previous is not None and previous != source:
                raise ValueError(
                    f"Dataset {ds_str!r} has conflicting prompt metadata: {previous} vs {source}."
                )
            dataset_prompt_sources[ds_str] = source
        cache_dir_path = Path(str(cache_dir)).expanduser()
        if cache_dir_path not in cache_dirs:
            cache_dirs.append(cache_dir_path)
        context_len = node.get("context_len")
        if context_len is not None:
            context_lens.add(int(context_len))
    return dataset_dirs, cache_dirs, context_lens, dataset_prompt_sources


def _read_unique_prompts(
    dataset_dirs: list[str],
    dataset_prompt_sources: dict[str, tuple[str, str]],
) -> list[str]:
    prompts: list[str] = []
    seen = set()
    for ds_dir in dataset_dirs:
        metadata_file, prompt_field = dataset_prompt_sources.get(
            ds_dir, ("meta/tasks.jsonl", "task")
        )
        tasks_path = Path(ds_dir) / metadata_file
        if not tasks_path.exists():
            raise FileNotFoundError(f"Missing tasks metadata file: {tasks_path}")
        with tasks_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                task = str(record[prompt_field]).strip()
                if not task:
                    raise ValueError(
                        f"Empty {prompt_field!r} field at {tasks_path}:{line_idx}"
                    )
                prompt = DEFAULT_PROMPT.format(task=task)
                if prompt not in seen:
                    seen.add(prompt)
                    prompts.append(prompt)
    return prompts


def _model_id_to_enc_id(model_id: str) -> str:
    base = str(model_id).split("/")[-1]
    return re.sub(r"[^a-z0-9]+", "", base.lower()) or "textenc"


def _atomic_torch_save(payload: dict[str, torch.Tensor], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp.{uuid.uuid4().hex}"
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, output_path)


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)
    is_distributed, rank, world_size, local_rank = _init_distributed()

    overwrite = _to_bool(cfg.get("overwrite", True))
    dataset_dirs, cache_dirs, context_lens, dataset_prompt_sources = (
        _collect_dataset_settings(cfg.data)
    )
    if len(context_lens) != 1:
        raise ValueError(f"Expected single context_len, got {sorted(context_lens)}.")
    context_len = next(iter(context_lens))
    prompts = _read_unique_prompts(dataset_dirs, dataset_prompt_sources)
    if not prompts:
        logger.warning("No prompts found; nothing to do.")
        return

    device = (
        f"cuda:{local_rank}"
        if is_distributed and torch.cuda.is_available()
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model_id = str(cfg.model.get("model_id", DEFAULT_MODEL_ID))
    tokenizer_model_id = str(
        cfg.model.get("tokenizer_model_id", DEFAULT_TOKENIZER_MODEL_ID)
    )
    redirect_common_files = bool(cfg.model.get("redirect_common_files", True))
    enc_id = _model_id_to_enc_id(model_id)

    _, text_config, _, tokenizer_config = _resolve_configs(
        model_id=model_id,
        tokenizer_model_id=tokenizer_model_id,
        redirect_common_files=redirect_common_files,
    )
    text_config.download_if_necessary()
    tokenizer_config.download_if_necessary()

    text_encoder = _load_registered_model(
        text_config.path,
        "wan_video_text_encoder",
        torch_dtype=torch.bfloat16,
        device=device,
    ).eval()
    tokenizer = HuggingfaceTokenizer(
        name=tokenizer_config.path, seq_len=context_len, clean="whitespace"
    )

    prompts = prompts[rank::world_size] if is_distributed else prompts
    if not overwrite:
        prompts = [
            p
            for p in prompts
            if any(
                not (
                    c / f"{hashlib.sha256(p.encode('utf-8')).hexdigest()}.t5_len{context_len}.{enc_id}.pt"
                ).exists()
                for c in cache_dirs
            )
        ]

    with tqdm(
        total=len(prompts),
        desc=f"Encoding prompts (rank {rank}/{world_size})"
        if is_distributed
        else "Encoding prompts",
        disable=is_distributed and rank != 0,
    ) as pbar:
        with torch.no_grad():
            for start in range(0, len(prompts), DEFAULT_BATCH_SIZE):
                batch_prompts = prompts[start : start + DEFAULT_BATCH_SIZE]
                ids, mask = tokenizer(
                    batch_prompts, return_mask=True, add_special_tokens=True
                )
                ids = ids.to(device)
                mask = mask.to(device=device, dtype=torch.bool)
                context = text_encoder(ids, mask)
                for i, prompt in enumerate(batch_prompts):
                    hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                    payload = {
                        "context": context[i].detach().to("cpu", torch.bfloat16).contiguous(),
                        "mask": mask[i].detach().to("cpu", torch.bool).contiguous(),
                    }
                    for cache_dir in cache_dirs:
                        cache_path = cache_dir / f"{hashed}.t5_len{context_len}.{enc_id}.pt"
                        if cache_path.exists() and not overwrite:
                            continue
                        _atomic_torch_save(payload, cache_path)
                pbar.update(len(batch_prompts))

    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Episode-split RoboCasa-GR1 dataset reader built on LeRobot."""
from __future__ import annotations

import bisect
import hashlib
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .contracts import (
    ACCEPTED_FORMATS,
    ACCEPTED_MANIFEST_SCHEMAS,
    ACTIVE,
    IMAGE_CONTRACT,
    PROMPT,
    VIDEO_KEY,
    digest,
    jsonl,
    model_video_tensor,
    motion_window,
)


class GR1Dataset(Dataset):
    def __init__(
        self,
        dataset_dirs,
        manifest_path,
        regime,
        is_training_set,
        processor,
        pretrained_norm_stats,
        text_embedding_cache_dir,
        with_motion: bool = True,
        context_len: int = 128,
        allow_smoke: bool = False,
        trace_cache_size: int = 1,
        model_image_size=(256, 320),
        model_image_transform: str = "stretch",
        prompt_metadata_file: str = "meta/motion.jsonl",
        prompt_field: str = "source_instruction",
    ):
        from tracewam.datasets.lerobot.utils.normalizer import (
            load_dataset_stats_from_json,
        )

        self.manifest_path = Path(manifest_path)
        if prompt_metadata_file != "meta/motion.jsonl" or prompt_field != "source_instruction":
            raise ValueError(
                "GR1 requires the source natural-language instruction from its Motion manifest"
            )
        manifest = json.loads(self.manifest_path.read_text())
        if (
            manifest.get("schema") not in ACCEPTED_MANIFEST_SCHEMAS
            or manifest.get("active_indices") != ACTIVE
        ):
            raise ValueError("Incompatible GR1 training manifest")
        if (
            manifest.get("motion_schema") not in ACCEPTED_FORMATS
            or manifest.get("image_contract") != IMAGE_CONTRACT
        ):
            raise ValueError(
                "Prepared data belongs to an incompatible annotation contract"
            )
        if manifest["scope"] != "full_collection" and not allow_smoke:
            raise ValueError("Smoke-only data cannot be used for production training")
        if regime not in ("full", "few"):
            raise ValueError("regime must be 'full' or 'few'")
        stats_path = Path(pretrained_norm_stats)
        if digest(stats_path) != manifest["stats_sha256"][regime]:
            raise ValueError("Statistics do not match the selected training split")
        roots = {Path(p).name: Path(p) for p in dataset_dirs}
        if set(roots) != set(manifest["tasks"]):
            raise ValueError("Dataset task roots differ from frozen manifest")
        self.tasks, self.ends, total = [], [], 0
        split = regime if is_training_set else "val"
        for name, spec in sorted(manifest["tasks"].items()):
            root = roots[name]
            if digest(root / "meta/motion.jsonl") != spec["motion_manifest_sha256"]:
                raise ValueError(
                    f"Published snapshot changed: {name}; prepare a new manifest"
                )
            rows = {r["episode_index"]: r for r in jsonl(root / "meta/motion.jsonl")}
            ids = spec[split]
            total += sum(rows[i]["length"] for i in ids)
            self.tasks.append((root, ids, rows))
            self.ends.append(total)
        self.processor = processor.train() if is_training_set else processor.eval()
        self.processor.set_normalizer_from_stats(
            load_dataset_stats_from_json(str(stats_path))
        )
        self.text_embedding_cache_dir = Path(text_embedding_cache_dir)
        self.context_len, self.with_motion = context_len, with_motion
        self.model_image_size = tuple(int(v) for v in model_image_size)
        self.model_image_transform = str(model_image_transform)
        self.trace_cache_size = max(1, int(trace_cache_size))
        self._readers, self._traces, self._texts = {}, OrderedDict(), {}

    def __len__(self):
        return self.ends[-1]

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_readers={}, _traces=OrderedDict(), _texts={})
        return state

    def _reader(self, task_index):
        if task_index not in self._readers:
            from tracewam.datasets.lerobot.lerobot.lerobot_dataset import LeRobotDataset

            root, episodes, _ = self.tasks[task_index]
            self._readers[task_index] = LeRobotDataset(
                repo_id=root.name,
                root=root,
                episodes=episodes,
                video_backend="torchcodec",
                delta_timestamps={
                    VIDEO_KEY: [i / 20 for i in range(0, 33, 4)],
                    "observation.state": [i / 20 for i in range(33)],
                    "action": [i / 20 for i in range(32)],
                },
            )
        return self._readers[task_index]

    def _trace(self, root, row):
        path = root / row["motion_trace"]
        if path not in self._traces:
            if digest(path) != row["motion_sha256"]:
                raise ValueError(f"Changed motion trace: {path}")
            with np.load(path, allow_pickle=False) as z:
                if (
                    str(z["format"]) not in ACCEPTED_FORMATS
                    or str(z["image_contract"]) != IMAGE_CONTRACT
                ):
                    raise ValueError(f"Incompatible trace: {path}")
                self._traces[path] = {
                    k: z[k]
                    for k in (
                        "query_uv",
                        "future_uvd_query",
                        "future_uvd_query_valid",
                        "future_frame_index",
                        "anchor_valid",
                    )
                }
            while len(self._traces) > self.trace_cache_size:
                self._traces.popitem(last=False)
        self._traces.move_to_end(path)
        return self._traces[path]

    def _context(self, prompt):
        if prompt not in self._texts:
            key = hashlib.sha256(prompt.encode()).hexdigest()
            path = (
                self.text_embedding_cache_dir
                / f"{key}.t5_len{self.context_len}.wan22ti2v5b.pt"
            )
            payload = torch.load(path, map_location="cpu", weights_only=True)
            ctx, mask = payload["context"].clone(), payload["mask"].bool()
            if ctx.shape != (self.context_len, 4096) or mask.shape != (self.context_len,):
                raise ValueError(f"Invalid text cache: {path}")
            if not torch.isfinite(ctx).all():
                raise ValueError(f"Nonfinite text cache: {path}")
            ctx[~mask] = 0
            self._texts[prompt] = (ctx, torch.ones_like(mask))
        return self._texts[prompt]

    def __getitem__(self, index):
        if index < 0 or index >= len(self):
            raise IndexError(index)
        task_index = bisect.bisect_right(self.ends, index)
        local_index = index - (self.ends[task_index - 1] if task_index else 0)
        item = self._reader(task_index)[local_index]
        root, _, rows = self.tasks[task_index]
        row = rows[int(item["episode_index"])]
        frame = int(item["frame_index"])
        if str(item["task"]) != row["source_instruction"]:
            raise ValueError("LeRobot language/Motion episode alignment mismatch")
        action, state = item["action"][:, ACTIVE], item["observation.state"][:, ACTIVE]
        if action.shape != (32, 29) or state.shape != (33, 29):
            raise ValueError("Unexpected GR1 control window")
        normalized = self.processor.normalizer.forward(
            {"action": {"default": action}, "state": {"default": state}}
        )
        video = (
            model_video_tensor(
                item[VIDEO_KEY], self.model_image_size, self.model_image_transform
            )
            .mul(2)
            .sub(1)
            .permute(1, 0, 2, 3)
        )
        prompt = PROMPT.format(task=item["task"])
        context, context_mask = self._context(prompt)
        result = dict(
            video=video,
            action=normalized["action"]["default"],
            proprio=normalized["state"]["default"][:-1],
            prompt=prompt,
            context=context,
            context_mask=context_mask,
            image_is_pad=item[VIDEO_KEY + "_is_pad"],
            action_is_pad=item["action_is_pad"],
            proprio_is_pad=item["observation.state_is_pad"],
            episode_index=int(item["episode_index"]),
            frame_index=frame,
            dataset_name=root.name,
        )
        if self.with_motion:
            result.update(
                motion_window(
                    self._trace(root, row),
                    frame,
                    self.model_image_size,
                    self.model_image_transform,
                )
            )
        return result

"""Utilities for evaluating TraceWAM policies in LIBERO simulation environments."""

import math
import os
import pathlib
import time

import imageio
import numpy as np
from PIL import Image, ImageDraw
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv


def _patch_robosuite_numpy2_segmentation() -> None:
    """Keep robosuite's ID-color decoder working with NumPy 2."""
    from robosuite.utils import binding_utils

    context_class = binding_utils.MjRenderContext
    if getattr(context_class.read_pixels, "_tracewam_numpy2_compatible", False):
        return

    def read_pixels(self, width, height, depth=False, segmentation=False):
        viewport = binding_utils.mujoco.MjrRect(0, 0, width, height)
        rgb_img = np.empty((height, width, 3), dtype=np.uint8)
        depth_img = np.empty((height, width), dtype=np.float32) if depth else None
        binding_utils.mujoco.mjr_readPixels(
            rgb=rgb_img,
            depth=depth_img,
            viewport=viewport,
            con=self.con,
        )
        ret_img = rgb_img
        if segmentation:
            id_color = rgb_img.astype(np.int32, copy=False)
            seg_img = (
                id_color[:, :, 0]
                + id_color[:, :, 1] * (2**8)
                + id_color[:, :, 2] * (2**16)
            )
            seg_img[seg_img >= (self.scn.ngeom + 1)] = 0
            seg_ids = np.full(
                (self.scn.ngeom + 1, 2), fill_value=-1, dtype=np.int32
            )
            for index in range(self.scn.ngeom):
                geom = self.scn.geoms[index]
                if geom.segid != -1:
                    seg_ids[geom.segid + 1, 0] = geom.objtype
                    seg_ids[geom.segid + 1, 1] = geom.objid
            ret_img = seg_ids[seg_img]
        return (ret_img, depth_img) if depth else ret_img

    read_pixels._tracewam_numpy2_compatible = True
    context_class.read_pixels = read_pixels


_patch_robosuite_numpy2_segmentation()

DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
LIBERO_ENV_RESOLUTION = 256


def get_libero_env(
    task,
    resolution,
    seed,
    env_num=1,
    task_description_protocol=None,
):
    """Initialize and return the LIBERO environment along with the task description."""
    from experiments.libero.libero_plus_prompt import resolve_task_description

    task_description = resolve_task_description(
        task,
        protocol=task_description_protocol,
        active_variant=os.environ.get("TRACEWAM_ACTIVE_LIBERO_VARIANT"),
    )
    task_bddl_file = str(
        pathlib.Path(get_libero_path("bddl_files"))
        / task.problem_folder
        / task.bddl_file
    )
    env_args = {
        "bddl_file_name": task_bddl_file,
        "camera_heights": resolution,
        "camera_widths": resolution,
    }
    if env_num > 1:
        env = SubprocVectorEnv([lambda: OffScreenRenderEnv(**env_args) for _ in range(env_num)])
    else:
        env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env, task_description


def get_libero_dummy_action():
    """Return a no-op action while waiting for objects to settle."""
    return [0, 0, 0, 0, 0, 0, -1]


def get_libero_image(obs):
    """Extract and rotate LIBERO camera observations 180 degrees to match training."""
    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    return {
        "image": img,
        "wrist_image": wrist_img,
    }


def save_rollout_video(rollout_dir, rollout_images, idx, success, task_description, log_file=None, fps=24):
    """Save an MP4 replay of an episode."""
    processed_task_description = (
        task_description.lower().replace(" ", "_").replace("\n", "_").replace(".", "_")[:50]
    )
    mp4_path = f"{rollout_dir}/{DATE_TIME}--episode={idx}--success={success}--task={processed_task_description}.mp4"
    video_writer = imageio.get_writer(mp4_path, fps=fps)
    for img in rollout_images:
        if isinstance(img, dict):
            image = []
            for key, value in img.items():
                value_array = np.array(value) if isinstance(value, Image.Image) else value.copy()
                pil_img = Image.fromarray(value_array)
                draw = ImageDraw.Draw(pil_img)
                draw.text((10, 10), f"{key}", fill=(255, 255, 255))
                image.append(np.array(pil_img))
            frame = np.concatenate(image, axis=1)
        elif isinstance(img, Image.Image):
            frame = np.array(img.convert("RGB"))
        else:
            frame = np.array(img)
        video_writer.append_data(frame)
    video_writer.close()
    print(f"Saved rollout MP4 at path {mp4_path}")
    if log_file is not None:
        log_file.write(f"Saved rollout MP4 at path {mp4_path}\n")
    return mp4_path


def quat2axisangle(quat):
    """Convert quaternion (x, y, z, w) to axis-angle exponential coordinates."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def invert_gripper_action(action):
    """Flip the sign of the gripper action (last dimension)."""
    action[..., -1] = action[..., -1] * -1.0
    return action

# Copyright (c) 2025 Haian Jin. Created for the LVSM project (ICLR 2025).

import random
import numpy as np
import torch
import torch.nn as nn
from easydict import EasyDict as edict
from einops import rearrange
import imageio



def create_video_from_frames(frames, output_video_file, framerate=30):
    """
    Creates a video from a sequence of frames.

    Parameters:
        frames (numpy.ndarray): Array of image frames (shape: N x H x W x C).
        output_video_file (str): Path to save the output video file.
        framerate (int, optional): Frames per second for the video. Default is 30.
    """
    frames = np.asarray(frames)

    # Normalize frames if values are in [0,1] range
    if frames.max() <= 1:
        frames = (frames * 255).astype(np.uint8)

    imageio.mimsave(output_video_file, frames, fps=framerate, quality=8)



class ProcessData(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    @torch.no_grad()
    def compute_rays(self, c2w, fxfycxcy, h=None, w=None, device="cuda"):
        """
        Args:
            c2w (torch.tensor): [b, v, 4, 4]
            fxfycxcy (torch.tensor): [b, v, 4], in pixels of the ray grid
            h (int): height of the image
            w (int): width of the image
        Returns:
            ray_o (torch.tensor): [b, v, 3, h, w]
            ray_d (torch.tensor): [b, v, 3, h, w]
        """

        b, v = c2w.size()[:2]
        c2w = c2w.reshape(b * v, 4, 4)

        if h is None or w is None:
            h = int(2 * fxfycxcy[..., 3].max().item())
            w = int(2 * fxfycxcy[..., 2].max().item())

        fxfycxcy = fxfycxcy.reshape(b * v, 4)
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        y, x = y.to(device), x.to(device)
        x = x[None, :, :].expand(b * v, -1, -1).reshape(b * v, -1)
        y = y[None, :, :].expand(b * v, -1, -1).reshape(b * v, -1)
        x = (x + 0.5 - fxfycxcy[:, 2:3]) / fxfycxcy[:, 0:1]
        y = (y + 0.5 - fxfycxcy[:, 3:4]) / fxfycxcy[:, 1:2]
        z = torch.ones_like(x)
        ray_d = torch.stack([x, y, z], dim=2)  # [b*v, h*w, 3]
        ray_d = torch.bmm(ray_d, c2w[:, :3, :3].transpose(1, 2))  # [b*v, h*w, 3]
        ray_d = ray_d / torch.norm(ray_d, dim=2, keepdim=True)  # [b*v, h*w, 3]
        ray_o = c2w[:, :3, 3][:, None, :].expand_as(ray_d)  # [b*v, h*w, 3]

        ray_o = rearrange(ray_o, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w, c=3)
        ray_d = rearrange(ray_d, "(b v) (h w) c -> b v c h w", b=b, v=v, h=h, w=w, c=3)

        return ray_o, ray_d
    
    def fetch_views(self, data_batch, has_target_image=False, target_has_input=True):
        """
        Splits the input data batch into input and target sets.
        
        Args:
            data_batch (dict): Contains input tensors with the following keys:
                - 'image' (torch.Tensor): Shape [b, v, c, h, w], optional for some target views
                - 'fxfycxcy' (torch.Tensor): Shape [b, v, 4]
                - 'c2w' (torch.Tensor): Shape [b, v, 4, 4]
            target_has_input (bool): RoboTwin reconstructs the full camera pool and expects True.

        Returns:
            tuple: (input_dict, target_dict), both as EasyDict objects.

        """
        images = data_batch["image"]
        batch_size, num_views = images.shape[:2]
        training = self.config.training
        inference = getattr(self.config, "inference", {})
        view_range = training.get("input_view_range")
        if view_range is None and training.get("dynamic_input_view_num", False):
            # Archived configs used 2 as the lower bound and the static camera count as the upper bound.
            num_static = num_views - 2 if training.get("include_wrist_cameras", True) else num_views
            view_range = (2, max(2, num_static))
        counts = data_batch.get("source_view_count")
        if counts is not None:
            if counts.shape != (batch_size,) or counts.dtype != torch.long or ((counts < 1) | (counts > num_views)).any():
                raise ValueError("source_view_count must contain one valid camera count per frame")
            num_input = int(counts.max().item())
        elif "num_input_views" in data_batch:
            num_input = int(data_batch["num_input_views"][0].item())
        elif view_range is not None and not inference.get("if_inference", False):
            low, high = view_range
            if not (type(low) is int and type(high) is int and 1 <= low <= high <= num_views):
                raise ValueError(f"Expected integer input view bounds within [1, {num_views}], got {view_range}")
            num_input = int(np.random.randint(low, high + 1))
        else:
            num_input = inference.get("num_input_views", training.get("num_input_views"))
        if num_input is None or not 1 <= num_input <= num_views:
            raise ValueError(f"Expected between 1 and {num_views} input views, got {num_input}")

        if not target_has_input:
            raise ValueError("RoboTwin uses every loaded camera as a reconstruction target")
        target_indices = torch.tensor(
            [random.sample(range(num_views), num_views) for _ in range(batch_size)],
            dtype=torch.long, device=images.device,
        )

        rows = torch.arange(batch_size, device=images.device)[:, None]
        source, target = edict(), edict()
        if counts is not None:
            source.view_counts = counts
            slots = torch.arange(num_input, device=images.device)
            input_indices = torch.minimum(slots, counts[:, None] - 1)
        for key, value in data_batch.items():
            if key == "scene_name":
                source[key] = target[key] = value
                continue
            if key in ("num_input_views", "source_view_count"):
                continue
            source[key] = value[:, :num_input] if counts is None else value[rows, input_indices]
            if key != "image" or has_target_image:
                target[key] = value[rows, target_indices]

        source.image_h_w = target.image_h_w = images.shape[-2:]
        return source, target


    
    @torch.no_grad()
    def forward(self, data_batch, has_target_image=True, target_has_input=True, compute_rays=True):
        """
        Preprocesses the input data batch and (optionally) computes ray_o and ray_d.

        Args:
            data_batch (dict): Contains input tensors with the following keys:
                - 'image' (torch.Tensor): Shape [b, v, c, h, w]
                - 'fxfycxcy' (torch.Tensor): Shape [b, v, 4]
                - 'c2w' (torch.Tensor): Shape [b, v, 4, 4]
            has_target_image (bool): If True, target views have image supervision.
            target_has_input (bool): RoboTwin reconstructs the full camera pool and expects True.
            compute_rays (bool): If True, compute ray_o and ray_d.
                
        Returns:
            Input and Target data_batch (dict): Contains processed tensors with the following keys:
                - 'image' (torch.Tensor): Shape [b, v, c, h, w]
                - 'fxfycxcy' (torch.Tensor): Shape [b, v, 4]
                - 'c2w' (torch.Tensor): Shape [b, v, 4, 4]
                - 'ray_o' (torch.Tensor): Shape [b, v, 3, h, w]
                - 'ray_d' (torch.Tensor): Shape [b, v, 3, h, w]
                - 'image_h_w' (tuple): (height, width)
        """
        input_dict, target_dict = self.fetch_views(data_batch, has_target_image=has_target_image, target_has_input=target_has_input)

        if compute_rays:
            for dict in [input_dict, target_dict]:
                c2w = dict["c2w"]
                fxfycxcy = dict["fxfycxcy"]
                image_height, image_width = dict["image_h_w"]

                ray_o, ray_d = self.compute_rays(c2w, fxfycxcy, image_height, image_width, device=data_batch["image"].device)
                dict["ray_o"], dict["ray_d"] = ray_o, ray_d

        return input_dict, target_dict


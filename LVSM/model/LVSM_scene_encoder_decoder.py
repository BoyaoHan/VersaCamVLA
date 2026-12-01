# Copyright (c) 2025 Haian Jin. Created for the LVSM project (ICLR 2025).

import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from easydict import EasyDict as edict
from einops.layers.torch import Rearrange
from einops import rearrange
import traceback
from utils import camera_utils, data_utils
from .transformer import QK_Norm_TransformerBlock, init_weights
from .loss import LossComputer


class Images2LatentScene(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.process_data = data_utils.ProcessData(config)

        # Initialize both input tokenizers, and output de-tokenizer
        self._init_tokenizers()
        
        # Initialize transformer blocks
        self._init_transformer()
        
        # Initialize loss computer
        self.loss_computer = LossComputer(config)

    def _create_tokenizer(self, in_channels, patch_size, d_model):
        """Helper function to create a tokenizer with given config"""
        tokenizer = nn.Sequential(
            Rearrange(
                "b v c (hh ph) (ww pw) -> (b v) (hh ww) (ph pw c)",
                ph=patch_size,
                pw=patch_size,
            ),
            nn.Linear(
                in_channels * (patch_size**2),
                d_model,
                bias=False,
            ),
        )
        tokenizer.apply(init_weights)

        return tokenizer

    def _init_tokenizers(self):
        """Initialize the image and target pose tokenizers, and image token decoder"""
        # Image tokenizer
        self.image_tokenizer = self._create_tokenizer(
            in_channels = self.config.model.image_tokenizer.in_channels,
            patch_size = self.config.model.image_tokenizer.patch_size,
            d_model = self.config.model.transformer.d
        )
        
        # Target pose tokenizer
        self.target_pose_tokenizer = self._create_tokenizer(
            in_channels = self.config.model.target_pose_tokenizer.in_channels,
            patch_size = self.config.model.target_pose_tokenizer.patch_size,
            d_model = self.config.model.transformer.d
        )
        
        # Image token decoders: copy one initialized MLP into RGB / semantic / mask branches.
        base_image_decoder = self._create_image_token_decoder()
        self.rgb_token_decoder = base_image_decoder
        if self.config.training.get("initialize_from_backbone", False):
            self.semantic_token_decoder = self._create_image_token_decoder()
            self.edge_token_decoder = self._create_image_token_decoder()
        else:
            self.semantic_token_decoder = copy.deepcopy(base_image_decoder)
            self.edge_token_decoder = copy.deepcopy(base_image_decoder)

    @property
    def image_token_decoder(self):
        # Backward compatible alias for legacy call sites.
        return self.rgb_token_decoder

    def _create_image_token_decoder(self):
        decoder = nn.Sequential(
            nn.LayerNorm(self.config.model.transformer.d, bias=False),
            nn.Linear(
                self.config.model.transformer.d,
                (self.config.model.target_pose_tokenizer.patch_size**2) * 3,
                bias=False,
            ),
            nn.Sigmoid(),
        )
        decoder.apply(init_weights)
        return decoder


    def _init_transformer(self):
        """Initialize transformer blocks"""
        config = self.config.model.transformer
        use_qk_norm = config.get("use_qk_norm", False)

        # latent vectors for LVSM encoder-decoder
        self.n_light_field_latent = nn.Parameter(
            torch.randn(
                config.n_latent_vectors,
                config.d,
            )
        )
        nn.init.trunc_normal_(self.n_light_field_latent, std=0.02)

        # Create transformer blocks
        self.transformer_encoder = [
            QK_Norm_TransformerBlock(
                config.d, config.d_head, use_qk_norm=use_qk_norm
            ) for _ in range(config.encoder_n_layer)
        ]

        self.transformer_decoder = [
            QK_Norm_TransformerBlock(
                config.d, config.d_head, use_qk_norm=use_qk_norm
            ) for _ in range(config.decoder_n_layer)
        ]
        
        # Apply special initialization if configured
        if config.get("special_init", False):
            # Encoder
            for idx, block in enumerate(self.transformer_encoder):
                if config.get("depth_init", False):
                    weight_init_std = 0.02 / (2 * (idx + 1)) ** 0.5
                else:
                    weight_init_std = 0.02 / (2 * config.encoder_n_layer) ** 0.5
                block.apply(lambda module: init_weights(module, weight_init_std))

            # Decoder
            for idx, block in enumerate(self.transformer_decoder):
                if config.get("depth_init", False):
                    weight_init_std = 0.02 / (2 * (idx + 1)) ** 0.5
                else:
                    weight_init_std = 0.02 / (2 * config.decoder_n_layer) ** 0.5
                block.apply(lambda module: init_weights(module, weight_init_std))  
        else:
            # Encoder
            for block in self.transformer_encoder:
                block.apply(init_weights)

            # Decoder
            for block in self.transformer_decoder:
                block.apply(init_weights)

                
        self.transformer_encoder = nn.ModuleList(self.transformer_encoder)
        self.transformer_decoder = nn.ModuleList(self.transformer_decoder)
        self.transformer_input_layernorm_decoder = nn.LayerNorm(config.d, bias=False)


    def train(self, mode=True):
        """Override the train method to keep the loss computer in eval mode"""
        super().train(mode)
        self.loss_computer.eval()
        return self

    def initialize_backbone(self, path):
        """Appendix C.2 warm-starts the scene backbone and randomly initializes the three heads."""
        if not path or not os.path.isfile(path):
            raise FileNotFoundError(f"Set training.resume_ckpt to the pretrained LVSM checkpoint (got {path!r})")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        state = {key.removeprefix("module."): value for key, value in checkpoint.get("model", checkpoint).items()}
        prefixes = ("image_tokenizer.", "target_pose_tokenizer.", "transformer_")
        expected = [key for key in self.state_dict() if key == "n_light_field_latent" or key.startswith(prefixes)]
        missing = set(expected) - state.keys()
        if missing:
            raise ValueError(f"Missing pretrained backbone weights: {sorted(missing)}")
        self.load_state_dict({key: state[key] for key in expected}, strict=False)

    def _copy_decoder_weights(self, state_dict, src_prefix, dst_prefix):
        src_keys = [k for k in state_dict.keys() if k.startswith(src_prefix)]
        for src_key in src_keys:
            suffix = src_key[len(src_prefix):]
            dst_key = dst_prefix + suffix
            if dst_key not in state_dict:
                src_value = state_dict[src_key]
                if torch.is_tensor(src_value):
                    state_dict[dst_key] = src_value.clone()
                else:
                    state_dict[dst_key] = copy.deepcopy(src_value)

    def _expand_legacy_decoder_state_dict(self, state_dict):
        state_dict = dict(state_dict)
        has_rgb = any(k.startswith("rgb_token_decoder.") for k in state_dict.keys())
        has_semantic = any(k.startswith("semantic_token_decoder.") for k in state_dict.keys())
        has_edge = any(k.startswith("edge_token_decoder.") for k in state_dict.keys())
        has_legacy = any(k.startswith("image_token_decoder.") for k in state_dict.keys())

        # Legacy checkpoint: only one decoder named image_token_decoder.
        if has_legacy and not has_rgb:
            self._copy_decoder_weights(state_dict, "image_token_decoder.", "rgb_token_decoder.")
            has_rgb = True
            legacy_keys = [k for k in state_dict.keys() if k.startswith("image_token_decoder.")]
            for legacy_key in legacy_keys:
                state_dict.pop(legacy_key, None)

        # Initialize missing branches from RGB decoder weights.
        if has_rgb and not has_semantic:
            self._copy_decoder_weights(state_dict, "rgb_token_decoder.", "semantic_token_decoder.")
        if has_rgb and not has_edge:
            self._copy_decoder_weights(state_dict, "rgb_token_decoder.", "edge_token_decoder.")

        return state_dict

    def load_state_dict(self, state_dict, strict=True):
        state_dict = self._expand_legacy_decoder_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict)


    
    def pass_layers(self, transformer_blocks, input_tokens, gradient_checkpoint=False, checkpoint_every=1):
        """
        Helper function to pass input tokens through all transformer blocks with optional gradient checkpointing.
        
        Args:
            input_tokens: Tensor of shape [batch_size, num_views * num_patches, hidden_dim]
                The input tokens to process through the transformer blocks.
            gradient_checkpoint: bool, default False
                Whether to use gradient checkpointing to save memory during training.
            checkpoint_every: int, default 1 
                Number of transformer layers to group together for gradient checkpointing.
                Only used when gradient_checkpoint=True.
                
        Returns:
            Tensor of shape [batch_size, num_views * num_patches, hidden_dim]
                The processed tokens after passing through all transformer blocks.
        """
        num_layers = len(transformer_blocks)
        
        if not gradient_checkpoint:
            # Standard forward pass through all layers
            for layer in transformer_blocks:
                input_tokens = layer(input_tokens)
            return input_tokens
            
        # Gradient checkpointing enabled - process layers in groups
        def _process_layer_group(tokens, start_idx, end_idx):
            """Helper to process a group of consecutive layers."""
            for idx in range(start_idx, end_idx):
                tokens = transformer_blocks[idx](tokens)
            return tokens
            
        # Process layer groups with gradient checkpointing
        for start_idx in range(0, num_layers, checkpoint_every):
            end_idx = min(start_idx + checkpoint_every, num_layers)
            input_tokens = torch.utils.checkpoint.checkpoint(
                _process_layer_group,
                input_tokens,
                start_idx,
                end_idx,
                use_reentrant=False
            )
            
        return input_tokens
            

    def get_posed_input(self, images=None, ray_o=None, ray_d=None, method="default_plucker"):
        '''
        Args:
            images: [b, v, c, h, w]
            ray_o: [b, v, 3, h, w]
            ray_d: [b, v, 3, h, w]
            method: Method for creating pose conditioning
        Returns:
            posed_images: [b, v, c+6, h, w] or [b, v, 6, h, w] if images is None
        '''

        if method == "custom_plucker":
            o_dot_d = torch.sum(-ray_o * ray_d, dim=2, keepdim=True)
            nearest_pts = ray_o + o_dot_d * ray_d
            pose_cond = torch.cat([ray_d, nearest_pts], dim=2)
            
        elif method == "aug_plucker":
            o_dot_d = torch.sum(-ray_o * ray_d, dim=2, keepdim=True)
            nearest_pts = ray_o + o_dot_d * ray_d
            o_cross_d = torch.cross(ray_o, ray_d, dim=2)
            pose_cond = torch.cat([o_cross_d, ray_d, nearest_pts], dim=2)
            
        else:  # default_plucker
            o_cross_d = torch.cross(ray_o, ray_d, dim=2)
            pose_cond = torch.cat([o_cross_d, ray_d], dim=2)

        if images is None:
            return pose_cond
        else:
            return torch.cat([images * 2.0 - 1.0, pose_cond], dim=2)

    def _decode_single_branch(self, image_tokens, decoder, height, width):
        patch_size = self.config.model.target_pose_tokenizer.patch_size
        rendered = decoder(image_tokens.to(torch.float32))
        rendered = rearrange(
            rendered,
            "b (hh ww) (p1 p2 c) -> b c (hh p1) (ww p2)",
            hh=height // patch_size,
            ww=width // patch_size,
            p1=patch_size,
            p2=patch_size,
            c=3,
        )
        return rendered

    def _decode_target_views_per_view(
        self,
        latent_tokens,
        target_pose_cond,
        height,
        width,
        gradient_checkpoint,
        checkpoint_every,
    ):
        _, v_target, _, _, _ = target_pose_cond.size()
        all_rgb_rendered = []
        all_semantic_rendered = []
        all_edge_rendered = []

        for v_idx in range(v_target):
            single_pose_cond = target_pose_cond[:, v_idx : v_idx + 1]
            single_pose_tokens = self.target_pose_tokenizer(single_pose_cond)
            decoder_input_tokens = torch.cat((single_pose_tokens, latent_tokens), dim=1)
            decoder_input_tokens = self.transformer_input_layernorm_decoder(decoder_input_tokens)

            transformer_output_tokens = self.pass_layers(
                self.transformer_decoder,
                decoder_input_tokens,
                gradient_checkpoint=gradient_checkpoint,
                checkpoint_every=checkpoint_every,
            )

            n_patches = single_pose_tokens.shape[1]
            n_latent_vectors = latent_tokens.shape[1]
            target_image_tokens, _ = transformer_output_tokens.split(
                [n_patches, n_latent_vectors], dim=1
            )

            all_rgb_rendered.append(
                self._decode_single_branch(
                    target_image_tokens, self.rgb_token_decoder, height, width
                )
            )
            all_semantic_rendered.append(
                self._decode_single_branch(
                    target_image_tokens, self.semantic_token_decoder, height, width
                )
            )
            all_edge_rendered.append(
                self._decode_single_branch(
                    target_image_tokens, self.edge_token_decoder, height, width
                )
            )

        rendered_rgb = torch.stack(all_rgb_rendered, dim=1)
        rendered_semantic = torch.stack(all_semantic_rendered, dim=1)
        rendered_edge = torch.stack(all_edge_rendered, dim=1)
        return rendered_rgb, rendered_semantic, rendered_edge

    def encode(self, source, *, gradient_checkpoint=False):
        """Encode valid source cameras with the same Transformer weights for every view count."""
        posed = self.get_posed_input(images=source.image, ray_o=source.ray_o, ray_d=source.ray_d)

        def encode_group(images):
            batch = images.shape[0]
            patches = self.image_tokenizer(images).reshape(batch, -1, self.n_light_field_latent.shape[-1])
            queries = self.n_light_field_latent.expand(batch, -1, -1)
            encoded = self.pass_layers(
                self.transformer_encoder, torch.cat((queries, patches), dim=1),
                gradient_checkpoint=gradient_checkpoint, checkpoint_every=self.config.training.grad_checkpoint_every,
            )
            return encoded[:, :queries.shape[1]]

        counts = source.get("view_counts")
        if counts is None:
            return encode_group(posed)
        # Grouping by true length keeps padded cameras out of every attention layer.
        rows, outputs = [], []
        for count in counts.unique().tolist():
            group = (counts == count).nonzero(as_tuple=True)[0]
            rows.append(group)
            outputs.append(encode_group(posed[group, :count]))
        return torch.cat(outputs)[torch.cat(rows).argsort()]

    def forward(self, data_batch, has_target_image=True):
        source, target = self.process_data(
            data_batch, has_target_image=has_target_image,
            target_has_input=self.config.training.get("target_has_input", True), compute_rays=True,
        )
        checkpoint_every = self.config.training.grad_checkpoint_every
        checkpointing = self.training and torch.is_grad_enabled()
        latent_tokens = self.encode(source, gradient_checkpoint=checkpointing)
        target_pose_cond = self.get_posed_input(ray_o=target.ray_o, ray_d=target.ray_d)
        height, width = target.image_h_w

        rendered_images, rendered_semantic_images, rendered_edge_images = self._decode_target_views_per_view(
            latent_tokens=latent_tokens,
            target_pose_cond=target_pose_cond,
            height=height,
            width=width,
            gradient_checkpoint=checkpointing,
            checkpoint_every=checkpoint_every,
        )
        if has_target_image:
            loss_metrics = self.loss_computer(
                rendered_images,
                target.image
            )
            semantic_l2_loss = torch.tensor(0.0, device=rendered_images.device)
            semantic_psnr = torch.tensor(0.0, device=rendered_images.device)
            edge_l2_loss = torch.tensor(0.0, device=rendered_images.device)
            edge_psnr = torch.tensor(0.0, device=rendered_images.device)
            semantic_l2_weight = self.config.training.get("semantic_l2_loss_weight", 1.0)
            edge_l2_weight = self.config.training.get("edge_l2_loss_weight", 1.0)

            if hasattr(target, "semantic_image"):
                semantic_l2_loss = F.mse_loss(rendered_semantic_images, target.semantic_image)
                semantic_psnr = -10.0 * torch.log10(torch.clamp(semantic_l2_loss, min=1e-8))

            if hasattr(target, "edge_image"):
                edge_l2_loss = F.mse_loss(rendered_edge_images, target.edge_image)
                edge_psnr = -10.0 * torch.log10(torch.clamp(edge_l2_loss, min=1e-8))

            loss_metrics.loss = (
                loss_metrics.loss
                + semantic_l2_weight * semantic_l2_loss
                + edge_l2_weight * edge_l2_loss
            )
            loss_metrics.semantic_l2_loss = semantic_l2_loss
            loss_metrics.edge_l2_loss = edge_l2_loss
            loss_metrics.semantic_psnr = semantic_psnr
            loss_metrics.edge_psnr = edge_psnr
        else:
            loss_metrics = None

        result = edict(
            input=source,
            target=target,
            loss_metrics=loss_metrics,
            render=rendered_images,
            render_semantic=rendered_semantic_images,
            render_edge=rendered_edge_images,
            )
        
        return result


    @torch.no_grad()
    def render_video(self, data_batch, traj_type="interpolate", num_frames=60, loop_video=False, order_poses=False):
        """
        Render a video from the model.
        
        Args:
            result: Edict from forward pass or just data
            traj_type: Type of trajectory
            num_frames: Number of frames to render
            loop_video: Whether to loop the video
            order_poses: Whether to order poses
            
        Returns:
            result: Updated with video rendering
        """
    
        if data_batch.input is None:
            input, target = self.process_data(data_batch, has_target_image=False, target_has_input=self.config.training.get("target_has_input", True), compute_rays=True)
            data_batch = edict(input=input, target=target)
        else:
            input, target = data_batch.input, data_batch.target
        
        latent_tokens = self.encode(input)
        h, w = input.image_h_w

        if traj_type == "interpolate":
            c2ws = input.c2w # [b, v, 4, 4]
            fxfycxcy = input.fxfycxcy #  [b, v, 4]
            device = input.c2w.device

            # Create intrinsics from fxfycxcy
            intrinsics = torch.zeros((c2ws.shape[0], c2ws.shape[1], 3, 3), device=device) # [b, v, 3, 3]
            intrinsics[:, :,  0, 0] = fxfycxcy[:, :, 0]
            intrinsics[:, :,  1, 1] = fxfycxcy[:, :, 1]
            intrinsics[:, :,  0, 2] = fxfycxcy[:, :, 2]
            intrinsics[:, :,  1, 2] = fxfycxcy[:, :, 3]

            # Loop video if requested
            if loop_video or c2ws.shape[1] == 1:
                c2ws = torch.cat([c2ws, c2ws[:, [0], :]], dim=1)
                intrinsics = torch.cat([intrinsics, intrinsics[:, [0], :]], dim=1)

            # Interpolate camera poses
            all_c2ws, all_intrinsics = [], []
            for b in range(input.image.size(0)):
                cur_c2ws, cur_intrinsics = camera_utils.get_interpolated_poses_many(
                    c2ws[b, :, :3, :4], intrinsics[b], num_frames, order_poses=order_poses
                )
                all_c2ws.append(cur_c2ws.to(device))
                all_intrinsics.append(cur_intrinsics.to(device))

            all_c2ws = torch.stack(all_c2ws, dim=0) # [b, num_frames, 3, 4]
            all_intrinsics = torch.stack(all_intrinsics, dim=0) # [b, num_frames, 3, 3]

            # Add homogeneous row to c2ws
            homogeneous_row = torch.tensor([[[0, 0, 0, 1]]], device=device).expand(all_c2ws.shape[0], all_c2ws.shape[1], -1, -1)
            all_c2ws = torch.cat([all_c2ws, homogeneous_row], dim=2)

            # Convert intrinsics to fxfycxcy format
            all_fxfycxcy = torch.zeros((all_intrinsics.shape[0], all_intrinsics.shape[1], 4), device=device)
            all_fxfycxcy[:, :, 0] = all_intrinsics[:, :, 0, 0]  # fx
            all_fxfycxcy[:, :, 1] = all_intrinsics[:, :, 1, 1]  # fy
            all_fxfycxcy[:, :, 2] = all_intrinsics[:, :, 0, 2]  # cx
            all_fxfycxcy[:, :, 3] = all_intrinsics[:, :, 1, 2]  # cy

        # Compute rays for rendering
        rendering_ray_o, rendering_ray_d = self.process_data.compute_rays(
            fxfycxcy=all_fxfycxcy, c2w=all_c2ws, h=h, w=w, device=device
        )

        # Get pose conditioning for target views
        target_pose_cond = self.get_posed_input(
            ray_o=rendering_ray_o.to(input.image.device), 
            ray_d=rendering_ray_d.to(input.image.device)
        )
                
        height, width = target.image_h_w
        video_rendering, _, _ = self._decode_target_views_per_view(
            latent_tokens=latent_tokens,
            target_pose_cond=target_pose_cond,
            height=height,
            width=width,
            gradient_checkpoint=False,
            checkpoint_every=1,
        )
        data_batch.video_rendering = video_rendering.cpu()

        return data_batch

    @torch.no_grad()
    def load_ckpt(self, load_path):
        if os.path.isdir(load_path):
            ckpt_names = [file_name for file_name in os.listdir(load_path) if file_name.endswith(".pt")]
            ckpt_names = sorted(ckpt_names, key=lambda x: x)
            ckpt_paths = [os.path.join(load_path, ckpt_name) for ckpt_name in ckpt_names]
        else:
            ckpt_paths = [load_path]
        try:
            checkpoint = torch.load(ckpt_paths[-1], map_location="cpu", weights_only=True)
        except Exception:
            traceback.print_exc()
            print(f"Failed to load {ckpt_paths[-1]}")
            return None
        
        self.load_state_dict(checkpoint["model"], strict=False)
        return 0

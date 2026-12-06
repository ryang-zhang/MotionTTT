"""
metrics.py

Utility classes defining a Metrics container and multiple Trackers to enable model/stage-specific logging to various
endpoints (e.g., JSONL local logs, Weights & Biases).
"""

from fnmatch import fnmatchcase
import math
from typing import Tuple
import re
import json
import numpy as np
import torch

from accelerate.logging import get_logger

logger = get_logger(__name__)


# === Define Tracker Interface ===
#

# utils/cli_parser.py


def normalize_dotlist_args(args):
    """
    Convert ['--x.y', 'val'] and ['--flag'] → ['x.y=val', 'flag=true']
    """
    normalized = []
    skip = False
    for i in range(len(args)):
        if skip:
            skip = False
            continue

        arg = args[i]
        if arg.startswith("--"):
            key = arg.lstrip("-")
            if "=" in key:
                normalized.append(key)
            elif i + 1 < len(args) and not args[i + 1].startswith("--"):
                normalized.append(f"{key}={args[i + 1]}")
                skip = True
            else:
                normalized.append(f"{key}=true")
        else:
            pass  # skip orphaned values
    return normalized


def build_warmup_stable_decay_scheduler(
    optimizer,
    num_warmup_steps,
    num_stable_steps,
    num_decay_steps,
    min_lr_ratio=0.0,
):
    """Create a cosine warmup-stable-decay learning-rate schedule."""
    num_warmup_steps = int(num_warmup_steps)
    num_stable_steps = int(num_stable_steps)
    num_decay_steps = int(num_decay_steps)
    min_lr_ratio = float(min_lr_ratio)

    phase_steps = (num_warmup_steps, num_stable_steps, num_decay_steps)
    if any(step < 0 for step in phase_steps):
        raise ValueError(f"WSD phase lengths must be non-negative, got {phase_steps}")
    if sum(phase_steps) <= 0:
        raise ValueError("WSD requires at least one scheduler step")
    if not 0.0 <= min_lr_ratio <= 1.0:
        raise ValueError(
            f"min_lr_ratio must be in [0, 1], got {min_lr_ratio}"
        )

    stable_end = num_warmup_steps + num_stable_steps

    def lr_lambda(current_step):
        if num_warmup_steps > 0 and current_step < num_warmup_steps:
            return float(current_step) / float(num_warmup_steps)
        if current_step < stable_end:
            return 1.0
        if num_decay_steps == 0:
            return min_lr_ratio

        decay_step = min(max(current_step - stable_end, 0), num_decay_steps)
        decay_progress = float(decay_step) / float(num_decay_steps)
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_param_lr_groups(model, cfg):
    """
    build multiple param groups based on cfg.trainer.learning_rate.
    support specifying different learning rates for different modules, the rest use base.

    Args:
        vla: nn.Module model object
        cfg: config object, requires cfg.trainer.learning_rate dictionary

    Returns:
        List[Dict]: param_groups that can be used to build optimizer with torch.optim
    """

    lr_cfg = cfg.trainer.learning_rate
    base_lr = lr_cfg.get("base", 1e-4)  # default base learning rate

    freeze_modules = cfg.trainer.get("freeze_modules", "")
    if not isinstance(freeze_modules, str):
        freeze_modules = ""
    freeze_patterns = [p.strip() for p in freeze_modules.split(",") if p.strip()]

    used_params = set()
    frozen_params = set()
    param_groups = []

    def _resolve_params(root, dotted_path):
        target = root
        for attr in dotted_path.split("."):
            target = getattr(target, attr)
        if isinstance(target, torch.nn.Parameter):
            return [target]
        if target is None:
            return []
        return list(target.parameters())

    for freeze_path in freeze_patterns:
        try:
            frozen_params.update(id(p) for p in _resolve_params(model, freeze_path))
        except AttributeError:
            print(f"⚠️ freeze module path does not exist: {freeze_path}")
            continue

    # Sort descending by module-path depth so child overrides (e.g. action_model.vector_field)
    # always claim their parameters before parent paths (e.g. action_model), preventing
    # duplicate parameters across optimizer param groups regardless of YAML ordering.
    lr_items = [
        (idx, module_name, lr)
        for idx, (module_name, lr) in enumerate(lr_cfg.items())
        if module_name != "base"
    ]
    lr_items.sort(key=lambda item: (-len(item[1].split(".")), item[0]))

    for _, module_name, lr in lr_items:
        try:
            raw_params = _resolve_params(model, module_name)
            params = [
                p
                for p in raw_params
                if p.requires_grad and id(p) not in frozen_params and id(p) not in used_params
            ]
            if params:
                param_groups.append({"params": params, "lr": lr, "name": module_name})
                used_params.update(id(p) for p in params)
        except AttributeError:
            logger.warning(f"⚠️ module path `{module_name}` not found in model")

    # assign base learning rate to the remaining unused parameters (exclude frozen ones)
    other_params = [
        p
        for p in model.parameters()
        if p.requires_grad
        and id(p) not in used_params
        and id(p) not in frozen_params
    ]
    if other_params:
        param_groups.append({"params": other_params, "lr": base_lr, "name": "base"})

    if not param_groups:
        raise RuntimeError(
            "No trainable parameters were selected for the optimizer. "
            "Check trainer.trainable_modules/freeze_modules."
        )

    return param_groups


import torch.distributed as dist


def only_main_process(func):
    """
    decorator: only run in main process (rank=0)
    """

    def wrapper(*args, **kwargs):
        if dist.is_initialized() and dist.get_rank() != 0:
            return None  # non-main process does not execute
        return func(*args, **kwargs)

    return wrapper


from torchvision.ops import box_iou
from PIL import Image


def resize_images(images, target_size=(224, 224)):
    """
    recursively resize all images in the nested list.

    :param images: nested list of images or single image.
    :param target_size: target size (width, height) after resizing.
    :return: resized images list, keeping the original nested structure.
    """
    if isinstance(images, Image.Image):  # if it is a single PIL image
        return images.resize(target_size)
    elif isinstance(images, list):  # if it is a list, recursively process each element
        return [resize_images(img, target_size) for img in images]
    else:
        raise ValueError("Unsupported image type or structure.")


import torch.distributed as dist


class TrainerUtils:
    @staticmethod
    def configure_trainable_parameters(
        model,
        freeze_modules="",
        trainable_modules="",
    ):
        """Apply an explicit trainable allowlist, or fall back to freezing paths.

        Patterns use shell wildcards against full parameter names. A pattern
        without a wildcard also selects a parameter or every parameter below
        the named module path.
        """
        patterns = []
        if isinstance(trainable_modules, str):
            patterns = [
                pattern.strip()
                for pattern in trainable_modules.split(",")
                if pattern.strip()
            ]
        if not patterns:
            return TrainerUtils.freeze_backbones(
                model, freeze_modules=freeze_modules
            )

        named_parameters = list(model.named_parameters())
        for _, parameter in named_parameters:
            parameter.requires_grad = False

        match_counts = {pattern: 0 for pattern in patterns}
        trainable_names = []
        for name, parameter in named_parameters:
            matched_patterns = [
                pattern
                for pattern in patterns
                if name == pattern
                or name.startswith(pattern + ".")
                or fnmatchcase(name, pattern)
            ]
            if matched_patterns:
                parameter.requires_grad = True
                trainable_names.append(name)
                for pattern in matched_patterns:
                    match_counts[pattern] += 1

        unmatched_patterns = [
            pattern for pattern, count in match_counts.items() if count == 0
        ]
        if unmatched_patterns:
            raise ValueError(
                "trainer.trainable_modules patterns matched no parameters: "
                + ", ".join(unmatched_patterns)
            )
        if not trainable_names:
            raise RuntimeError("The trainable parameter allowlist selected nothing")

        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        if rank == 0:
            print("#" * 30)
            print(f"Trainable parameter patterns: {patterns}")
            print(
                f"Selected {len(trainable_names)} parameter tensors "
                f"({sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad):,} parameters)"
            )
        return model

    @staticmethod
    def freeze_backbones(model, freeze_modules=""):
        """
        directly freeze the specified submodules based on the relative module path list (patterns), no longer recursively find all submodule names:
          - patterns: read from config.trainer.freeze_modules, separated by commas to get the "relative path" list
            for example "qwen_vl_interface, action_model.net",
            it means to freeze model.qwen_vl_interface and model.action_model.net.

        Args:
            model: nn.Module model object
            freeze_modules: relative module path list (patterns)

        Returns:
            model: nn.Module model object
        return:
          - model:
        """
        frozen = []
        print("#"*30)
        print(freeze_modules)
        if freeze_modules and type(freeze_modules) == str:
            # split and remove whitespace
            patterns = [p.strip() for p in freeze_modules.split(",") if p.strip()] if freeze_modules else []

            for path in patterns:
                # split the "relative path" by dots, for example "action_model.net" → ["action_model", "net"]
                attrs = path.split(".")
                module = model
                try:
                    for attr in attrs:
                        module = getattr(module, attr)
                    # if the module is successfully get, freeze it and its all submodule parameters
                    for param in module.parameters():
                        param.requires_grad = False
                    frozen.append(path)
                except AttributeError:
                    # if the attribute does not exist, skip and print warning
                    print(f"⚠️ module path does not exist, cannot freeze: {path}")
                    continue

        # accelerator.wait_for_everyone()  # synchronize when distributed training
        if dist.get_rank == 0:
            print(f"🔒 Frozen modules with re pattern: {frozen}")
        return model

    @staticmethod
    def print_trainable_parameters(model):
        """
        print the total number of parameters and trainable parameters of the model
        :param model: PyTorch model instance
        """
        if dist.get_rank() != 0:
            return
        print("📊 model parameter statistics:")
        num_params = sum(p.numel() for p in model.parameters())
        num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"# Parameters (in millions): {num_params / 10**6:.3f} Total, {num_trainable_params / 10**6:.3f} Trainable"
        )
        return num_params, num_trainable_params

    @staticmethod
    def _load_fm_to_ode_migration(model, checkpoint: dict, rank: int = 0) -> None:
        """Strictly migrate a FlowmatchingActionHead checkpoint into ODEActionHead.

        Preserves 100% of ``backbone_interface.*``, ``action_model.model.*``
        (16 DiT blocks + 8 TTTLayers + timestep_encoder + proj_out_1/2),
        ``action_model.register_tokens``, and shape-compatible
        ``action_model.state_encoder.*`` (supporting single-emb MLP -> multi-emb
        CategorySpecificMLP broadcast warm-start). Fails loudly if any shared
        key is missing or any non-allowlisted key is unexpected.
        """
        model_sd = model.state_dict()
        filtered_ckpt = dict(checkpoint)

        # Optional warm-start: single-emb MLP state_encoder -> multi-emb CategorySpecificMLP
        se_l1_w = "action_model.state_encoder.layer1.weight"
        se_l1_W = "action_model.state_encoder.layer1.W"
        if se_l1_w in filtered_ckpt and se_l1_W in model_sd:
            for layer_idx in ("layer1", "layer2"):
                w_key = f"action_model.state_encoder.{layer_idx}.weight"
                b_key = f"action_model.state_encoder.{layer_idx}.bias"
                W_key = f"action_model.state_encoder.{layer_idx}.W"
                B_key = f"action_model.state_encoder.{layer_idx}.b"
                if w_key in filtered_ckpt and W_key in model_sd:
                    w_t = filtered_ckpt[w_key].transpose(0, 1)  # (in, out)
                    if tuple(w_t.shape) == tuple(model_sd[W_key].shape[1:]):
                        n_cat = model_sd[W_key].shape[0]
                        filtered_ckpt[W_key] = w_t.unsqueeze(0).expand(n_cat, -1, -1).contiguous()
                        filtered_ckpt.pop(w_key)
                if b_key in filtered_ckpt and B_key in model_sd:
                    b_v = filtered_ckpt[b_key]
                    if tuple(b_v.shape) == tuple(model_sd[B_key].shape[1:]):
                        n_cat = model_sd[B_key].shape[0]
                        filtered_ckpt[B_key] = b_v.unsqueeze(0).expand(n_cat, -1).contiguous()
                        filtered_ckpt.pop(b_key)

        # Drop shape-mismatched state_encoder keys cleanly (e.g. HUMANO state_dim change).
        skipped_state_enc = []
        for key in list(filtered_ckpt.keys()):
            if key.startswith("action_model.state_encoder.") and key in model_sd:
                if tuple(filtered_ckpt[key].shape) != tuple(model_sd[key].shape):
                    skipped_state_enc.append(key)
                    filtered_ckpt.pop(key)

        incompatible = model.load_state_dict(filtered_ckpt, strict=False)
        missing_keys = list(incompatible.missing_keys)
        unexpected_keys = list(incompatible.unexpected_keys)

        allowed_missing_prefixes = (
            "action_model.cond_readout.",
            "action_model.vector_field.",
            "action_model.init_action_head.",
            "action_model.diversity_head.",
        )
        allowed_missing_exact = {"action_model.ode_query_tokens"}
        if skipped_state_enc:
            allowed_missing_prefixes = (*allowed_missing_prefixes, "action_model.state_encoder.")

        allowed_unexpected_prefixes = (
            "action_model.action_encoder.",
            "action_model.action_decoder.",
            "action_model.position_embedding.",
        )
        state_enc_absent = not any(k.startswith("action_model.state_encoder.") for k in model_sd)
        if state_enc_absent or skipped_state_enc:
            allowed_unexpected_prefixes = (*allowed_unexpected_prefixes, "action_model.state_encoder.")

        bad_missing = [
            k for k in missing_keys
            if k not in allowed_missing_exact and not k.startswith(allowed_missing_prefixes)
        ]
        bad_unexpected = [
            k for k in unexpected_keys
            if not k.startswith(allowed_unexpected_prefixes)
        ]
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                "FM->ODE checkpoint migration verification failed! "
                f"Disallowed missing keys ({len(bad_missing)}): {bad_missing[:10]}; "
                f"Disallowed unexpected keys ({len(bad_unexpected)}): {bad_unexpected[:10]}"
            )
        if rank == 0:
            loaded_count = len(model_sd) - len(missing_keys)
            print(
                f"✅ Verified FM->ODE migration: {loaded_count}/{len(model_sd)} model keys loaded strictly, "
                f"{len(missing_keys)} fresh ODE keys, {len(unexpected_keys)} retired FM keys skipped"
            )

    @staticmethod
    def load_pretrained_backbones(
        model,
        checkpoint_path=None,
        reload_modules=None,
        checkpoint_load_mode: str = "flexible",
    ):
        """
        load checkpoint:
        - if reload_modules is set, load by path part (supports both nn.Module and nn.Parameter)
        - otherwise load according to ``checkpoint_load_mode``:
          ``"flexible"`` (default strict=False), ``"strict"`` (strict=True),
          or ``"fm_to_ode_migration"`` (strict shared-key verification for FM -> ODE).
        """
        if not checkpoint_path:
            return model
        mode = str(checkpoint_load_mode or "flexible").lower()
        if mode not in ("flexible", "strict", "fm_to_ode_migration"):
            raise ValueError(
                f"Unsupported checkpoint_load_mode={checkpoint_load_mode!r}; "
                "expected 'flexible', 'strict', or 'fm_to_ode_migration'"
            )
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
        if rank == 0:
            print(f"📦 loading checkpoint: {checkpoint_path} (mode={mode})")

        loaded_modules = []
        # Serialize checkpoint loading across ranks to avoid peak CPU memory
        # being multiplied by world_size (which can OOM in containerized envs).
        for r in range(world_size):
            if r == rank:
                try:
                    checkpoint = torch.load(
                        checkpoint_path, map_location="cpu", mmap=True, weights_only=False
                    )
                except TypeError:
                    # fallback for older torch without mmap/weights_only kwargs
                    checkpoint = torch.load(checkpoint_path, map_location="cpu")
                except Exception as e:
                    raise RuntimeError(f"❌ loading checkpoint failed: {e}")

                if reload_modules:  # partial load
                    module_paths = [p.strip() for p in reload_modules.split(",") if p.strip()]
                    for path in module_paths:
                        sub_modules = path.split(".")
                        target = model
                        try:
                            for module_name in sub_modules:
                                target = getattr(target, module_name)
                            if isinstance(target, torch.nn.Parameter):
                                if path in checkpoint:
                                    src = checkpoint[path]
                                    if tuple(src.shape) != tuple(target.shape):
                                        raise RuntimeError(
                                            f"Shape mismatch loading parameter '{path}': "
                                            f"ckpt {tuple(src.shape)} vs model {tuple(target.shape)}"
                                        )
                                    with torch.no_grad():
                                        target.copy_(src.to(device=target.device, dtype=target.dtype))
                                    if rank == 0:
                                        print(f"✅ parameter loaded to '{path}'")
                                    loaded_modules.append(path)
                                elif rank == 0:
                                    print(f"⚠️ parameter not found in checkpoint '{path}'")
                            else:
                                prefix = path + "."
                                sub_state_dict = {
                                    k[len(prefix):]: v for k, v in checkpoint.items() if k.startswith(prefix)
                                }
                                if sub_state_dict:
                                    target.load_state_dict(sub_state_dict, strict=True)
                                    if rank == 0:
                                        print(f"✅ parameters loaded to module '{path}'")
                                    loaded_modules.append(path)
                                else:
                                    if rank == 0:
                                        print(f"⚠️ parameters not found in checkpoint '{path}'")
                        except AttributeError:
                            if rank == 0:
                                print(f"❌ cannot find module path: {path}")
                else:  # full load
                    try:
                        if mode == "fm_to_ode_migration":
                            TrainerUtils._load_fm_to_ode_migration(model, checkpoint, rank=rank)
                        elif mode == "strict":
                            model.load_state_dict(checkpoint, strict=True)
                            if rank == 0:
                                print("✅ loaded <full_model> model parameters (strict=True)")
                        else:
                            model.load_state_dict(checkpoint, strict=False)
                            if rank == 0:
                                print("✅ loaded <full_model> model parameters")
                        loaded_modules = ["<full_model>"]
                    except Exception as e:
                        raise RuntimeError(f"❌ loading full model failed: {e}")

                del checkpoint
                import gc
                gc.collect()
            if world_size > 1:
                dist.barrier()
        return model

    @staticmethod
    def print_freeze_status(model):
        """
        print the freezing status of each parameter in the model
        :param model: PyTorch model instance
        """
        for name, param in model.named_parameters():
            status = "Frozen" if not param.requires_grad else "Trainable"
            print(f"{name:60s}  |  {status}")

    @staticmethod
    def setup_distributed_training(accelerator, *components):
        """
        use Accelerator to prepare distributed training components
        :param accelerator: Accelerate instance
        :param components: any number of components (such as model, optimizer, dataloader, etc.)
        :return: prepared distributed components (in the same order as input)
        """

        # use accelerator.prepare method to wrap components
        prepared_components = accelerator.prepare(*components)
        return prepared_components

    @staticmethod
    def euclidean_distance(predicted: np.ndarray, ground_truth: np.ndarray) -> float:
        return np.linalg.norm(predicted - ground_truth)

    @staticmethod
    def _reset_dataloader(dataloader, epoch_counter):
        """safe reset dataloader iterator"""
        # 1. update epoch counter
        epoch_counter += 1

        # 2. set new epoch (distributed core)
        if hasattr(dataloader, "sampler") and callable(getattr(dataloader.sampler, "set_epoch", None)):
            dataloader.sampler.set_epoch(epoch_counter)

        # 3. create new iterator
        return iter(dataloader), epoch_counter

    @staticmethod
    def compute_grad_angle_with_stats(grads_a: list[torch.Tensor], grads_v: list[torch.Tensor]) -> Tuple[float, float]:
        """
        compute the cosine angle between two groups of gradient vectors (degrees), and calculate the average angle and variance.
        grads_a, grads_v: gradient Tensor list corresponding to the same parameter list interface_params
        return:
            mean_angle_deg: average angle (degrees)
            angle_variance: angle variance
        """
        angle_degs = []

        # compute the cosine angle between each gradient block grads_a[0].shape = 1280, 3, 14, 14
        # grads_1 = grads_a[0][0]  # [3, 14, 14]
        # grads_2 = grads_v[0][0]
        # grads_a = grads_1.view(-1, 3)  # reshape to [196, 3]
        # grads_v = grads_2.view(-1, 3)

        # lang linear
        # reshape to 14*14, 3
        # layer
        grads_action = grads_a[0]  # [2048, 11008]
        grads_action = grads_action[
            :32, :7
        ]  # only take the first 7 elements, avoid cosim failure in high-dimensional space
        grads_vl = grads_v[0]  # [2048, 11008]
        grads_vl = grads_vl[
            :32, :7
        ]  # only take the first 32 elements, 7 dimensions, avoid cosim failure in high-dimensional space
        for g_a, g_v in zip(grads_action, grads_vl):
            dot = torch.sum(g_a * g_v)
            norm_a_sq = torch.sum(g_a * g_a)
            norm_v_sq = torch.sum(g_v * g_v)

            # avoid division by zero
            norm_a = torch.sqrt(norm_a_sq + 1e-16)
            norm_v = torch.sqrt(norm_v_sq + 1e-16)

            cos_sim = (dot / (norm_a * norm_v)).clamp(-1.0, 1.0)
            angle_rad = torch.acos(cos_sim)
            angle_deg = angle_rad * (180.0 / torch.pi)

            angle_degs.append(angle_deg.item())

        # compute the average angle and variance
        angle_degs_tensor = torch.tensor(angle_degs)
        mean_angle_deg = torch.mean(angle_degs_tensor).item()
        angle_variance = torch.sqrt(torch.var(angle_degs_tensor)).item()
        # accelerator.wait_for_everyone()
        return mean_angle_deg, angle_variance

    @staticmethod
    def pcgrad_project(grads_a: list[torch.Tensor], grads_v: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        apply PCGrad projection to the second group of gradients grads_v, suppress negative transfer between grads_a and grads_v
        if the dot product of two groups of gradients < 0, then:
            grads_v <- grads_v - (dot / ||grads_a||^2) * grads_a
        return the new grads_v list
        """
        # first compute dot and ||grads_a||^2
        dot, norm_a_sq = 0.0, 0.0
        for g_a, g_v in zip(grads_a, grads_v):
            dot += torch.sum(g_a * g_v)
            norm_a_sq += torch.sum(g_a * g_a)

        if dot < 0:
            coeff = dot / (norm_a_sq + 1e-6)
            # projection
            grads_v = [g_v - coeff * g_a for g_a, g_v in zip(grads_a, grads_v)]

        return grads_v

    @staticmethod
    def eval_qwenpi(qwenpi, dataloader, num_batches=20):
        """
        evaluate QwenQFormerDiT model, compute IoU and action distance.

        Args:
            qwenpi: QwenQFormerDiT model instance.
            dataloader: data loader.
            num_batches: number of batches to evaluate.

        Returns:
            dict: contains IoU and action distance evaluation results.
        """
        iou_scores = []
        action_distances = []
        count = 0

        dataset_iter = iter(dataloader)
        while count < num_batches:
            try:
                batch_samples = next(dataset_iter)
                count += 1
            except StopIteration:
                break

            # extract data
            images = [example["image"] for example in batch_samples]
            instructions = [example["lang"] for example in batch_samples]
            actions = [example["action"] for example in batch_samples]
            solutions = [example["solution"] for example in batch_samples]

            # model prediction
            predicted_solutions, normalized_actions = qwenpi.predict_action_withCoT(
                images=images, instructions=instructions, use_ddim=False, num_ddim_steps=20
            )

            # extract and convert predicted results
            parsed_solutions = []
            for solution in predicted_solutions:
                parsed_solution = TrainerUtils.extract_json_from_string(solution)
                parsed_solutions.append(parsed_solution)

            # compute IoU
            for pred_dict, gt_dict in zip(parsed_solutions, solutions):
                pred_pick_bbox = torch.tensor(pred_dict["pick"]["bbox_2d"], dtype=torch.float32).unsqueeze(0)
                gt_pick_bbox = torch.tensor(gt_dict["pick"]["bbox_2d"], dtype=torch.float32).unsqueeze(0)
                pred_place_bbox = torch.tensor(pred_dict["place"]["bbox_2d"], dtype=torch.float32).unsqueeze(0)
                gt_place_bbox = torch.tensor(gt_dict["place"]["bbox_2d"], dtype=torch.float32).unsqueeze(0)

                pick_iou = box_iou(pred_pick_bbox, gt_pick_bbox).item()
                place_iou = box_iou(pred_place_bbox, gt_place_bbox).item()

                iou_scores.append({"pick_iou": pick_iou, "place_iou": place_iou})

            # compute action distance
            actions = np.array(actions)  # convert to numpy array
            num_pots = np.prod(actions.shape)  # B*len*dim
            action_distance = TrainerUtils.euclidean_distance(normalized_actions, actions)
            average_action_distance = action_distance / num_pots
            action_distances.append(average_action_distance)

        # summarize results
        avg_action_distance = np.mean(action_distances)
        return {"iou_scores": iou_scores, "average_action_distance": avg_action_distance}

    @staticmethod
    def extract_json_from_string(input_string):
        """
        extract valid JSON part from string and convert to dictionary.

        Args:
            input_string (str): string containing extra characters.

        Returns:
            dict: dictionary extracted and parsed.
        """
        json_match = re.search(r"{.*}", input_string, re.DOTALL)
        if json_match:
            json_str = json_match.group(0)
            try:
                return json.loads(json_str)
            except json.JSONDecodeError as e:
                print(f"JSON decode failed: {e}")
                return None
        else:
            print("No valid JSON part found")
            return None

    def _get_latest_checkpoint(self, checkpoint_dir):
        """Find the latest checkpoint in the directory based on step number."""
        if not os.path.exists(checkpoint_dir):
            self.accelerator.print(f"No checkpoint directory found at {checkpoint_dir}")
            return None, 0

        # 获取所有符合命名规则，确保只匹配以 .pt 结尾的文件
        checkpoints = [
            f for f in os.listdir(checkpoint_dir) 
            if re.match(r"steps_(\d+)_pytorch_model\.pt$", f)  # 添加 $ 确保以 .pt 结尾
            and os.path.isfile(os.path.join(checkpoint_dir, f))  # 确保是文件
        ]

        if not checkpoints:
            self.accelerator.print(f"No checkpoints found in {checkpoint_dir}")
            return None, 0

        # 提取步数并排序
        try:
            checkpoints_with_steps = [
                (ckpt, int(re.search(r"steps_(\d+)_pytorch_model\.pt", ckpt).group(1)))
                for ckpt in checkpoints
            ]
        except AttributeError as e:
            self.accelerator.print(f"Error parsing checkpoint filenames: {e}")
            return None, 0

        # 按步数排序，获取最新的 checkpoint
        checkpoints_with_steps.sort(key=lambda x: x[1])
        latest_checkpoint, completed_steps = checkpoints_with_steps[-1]

        latest_checkpoint_path = os.path.join(checkpoint_dir, latest_checkpoint)
        self.accelerator.print(f"Latest checkpoint found: {latest_checkpoint_path}")
        return latest_checkpoint_path, completed_steps

import os


def is_main_process():
    rank = int(os.environ.get("RANK", 0))  # if RANK is not set, default to 0
    return rank == 0

"""YOLOv8 World Model.

This module contains the WorldModel class for YOLOv8 world detection.
Migrated from yolov8.models.tasks to improve code organization.
"""
import torch

from yolov8.models.yolov8.detect import DetectionModel
from ultralytics.nn.modules import C2fAttn, ImagePoolingAttn, WorldDetect
from ultralytics.utils.plotting import feature_visualization


class WorldModel(DetectionModel):
    """YOLOv8 World Model."""

    def __init__(self, cfg="yolov8n-world.yaml", ch=3, nc=None, verbose=True):
        """Initialize YOLOv8 world model with given config and parameters."""
        self.txt_feats = torch.zeros(1, nc or 80, 512)
        self.clip_model = None
        self._initializing_world_model = True
        super().__init__(cfg=cfg, ch=ch, nc=nc, verbose=verbose)
        self._initializing_world_model = False

    @staticmethod
    def _validated_classes(text) -> list[str]:
        if not isinstance(text, (list, tuple)) or not text:
            raise ValueError("WorldModel classes must be a non-empty list of strings")
        classes = [str(name).strip() for name in text]
        if any(not name for name in classes):
            raise ValueError("WorldModel class names must not be empty")
        return classes

    def set_classes(self, text, batch=80, cache_clip_model=True):
        """Encode and install text classes for open-vocabulary inference."""
        classes = self._validated_classes(text)
        self.txt_feats = self.get_text_pe(
            classes,
            batch=batch,
            cache_clip_model=cache_clip_model,
        )
        self.nc = len(classes)
        self.model[-1].nc = self.nc
        self.names = {index: name for index, name in enumerate(classes)}

    def get_text_pe(self, text, batch=80, cache_clip_model=True):
        """Return CLIP text embeddings for the requested classes."""
        classes = self._validated_classes(text)
        if isinstance(batch, bool) or not isinstance(batch, int) or batch <= 0:
            raise ValueError("WorldModel text batch size must be a positive integer")

        from ultralytics.nn.text_model import build_text_model

        device = next(self.model.parameters()).device
        if self.clip_model is None and cache_clip_model:
            self.clip_model = build_text_model("clip:ViT-B/32", device=device)
        text_model = self.clip_model if cache_clip_model else build_text_model("clip:ViT-B/32", device=device)
        text_tokens = text_model.tokenize(classes)
        features = [text_model.encode_text(tokens).detach() for tokens in text_tokens.split(batch)]
        encoded = features[0] if len(features) == 1 else torch.cat(features, dim=0)
        return encoded.reshape(-1, len(classes), encoded.shape[-1])

    def _resolved_text_features(self, x, txt_feats=None):
        features = self.txt_feats if txt_feats is None else txt_feats
        if not isinstance(features, torch.Tensor) or features.ndim != 3:
            raise ValueError("WorldModel text features must have shape [batch, classes, channels]")
        if (
            txt_feats is None
            and not self._initializing_world_model
            and not torch.count_nonzero(features).item()
        ):
            raise RuntimeError("WorldModel classes are not configured; call set_classes() before inference")
        features = features.to(device=x.device, dtype=x.dtype)
        if features.shape[0] == 1 and x.shape[0] != 1:
            features = features.expand(x.shape[0], -1, -1)
        elif features.shape[0] != x.shape[0]:
            raise ValueError("WorldModel text-feature batch size must be one or match the image batch")
        return features

    def predict(self, x, profile=False, visualize=False, txt_feats=None, augment=False, embed=None):
        """Perform a WorldModel forward pass with text-conditioned layers."""
        if augment:
            raise ValueError("WorldModel does not support augmented inference")
        text_features = self._resolved_text_features(x, txt_feats)
        original_text_features = text_features.clone()
        outputs, timings, embeddings = [], [], []
        embed_layers = frozenset(embed) if embed is not None else frozenset()
        max_embed = max(embed_layers) if embed_layers else None

        for module in self.model:
            if module.f != -1:
                x = (
                    outputs[module.f]
                    if isinstance(module.f, int)
                    else [x if index == -1 else outputs[index] for index in module.f]
                )
            if profile:
                self._profile_one_layer(module, x, timings)
            if isinstance(module, C2fAttn):
                x = module(x, text_features)
            elif isinstance(module, WorldDetect):
                x = module(x, original_text_features)
            elif isinstance(module, ImagePoolingAttn):
                text_features = module(x, text_features)
            else:
                x = module(x)

            outputs.append(x if module.i in self.save else None)
            if visualize:
                feature_visualization(x, module.type, module.i, save_dir=visualize)
            if module.i in embed_layers:
                embeddings.append(torch.nn.functional.adaptive_avg_pool2d(x, (1, 1)).flatten(1))
                if module.i == max_embed:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def loss(self, batch, preds=None):
        """Compute detection loss with per-batch text features."""
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()
        if preds is None:
            if "txt_feats" not in batch:
                raise KeyError("WorldModel training batches must contain txt_feats")
            preds = self.forward(batch["img"], txt_feats=batch["txt_feats"])
        return self.criterion(preds, batch)

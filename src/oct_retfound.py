"""Adaptadores de Ana Júlia no mesmo contrato de oct_gpu: RETFound OCT, ViT-L supervisionado e CNN do zero.

Não altera os módulos de Paula. `ViTBackbone` herda `embed` de `oct_gpu.Backbone`, então benchmark,
extract_chunks, fit_linear e save_evaluation funcionam sem mudanças. O ajuste parcial reutiliza
`oct_gpu.fit_partial`, trocando apenas a classe de rede durante a chamada.
"""
from pathlib import Path
from functools import partial
import sys, hashlib, json
import numpy as np
import torch
from torch import nn
import oct_gpu
from oct_experiments import sha

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
PREPROCESSING = {'rgb': True, 'size': [224, 224], 'resize': 'PIL_BICUBIC_whole_image', 'crop': False,
                 'aspect_ratio_preserved': False, 'rescale': 1 / 255, 'augmentations': False}


def state_digest(model):
    """SHA-256 dos tensores do state_dict, em ordem: identifica os pesos realmente carregados."""
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def build_retfound(checkpoint, retfound_repo, global_pool=True):
    """Arquitetura oficial (models_vit.RETFound_mae) com os pesos MAE do encoder."""
    repo = str(Path(retfound_repo))
    if repo not in sys.path: sys.path.insert(0, repo)
    import models_vit
    model = models_vit.RETFound_mae(img_size=224, num_classes=0, drop_path_rate=0., global_pool=global_pool)
    # Checkpoint oficial baixado pelo próprio projeto; contém objetos além de tensores.
    state = torch.load(checkpoint, map_location='cpu', weights_only=False)['model']
    assert state['pos_embed'].shape == model.pos_embed.shape, 'pos_embed incompatível com 224 px.'
    msg = model.load_state_dict(state, strict=False)
    # global_pool=True: norm final é removida e fc_norm (LayerNorm 1/0) é nova, como no repositório oficial.
    allowed_missing = {'fc_norm.weight', 'fc_norm.bias'} if global_pool else set()
    assert set(msg.missing_keys) <= allowed_missing, f'Pesos do encoder ausentes: {msg.missing_keys}'
    bad = [k for k in msg.unexpected_keys if not (k.startswith('decoder') or k == 'mask_token'
           or (global_pool and k.startswith('norm.')))]
    assert not bad, f'Chaves inesperadas: {bad}'
    return model, {'missing_keys': sorted(msg.missing_keys), 'n_unexpected_keys': len(msg.unexpected_keys)}


def retfound_features(model, x):
    return model.forward_features(x).reshape(x.shape[0], -1)


def timm_cls_features(model, x):
    return model.forward_head(model.forward_features(x), pre_logits=True)


class ViTBackbone(oct_gpu.Backbone):
    """Mesma interface de oct_gpu.Backbone (model, mean, std, dim, identity, preprocessing, forward, embed)."""
    def __init__(self, name, device, checkpoint=None, retfound_repo=None, global_pool=True,
                 timm_name='vit_large_patch16_224.augreg_in21k_ft_in1k'):
        self.name = name; self.device = torch.device(device)
        if name == 'retfound_mae_oct':
            assert checkpoint and Path(checkpoint).is_file(), 'Baixe RETFound_mae_natureOCT.pth.'
            self.model, load_report = build_retfound(checkpoint, retfound_repo, global_pool)
            self.features = retfound_features
            self.mean, self.std = IMAGENET_MEAN, IMAGENET_STD  # util/datasets.py oficial
            self.identity = {'repo': 'YukunZhou/RETFound_mae_natureOCT', 'file': 'RETFound_mae_natureOCT.pth',
                             'checkpoint_sha256': sha(checkpoint), 'architecture': 'models_vit.RETFound_mae ViT-L/16',
                             'feature': ('mean of patch tokens (no CLS) + fc_norm, official global_pool=True'
                                         if global_pool else 'CLS token after pretrained final norm'),
                             'global_pool': global_pool, 'load_report': load_report}
        elif name == 'vit_large_supervised':
            import timm
            self.model = timm.create_model(timm_name, pretrained=True, num_classes=0)
            self.features = timm_cls_features
            cfg = self.model.pretrained_cfg
            self.mean, self.std = list(cfg['mean']), list(cfg['std'])
            self.identity = {'timm_name': timm_name, 'hf_hub_id': cfg.get('hf_hub_id'), 'timm_version': timm.__version__,
                             'feature': 'CLS token after final norm (forward_head pre_logits)'}
        else:
            raise ValueError(name)
        self.dim = int(self.model.embed_dim); assert self.dim == 1024
        self.identity['weights_digest'] = state_digest(self.model)
        self.identity = json.loads(json.dumps(self.identity))
        self.model.eval().requires_grad_(False).to(self.device)
        self.preprocessing = {**PREPROCESSING, 'mean': list(self.mean), 'std': list(self.std)}

    def forward(self, x):
        return self.features(self.model, x)


class PartialViT(nn.Module):
    """Equivalente a PartialDINO: dois últimos blocos + nova cabeça linear; o resto e a norm final congelados."""
    def __init__(self, vit, features):
        super().__init__(); self.backbone = vit; self.features = features
        assert hasattr(vit, 'blocks') and len(vit.blocks) >= 2
        self.backbone.requires_grad_(False)
        for block in self.backbone.blocks[-2:]: block.requires_grad_(True)
        self.head = nn.Linear(vit.embed_dim, 8)

    def train(self, mode=True):
        super().train(mode); self.backbone.eval()
        for block in self.backbone.blocks[-2:]: block.train(mode)
        self.head.train(mode); return self

    def forward(self, x):
        return self.head(self.features(self.backbone, x))


class SmallCNN(nn.Module):
    """CNN pequena sem pré-treino. GroupNorm em vez de BatchNorm: fit_partial salva só parâmetros,
    e buffers de BatchNorm (médias móveis) não seriam restaurados com o melhor estado."""
    def __init__(self, widths=(32, 64, 128, 256), n_classes=8):
        super().__init__(); layers = []; c = 3
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1, bias=False), nn.GroupNorm(8, w), nn.ReLU(inplace=True),
                       nn.Conv2d(w, w, 3, padding=1, bias=False), nn.GroupNorm(8, w), nn.ReLU(inplace=True),
                       nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers); self.pool = nn.AdaptiveAvgPool2d(1); self.head = nn.Linear(c, n_classes)

    def forward(self, x):
        return self.head(self.pool(self.features(x)).flatten(1))


class CNNAdapter:
    """Objeto mínimo exigido por fit_partial/probabilities: device, mean, std, model."""
    def __init__(self, device, widths=(32, 64, 128, 256)):
        self.name = 'small_cnn_scratch'; self.device = torch.device(device); self.model = None; self.widths = list(widths)
        self.mean, self.std = IMAGENET_MEAN, IMAGENET_STD
        n = sum(p.numel() for p in SmallCNN(widths).parameters())
        self.identity = {'architecture': 'SmallCNN conv3x3x2+GroupNorm+ReLU+MaxPool por estágio, GAP, linear',
                         'widths': self.widths, 'parameters': n, 'pretrained': False}
        self.preprocessing = {**PREPROCESSING, 'mean': self.mean, 'std': self.std}


def fit_with(net_factory, adapter, train, val, root, folder, config):
    """Chama oct_gpu.fit_partial trocando PartialDINO por net_factory(adapter.model) só durante a chamada."""
    original = oct_gpu.PartialDINO
    oct_gpu.PartialDINO = net_factory
    try:
        return oct_gpu.fit_partial(adapter, train, val, root, folder, config)
    finally:
        oct_gpu.PartialDINO = original


def fit_partial_vit(adapter, train, val, root, folder, config):
    return fit_with(lambda model: PartialViT(model, adapter.features), adapter, train, val, root, folder, config)


def fit_cnn(adapter, train, val, root, folder, config):
    return fit_with(lambda _: SmallCNN(adapter.widths), adapter, train, val, root, folder, config)

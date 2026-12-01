"""
Loads the BasicVSR, BasicVSR++, RealBasicVSR and EDVR networks from open-mmlab/mmagic's own source files, without
installing mmagic, mmengine or mmcv (mmcv's compiled ops have no wheels for current torch on Windows). The source files
are downloaded at a pinned commit into the model's .cache/src. The few mmengine / mmcv pieces they import are replaced
by minimal stand-ins below, and mmcv's modulated deformable convolution by torchvision.ops.deform_conv2d, which takes
the same DCNv2 offset layout (BasicSR runs mmagic's BasicVSR++ weights the same way).

    import mmagic_shim
    nets = mmagic_shim.load(HERE / ".cache" / "src")
    net = nets.BasicVSRPlusPlusNet(mid_channels=64, num_blocks=7)

Weights: mmagic checkpoints keep the network under "state_dict" with a "generator." prefix (see load_generator).
"""

from __future__ import annotations

import importlib
import logging
import sys
import types
import urllib.request
from pathlib import Path

import torch
import torch.nn as nn
import torchvision

COMMIT = "0a560bba9b79ebe78574e1d4cbbdd0e798e63568"  # open-mmlab/mmagic main, 2024-01-31 (v1.2.0)
FILES = [
    "mmagic/models/archs/sr_backbone.py",
    "mmagic/models/archs/upsample.py",
    "mmagic/models/utils/flow_warp.py",
    "mmagic/models/editors/basicvsr/basicvsr_net.py",
    "mmagic/models/editors/basicvsr_plusplus_net/basicvsr_plusplus_net.py",
    "mmagic/models/editors/real_basicvsr/real_basicvsr_net.py",
    "mmagic/models/editors/edvr/edvr_net.py",
]


def fetch(src: Path) -> Path:
    root = src / f"mmagic-{COMMIT[:7]}"
    for name in FILES:
        path = root / name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://raw.githubusercontent.com/open-mmlab/mmagic/{COMMIT}/{name}"
            urllib.request.urlretrieve(url, path.with_suffix(".part"))
            path.with_suffix(".part").rename(path)
    return root


def _module(name: str, path: Path | None = None, **attrs) -> types.ModuleType:
    module = types.ModuleType(name)
    if path is not None:
        module.__path__ = [str(path)]  # a package, so relative imports inside the real files resolve
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


# ---- stand-ins for mmengine / mmcv -------------------------------------------------------------------------------

class BaseModule(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()


def constant_init(module: nn.Module, val: float, bias: float = 0) -> None:
    if getattr(module, "weight", None) is not None:
        nn.init.constant_(module.weight, val)
    if getattr(module, "bias", None) is not None:
        nn.init.constant_(module.bias, bias)


def kaiming_init(module: nn.Module, a=0, mode="fan_out", nonlinearity="relu", bias=0, distribution="normal"):
    nn.init.kaiming_normal_(module.weight, a=a, mode=mode, nonlinearity=nonlinearity)
    if getattr(module, "bias", None) is not None:
        nn.init.constant_(module.bias, bias)


def print_log(msg, logger=None, level=logging.INFO) -> None:
    logging.getLogger("mmagic").log(level, msg)


def load_checkpoint(*args, **kwargs):
    raise NotImplementedError("pretrained sub-networks are loaded with the full checkpoint (load_generator)")


class MMLogger:
    @staticmethod
    def get_current_instance():
        return logging.getLogger("mmagic")


class ConvModule(nn.Module):
    """mmcv.cnn.ConvModule as SPyNet and EDVR use it: conv (bias, no norm) + optional ReLU / LeakyReLU; same parameter
    names (conv.*)"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, norm_cfg=None,
                 act_cfg=dict(type="ReLU"), **kwargs):
        super().__init__()
        assert norm_cfg is None and not kwargs, (norm_cfg, kwargs)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=True)
        if act_cfg is None:
            self.activate = None
        elif act_cfg["type"] == "ReLU":
            self.activate = nn.ReLU(inplace=True)
        elif act_cfg["type"] == "LeakyReLU":
            self.activate = nn.LeakyReLU(act_cfg.get("negative_slope", 0.01), inplace=True)
        else:
            raise NotImplementedError(act_cfg)

    def forward(self, x):
        x = self.conv(x)
        return self.activate(x) if self.activate is not None else x


def _pair(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


class ModulatedDeformConv2d(nn.Module):
    """mmcv.ops.ModulatedDeformConv2d's parameters and attributes (weight, bias, stride, ...); no forward of its own"""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1,
                 deform_groups=1, bias=True):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.kernel_size, self.stride = _pair(kernel_size), _pair(stride)
        self.padding, self.dilation = _pair(padding), _pair(dilation)
        self.groups, self.deform_groups = groups, deform_groups
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)


def modulated_deform_conv2d(x, offset, mask, weight, bias, stride, padding, dilation, groups, deform_groups):
    # torchvision infers the offset groups from offset's channels (2 * deform_groups * kh * kw) and the conv groups
    # from weight's input channels
    assert groups == 1 and offset.size(1) == 2 * deform_groups * weight.size(2) * weight.size(3)
    return torchvision.ops.deform_conv2d(x, offset, weight, bias, stride=_pair(stride), padding=_pair(padding),
                                         dilation=_pair(dilation), mask=mask)


def default_init_weights(module, scale=1):
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight)
            m.weight.data *= scale
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def make_layer(block, num_blocks, **kwarg):
    return nn.Sequential(*[block(**kwarg) for _ in range(num_blocks)])


class _Registry:
    def register_module(self, *args, **kwargs):
        return lambda cls: cls


# ---- loader ------------------------------------------------------------------------------------------------------

def load(src: Path) -> types.SimpleNamespace:
    root = fetch(src)
    mmengine = _module("mmengine", MMLogger=MMLogger, print_log=print_log)
    mmengine.model = _module("mmengine.model", BaseModule=BaseModule)
    mmengine.model.weight_init = _module("mmengine.model.weight_init", constant_init=constant_init,
                                         kaiming_init=kaiming_init)
    mmengine.runner = _module("mmengine.runner", load_checkpoint=load_checkpoint)
    mmcv = _module("mmcv")
    mmcv.cnn = _module("mmcv.cnn", ConvModule=ConvModule)
    mmcv.ops = _module("mmcv.ops", ModulatedDeformConv2d=ModulatedDeformConv2d,
                       modulated_deform_conv2d=modulated_deform_conv2d)

    pkg = root / "mmagic"
    _module("mmagic", pkg)
    _module("mmagic.registry", MODELS=_Registry())
    _module("mmagic.models", pkg / "models")
    _module("mmagic.models.editors", pkg / "models" / "editors")
    for sub in ("basicvsr", "basicvsr_plusplus_net", "real_basicvsr", "edvr"):
        _module(f"mmagic.models.editors.{sub}", pkg / "models" / "editors" / sub)
    utils = _module("mmagic.models.utils", pkg / "models" / "utils",
                    default_init_weights=default_init_weights, make_layer=make_layer)
    utils.flow_warp = importlib.import_module("mmagic.models.utils.flow_warp").flow_warp
    archs = _module("mmagic.models.archs", pkg / "models" / "archs")
    archs.ResidualBlockNoBN = importlib.import_module("mmagic.models.archs.sr_backbone").ResidualBlockNoBN
    archs.PixelShufflePack = importlib.import_module("mmagic.models.archs.upsample").PixelShufflePack

    basicvsr = importlib.import_module("mmagic.models.editors.basicvsr.basicvsr_net")
    plusplus = importlib.import_module("mmagic.models.editors.basicvsr_plusplus_net.basicvsr_plusplus_net")
    real = importlib.import_module("mmagic.models.editors.real_basicvsr.real_basicvsr_net")
    edvr = importlib.import_module("mmagic.models.editors.edvr.edvr_net")
    return types.SimpleNamespace(BasicVSRNet=basicvsr.BasicVSRNet, BasicVSRPlusPlusNet=plusplus.BasicVSRPlusPlusNet,
                                 RealBasicVSRNet=real.RealBasicVSRNet, EDVRNet=edvr.EDVRNet, commit=COMMIT)


def batch_spynet(net: nn.Module, batch: int = 8) -> None:
    """BasicVSR / BasicVSR++ compute the optical flow of all neighbouring frame pairs of a clip in one SPyNet call; at
    640x480 that batch of 48 pairs alone needs ~10 GB. Running SPyNet on `batch` pairs at a time gives the same flows
    (SPyNet treats every pair independently)."""
    spynet = net.spynet if hasattr(net, "spynet") else net.basicvsr.spynet
    forward = spynet.forward

    def forward_in_batches(ref, supp):
        return torch.cat([forward(ref[i:i + batch], supp[i:i + batch]) for i in range(0, ref.size(0), batch)])

    spynet.forward = forward_in_batches


def load_generator(net: nn.Module, checkpoint: Path) -> None:
    """loads an mmagic / mmediting checkpoint's generator weights (strict: every parameter must match)"""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    generator = {k.removeprefix("generator."): v for k, v in state.items() if k.startswith("generator.")}
    net.load_state_dict(generator, strict=True)

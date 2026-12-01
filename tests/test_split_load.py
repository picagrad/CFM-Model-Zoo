"""A checkpoint loads into a split backbone as into the stock one. The generated split class runs the stock class's
_load_from_state_dict with __class__ set to the stock class while it runs, so a stock hook that tests
`self.__class__ is <its class>` (mmpretrain's SwinTransformer converting an old checkpoint: norm. -> norm3.) still
fires, and the class is restored afterwards, also when the load raises. CPU, small random-init backbones."""
import collections
import importlib.util

import pytest
import torch

from cfm_model_zoo.split_backbones import get_split_backbone_class, split_backbone_in_place


def _old_format(state):
    """An mmpretrain Swin state dict as old checkpoints hold it: `norm.` for the last stage's norm, no versions."""
    old = collections.OrderedDict((k.replace('norm3.', 'norm.') if k.startswith('norm3.') else k, v)
                                  for k, v in state.items())
    old._metadata = collections.OrderedDict()            # no 'version' entries: the stock hook converts
    return old


def _mmpretrain_swin():
    if importlib.util.find_spec('mmpretrain') is None:
        pytest.skip('mmpretrain is not installed')
    from mmpretrain.models.backbones import SwinTransformer
    torch.manual_seed(0)
    model = SwinTransformer(arch='tiny', img_size=64, out_indices=(3,))
    with torch.no_grad():   # off its init (ones / zeros), so a norm that fails to load is visible
        model.norm3.weight.normal_()
        model.norm3.bias.normal_()
    return SwinTransformer, model


def test_an_old_format_swin_checkpoint_loads_into_the_split_backbone_as_into_stock():
    SwinTransformer, source = _mmpretrain_swin()
    old = _old_format(source.state_dict())
    assert any(k.startswith('norm.') for k in old) and not any(k.startswith('norm3.') for k in old)
    stock = SwinTransformer(arch='tiny', img_size=64, out_indices=(3,))
    split = SwinTransformer(arch='tiny', img_size=64, out_indices=(3,))
    split_backbone_in_place(split)
    stock.load_state_dict(_old_format(source.state_dict()))
    split.load_state_dict(_old_format(source.state_dict()))
    assert type(split) is get_split_backbone_class(SwinTransformer)          # restored after the load
    for k, v in source.state_dict().items():
        assert torch.equal(stock.state_dict()[k], v), k
        assert torch.equal(split.state_dict()[k], v), k                     # norm3 included


def test_the_split_class_is_restored_when_the_stock_load_raises(monkeypatch):
    SwinTransformer, split = _mmpretrain_swin()
    split_backbone_in_place(split)
    split_cls = type(split)

    def boom(self, *args, **kwargs):
        assert type(self) is SwinTransformer                                 # the stock class while it runs
        raise RuntimeError('boom')
    monkeypatch.setattr(SwinTransformer, '_load_from_state_dict', boom)
    with pytest.raises(RuntimeError, match='boom'):
        split.load_state_dict(split.state_dict())
    assert type(split) is split_cls


def test_a_backbone_without_a_class_check_loads_exactly_as_before():
    if importlib.util.find_spec('mmdet') is None:
        pytest.skip('mmdet is not installed')
    from mmdet.models.backbones import ResNet
    torch.manual_seed(0)
    source = ResNet(depth=18)
    split = ResNet(depth=18)
    split_backbone_in_place(split)
    result = split.load_state_dict(source.state_dict())
    assert not result.missing_keys and not result.unexpected_keys
    assert type(split) is get_split_backbone_class(ResNet)
    assert all(torch.equal(split.state_dict()[k], v) for k, v in source.state_dict().items())

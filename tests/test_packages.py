"""The one package list (naming.SPLIT_PACKAGES) and what reads it. CPU, no models built."""
import importlib.util

import cfm_model_zoo  # noqa: F401  -- first: the package warns if mmdet/mmseg are imported before it

import pytest
import torch
from mmengine.structures import BaseDataElement, InstanceData

from cfm_model_zoo import naming, split_backbones as sb, split_models
from cfm_model_zoo.split_utils import to_device


def test_the_package_list_and_its_prefixes():
    assert naming.SPLIT_PACKAGES == ('mmdet', 'mmseg', 'mmpretrain', 'mmpose', 'mmaction', 'mmdet3d')
    assert [naming.package_prefix(p) for p in naming.SPLIT_PACKAGES] == [
        'MMDet', 'MMSeg', 'MMPretrain', 'MMPose', 'MMAction', 'MMDet3D']
    assert naming.split_class_name('ResNet', 'mmdet3d') == 'MMDet3DSplitResNet'


@pytest.mark.parametrize('name, prefix, base', [('MMDet3DSplitResNet', 'MMDet3D', 'ResNet'),
                                                ('MMDetSplitResNet', 'MMDet', 'ResNet'),
                                                ('MMPretrainSplitRegNet', 'MMPretrain', 'RegNet')])
def test_class_name_patterns_read_the_longest_prefix(name, prefix, base):
    m = sb._GENERATED_NAME.match(name)
    assert (m['prefix'], m['base']) == (prefix, base)
    m = split_models._SPLIT_NAME.match(name)
    assert (m['prefix'], m['base']) == (prefix, base)
    assert naming._SPLIT_PREFIX.sub('', name) == base


def test_legacy_backbone_name_reads_the_longest_package():
    m = sb._OLD_GENERATED_NAME.match('SplitResNet_mmdet3d')
    assert (m['base'], m['pkg']) == ('ResNet', 'mmdet3d')


@pytest.mark.parametrize('package', ['mmpretrain', 'mmpose', 'mmaction', 'mmdet3d'])
def test_a_name_from_a_library_that_is_not_installed_is_just_missing(package):
    if importlib.util.find_spec(package) is not None:
        pytest.skip(f'{package} is installed')
    assert not hasattr(sb, naming.split_class_name('ResNet', package))


def test_package_registries_holds_only_installed_libraries():
    regs = split_models._package_registries()
    assert {'mmdet', 'mmseg'} <= set(regs)
    assert all(importlib.util.find_spec(p) is not None for p in regs)


def test_to_device_moves_any_mmengine_data_element():
    class _OtherLibrarySample(BaseDataElement):   # stands in for mmpretrain's DataSample, PoseDataSample, ...
        pass

    s = _OtherLibrarySample()
    s.gt = InstanceData(v=torch.zeros(2))
    moved = to_device({'inputs': torch.zeros(1), 'data_samples': [s]}, 'cpu')
    assert isinstance(moved['data_samples'][0], _OtherLibrarySample)
    assert moved['data_samples'][0].gt.v.device.type == 'cpu'

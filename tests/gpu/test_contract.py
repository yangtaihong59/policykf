"""Explicit GPU contract test for accelerated forward and training gradients."""
import pytest
import torch

from policykf.core import PolicyKFNet
from policykf.remote.smoke import SEED, checks

pytestmark = pytest.mark.cuda


@pytest.mark.parametrize("symgate", [False, True])
def test_core_accel_forward_and_training_gradients(symgate):
    torch.manual_seed(SEED)
    checks(net=PolicyKFNet(hidden=32, layers=2, symgate=symgate))


@pytest.mark.parametrize("mask", ["lam_only", "s_only"])
def test_actuator_mask_cuda_forward_gradients_replay(mask):
    torch.manual_seed(SEED)
    checks(net=PolicyKFNet(hidden=32, layers=2, actuator_mask=mask))

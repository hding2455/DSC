"""Single-GPU checks for a CUDA build. No weights or COCO files required."""
import mmcv
import numpy as np
import pytest
import torch
import torchvision
from PIL import Image

from mmdet.apis import inference_detector
from mmdet.core import BitmapMasks
from mmdet.models import build_detector
from mmdet.ops import (deform_conv, get_compiling_cuda_version, nms,
                       roi_align, sigmoid_focal_loss)


@pytest.fixture(scope='module', autouse=True)
def require_cuda():
    if not torch.cuda.is_available():
        pytest.skip('Requires an NVIDIA GPU')
    assert get_compiling_cuda_version() != 'not available', (
        'Rebuild the DSC extensions with CUDA enabled')


@pytest.mark.parametrize('count', [3, 65, 129])
def test_nms_cuda(count):
    # Exercise partial and multiple 64-bit suppression masks.
    with torch.cuda.stream(torch.cuda.Stream()):
        xy = torch.arange(count, device='cuda', dtype=torch.float32)
        xy = torch.stack((xy // 2, xy // 2), dim=1)
        boxes = torch.cat((xy, xy + 12), dim=1)
        scores = torch.linspace(1., 0.1, count, device='cuda')
        expected = torchvision.ops.nms(boxes, scores, 0.5)
        _, keep = nms(torch.cat((boxes, scores[:, None]), dim=1), 0.5)
        torch.testing.assert_close(keep, expected)


def test_roi_align_cuda():
    x = torch.randn(1, 3, 12, 12, device='cuda', requires_grad=True)
    rois = x.new_tensor([[0., 0., 2., 8., 9.]])
    actual = roi_align(x, rois, (3, 3), 1., 2, True)
    expected = torchvision.ops.roi_align(x, rois, 3, 1., 2, aligned=True)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), x)[0],
        torch.autograd.grad(expected.sum(), x)[0], atol=2e-5, rtol=1e-4)


def test_sigmoid_focal_loss_cuda():
    logits = torch.randn(8, 4, device='cuda', requires_grad=True)
    labels = torch.arange(8, device='cuda') % 4
    actual = sigmoid_focal_loss(logits, labels, 2., 0.25)
    expected = torchvision.ops.sigmoid_focal_loss(
        logits, torch.nn.functional.one_hot(labels, 4).float())
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=1e-4)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), logits)[0],
        torch.autograd.grad(expected.sum(), logits)[0], atol=2e-5, rtol=1e-4)


@pytest.mark.parametrize('step', [(), (1,)])
def test_deform_conv_cuda(step):
    # With zero offsets, deformable convolution reduces to convolution.
    x = torch.randn(1, 4, 12, 12, device='cuda', requires_grad=True)
    offsets = x.new_zeros((1, 18, 12, 12), requires_grad=True)
    weight = torch.randn(4, 4, 3, 3, device='cuda', requires_grad=True)
    actual = deform_conv(x, offsets, weight, 1, 1, 1, 1, 1, *step)
    expected = torch.nn.functional.conv2d(x, weight, padding=1)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=5e-4)
    dx, dw, doffset = torch.autograd.grad(
        actual, (x, weight, offsets), torch.ones_like(actual))
    reference = torch.autograd.grad(
        expected, (x, weight), torch.ones_like(expected))
    torch.testing.assert_close((dx, dw), reference, atol=2e-5, rtol=5e-4)
    assert torch.isfinite(doffset).all()


@pytest.mark.parametrize('variant', ['fast_dsc', 'dsc'])
def test_dsc_cuda_inference_and_backward(variant, tmp_path):
    torch.manual_seed(123)
    cfg = mmcv.Config.fromfile(f'configs/dsc/{variant}_r50_fpn_1x_coco.py')
    cfg.model.pretrained = None
    cfg.data.test.pipeline[1].img_scale = (160, 128)
    for rpn in (cfg.test_cfg.rpn, cfg.train_cfg.rpn_proposal):
        rpn.nms_pre, rpn.nms_post, rpn.max_num = 64, 16, 16
    cfg.train_cfg.rcnn[0].sampler.num = 16
    cfg.test_cfg.rcnn.max_per_img = 4
    model = build_detector(cfg.model, train_cfg=cfg.train_cfg,
                           test_cfg=cfg.test_cfg).cuda()
    model.cfg = cfg
    model.eval()
    image_path = tmp_path / 'image.jpg'
    Image.new('RGB', (160, 128), (107, 117, 127)).save(image_path)
    boxes, masks = inference_detector(model, str(image_path))
    assert len(boxes) == len(masks) == 80
    assert sum(map(len, boxes)) == sum(map(len, masks)) > 0
    assert all(np.isfinite(box).all() for box in boxes)

    model.train()
    mask = np.zeros((1, 128, 160), dtype=np.uint8)
    mask[:, 24:96, 32:112] = 1
    shape = (128, 160, 3)
    meta = dict(img_shape=shape, ori_shape=shape, pad_shape=shape,
                scale_factor=1., flip=False)
    losses = model(
        img=torch.randn(1, 3, 128, 160, device='cuda'),
        img_metas=[meta],
        gt_bboxes=[torch.tensor([[32., 24., 112., 96.]], device='cuda')],
        gt_labels=[torch.tensor([1], device='cuda')],
        gt_masks=[BitmapMasks(mask, 128, 160)],
        gt_semantic_seg=torch.zeros(1, 1, 16, 20, dtype=torch.long,
                                    device='cuda'),
        return_loss=True)
    loss, _ = model._parse_losses(losses)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and torch.stack([torch.isfinite(g).all() for g in grads]).all()
    semantic = model.roi_head.semantic_head
    weight = semantic.lateral_convs[semantic.fusion_level].conv.weight
    assert weight.grad is not None and weight.grad.abs().sum().item() > 0

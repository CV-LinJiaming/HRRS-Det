from typing import List, Tuple



import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import constant_, xavier_uniform_

from.DSConv import DSConv2D
from.conv import CBAM

from ultralytics.utils.tal import TORCH_1_10, dist2bbox, dist2rbox, make_anchors
from ultralytics.utils.torch_utils import fuse_conv_and_bn, smart_inference_mode


from .block import DFL, SAVPE, BNContrastiveHead, ContrastiveHead, Proto, Residual, SwiGLUFFN
from .conv import Conv, DWConv
from .transformer import MLP, DeformableTransformerDecoder, DeformableTransformerDecoderLayer
from .utils import bias_init_with_prob, linear_init

class SDSHead(nn.Module):

    dynamic = False
    export = False
    format = None
    end2end = False
    max_det = 300
    shape = None
    anchors = torch.empty(0)
    strides = torch.empty(0)
    legacy = False

    def __init__(self, nc=80, ch=()):
        super().__init__()
        self.nc = nc
        self.nl = len(ch)
        self.reg_max = 16
        self.no = nc + self.reg_max * 4


        c2 = max((16, ch[0] // 4, self.reg_max * 4))
        c3 = max(ch[0], min(self.nc, 100))


        self.cv2 = nn.Sequential(
            DSConv2D(c2, c2, 3),
            DSConv2D(c2, c2, 3),
            DSConv2D(c2, c2, 3)
        )

        self.cv3 = nn.Sequential(
            nn.Sequential(DSConv2D(c3, c3, 3)),
            nn.Sequential(DSConv2D(c3, c3, 3)),
            nn.Sequential(DSConv2D(c3, c3, 3))
        )


        self.bn2 = nn.ModuleList([nn.BatchNorm2d(c2) for _ in range(self.nl)])  # 回归分支每个层级独立BN
        self.bn3 = nn.ModuleList([nn.BatchNorm2d(c3) for _ in range(self.nl)])  # 分类分支每个层级独立BN


        self.adjust_cv2 = nn.ModuleList([Conv(x, c2, 1) for x in ch])  # 回归分支通道调整
        self.adjust_cv3 = nn.ModuleList([Conv(x, c3, 1) for x in ch])  # 分类分支通道调整


        self.attn = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(c2 + c3, (c2 + c3) // 4, 1),
                nn.SiLU(),
                nn.Conv2d((c2 + c3) // 4, c2 + c3, 1),
                nn.Sigmoid()
            ) for _ in range(self.nl)
        ])

        # 输出卷积（回归和分类头）
        # self.out_reg = nn.Conv2d(c2, 4 * self.reg_max, 1)  # 共享回归输出卷积
        # self.out_cls = nn.Conv2d(c3, self.nc, 1)          # 共享分类输出卷积
        self.out_reg = nn.Sequential(nn.Conv2d(c2, 4 * self.reg_max, 1))  # 共享回归输出卷积（包装为序列）
        self.out_cls = nn.Sequential(nn.Conv2d(c3, self.nc, 1))

        self.dfl = DFL(self.reg_max) if self.reg_max > 1 else nn.Identity()

    def forward(self, x):
        """前向传播：结合DSConv2D和注意力机制"""
        for i in range(self.nl):



            # 回归分支：通道调整 -> DSConv2D共享卷积 -> 独立BN -> 输出
            reg_feat = self.adjust_cv2[i](x[i])
            cls_feat = self.adjust_cv3[i](x[i])


            # 特征交互
            cat_feat = torch.cat([reg_feat, cls_feat], dim=1)
            attn_weight = self.attn[i](cat_feat)
            reg_attn, cls_attn = torch.split(attn_weight, [reg_feat.shape[1], cls_feat.shape[1]], dim=1)
            reg_feat = reg_feat * reg_attn
            cls_feat = cls_feat * cls_attn


            reg_feat = self.cv2[0](reg_feat)  # DSConv2D
            reg_feat = self.cv2[1](reg_feat)
            reg_feat = self.cv2[2](reg_feat)
            reg_feat = self.bn2[i](reg_feat)
            reg_out = self.out_reg(reg_feat)

            # 分类分支：通道调整 -> DSConv2D共享卷积 -> 独立BN -> 输出

            cls_feat = self.cv3[0](cls_feat)  # DSConv2D
            cls_feat = self.cv3[1](cls_feat)
            cls_feat = self.cv3[2](cls_feat)
            cls_feat = self.bn3[i](cls_feat)
            cls_out = self.out_cls(cls_feat)

            # 拼接回归和分类结果
            x[i] = torch.cat((reg_out, cls_out), 1)

        if self.training:
            return x
        y = self._inference(x)
        return y if self.export else (y, x)

    def forward_end2end(self, x):
        """
        Performs forward pass of the v10Detect module.

        Args:
            x (List[torch.Tensor]): Input feature maps from different levels.

        Returns:
            (dict | tuple): If in training mode, returns a dictionary containing the outputs of both one2many and
                one2one detections. If not in training mode, returns processed detections or a tuple with
                processed detections and raw outputs.
        """
        x_detach = [xi.detach() for xi in x]
        one2one = [
            torch.cat((self.one2one_cv2[i](x_detach[i]), self.one2one_cv3[i](x_detach[i])), 1) for i in range(self.nl)
        ]
        for i in range(self.nl):
            x[i] = torch.cat((self.cv2[i](x[i]), self.cv3[i](x[i])), 1)
        if self.training:  # Training path
            return {"one2many": x, "one2one": one2one}

        y = self._inference(one2one)
        y = self.postprocess(y.permute(0, 2, 1), self.max_det, self.nc)
        return y if self.export else (y, {"one2many": x, "one2one": one2one})

    def _inference(self, x):
        """
        Decode predicted bounding boxes and class probabilities based on multiple-level feature maps.

        Args:
            x (List[torch.Tensor]): List of feature maps from different detection layers.

        Returns:
            (torch.Tensor): Concatenated tensor of decoded bounding boxes and class probabilities.
        """
        # Inference path
        shape = x[0].shape  # BCHW
        x_cat = torch.cat([xi.view(shape[0], self.no, -1) for xi in x], 2)
        if self.format != "imx" and (self.dynamic or self.shape != shape):
            self.anchors, self.strides = (x.transpose(0, 1) for x in make_anchors(x, self.stride, 0.5))
            self.shape = shape

        if self.export and self.format in {"saved_model", "pb", "tflite", "edgetpu", "tfjs"}:  # avoid TF FlexSplitV ops
            box = x_cat[:, : self.reg_max * 4]
            cls = x_cat[:, self.reg_max * 4 :]
        else:
            box, cls = x_cat.split((self.reg_max * 4, self.nc), 1)

        if self.export and self.format in {"tflite", "edgetpu"}:

            grid_h = shape[2]
            grid_w = shape[3]
            grid_size = torch.tensor([grid_w, grid_h, grid_w, grid_h], device=box.device).reshape(1, 4, 1)
            norm = self.strides / (self.stride[0] * grid_size)
            dbox = self.decode_bboxes(self.dfl(box) * norm, self.anchors.unsqueeze(0) * norm[:, :2])
        elif self.export and self.format == "imx":
            dbox = self.decode_bboxes(
                self.dfl(box) * self.strides, self.anchors.unsqueeze(0) * self.strides, xywh=False
            )
            return dbox.transpose(1, 2), cls.sigmoid().permute(0, 2, 1)
        else:
            dbox = self.decode_bboxes(self.dfl(box), self.anchors.unsqueeze(0)) * self.strides

        return torch.cat((dbox, cls.sigmoid()), 1)

    def bias_init(self):
        """Initialize Detect() biases, adapted for PSC-Head shared layers"""
        m = self

        for s in m.stride:

            m.out_reg[-1].bias.data[:] = 1.0


            m.out_cls[-1].bias.data[:m.nc] = math.log(5 / m.nc / (640 / s) ** 2)

        if self.end2end:
            for s in m.stride:
                m.one2one_cv2[-1].bias.data[:] = 1.0
                m.one2one_cv3[-1].bias.data[:m.nc] = math.log(5 / m.nc / (640 / s) ** 2)

    def decode_bboxes(self, bboxes, anchors, xywh=True):
        """Decode bounding boxes."""
        return dist2bbox(bboxes, anchors, xywh=xywh and (not self.end2end), dim=1)

    @staticmethod
    def postprocess(preds: torch.Tensor, max_det: int, nc: int = 80):
        """
        Post-processes YOLO model predictions.

        Args:
            preds (torch.Tensor): Raw predictions with shape (batch_size, num_anchors, 4 + nc) with last dimension
                format [x, y, w, h, class_probs].
            max_det (int): Maximum detections per image.
            nc (int, optional): Number of classes. Default: 80.

        Returns:
            (torch.Tensor): Processed predictions with shape (batch_size, min(max_det, num_anchors), 6) and last
                dimension format [x, y, w, h, max_class_prob, class_index].
        """
        batch_size, anchors, _ = preds.shape  # i.e. shape(16,8400,84)
        boxes, scores = preds.split([4, nc], dim=-1)
        index = scores.amax(dim=-1).topk(min(max_det, anchors))[1].unsqueeze(-1)
        boxes = boxes.gather(dim=1, index=index.repeat(1, 1, 4))
        scores = scores.gather(dim=1, index=index.repeat(1, 1, nc))
        scores, index = scores.flatten(1).topk(min(max_det, anchors))
        i = torch.arange(batch_size)[..., None]  # batch indices
        return torch.cat([boxes[i, index // nc], scores[..., None], (index % nc)[..., None].float()], dim=-1)
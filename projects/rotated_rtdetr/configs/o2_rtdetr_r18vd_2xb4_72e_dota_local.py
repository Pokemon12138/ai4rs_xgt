# 本地适配版：r18vd + DOTA-v1.0，单卡可跑，预训练权重用本地文件
# 基于 o2_rtdetr_r18vd_2xb4_72e_dota.py，仅覆盖必要项
from mmengine.config import read_base
with read_base():
    from .o2_rtdetr_r18vd_2xb4_72e_dota import *

# 指向本地预训练权重（已下载，避免训练时连网）
pretrained_local = '/data/xgt/DOTA/pretrain/resnet18vd_pretrained_55f5a0d6.pth'
model.backbone.init_cfg = dict(type='Pretrained', checkpoint=pretrained_local)

# 输出目录
work_dir = './work_dirs/o2_rtdetr_r18vd_2xb4_72e_dota'

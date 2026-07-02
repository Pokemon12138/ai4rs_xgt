# 48GB 单卡优化版：r18vd + DOTA-v1.0，batch_size=24（充分利用 4090 48GB）
#
# 显存实测（4090 48GB，1024x1024 输入）:
#   bs=8  -> 10.3GB
#   bs=16 -> 20.5GB
#   bs=24 -> 32.1GB  <-- 选用，留约 16GB 余量应对训练波动
#   bs=32 -> 40.8GB  (临界，训练中可能 OOM)
#
# 学习率调整（线性 scaling rule，DETR 标准做法）:
#   原始基准: 2GPU x bs4 = 总bs8, lr=1e-4
#   现单卡:   1GPU x bs24 = 总bs24, scaling = 24/8 = 3.0
#   新 lr = 1e-4 x 3 = 3e-4
#   backbone lr 同步 (经 paramwise lr_mult=0.1 -> backbone lr=3e-5)
#
# warmup 等比例放大（保持 warmup 样本数大致一致）:
#   原 bs8 时 warmup 2000 iter = 16000 样本
#   现 bs24 时 warmup = 16000/24 ≈ 667 iter，取 700
from mmengine.config import read_base
with read_base():
    from .o2_rtdetr_r18vd_2xb4_72e_dota import *

# 本地预训练权重
pretrained_local = '/data/xgt/DOTA/pretrain/resnet18vd_pretrained_55f5a0d6.pth'
model.backbone.init_cfg = dict(type='Pretrained', checkpoint=pretrained_local)

# ⚠️ 关键：修正数据划分，避免数据泄漏
# 原始 dota_rr.py 把 train+val 合并成 trainval 训练，验证也用 trainval → mAP 虚高(0.88)
# 正确做法：只用 train(1411 大图) 训练，val(458 大图) 独立评测，与论文 77.31 口径一致
train_dataloader.dataset.ann_file = 'train/annfiles/'
train_dataloader.dataset.data_prefix = dict(img_path='train/images/')

# 单卡配置：batch_size 提升到 24
train_dataloader.batch_size = 24
train_dataloader.num_workers = 4
train_dataloader.persistent_workers = False

# 学习率线性放大: 1e-4 -> 3e-4 (24/8=3 倍)
optim_wrapper.optimizer.lr = 0.0003

# warmup 等比例放大: 2000 iter (bs8) -> 700 iter (bs24)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=700)
]

# auto_scale_lr 关闭（已手动算好 lr，避免二次缩放）
auto_scale_lr = dict(enable=False, base_batch_size=24)

# ⚠️ 修复数据泄漏：让 val 指向独立的 val 切图目录（5297 patch），
# 而非默认的 trainval（与训练集相同会导致 mAP 虚高，实测 0.88 即此问题）。
# 验证集源大图(458)与训练集源大图(931)零交集，切分已确认干净。
val_dataloader.dataset.ann_file = 'val/annfiles/'
val_dataloader.dataset.data_prefix = dict(img_path='val/images/')

# 显式声明 val_evaluator：patch 级 mAP，用于训练过程中的快速对照。
# 注意：DOTAMetric 的 merge_patches=True 只生成提交 zip 不返回 mAP（见 dota_metric.py:317-321），
# 所以本地 val 只能用 patch 级评测；大图级分数需提交 DOTA 服务器（见下方 test_evaluator）。
val_evaluator = dict(type='DOTAMetric', metric='mAP')

# 生成 test 集提交文件用：merge_patches=True 把 patch 预测合并回大图，输出 Task1.zip 提交服务器。
# 这是写论文时唯一可信的大图级分数来源。
# 默认指向 test 集（10833 patch，无标注），评测命令: tools/test.py <config> <ckpt>
test_evaluator = dict(
    type='DOTAMetric',
    format_only=True,
    merge_patches=True,
    outfile_prefix='./work_dirs/Task1')

# 输出目录（新目录，避免从泄漏数据训出的旧 epoch_*.pth 续训而污染新基线）
work_dir = './work_dirs/o2_rtdetr_r18vd_1xb24_72e_dota_clean'

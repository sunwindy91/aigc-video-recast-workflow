---
name: aigc-video-recast
description: 视频角色替换（视频换人/换装/二创）的工程级工作流。当用户要求把一段视频里的角色换成另一个角色（真人/动漫/游戏角色），尤其是要求"严格对照原片、保持构图动作画风、逐帧核验"时使用。涵盖 MiniMax H3 ref2va/FunControlNet/AddGuide、SD1.5 角色 LoRA + ControlNet 逐帧重绘、SCAIL-2 Replacement 三条路线的选型，以及构图/身份验证的量化核验方法。触发词：视频换角色、换人、recast、二创、保持原片动作、逐帧审核、H3 换角、非凡之爱二创。
---

# AIGC 视频角色替换 · 工程级工作流

> 实战来源：把《非凡之爱》19 拍短片男女主换成《一念永恒》白小纯/杜凌菲。
> 核心教训：**"生成"与"编辑"是两条根本不同的路线**。要求严格还原原片时，必须从"参考生成"升级为"编辑原片"。

## 1. 先做路线选型（这一步决定成败）

按"保真度需求 vs 硬件"选择，不要一上来就批量生成：

| 场景 | 推荐路线 | 硬件 |
|---|---|---|
| 要求构图/动作/画风**逐帧还原**原片 | **SCAIL-2 Replacement Mode**（Wan2.1 14B，SAM3.1 追踪，原生保留场景/音频/动作）或 **Wan2.2-Animate** | ≥24GB；8GB 需 int8+blockswap 且极慢 |
| 只要身份像、构图大致对，接受画风偏 3D | MiniMax H3 ref2va + 参考图/参考视频 | 8GB 可跑草稿（960×544/39帧） |
| 8GB 且要锁死画风/构图 | **SD1.5 + 角色 LoRA + ControlNet(canny) 逐帧 img2img** | 8GB 轻松，10–15 秒/帧 |
| 需要锁构图但又能换身份（理想） | H3 + FunControlNet Union mask+source | 实测 8GB 不可行（OOM/抖动），需 24GB |

**关键判断**：H3 ref2va 是"参考生成"，参考图会把所有镜头拉成"全身定妆照"构图——中景、特写、动作全丢。若任务要求"严格对照原片"，这条路线**先天不合格**。

## 2. 逐帧审核（必做第一步）

用 `scripts/audit_frames.py` 把原片与成片按拍抽取对应帧，生成三列对照表（原片/生成/叠加）。

量化指标（`scripts/verify_shot.py`）：
- **edgeIoU**：canny 边缘交并比 —— 锁构图的核心指标，≥0.6 才算构图对齐（H3 换角实测仅 0.027）
- **histCorr**：色彩直方图相关 —— 画风/色调一致性
- **lumDiff**：亮度均值差 —— 曝光漂移
- 辅助：DWPose 关键点误差、ArcFace 身份余弦相似度（目标角色 >0.6、原角色 <0.3）

## 3. 四条 H3 构图锁定路线的实测结论（8GB RTX 4060 Laptop）

1. **FunControlNet canny 控制（无 mask）**：960×544 OOM；608×352 落入 lowvram 抖动（GPU 27W/100%、采样停滞）。❌ 8GB 不可行。
2. **FunControlNet mask+source（局部重绘）**：人物变黑剪影。根因是 checkpoint 缺 `inpaint_masked_pixel_mode=post_norm` 元数据，掩膜孔洞填黑而非中灰。❌
3. **AddGuide 锚定原片首帧**：只锁第 0 帧，后续帧跑偏成单人 3D 半身像。❌ 单帧锚定不够。
4. **SD1.5 + 角色 LoRA + ControlNet(canny)**：构图/画风/背景逐像素保留，10–15 秒/帧。✅ 工艺成立，但身份替换强度是待解矛盾。

## 4. SD1.5 逐帧重绘工艺（8GB 可用）

工作流见 `scripts/sd15_recast_test.py`：
1. LoadImage 原片帧 → ImageScale 到 768×432
2. canny 提取边缘（**关键：制作"选择性 canny"——人物区边缘清零，只保留背景轮廓**，让人物能自由换装）
3. ControlNetApplyAdvanced(canny, strength 0.5–1.0)
4. CLIPTextEncode 写角色 LoRA 触发词 + 造型标签
5. VAEEncode → KSampler(img2img, denoise 0.6–0.75, steps 25, cfg 6) → VAEDecode
6. 训练角色 LoRA：数据集用**真实目标形象**，不要用二手生成的转述形象（本项目 `yx_yinian` LoRA 用豆包图训练，与官方剧照有源头差距，是身份还原不够的根本原因）

**踩坑**：
- denoise 太低（<0.5）换不动身份；太高（>0.8）破坏构图
- 双人同框时两个触发词会互相干扰，一人换成功一人不换 → 需 per-character 分区 mask 分别重绘
- 扁平插画用 rembg(u2net) 分割不准，mask 覆盖率偏低 → 需手工修正或换 SAM3 追踪
- Canny 节点阈值是 0–1 归一化（不是 0–255）；ImageScale 需要 `crop` 参数

## 5. H3 换角要点（若选 ref2va 路线）

- 帧数必须满足 `17n+5`（39/56/73/90/107/124），源码 `while n%17!=5: n+=1`
- 参考图输入键名：`ref_images.ref_image_0` / `_1` / `_2` / `_3`（不是裸 `ref_image_1`）
- 驱动 572.70 与 comfy_kitchen int8_attention 不兼容 → 把 `comfy/ldm/minimax/vae.py` 的 attention 改走标准 PyTorch 路径
- **prompt 绝不能出现 calligraphy/logo/ignore 等否定式提法**——会诱导模型在空白处画出文字和水印
- 4 步 turbo LoRA 削弱身份约束；追求身份精度用 20 步
- 960×544/39 帧耗时约 6–7 分钟；90 帧在本机必卡死

## 6. 后处理与交付

- 时序超分：SeedVR2 3B INT8 / FlashVSR tiny-long
- 插帧：RIFE 2x/4x（FILM 在 8GB 会 OOM）
- 音轨替换：`scripts/mux_douyin_audio.py`（支持裁时长/loudnorm/淡入淡出/视频流 copy）
- 字幕一律后期加——开源视频模型出字必崩

## 7. 何时才做全片

**仅在单镜工艺达到"细节最大还原"后再批量**。19 拍全片若开工方式未锁定，只会系统性复现第一版的偏差。先在每个代表性镜头（单人特写、双人中景、远景动作、空镜）上达标，再铺全片。

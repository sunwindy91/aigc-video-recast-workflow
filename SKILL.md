---
name: aigc-video-recast
description: 视频角色替换（视频换人/换装/二创）的工程级工作流。当用户要求把一段视频里的角色换成另一个角色（真人/动漫/游戏角色），尤其是要求"严格对照原片、保持构图动作画风、逐帧核验"时使用。涵盖 MiniMax H3 ref2va/FunControlNet/AddGuide、SD1.5 角色 LoRA + ControlNet 逐帧重绘、SCAIL-2 Replacement 三条路线的选型，以及构图/身份验证的量化核验方法。触发词：视频换角色、换人、recast、二创、保持原片动作、逐帧审核、H3 换角、非凡之爱二创。
---

# AIGC 视频角色替换 · 工程级工作流

> 实战来源：把《非凡之爱》19 拍短片男女主换成《一念永恒》白小纯/杜凌菲。
> **最重要的教训（实测纠正）**：要求"严格对照原片"时，要对照的是**分镜/构图/动作节点/伞色/音乐卡点**，不是原片像素。正确工艺是"**先出定妆图，再图生视频**"，而不是"参考生成"或"逐帧重绘"。

## 0. 先看别人的成片，再定方案（血泪教训）

我曾在未找到对标视频时断言"某二创不存在"，并据此走错方向、浪费大量 GPU 时间。**务必先找到同类已发布成品，看清它的画风和水准，再定工艺。**

- 抖音站内内容不被通用搜索引擎索引。找视频要走：抖音话题页 + 旧版 API `https://www.iesdouyin.com/web/api/v2/challenge/aweme/?ch_id=<话题ID>&count=50`。
- 同名关键词会被其他 IP 污染（"白小纯"同时是综艺选手），要用角色 CP 全名 + 作品名交叉验证。

## 1. 先做路线选型（这一步决定成败）

**首选工艺（实测最优，画风/身份/构图/五官全部达标）**：

**第 1 步 · 生成定妆图**——图生图模型（如 ImageGen）：
- 输入 1 = 原片该镜头帧（锁构图/姿势/背景布局）
- 输入 2/3 = 目标角色的**官方定妆剧照**（锁身份 + 画风基准）
- prompt：把原片帧转成目标画风，人物替换为参考图角色，保持 EXACT 构图和姿势，负面约束文字/水印/logo
- 实测：S08 单人和 S01 双人镜头均一次成功，五官精致有表情

**第 2 步 · 图生视频**——把定妆图作为 **start frame**（不是 ref_video）：
- Krea 官方教程原话："a start frame is the most reliable way to lock composition, character, and lighting"
- prompt 只描述动作和运镜，不重复描述角色外观（让定妆图承担身份）
- 每段 4–8 秒一个动作，按音乐剪接

**表情一致性（用户明确要求时必做）**：
- 一张"定妆式微笑"不够。每拍先从原片抽 3 个表情锚点（起/中/末），在 ImageGen prompt 里把表情写死：眼睑、嘴角、头部角度、手势。
- 例：S01 女主是掩嘴害羞、男主是仰头闭眼张嘴夸张拒绝；S08 女主是侧脸垂眸、平静略带忧郁、不笑。当前 S01/S08 表情版定妆图已按此重做。
- 视频阶段把表情变化写进 prompt（眨眼、抬下巴、视线移动），但不要重复服装/五官描述。
- 生成后必须抽 5 帧与原片同拍对照，表情节点不对就重做定妆图或重跑视频。

**云 VideoGen 实测约束**：
- 默认模型 `minimax-video-h3` **不允许 first frame 与 reference 素材同时使用**（reference_videos/reference_images 都不行）：要么只用首帧锁构图，要么只用参考素材但会丢构图；严格对分镜时选前者。
- 该模型**始终生成音频**，`enable_audio=false` 会报错；最终交付时再把音轨换成目标音乐。
- 成本：ImageGen 单图约 5–10 credits；VideoGen 5 秒视频约 50–100 credits。调用前必须先告知用户。

**镜头级复刻（用户强调"镜头一致性"时）**：
- 云端直接图生视频适合短参考，但难锁整段镜头曲线；应采用"云端关键帧 + 本地镜头级衍生"。
- 每拍云端生成 3 张关键帧：原片起始、动作峰值、结束时刻，严格对应原片构图/姿态/表情。
- 本地用这 3 张关键帧微调一个镜头专属 LoRA（如 `s01style`），触发词只描述该镜头。
- 本地逐帧生成：latent = 原片帧，ControlNet canny = 原片帧，LoRA = 云端关键帧外观。denoise 0.6–0.7、steps 20、cfg 6。
- 已验证失败方案：纯光流 warp 会重影；IPAdapter 压不动原片风格；纯提示词高降噪会崩构图。
- 核验必须逐帧对原片同时间点，重点看构图/景别/人物位置/手势/道具，而不是只看首尾。

**关键判断**：
- **不要**把"对照原片"理解成"像素级保留原片画面"。别人做二创时背景全重画成统一画风了，只保留分镜和动作。
- H3 ref2va 是"参考生成"，ref_video 只是软提示，参考图会把所有镜头拉成"全身定妆照"——中景、特写、动作全丢，**不适合严格对分镜的任务**。
- 以下路线均为实测失败的弯路，除非特殊需求否则不要走：
  - H3 + FunControlNet canny：960×544 OOM、608×352 显存抖动（8GB 不可行）
  - H3 + FunControlNet mask+source：黑剪影（checkpoint 缺 post_norm 配置）
  - H3 + AddGuide 锚定首帧：只锁第 0 帧，后续跑偏
  - SD1.5 + 角色 LoRA + canny 逐帧：构图/画风能锁，但身份换不干净、五官粗糙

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

## 8. 全片批量后的必查项（本项目实际踩坑）

1. **每个 LoRA 必须存在**：批量提交前先列目录/查 `/object_info/LoraLoader`。曾因 `s08_style.safetensors` 缺失导致 ComfyUI 400，前 7 拍中断在 S08。
2. **切条末帧必须人工核验**：S08 和 S18 都曾在 1.4 秒左右混入下一拍。用 scene detect 或逐帧图找真实切点，重抽原片帧后再训 LoRA。
3. **关键帧只解“镜头内一致性”，不是“生成别的镜头”**：prompt 必须写死原片的人物数量、左右位置、道具颜色。S14 因未写“EXACTLY TWO people”且左右轮廓与原片相反，ControlNet 保留原深色人 + LoRA 再塞两人，生成 3 人。修法是让关键帧的明暗轮廓与原片对齐，并把人数写进 prompt 和 caption。
4. **道具颜色要写进关键帧 caption**：S13 中帧生成灰色轿车而原片是黑色出租车，LoRA 会把错误颜色带到衍生帧。重做关键帧比靠 prompt 补救有效。
5. **抽检不能只看 5 帧联系表**：先做每拍 5 点抽检，发现异常再对该拍做全帧或重点帧对照；S06 帧 30 的右缘残影其实是原片当时有人经过，属于正确内容，不能误杀。
6. **组装时长必须复核**：`minterpolate=fps=24` 在本环境每拍固定少输出 5 帧（25 帧→70 帧而非 75 帧），导致 58.25 秒成片缩成 54.29 秒。修正滤镜链：
   `minterpolate=fps=24:...,tpad=stop_mode=clone:stop=5,setpts=N/24/TB`
   最终时长应等于 `总帧数 / 8`。

## 9. 本地 MiniMax H3 I2V：无 LoRA 的干净工艺（本项目最终主路线）

上面第 4/5 节的 SD1.5 LoRA 逐帧重绘、镜头专属 LoRA 衍生，全片实测都是"四不像"。**最终成立的是本地 H3 FL2VA 图生视频，不用任何角色/风格 LoRA**。

**两个分支务必分清**：
- `Ref2VA`（R2V）：ref_image/ref_video 是软参考，会把所有镜头拉成全身定妆照，构图必漂移，不适合严格对分镜。
- `FL2VA`（I2V）：以首帧为锚点生成后续帧，**首帧细节忠实延续**，这才是严格复刻分镜要用的分支。此前一直误用 Ref2VA，是长期漂移的根因。

**官方 I2V 节点链**（ComfyUI 0.46.0，8GB 可跑，显存约 7.3GB）：
`UNETLoader(fl2va_pruned_int8_convrot)` + `CLIPLoader(qwen3vl_32b_minimax_h3_nvfp4_awq, type=minimax)` +
`VAELoader(video_vae_int8_convrot)` + `VAELoader(audio_vae_fp32)` +
`MiniMaxH3ImageToVideo(first_frame=LoadImage)` → `BasicGuider` → `BasicScheduler(simple, steps=4)` →
`KSamplerSelect(res_multistep)` → `RandomNoise` → `SamplerCustomAdvanced` → `VAEDecode` + `VAEDecodeAudio` →
`CreateVideo(fps=24)` → `SaveVideo`。`LoraLoaderModelOnly` 只挂官方 4 步 turbo 加速 LoRA
（`minimax_h3_fl2v_turbo_4step`），不挂任何角色/风格 LoRA。

**帧数仍是 `17n+5`**：39/56/73/90/107/124。608×352、124 帧实测约 3 分 16 秒。

**关键帧决定成败（纠错顺序不可颠倒）**：
1. I2V 会忠实延续首帧的任何细节——**先精修首帧关键帧，再 I2V**。手部、袖口颜色、道具、服装颜色、人数，全部在首帧阶段锁死。
2. 用户指出 S08 握伞手仍是原片深棕写实手，根因就是首帧没改；用 ImageGen 重做首帧，明确"白皙国漫手 + 蓝白袍袖口"，裁掉水印后才通过。
3. **提示词只写动作节点，绝不描述新出现的身体部位**。写 "Her own hands stay still" 会额外生成一只粉袖手；改成 "Only one hand visible... No other hands anywhere" 才干净。
4. 双人镜头人数必须写进 prompt（"EXACTLY TWO people, no third person"），否则 I2V 会补人。

**全片批量**：每拍用各自的 `Sxx_start.png` 作首帧，按 `17n+5` 取 ≥ 目标时长的帧数，逐拍提交。详见 `batch_i2v_all.py`。

**切点/音轨**：ffmpeg `select='gt(scene,0.30)'` 从目标片检测切点，合并邻近转场帧得到 N 拍边界；按切点时长逐拍裁切再 concat。抖音片尾（账号搜索页）不是正片，要裁掉。静音拼接后再替换 DJ 音轨并 loudnorm。详见 `assemble_i2v.py`。

## 10. 视频级换角迁移：严格复刻镜头/剧情的最终方案（H3 FunControlNet）

第 9 节的 I2V 首帧法**只锁第 0 帧，后续动作靠 prompt 自由生成 → 剧情被改写**（实测：咖啡店窗外男女主消失、黄伞变黑伞、脸部特写变半身、甩伞动作全丢）。用户要"严格复刻原片镜头/剧情"时，**必须用视频级控制**：

**核心工艺**（本机 8GB 可跑，ComfyUI 0.46.0）：
- 分支用 **ref2va**；加载官方 `MiniMaxH3FunControlNetApply` + `ModelPatchLoader(minimax_h3_fun_controlnet_union_pruned_int8_convrot)` + `LoraLoaderModelOnly(ref2v_turbo_4step)`。
- **control_video = 原片该拍逐帧的控制图**（Canny / Depth / 原帧直传，由 `mode` 决定），strength=1.0（拉到 2.0 会重影）。
- **参考图 = 原片该拍首帧**（不是官方剧照！官方剧照的背景/画风会压过控制，把石墙街道带跑成剧照场景）。因为对标视频本身已是目标角色，用它的帧作参考就能锁住身份+服装+背景+画风。
- prompt 只写"follow the exact composition/background/movement of the control video"，**只在控制图抓不住的元素上补充**（水花、红花、红电话亭、突然入画的人），不要重复描述外观。

### 10.1 控制模式必须逐拍择优（最重要的修正）

**不要只用 Canny。** Canny 只提供线稿，颜色/材质/半透明元素（伞、水花、雨丝）全靠模型猜，必然产生**描边感 + 涂抹感**。实测 Canny 全片清晰度仅目标片的 **9%–38%（平均 25.7%）**，伞和水花糊成一团白雾。

同一拍 S07 四模式对照（拉普拉斯方差清晰度）：目标片 293.7 / Canny 196.8 / Raw 原帧直传 230.8 / **Depth 263.6**。

| 模式 | 适合 | 不适合 |
|---|---|---|
| **Depth**（DepthAnythingV2） | 单人特写、远景、**大物体道具（伞）**——伞完整无描边 | 双人近景互动（串脸、变性）、**密集小元素**（花丛/鸽群被画成大色块） |
| **Canny** | 双人近景互动、**密集小元素**（花丛、鸽群边缘信息丰富） | 半透明/大面积物体（伞、水花糊成雾）、会产生描边涂抹 |
| **Raw**（原帧直传） | 画质最干净 | 跟随最弱，动作和道具直接丢失 |

实测 19 拍择优结果：Depth 6 拍（S04 特写、S05 扶梯、S07 甩伞、S13、S14、S16）/ Canny 11 拍 / 返工 2 拍。**两种模式都要跑全片，再逐拍肉眼择优混合组装。**

其他已实测排除的变量：
- 步数 4→12 **无增益**（255.8 vs 252.4，turbo LoRA 为 4 步设计）。
- 分辨率 608×352→832×480 **反而失控**（伞变红色、人物手臂变形）。保持 608×352。

### 10.2 画质天花板与超分

H3（4 步 turbo + 608×352）画质天花板约在目标片的 **25–30%**，与控制模式无关。必须用后处理超分补：
- `RealESRGAN_x4plus_anime_6B`（18M，**GitHub release** 下载，hf-mirror 上没有）逐帧 4x 后缩到 1216×704。
- 实测 S10：统一 1216×704 下清晰度 9.9 → 364.9，线条锐利、发丝清晰、**无伪影**。
- **逐拍超分**（30–118 帧/拍），不要整片一次超分（2432×1408×1170 帧会爆显存）。

### 10.3 五个必须遵守的坑（都是实测踩出来的）
1. **参考图必须用目标片自己的帧**，不是官方剧照、不是二手生成图。
2. **帧数 ≤ 控制视频帧数**（按 17n+5 向下取）。超出部分模型自由发挥会导致结尾跳镜（S04 45 帧控制却生成 56 帧 → 结尾跳成全身）。
3. **水印必须 cv2 inpaint 彻底去除**，且要覆盖**左上和右下两处**（右下裁掉不够，Canny 会把水印边缘当结构保留、模型再画回来）。
4. **可变帧率视频必须 ffmpeg `-ss` 按秒定位切帧**，不能用 cv2 帧号 `int(t*fps)`（实测目标片 29.55fps 可变帧率，cv2 帧号会错位到别的镜头，S07 采到 S06 咖啡师）。
5. **控制视频 ≤15s**；超过要切片。每拍独立生成再按切点拼接。

**后期出现的元素**（首帧没有、中途才出现，如红电话亭、送花、窗外经过的人、伸进画面的手）：控制图和首帧参考都锚不住，必须在 prompt 里显式描述，否则会丢失或画错。实测 S17 用 `"a hand in a white robe sleeve reaches in from the right side to take the red umbrella"` 修好了（之前 Canny 画成黑色剪影、Depth 画成白网状）。

### 10.4 验收方法论

**不能只凭肉眼抽检，也不能只信指标。**
- `qc_sharpness.py`：逐拍拉普拉斯方差 vs 目标片，量化画质保持度。
- `pick_best_mode.py`：SSIM + 清晰度双指标自动评分。
- **但指标会被纹理骗**：Canny 把伞糊成白雾时，雾的边缘很锐利，清晰度数值反而虚高（S07 Canny 316 > Depth 306，肉眼 Depth 明显更好）；S17 Depth 画成白网状，清晰度 576 远超 Canny 127 但两者都错。**必须生成对照图肉眼复核**（`compare_modes.py`）。

**权重下载**：HuggingFace 常不可达，用 `hf-mirror.com`。`depth_anything_v2_vitl.pth` 在 `depth-anything/Depth-Anything-V2-Large` 仓库（**不在** `lllyasviel/Annotators`）；RealESRGAN 在 GitHub release。

脚本：`prepare_funcontrol_inputs.py`（ffmpeg 按秒切帧+双角 inpaint 去水印）、`h3_funcontrol_recast.py`（单拍，`--mode canny|depth|raw`）、`batch_funcontrol_all.py` / `batch_depth_all.py`（批量）、`assemble_mixed.py`（逐拍择优取片拼接）、`upscale_and_assemble.py`（超分+拼接+音轨）、`compare_modes.py`（双路线对照）、`pick_best_mode.py`（自动评分）、`qc_sharpness.py`（清晰度量化）。

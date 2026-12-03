# AIGC 视频角色替换 · 工程级工作流 Skill

把一段视频里的角色换成另一个角色（真人 / 动漫 / 游戏角色），并要求**严格对照原片、保持构图动作画风、逐帧核验**时使用的实战工作流。

## 核心结论

**"生成"与"编辑"是两条根本不同的路线。** 要求严格还原原片时，必须从"参考生成"升级为"编辑原片"。本仓库记录了在 8GB RTX 4060 Laptop 上实测的四条路线及结果，其中三条失败、一条部分成立。

## 内容

- `SKILL.md` —— skill 定义（路线选型、逐帧审核、四条路线实测结论、SD1.5 逐帧工艺、H3 要点、后处理、何时做全片）
- `CASE_STUDY.md` —— 完整实战案例（《非凡之爱》→ 白小纯/杜凌菲，19 拍逐帧审核 + 抖音二创调研 + GitHub 开源工作流调研）
- `scripts/` —— 可复用脚本
  - `audit_frames.py` 抽帧对照联系表
  - `verify_shot.py` 构图/画风量化核验（edgeIoU / histCorr / lumDiff）
  - `sd15_recast_test.py` SD1.5 + 角色 LoRA + ControlNet 逐帧重绘（8GB 可用）
  - `h3_canny_lock_test.py` / `h3_guide_test.py` H3 构图锁定路线验证（8GB 不可行的记录）
  - `mux_douyin_audio.py` 音轨替换

## 硬件适配速查

| 目标 | 8GB 本机 | 24GB+ 云端 |
|---|---|---|
| 身份相似、构图大致对 | H3 ref2va（960×544/39帧，6–7 分钟/镜） | H3 20 步 768p |
| 严格还原原片画面 | SD1.5 逐帧（画风完美，身份替换待加强） | SCAIL-2 Replacement / Wan2.2-Animate |

## 使用

把 `SKILL.md` 放到 WorkBuddy 的 skills 目录（`~/.workbuddy/skills/aigc-video-recast/`）即可作为 skill 加载；脚本按需复制到你的 ComfyUI 工作区并根据实际文件名调整输入路径。

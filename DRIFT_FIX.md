# Drift 修复版（2026-11-21）

## 安装
覆盖 ComfyUI/custom_nodes/h3_compact_loop（不要并排安装两个同名插件），重启ComfyUI并刷新页面。导入配套 MiniMaxH3_双采样_分段内循环_Drift修复版.json。

仅覆盖插件、继续使用旧接线会缺少新增输入。H3CompactOverlap 两个实例现在均需要 MODEL 和 SIGMAS，并新增 MODEL 输出：
- low：模型接原Get_models；SIGMAS接SplitSigmas.high_sigmas；新增MODEL输出接第一采样的BasicGuider.model。
- high：模型接原Get_models；SIGMAS接原Get_low；新增MODEL输出接第二采样的BasicGuider.model。
- 原positive、LATENT、state接线保留。第一段无前序上下文，直通原模型。

## 修复内容
旧版同时使用固定0掩码和硬minimax_keyframes绑定同一段继承尾部。这使尾部被重复约束，且没有按采样schedule调整上下文噪声状态。新版移除插件额外添加的硬关键帧，保留用户原有conditioning中的参考图片、视频及原关键帧。

从第二段开始，按实际SIGMAS计算下一sigma/当前sigma比例，对重叠前缀施加时序渐变掩码；通过同一状态同步采样器掩码和H3模型的video/audio denoise mask，避免两侧描述不同的噪声状态。只影响重叠前缀，后续新内容区域及音频掩码保持原值。

两个阶段仍各自继承空间尺寸匹配的尾部，不把高分辨率latent强制缩回低分辨率。继承本身是连续性的来源，并非单凭“两阶段各自继承”就能断定漂移根因。修复针对已确认的重复硬约束和缺少动态掩码，不等价于周期性身份重置或长期画质恢复。

每段复制原模型再安装补丁，不修改共享模型，也不把打过补丁的模型存入循环状态。若输入模型已有其他动态denoise-mask补丁，明确报错，避免静默叠加。

原双采样的模型、LoRA、步数、调度、提示词、主音频及分段参数均保持不变。不会自动纠正原始素材、LoRA、曝光或身份参考本身的问题；不承诺消除所有漂移。

## 验证
- Python编译和工作流双向接线检查通过。
- PyTorch CPU六项测试通过：首段直通；低/高分辨率掩码与音频不变性；32次调用无补丁累积；冲突补丁报错；空间尺寸错误检测；不同实际schedule产生不同掩码。
- 分段布局、递归双采样展开、外部模型加载器复用等原有模拟测试通过。
- 测试使用真实PyTorch张量，但ComfyUI ModelPatcher、NestedTensor接口采用测试替身；未加载H3权重、未验证实际GPU采样或长视频画质。32次调用测试不等价于32段真实视频画质测试。

先固定同一RandomNoise种子，用同一音频/参考素材对比原版与新版，检查第1、4、8段的人脸、曝光、动作和接缝。若画面仍退化，请提供这些段的截图或输出视频及完整日志，进一步判断模型/LoRA/参考约束问题。

需要支持 set_model_denoise_mask_function 和 apply-model wrapper 的ComfyUI版本，缺失会给出明确错误。

## 来源与许可
随包 drift_control_av.py 取自 Songssx/ComfyUI-MiniMaxH3-TimelineDirector main 050226d37d25e20d878b47bdf92c8f912afccdaa 中同名文件；文件原文注明改编自 ethanfel/ComfyUI-MiniMaxH3-Contex-Loop Drift-Control AV v1。该模块未修改，随包保留GPL-3.0许可证；本组合插件按GPL-3.0分发。

来源：
https://github.com/Songssx/ComfyUI-MiniMaxH3-TimelineDirector/blob/050226d37d25e20d878b47bdf92c8f912afccdaa/drift_control_av.py
https://github.com/ethanfel/ComfyUI-MiniMaxH3-Contex-Loop
H3帧/token及模型掩码接口核对：
https://github.com/comfyanonymous/ComfyUI/blob/master/comfy/ldm/minimax/model.py

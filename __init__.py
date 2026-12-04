
"""Segment loops around an existing H3 two-pass graph. Fixed 24 fps."""
import math

STATE = "H3_COMPACT_STATE"
FPS = 24


def aligned(frames):
    return 5 + 17 * max(0, math.ceil((frames - 5) / 17))


def layout(total, length, overlap):
    if total < 1:
        raise ValueError("Total duration must contain at least one frame")
    if length < 22 or (length - 5) % 17 or length > 3592:
        raise ValueError("Segment frames must be 5+17*n, between 22 and 3592")
    if overlap < 5 or (overlap - 5) % 17 or overlap >= length:
        raise ValueError("Overlap must be 5+17*n and smaller than segment frames")
    result = []
    start = 0
    while start < total:
        size = min(length, aligned(total - start))
        result.append((start, size))
        if start + size >= total:
            break
        start += size - overlap
    return result


class H3CompactStart:
    @classmethod
    def INPUT_TYPES(cls):
        optional = {
            "audio": ("AUDIO",),
            "state": (STATE,),
            **{f"image{i}": ("IMAGE",) for i in range(9)},
            **{f"Audio{i}": ("AUDIO",) for i in range(3)},
            **{f"video{i}": ("IMAGE",) for i in range(3)},
            **{f"video_audio{i}": ("AUDIO",) for i in range(3)},
            **{f"video_audio_{i}": ("AUDIO",) for i in range(3)},
        }
        return {
            "required": {
                "duration_mode": (["manual", "audio"], {"default": "manual"}),
                "total_duration": ("FLOAT", {"default": 0.0, "min": 0.0, "step": 0.1}),
                "segment_frames": ("INT", {"default": 124, "min": 22, "step": 17}),
                "overlap_frames": ("INT", {"default": 22, "min": 5, "step": 17}),
            },
            "optional": optional,
            "hidden": {"unique_id": "UNIQUE_ID"},
        }

    RETURN_TYPES = (
        "H3_COMPACT_FLOW", STATE, "INT", "AUDIO",
        "IMAGE", "IMAGE", "IMAGE",
        "AUDIO", "AUDIO", "AUDIO",
        *("IMAGE",) * 9,
        *("AUDIO",) * 3,
        "AUDIO", "AUDIO", "AUDIO",
        "FLOAT", "INT",
    )
    RETURN_NAMES = (
        "flow", "state", "length", "audio",
        "video0", "video1", "video2",
        "video_audio0", "video_audio1", "video_audio2",
        *(f"image{i}" for i in range(9)),
        *(f"Audio{i}" for i in range(3)),
        "video_audio_0", "video_audio_1", "video_audio_2",
        "total_duration", "index",
    )
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Compact Loop"

    def run(
        self, duration_mode, total_duration, segment_frames, overlap_frames,
        audio=None, state=None, unique_id=None, **inputs
    ):
        import torch
        import torch.nn.functional as F

        requested_duration = float(total_duration or 0.0)
        if duration_mode == "audio":
            if audio is not None:
                sr = int(audio["sample_rate"])
                wave = audio["waveform"]
                duration = wave.shape[-1] / sr
            elif requested_duration > 0:
                # A missing optional audio connection falls back to manual duration.
                duration = requested_duration
            else:
                raise ValueError(
                    "Duration mode is audio, but no master audio is connected; "
                    "connect audio or enter a positive manual total_duration."
                )
        else:
            duration = requested_duration
            if duration <= 0:
                # Avoid failing merely because the optional master audio is absent:
                # use it only as a fallback when it is actually connected.
                if audio is not None:
                    sr = int(audio["sample_rate"])
                    wave = audio["waveform"]
                    duration = wave.shape[-1] / sr
                else:
                    raise ValueError(
                        "Manual duration mode requires total_duration > 0. "
                        "The default 0.0 is a placeholder; enter the target duration."
                    )

        total = max(1, math.ceil(duration * FPS))
        windows = layout(total, segment_frames, overlap_frames)

        state = dict(state or {"index": 0, "frames": []})
        index = state["index"]
        if index >= len(windows):
            raise ValueError("Loop state index exceeds the calculated segment count")
        start, length = windows[index]
        state.update(
            start=start,
            length=length,
            total=total,
            count=len(windows),
            overlap=overlap_frames if index else 0,
            total_duration=total / FPS,
            duration_mode=duration_mode,
        )

        segment_audio = None
        if audio is not None:
            sr = int(audio["sample_rate"])
            wave = audio["waveform"]
            a = round(start * sr / FPS)
            b = round((start + length) * sr / FPS)
            piece = wave[..., a:min(b, wave.shape[-1])]
            piece = F.pad(piece, (0, max(0, b - a - piece.shape[-1])))
            segment_audio = dict(audio, waveform=piece)

        # Reference images/audio are optional pass-through conditioning inputs.
        reference_images = [inputs.get(f"image{i}") for i in range(9)]
        reference_audios = [inputs.get(f"Audio{i}") for i in range(3)]

        clips = []
        for i in range(3):
            value = inputs.get(f"video{i}")
            if value is not None:
                if len(value) == 0:
                    raise ValueError(f"video{i} contains no frames")

                last_frame = value[-1:]
                if start >= len(value):
                    value = last_frame.repeat(length, 1, 1, 1)
                else:
                    value = value[start:min(start + length, len(value))]
                    if len(value) < length:
                        value = torch.cat([
                            value,
                            last_frame.repeat(length - len(value), 1, 1, 1)
                        ], dim=0)
            clips.append(value)

        paired = []
        for i in range(3):
            value = inputs.get(f"video_audio_{i}")
            if value is None:
                value = inputs.get(f"video_audio{i}")
            if value is not None:
                rate = int(value["sample_rate"])
                w = value["waveform"]
                left = round(start * rate / FPS)
                right = round((start + length) * rate / FPS)
                if left >= w.shape[-1]:
                    w = w.new_zeros((*w.shape[:-1], right - left))
                else:
                    w = w[..., left:min(right, w.shape[-1])]
                    w = F.pad(w, (0, max(0, right - left - w.shape[-1])))
                value = dict(value, waveform=w)
            paired.append(value)

        return (
            "loop",
            state,
            length,
            segment_audio,
            *clips,
            *paired,
            *reference_images,
            *reference_audios,
            *paired,
            state["total_duration"],
            int(state["index"]),
        )



class H3CompactOverlap:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "latent": ("LATENT",),
                "state": (STATE,),
                "stage": (["low", "high"],),
                "model": ("MODEL",),
                "sigmas": ("SIGMAS",),
            }
        }

    RETURN_TYPES = ("CONDITIONING", "LATENT", "MODEL")
    RETURN_NAMES = ("positive", "latent", "model")
    FUNCTION = "apply"
    CATEGORY = "MiniMax H3/Compact Loop"

    def apply(self, positive, latent, state, stage, model, sigmas):
        from .drift_control_av import (
            install_drift_control_av_model,
            _schedule_values,
        )

        if stage not in ("low", "high"):
            raise ValueError("stage must be low or high")

        schedule = _schedule_values(sigmas)
        if len(schedule) < 2:
            raise ValueError(
                "Connect this stage actual sampling SIGMAS, with at least one step"
            )

        if state["index"] == 0:
            return (positive, latent, model)

        import torch
        from comfy.nested_tensor import NestedTensor
        from comfy.ldm.minimax.model import FRAME_PER_TOKEN

        overlap = state["overlap"]
        source = state[stage]["samples"]
        target = latent["samples"]

        if (
            not getattr(source, "is_nested", False)
            or not getattr(target, "is_nested", False)
        ):
            raise ValueError(
                "Expected nested H3 video/audio latent at both stages"
            )

        video, audio = target.tensors
        previous = source.tensors[0]

        if video.shape[3:] != previous.shape[3:]:
            raise ValueError("Previous/current stage dimensions differ")

        tokens = 0
        frames = 0

        while frames < overlap:
            frames += FRAME_PER_TOKEN[
                tokens % len(FRAME_PER_TOKEN)
            ]
            tokens += 1

        if frames != overlap or tokens > min(
            video.shape[2], previous.shape[2]
        ):
            raise ValueError("Invalid H3 overlap token alignment")

        tail = previous[:, :, -tokens:].to(
            video.device, video.dtype
        ).clone()

        merged = video.clone()
        merged[:, :, :tokens] = tail

        mask = getattr(
            latent.get("noise_mask"), "tensors", None
        )

        if mask is not None:
            if len(mask) < 2:
                raise ValueError(
                    "H3 noise_mask must contain video and audio masks"
                )

            vm = mask[0].clone()
            am = mask[1].clone()
        else:
            vm = torch.ones(
                (video.shape[0], 1, video.shape[2], 1, 1),
                device=video.device,
                dtype=video.dtype,
            )
            am = torch.ones(
                (audio.shape[0], 1, 1, audio.shape[-1]),
                device=audio.device,
                dtype=audio.dtype,
            )

       
        vm[:, :, :tokens] = 0

        # H3 audio latent: [B, C, 2, T], 40 Hz.
        previous_audio = source.tensors[1]
        audio_tokens = round(overlap * 40 / FPS)
        if (
            audio.ndim != 4
            or previous_audio.ndim != 4
            or audio.shape[:-1] != previous_audio.shape[:-1]
            or not 0 < audio_tokens <= previous_audio.shape[-1]
            or audio_tokens >= audio.shape[-1]
        ):
            raise ValueError("Invalid H3 audio overlap alignment")

        am = torch.broadcast_to(
            am.to(device=audio.device), audio.shape
        ).clone()
        audio = audio.clone()
        audio_tail = previous_audio[..., -audio_tokens:].to(
            device=audio.device, dtype=audio.dtype
        )
        audio[..., :audio_tokens] = torch.where(
            am[..., :audio_tokens] > 0,
            audio_tail,
            audio[..., :audio_tokens],
        )
        am[..., :audio_tokens] = 0

        result = dict(
            latent,
            samples=NestedTensor((merged, audio)),
            noise_mask=NestedTensor((vm, am)),
        )


        patched = install_drift_control_av_model(
            model,
            result,
            sigmas,
            prefix_steps=tokens,
        )

        return (positive, result, patched)




class H3CompactEnd:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "flow": ("H3_COMPACT_FLOW", {"rawLink": True}),
                "state": (STATE,),
                "low": ("LATENT",),
                "high": ("LATENT",),
                "images": ("IMAGE",),
            },
            "optional": {
                "original_audio": ("AUDIO",),
                "decoded_audio": ("AUDIO",),
            },
            "hidden": {
                "dynprompt": "DYNPROMPT",
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO")
    RETURN_NAMES = ("images", "audio")
    FUNCTION = "run"
    CATEGORY = "MiniMax H3/Compact Loop"

    def run(
        self,
        flow,
        state,
        low,
        high,
        images,
        original_audio=None,
        decoded_audio=None,
        dynprompt=None,
        unique_id=None,
    ):
        import torch
        import torch.nn.functional as F
        from comfy_execution.graph_utils import GraphBuilder, is_link

        fps = FPS
        index = int(state["index"])
        overlap_frames = int(state["overlap"])
        segment_length = int(state["length"])

        # ---------------------------------------------------------
        # 1. 保存当前轮视频帧，去掉与上一段重复的重叠帧
        # ---------------------------------------------------------
        if len(images) < segment_length:
            raise ValueError(
                f"Decoded video has {len(images)} frames, "
                f"but current segment requires {segment_length} frames."
            )

        next_state = dict(state)

        current_frames = images[
            overlap_frames:segment_length
        ].detach().cpu()

        next_state["frames"] = (
            state.get("frames", []) + [current_frames]
        )

        # ---------------------------------------------------------
        # 2. 保存当前轮 VAE 解码音频
        #    第一段不裁剪，后续段裁剪 overlap 对应的音频
        # ---------------------------------------------------------
        audio_enabled = state.get("generated_audio_enabled")

        if audio_enabled is None:
            audio_enabled = decoded_audio is not None

        if audio_enabled and decoded_audio is None:
            raise ValueError(
                f"Loop segment {index}: decoded_audio is missing. "
                "Connect the audio VAE Decode output on every loop iteration."
            )

        if not audio_enabled and decoded_audio is not None:
            raise ValueError(
                "decoded_audio was connected after the first segment. "
                "Keep decoded_audio connected consistently for every segment."
            )

        next_state["generated_audio_enabled"] = audio_enabled

        audio_chunks = list(state.get("generated_audio_chunks", []))

        if decoded_audio is not None:
            if "waveform" not in decoded_audio:
                raise ValueError("decoded_audio has no waveform.")

            if "sample_rate" not in decoded_audio:
                raise ValueError("decoded_audio has no sample_rate.")

            sample_rate = int(decoded_audio["sample_rate"])
            waveform = decoded_audio["waveform"]

            if sample_rate <= 0:
                raise ValueError("Invalid decoded_audio sample_rate.")

            if not isinstance(waveform, torch.Tensor):
                raise TypeError("decoded_audio waveform must be a torch.Tensor.")

            if waveform.ndim < 2:
                raise ValueError(
                    "decoded_audio waveform must have at least "
                    "[channels, samples] dimensions."
                )

            # 计算当前段需要裁掉的重叠音频采样数
            trim_samples = round(
                overlap_frames * sample_rate / fps
            )

            # 当前段的目标音频采样数
            segment_samples = round(
                segment_length * sample_rate / fps
            )

            # 转移到 CPU，避免循环过程中占用 GPU 显存
            waveform = waveform.detach().cpu()

            if waveform.shape[-1] < trim_samples:
                raise ValueError(
                    f"Segment {index}: decoded audio is shorter than "
                    "the overlap duration."
                )

            # 去掉当前段开头与上一段重复的音频
            waveform = waveform[..., trim_samples:]

            # 当前段理论上剩余的音频长度
            expected_samples = max(
                0, segment_samples - trim_samples
            )

            # 对齐当前段长度，处理 VAE 解码带来的采样数差异
            if waveform.shape[-1] > expected_samples:
                waveform = waveform[..., :expected_samples]
            elif waveform.shape[-1] < expected_samples:
                waveform = F.pad(
                    waveform,
                    (0, expected_samples - waveform.shape[-1])
                )

            if audio_chunks:
                previous = audio_chunks[0]

                if int(previous["sample_rate"]) != sample_rate:
                    raise ValueError(
                        "Decoded audio sample_rate changed between loop segments."
                    )

                previous_wave = previous["waveform"]

                if previous_wave.shape[:-1] != waveform.shape[:-1]:
                    raise ValueError(
                        "Decoded audio channel/batch dimensions changed "
                        "between loop segments."
                    )

            audio_chunks.append({
                "waveform": waveform,
                "sample_rate": sample_rate,
            })

        next_state["generated_audio_chunks"] = audio_chunks

        # ---------------------------------------------------------
        # 3. 判断是否为最后一段
        # ---------------------------------------------------------
        is_last = index + 1 == int(state["count"])
        print(
            f"[H3CompactEnd] Segment {index + 1}/{state['count']} "
            f"| index={index} "
            f"| total_frames={state['total']} "
            f"| total_duration={state['total_duration']:.3f}s "
            f"| is_last={is_last}",
            flush=True)

        if is_last:
            # -------------------------------
            # 合并视频
            # -------------------------------
            frames = torch.cat(
                next_state["frames"], dim=0
            )[:int(state["total"])]

            # -------------------------------
            # 合并生成音频
            # -------------------------------
            output_audio = None

            if audio_enabled and audio_chunks:
                sample_rate = int(audio_chunks[0]["sample_rate"])

                output_wave = torch.cat(
                    [item["waveform"] for item in audio_chunks],
                    dim=-1,
                )

                # 以最终视频帧数作为唯一时间轴
                target_samples = round(
                    len(frames) * sample_rate / fps
                )

                if output_wave.shape[-1] > target_samples:
                    output_wave = output_wave[..., :target_samples]

                elif output_wave.shape[-1] < target_samples:
                    output_wave = F.pad(
                        output_wave,
                        (0, target_samples - output_wave.shape[-1])
                    )

                output_audio = {
                    "waveform": output_wave,
                    "sample_rate": sample_rate,
                }

            # -------------------------------
            # 如果没有生成音频，则保留原始音频
            # -------------------------------
            elif original_audio is not None:
                sample_rate = int(original_audio["sample_rate"])

                target_samples = round(
                    len(frames) * sample_rate / fps
                )

                original_wave = original_audio["waveform"].detach().cpu()

                if original_wave.shape[-1] > target_samples:
                    original_wave = original_wave[..., :target_samples]

                elif original_wave.shape[-1] < target_samples:
                    original_wave = F.pad(
                        original_wave,
                        (0, target_samples - original_wave.shape[-1])
                    )

                output_audio = dict(
                    original_audio,
                    waveform=original_wave,
                )

            return (frames, output_audio)

        # ---------------------------------------------------------
        # 4. 保存两阶段 LATENT，供下一轮重叠约束使用
        # ---------------------------------------------------------
        def cpu_latent(value):
            result = dict(value)
            result["samples"] = value["samples"].to("cpu")
            result.pop("noise_mask", None)
            return result

        next_state.update(
            index=index + 1,
            low=cpu_latent(low),
            high=cpu_latent(high),
        )

        # ---------------------------------------------------------
        # 5. 构建下一轮循环图
        # ---------------------------------------------------------
        start = flow[0]
        end = unique_id

        ancestors = {}
        children = {}

        def visit(node_id):
            if node_id in ancestors:
                return

            node = dynprompt.get_node(node_id)
            ancestors[node_id] = node

            for value in node["inputs"].values():
                if is_link(value):
                    children.setdefault(
                        value[0], set()
                    ).add(node_id)

                    visit(value[0])

        visit(end)

        body = {start}

        def descend(node_id):
            for child in children.get(node_id, ()):
                if child not in body:
                    body.add(child)
                    descend(child)

        descend(start)

        if end not in body:
            raise ValueError(
                "End must depend on Start through the sampling chain."
            )

        graph = GraphBuilder()

        clones = {
            node_id: graph.node(
                ancestors[node_id]["class_type"]
            )
            for node_id in body
        }

        for node_id, node in clones.items():
            node.set_override_display_id(
                dynprompt.get_display_node_id(node_id)
            )

            for key, value in ancestors[node_id]["inputs"].items():
                node.set_input(
                    key,
                    clones[value[0]].out(value[1])
                    if is_link(value) and value[0] in body
                    else value,
                )

        # 将更新后的 state 传入下一轮 Start
        clones[start].set_input("state", next_state)

        return {
            "result": (
                clones[end].out(0),
                clones[end].out(1),
            ),
            "expand": graph.finalize(),
        }


NODE_CLASS_MAPPINGS = {
    c.__name__: c for c in (H3CompactStart, H3CompactOverlap, H3CompactEnd)
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3CompactStart": "H3 分段循环开始",
    "H3CompactOverlap": "H3 双采样重叠约束",
    "H3CompactEnd": "H3 分段循环结束 / 合并",
}

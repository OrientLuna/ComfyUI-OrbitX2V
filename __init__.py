"""ComfyUI custom node pack for OrbitX2V."""

if __package__:
    from .nodes import (
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        OrbitLingBotHandle,
        OrbitX2VApplyFastH3Preset,
        OrbitX2VApplyPiH3Adapter,
        OrbitX2VApplySVDQuantLoRA,
        OrbitX2VFastVAEDecode,
        OrbitX2VHardwareProbe,
        OrbitX2VLingBotLoader,
        OrbitX2VLingBotSampler,
        OrbitX2VLoadDiT,
        OrbitX2VLoadH3UNET,
        OrbitX2VLoadTextEncoder,
        OrbitX2VLoRALoader,
        OrbitX2VMagi2Planner,
    )
else:
    from nodes import (  # type: ignore[no-redef]
        NODE_CLASS_MAPPINGS,
        NODE_DISPLAY_NAME_MAPPINGS,
        OrbitLingBotHandle,
        OrbitX2VApplyFastH3Preset,
        OrbitX2VApplyPiH3Adapter,
        OrbitX2VApplySVDQuantLoRA,
        OrbitX2VFastVAEDecode,
        OrbitX2VHardwareProbe,
        OrbitX2VLingBotLoader,
        OrbitX2VLingBotSampler,
        OrbitX2VLoadDiT,
        OrbitX2VLoadH3UNET,
        OrbitX2VLoadTextEncoder,
        OrbitX2VLoRALoader,
        OrbitX2VMagi2Planner,
    )

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "OrbitLingBotHandle",
    "OrbitX2VApplyFastH3Preset",
    "OrbitX2VApplyPiH3Adapter",
    "OrbitX2VApplySVDQuantLoRA",
    "OrbitX2VFastVAEDecode",
    "OrbitX2VHardwareProbe",
    "OrbitX2VLingBotLoader",
    "OrbitX2VLingBotSampler",
    "OrbitX2VLoadDiT",
    "OrbitX2VLoadH3UNET",
    "OrbitX2VLoadTextEncoder",
    "OrbitX2VLoRALoader",
    "OrbitX2VMagi2Planner",
]

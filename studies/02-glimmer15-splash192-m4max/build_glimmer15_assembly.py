#!/usr/bin/env python3
"""Build and verify the local Splash 1.9.2 assembly for AtomicChat Muse-Glimmer-1.5-30B-Uncensored-GGUF (Q4_K_M + BF16 mmproj) + Meta INT4 DFlash2."""
from __future__ import annotations

import json
from pathlib import Path
import sys

LAB = Path("/Users/wilsonxu/Models/real-agent-lab")
SPLASH_DIR = LAB / "runtime/splash-1.9.2"
sys.path.insert(0, str(SPLASH_DIR))

from install import assembly, local, models  # type: ignore

TARGET_FILE = LAB / "candidates/glimmer15-atomic-gguf/Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf"
MMPROJ_FILE = LAB / "candidates/glimmer15-atomic-gguf/mmproj-Muse-Glimmer-1.5-30B-Uncensored-BF16.gguf"
DRAFT_DIR = LAB / "candidates/glimmer15-meta-int4-dflash2"
MODELS_ROOT = LAB / "splash-models"
SELECTION_NAME = "muse-glimmer-1.5-30b-uncensored"

TARGET_REV = "e7a89419e5ef0e888720dd2eca9c7e76fdbfb9a2"
DRAFT_REV = "1966a87abdb368b106ae19d1382667ecf6d0b928"


def build_glimmer15_assembly() -> Path:
    prepared_link = local.prepare_local_model(
        TARGET_FILE,
        draft=DRAFT_DIR,
        mmproj=MMPROJ_FILE,
        models_dir=MODELS_ROOT,
    )
    resolved = prepared_link.resolve()
    record = assembly.verify(resolved, full=True)
    if record.get("vision_format") != "gguf":
        raise RuntimeError(
            f"Expected vision_format='gguf', got {record.get('vision_format')!r} "
            f"(note={record.get('vision_unavailable')!r})"
        )
    if record.get("family") != "Muse-Glimmer-1.5-30B":
        raise RuntimeError(f"Unexpected family: {record.get('family')!r}")

    with models.installation_lock(MODELS_ROOT):
        sel_dir = MODELS_ROOT / ".selections"
        sel_dir.mkdir(parents=True, exist_ok=True)
        selection = sel_dir / SELECTION_NAME
        tmp = selection.with_name(selection.name + ".tmp")
        if tmp.exists() or tmp.is_symlink():
            tmp.unlink()
        tmp.symlink_to(resolved)
        tmp.replace(selection)

    receipt = {
        "resolved_assembly": str(resolved),
        "selection_link": str(MODELS_ROOT / ".selections" / SELECTION_NAME),
        "family": record["family"],
        "target_format": record["target_format"],
        "vision_format": record["vision_format"],
        "quantizable_weights": record.get("quantizable_weights"),
        "reasoning": record.get("reasoning"),
        "target_repo": "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        "target_file": TARGET_FILE.name,
        "mmproj_file": MMPROJ_FILE.name,
        "target_revision": TARGET_REV,
        "draft_repo": "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant",
        "draft_revision": DRAFT_REV,
        "file_count": len(record["files"]),
    }
    print(json.dumps(receipt, indent=2))
    return resolved


if __name__ == "__main__":
    build_glimmer15_assembly()

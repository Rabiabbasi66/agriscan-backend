"""
3D Point Cloud Generation
--------------------------
Uses COLMAP reconstruction to generate a point cloud from multiple drone
images. Requires the COLMAP binary on PATH. When COLMAP is missing or fails,
the function returns None — no synthetic placeholder point cloud is made.

Output: PLY file written to disk → then uploaded to S3.
"""

from __future__ import annotations
import logging
import subprocess
import shutil
from pathlib import Path

logger = logging.getLogger(__name__)


def generate_pointcloud_colmap(image_paths: list[str], output_dir: str) -> str | None:
    """
    Run COLMAP automatic reconstruction.
    Returns path to the dense point cloud PLY file, or None on failure.
    Requires COLMAP binary on PATH.
    """
    if not shutil.which("colmap"):
        logger.warning("COLMAP not found on PATH — skipping 3D reconstruction.")
        return None

    workspace = Path(output_dir) / "colmap_workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    img_dir = workspace / "images"
    img_dir.mkdir(exist_ok=True)

    for p in image_paths:
        shutil.copy(p, img_dir / Path(p).name)

    db_path = str(workspace / "database.db")
    sparse_dir = workspace / "sparse"
    dense_dir = workspace / "dense"
    sparse_dir.mkdir(exist_ok=True)
    dense_dir.mkdir(exist_ok=True)

    try:
        subprocess.run([
            "colmap", "automatic_reconstructor",
            "--workspace_path", str(workspace),
            "--image_path", str(img_dir),
            "--dense", "1",
        ], check=True, timeout=300, capture_output=True)

        ply_files = list(dense_dir.rglob("*.ply"))
        if ply_files:
            output_ply = Path(output_dir) / "pointcloud.ply"
            shutil.copy(ply_files[0], output_ply)
            logger.info("Point cloud generated: %s", output_ply)
            return str(output_ply)

        logger.warning("COLMAP ran but no PLY output found.")
        return None
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as e:
        logger.error("COLMAP failed: %s", e)
        return None

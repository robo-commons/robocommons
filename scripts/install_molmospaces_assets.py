"""Download the MolmoSpaces FloorPlan1 kitchen and the `objects/` assets a manifest lists.

The FloorPlan1 kitchen is always installed, whatever preset the manifest names.

Run inside the MolmoSpaces environment after `python -m molmo_spaces.molmo_spaces_constants`:

    python scripts/install_molmospaces_assets.py                      # kitchen_molmo
    python scripts/install_molmospaces_assets.py path/to/manifest.yaml
"""
import sys
from pathlib import Path

import yaml
from molmo_spaces.molmo_spaces_constants import get_scenes
from molmo_spaces.utils.lazy_loading_utils import install_scene_with_objects_and_grasps_from_path, install_uid

DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "robocommons/domains/kitchen_molmo/manifest.yaml"


def main(manifest_path: Path) -> None:
    # iTHOR FloorPlan1 kitchen, the scene behind the `ithor_1` preset.
    install_scene_with_objects_and_grasps_from_path(get_scenes("ithor", "train")["train"][1])
    manifest = yaml.safe_load(manifest_path.read_text())
    for asset in manifest["assets"]:
        # Same precedence as the manifest loader: top-level xml_path, else properties.xml_path.
        resource = asset.get("xml_path") or (asset.get("properties") or {}).get("xml_path") or ""
        if resource.startswith("objects/"):
            install_uid(Path(resource).stem)


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MANIFEST)

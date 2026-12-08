"""Package MJCF resources beside one task, without importing its framework."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


def bundle_scene_assets(xml: str, code_dir, *, source_dir=None, _models=()) -> str:
    """Return MJCF whose file resources all travel with ``code_dir``.

    Includes are expanded using MJCF's main-file-relative semantics. Compiler
    asset directories and mixed absolute/relative refs are resolved before
    rebasing. Native file bytes use hardlinks (copy fallback); XML models are
    recursively packaged. Missing resources fail export instead of leaving a
    machine-local path. The model's physics and asset names are unchanged.
    """
    code_dir = Path(code_dir).resolve()
    source_dir = Path(source_dir or code_dir).resolve()
    tree = ET.fromstring(xml)
    if tree.tag != "mujoco":
        raise ValueError("Scene resource export requires an MJCF mujoco root")
    included = set()

    def expand(parent):
        for node in list(parent):
            if node.tag != "include":
                expand(node)
                continue
            source = (source_dir / node.attrib["file"]).resolve(strict=True)
            if source in included:
                raise ValueError(f"Repeated or cyclic MJCF include: {source}")
            included.add(source)
            child = ET.parse(source).getroot()
            if not len(child):
                raise ValueError(f"Empty MJCF include: {source}")
            expand(child)
            index = list(parent).index(node)
            parent.remove(node)
            for offset, element in enumerate(child):
                parent.insert(index + offset, element)

    expand(tree)
    compiler = tree.find("compiler")
    options = compiler.attrib if compiler is not None else {}
    meshdir = options.get("meshdir", options.get("assetdir", ""))
    texturedir = options.get("texturedir", options.get("assetdir", ""))
    strippath = options.get("strippath") == "true"
    references = [(node, key, value) for node in tree.iter()
                  for key, value in node.attrib.items()
                  if (key == "file" or node.tag == "texture" and key in {
                      "fileright", "fileleft", "fileup", "filedown", "filefront", "fileback"})
                  and value]
    if not references and not included:
        return xml
    pool = code_dir / "assets"
    for node, key, value in references:
        # MuJoCo applies strippath before testing absolute file paths.
        name = Path(value.replace("\\", "/")).name if strippath else value
        directory = texturedir if node.tag == "texture" else (
            meshdir if node.tag in {"mesh", "hfield", "skin"} else "")
        source = (source_dir / directory / name).resolve(strict=True)
        if not source.is_file():
            raise ValueError(f"MJCF resource is not a regular file: {source}")
        if source.is_relative_to(pool):
            target = source
        else:
            # Preserve basenames: MJCF derives unnamed asset names from them.
            target = pool / hashlib.sha256(str(source).encode()).hexdigest() / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if node.tag == "model":
                if source in _models:
                    raise ValueError(f"Cyclic MJCF model resource: {source}")
                nested = bundle_scene_assets(
                    source.read_text(), target.parent, source_dir=source.parent,
                    _models=(*_models, source))
                target.write_text(nested, encoding="utf-8")
            elif not target.exists():
                try:
                    os.link(source, target)
                except OSError:
                    shutil.copy2(source, target)
            elif not target.samefile(source) and target.read_bytes() != source.read_bytes():
                raise ValueError(f"Packaged MJCF resource changed: {source}")
        node.set(key, target.relative_to(code_dir).as_posix())
    if compiler is not None:
        # Every reference now includes its own package-relative directory.
        for key in ("meshdir", "texturedir", "assetdir", "strippath"):
            compiler.attrib.pop(key, None)
    return ET.tostring(tree, encoding="unicode")

"""Build MuJoCo scenes from asset MJCF without booting a framework env.

Task generation needs only an ``(MjModel, MjData)`` built from asset MJCF;
the framework env is what the compiled task runs in, not something
generation instantiates. This module assembles scenes and binds task words
to bodies in them. Placing and measuring task props is the job of
``placement_ops`` and ``MeasuredProp``; this module only trial-seats probe
props with them while binding a task word to a surface.

Sections, in order:

- Building a scene from asset MJCF: :func:`assemble_scene`,
  :func:`compose_scene_mjcf`, :func:`load_asset_mjcf`,
  :func:`extract_body_mjcf`, :func:`clone_native_subtree`, and the
  descriptor's ``scene_disableflags`` (:func:`apply_scene_physics`).
- Boot inputs for composed scenes: :func:`build_preset_env_kwargs` and
  :func:`build_scaffold_env_kwargs` build ``ROBOCOMMONS_ENV_KWARGS``;
  :func:`parse_preset_spec` reads a human preset string; donors are staged
  into the base scene and the result is cached on disk.
- :class:`RawSceneEnv`, a minimal env over a composed scene, and
  :func:`render_raw_env_rgb` to render one.
- Binding task words to scene bodies at boot:
  :func:`bind_placeable_aliases`, :func:`bind_placeable_surface`,
  :func:`resolve_fixture_bodies`. A ``scene_props`` word that names no body
  raises :class:`UnboundSceneWordError`, or :class:`MisfiledDonorError`
  when it is a manifest donor.
- The work-surface catalog shown to a human:
  :func:`enumerate_work_surfaces`, :func:`describe_work_surfaces`,
  :func:`resolve_work_surface_token`.
- Reading a booted scene back: :func:`extract_scene_xml`,
  :func:`reset_joint_qpos`, and :func:`scene_export_state`, the scene
  without its robot, for native replay.
- Robot placement, re-exported from ``robot_attach`` for existing importers.
"""
from __future__ import annotations

from robocommons.core.env import cache_dir

from contextlib import suppress
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from typing import Iterable, Tuple


# ── Building a scene from asset MJCF ─────────────────────────────────────────


# Ground plane plus a key light (an unlit scaffold renders black), aimed into
# the auto-frame camera's hemisphere (azimuth 135, elevation -35).
_DEFAULT_SCAFFOLD = (
    '<geom name="ground" type="plane" size="5 5 0.1"/>'
    '<light name="scaffold_key" directional="true" pos="0 0 4" '
    'dir="0.3 0.3 -1" diffuse="0.9 0.9 0.9"/>')


def assemble_scene(attachments: Iterable[Tuple[str, object, Tuple[float, float, float]]],
                   *, scaffold: str = _DEFAULT_SCAFFOLD,
                   gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)):
    """Build ``(model, data, ids)`` from asset MJCFs with MuJoCo's ``<attach>``.

    ``attachments`` is ``(name, mjcf_str_or_bytes, (x, y, z))`` per asset.
    ``ids`` maps each attachment name to its root body id (the root is
    renamed ``{name}_{root}``) and each named ``<body>`` in ``scaffold`` to
    its id. A body moves only if its MJCF has a ``<freejoint/>``; none is
    added here. Raises KeyError if an expected body is missing after
    attach."""
    import mujoco
    files: dict = {}
    decls: list = []
    frames: list = []
    roots: dict = {}
    for name, mjcf, (px, py, pz) in attachments:
        src = mjcf.decode() if isinstance(mjcf, (bytes, bytearray)) else str(mjcf)
        files[f"{name}.xml"] = src.encode()
        decls.append(f'<model name="{name}" file="{name}.xml"/>')
        frames.append(f'<frame pos="{px} {py} {pz}">'
                      f'<attach model="{name}" prefix="{name}_"/></frame>')
        roots[name] = f"{name}_{_root_body_name(src)}"
    gx, gy, gz = gravity
    parent = (f'<mujoco><option gravity="{gx} {gy} {gz}"/>'
              f'<asset>{"".join(decls)}</asset>'
              f'<worldbody>{scaffold}{"".join(frames)}</worldbody></mujoco>')
    m = mujoco.MjModel.from_xml_string(parent, assets=files)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)

    def _bid(nm):
        b = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, nm))
        if b < 0:  # a silent -1 would become a wrong-body read later
            raise KeyError(f"assemble_scene: no body named {nm!r} after attach")
        return b
    ids = {name: _bid(full) for name, full in roots.items()}
    for b in ET.fromstring(f"<worldbody>{scaffold}</worldbody>").iter("body"):
        if b.get("name"):
            ids[b.get("name")] = _bid(b.get("name"))
    return m, d, ids


def _compose_scene_mjcf_et(
    attachments: Iterable[Tuple[str, object, Tuple[float, float, float]]],
    *,
    scaffold: str = _DEFAULT_SCAFFOLD,
    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
    base_xml: str = "",
    base_assets: dict | None = None,
) -> str:
    """ElementTree fallback for ``compose_scene_mjcf`` on MuJoCo < 3.2 (no ``MjSpec``)."""
    import os as _os
    import mujoco

    if base_xml:
        b = str(base_xml)
        if len(b) < 4096 and "<" not in b and _os.path.exists(b):
            parent_str = load_asset_mjcf(b, ensure_freejoint=False)
        else:
            parent_str = b
    else:
        gx, gy, gz = gravity
        parent_str = (
            f'<mujoco><option gravity="{gx} {gy} {gz}"/>'
            f'<worldbody>{scaffold}</worldbody></mujoco>'
        )
    parent_root = ET.fromstring(parent_str)
    parent_wb = parent_root.find("worldbody")
    if parent_wb is None:
        parent_wb = ET.SubElement(parent_root, "worldbody")
    parent_asset = parent_root.find("asset")
    if parent_asset is None:
        parent_asset = ET.Element("asset")
        wb_idx = list(parent_root).index(parent_wb)
        parent_root.insert(wb_idx, parent_asset)

    for name, mjcf, (px, py, pz) in attachments:
        src = mjcf.decode() if isinstance(mjcf, (bytes, bytearray)) else str(mjcf)
        root_nm = _root_body_name(src)
        prefix = f"{name}__"
        child_root = ET.fromstring(src)

        class_map: dict[str, str] = {}
        for d in child_root.iter("default"):
            cls_nm = d.get("class")
            if cls_nm:
                new_cls = f"{prefix}{cls_nm}"
                class_map[cls_nm] = new_cls
                d.set("class", new_cls)
        if class_map:
            for el in child_root.iter():
                for attr in ("class", "childclass"):
                    val = el.get(attr)
                    if val in class_map:
                        el.set(attr, class_map[val])

        asset_map: dict[str, str] = {}
        child_asset = child_root.find("asset")
        if child_asset is not None:
            for el in list(child_asset):
                nm = el.get("name")
                if not nm and el.get("file"):
                    nm = _os.path.splitext(_os.path.basename(el.get("file") or ""))[0]
                if nm:
                    new_nm = f"{prefix}{nm}"
                    asset_map[nm] = new_nm
                    el.set("name", new_nm)
                parent_asset.append(el)
        if asset_map:
            for el in child_root.iter():
                for attr in ("mesh", "texture", "material", "hfield", "skin"):
                    val = el.get(attr)
                    if val in asset_map:
                        el.set(attr, asset_map[val])

        wb_idx = list(parent_root).index(parent_wb)
        for d in list(child_root.findall("default")):
            parent_root.insert(wb_idx, d)
            wb_idx += 1

        child_wb = child_root.find("worldbody")
        body = child_wb.find("body") if child_wb is not None else None
        if body is None:
            continue
        for el in body.iter():
            if el is body:
                continue
            el_nm = el.get("name")
            if el_nm:
                el.set("name", f"{prefix}{el_nm}")
        body.set("name", str(name))
        body.set("pos", f"{px} {py} {pz}")
        parent_wb.append(body)

        old_root = f"{prefix}{root_nm}"
        for sec_tag in ("contact", "equality", "tendon", "actuator", "sensor"):
            child_sec = child_root.find(sec_tag)
            if child_sec is None:
                continue
            parent_sec = parent_root.find(sec_tag)
            if parent_sec is None:
                parent_sec = ET.SubElement(parent_root, sec_tag)
            for item in list(child_sec):
                item_nm = item.get("name")
                if item_nm:
                    item.set("name", f"{prefix}{item_nm}")
                for attr in ("body1", "body2", "bodyname1", "bodyname2", "name1", "name2",
                             "objname", "refname", "target", "targetbody", "joint", "joint1", "joint2", "site"):
                    val = item.get(attr)
                    if val:
                        if val in (root_nm, old_root):
                            item.set(attr, str(name))
                        else:
                            item.set(attr, f"{prefix}{val}")
                parent_sec.append(item)

    out_xml = ET.tostring(parent_root, encoding="unicode")
    if base_assets:
        mujoco.MjModel.from_xml_string(out_xml, dict(base_assets))
    else:
        mujoco.MjModel.from_xml_string(out_xml)
    return out_xml


def compose_scene_mjcf(attachments: Iterable[Tuple[str, object, Tuple[float, float, float]]],
                       *, scaffold: str = _DEFAULT_SCAFFOLD,
                       gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81),
                       base_xml: str = "",
                       base_assets: dict | None = None) -> str:
    """Compose attach-ready asset MJCFs into one flat scene XML string.

    ``attachments`` is ``(name, mjcf, (x, y, z))`` per asset. For frameworks
    that boot from a scene document; :func:`assemble_scene` returns a
    ``(model, data)`` pair instead. Each root body is renamed to its
    attachment name, so the names a domain config declares are the body names
    in the booted model. Children must be self-resolving (see
    :func:`load_asset_mjcf`). The scene is compiled here so an unresolved
    mesh fails now, naming the file, rather than inside the framework's boot.

    ``base_xml`` (an XML string or path) composes into an existing full scene,
    such as a robosuite kitchen's ``env.model.get_xml()``, instead of the
    scaffold; ``scaffold`` and ``gravity`` are then ignored. Frameworks that
    compile from in-memory assets pass them as ``base_assets``
    ({name: bytes}); a caller recompiling the returned XML must supply the
    same dict."""
    import mujoco
    if not hasattr(mujoco, "MjSpec"):
        return _compose_scene_mjcf_et(
            attachments,
            scaffold=scaffold,
            gravity=gravity,
            base_xml=base_xml,
            base_assets=base_assets,
        )
    if base_xml:
        import os as _os
        b = str(base_xml)
        # A path: absolutize its asset refs so the returned XML loads from any
        # CWD (to_xml() would keep them relative to the original scene dir).
        if len(b) < 4096 and "<" not in b and _os.path.exists(b):
            parent = mujoco.MjSpec.from_string(
                load_asset_mjcf(b, ensure_freejoint=False))
        else:
            parent = mujoco.MjSpec.from_string(b,
                                               assets=dict(base_assets or {}))
    else:
        gx, gy, gz = gravity
        parent = mujoco.MjSpec.from_string(
            f'<mujoco><option gravity="{gx} {gy} {gz}"/>'
            f'<worldbody>{scaffold}</worldbody></mujoco>')
    for name, mjcf, (px, py, pz) in attachments:
        src = mjcf.decode() if isinstance(mjcf, (bytes, bytearray)) else str(mjcf)
        root = _root_body_name(src)  # same named-root contract as assemble_scene
        child = mujoco.MjSpec.from_string(src)
        frame = parent.worldbody.add_frame(pos=[px, py, pz])
        attached = frame.attach_body(child.worldbody.first_body(), f"{name}__", "")
        attached.name = name
        # The root rename does not update references to it (e.g. a child's
        # <contact><exclude>), so rewrite exact matches of the prefixed name.
        old = f"{name}__{root}"
        for coll in ("excludes", "equalities", "sensors", "actuators",
                     "cameras", "lights"):
            for item in getattr(parent, coll, ()):
                for attr in ("bodyname1", "bodyname2", "name1", "name2",
                             "objname", "refname", "target", "targetbody"):
                    with suppress(Exception):  # collection item without that ref attr
                        if getattr(item, attr, None) == old:
                            setattr(item, attr, name)
    parent.compile()
    return parent.to_xml()


def load_asset_mjcf(xml_path, *, ensure_freejoint: bool = True) -> str:
    """Read an asset MJCF file and return it as a string that attaches from anywhere.

    Relative mesh, texture, hfield and skin ``file`` paths are made absolute
    against the file's ``<compiler meshdir/texturedir>``, so the string
    compiles from any directory. Named top-level ``<default>`` classes are
    wrapped, ungrouped sites go to group 5 so default views hide them, and an
    unnamed root body is named after the model. With ``ensure_freejoint``,
    the root body gets a ``<freejoint/>`` when it has no free joint (RoboEval
    prop XMLs leave the joint to the framework); assets that have one, such
    as MolmoSpaces THOR prefabs, keep it."""
    import os
    path = os.path.abspath(str(xml_path))
    root = ET.parse(path).getroot()
    base = os.path.dirname(path)
    comp = root.find("compiler")
    meshdir = comp.get("meshdir", "") if comp is not None else ""
    texdir = comp.get("texturedir", "") if comp is not None else ""

    def _rehome(d):
        # A missing absolute dir (another machine's path): re-root it by the
        # longest path suffix that exists under the asset file's ancestors.
        if not d or not os.path.isabs(d) or os.path.isdir(d):
            return d
        parts = [p for p in d.split(os.sep) if p]
        anc = base
        while anc and anc != os.sep:
            for i in range(len(parts)):
                cand = os.path.join(anc, *parts[i:])
                if os.path.isdir(cand):
                    return cand
            anc = os.path.dirname(anc)
        return d

    meshdir, texdir = _rehome(meshdir), _rehome(texdir)
    for tag, sub in (("mesh", meshdir), ("hfield", meshdir), ("skin", meshdir),
                     ("texture", texdir)):
        for el in root.iter(tag):
            f = el.get("file")
            if f and not os.path.isabs(f):
                el.set("file", os.path.join(base, sub, f))
    if comp is not None:
        comp.attrib.pop("meshdir", None)
        comp.attrib.pop("texturedir", None)
    # MuJoCo rejects a named top-level <default>; wrapping it in an unnamed one
    # is equivalent because geoms reference the class explicitly.
    for d in list(root.findall("default")):
        if d.get("class"):
            idx = list(root).index(d)
            root.remove(d)
            wrap = ET.Element("default")
            wrap.append(d)
            root.insert(idx, wrap)
    # Sites are diagnostics: hide ungrouped ones from default views.
    for site in root.iter("site"):
        if site.get("group") is None:
            site.set("group", "5")
    wb = root.find("worldbody")
    body = wb.find("body") if wb is not None else None
    if body is not None and not body.get("name"):
        # attach needs a named root; scanned assets (e.g. YCB) ship an unnamed one.
        stem = (root.get("model") or os.path.basename(base)
                or os.path.splitext(os.path.basename(path))[0])
        body.set("name", stem.replace("/", "_"))
    if (body is not None and not body.findall("geom")
            and len(body.findall("body")) == 1):
        inner = body.find("body")
        if inner is not None and inner.get("name") == "object" and inner.get("pos"):
            inner.attrib.pop("pos", None)
    if ensure_freejoint:
        if (body is not None and body.find("freejoint") is None
                and not any(j.get("type") == "free"
                            for j in body.findall("joint"))):
            body.insert(0, ET.Element("freejoint"))
    return ET.tostring(root, encoding="unicode")


def _root_body_name(mjcf: str) -> str:
    """Name of the child MJCF's root ``<body>``; attach renames it to ``{prefix}{name}``.

    Raises ValueError when the root body is unnamed."""
    wb = ET.fromstring(mjcf).find("worldbody")
    body = wb.find("body") if wb is not None else None
    name = body.get("name") if body is not None else None
    if not name:
        raise ValueError(
            "assemble_scene: child MJCF has no NAMED root <body> under <worldbody> "
            "— <attach> needs a named root to resolve a body id")
    return name


def extract_body_mjcf(scene_xml, body_name, *, base_assets=None) -> str:
    """Extract one free body's subtree from a scene document as a standalone donor MJCF.

    ``MjSpec.attach_body`` copies the subtree along with the meshes,
    materials and textures it references. The donor's root body is named
    ``body_name``, and the donor is compiled and round-trip checked before
    it is returned. Raises ``ValueError`` naming the body when it is absent
    or its root has no free joint (fixtures and robot links cannot be
    cloned)."""
    import mujoco
    doc = _strip_keyframes(_scene_doc(scene_xml))
    assets = dict(base_assets or {})
    model = mujoco.MjModel.from_xml_string(doc, assets)
    nm = str(body_name)
    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, nm)
    if bid < 0:
        near = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                for i in range(model.nbody)]
        near = [b for b in near if b and nm.lower() in b.lower()][:6]
        raise ValueError(
            f"extract_body_mjcf: no body named {nm!r} in the scene "
            f"(near-matches: {near})")
    adr, num = int(model.body_jntadr[bid]), int(model.body_jntnum[bid])
    if not any(model.jnt_type[adr + j] == mujoco.mjtJoint.mjJNT_FREE
               for j in range(num)):
        raise ValueError(
            f"extract_body_mjcf: body {nm!r} is not a free body (no free "
            f"joint on its root) — fixtures/robot links are not clonable")
    src = mujoco.MjSpec.from_string(doc, assets=assets)
    donor = mujoco.MjSpec.from_string("<mujoco/>", assets=assets)
    attached = donor.worldbody.add_frame().attach_body(src.body(nm), "", "")
    attached.name = nm
    donor.compile()  # fail here if the asset copy is incomplete
    out = _strip_keyframes(donor.to_xml())
    # to_xml() emits the child's main default as a nested classless <default>,
    # which fails to re-parse; hoisting its children one level is equivalent.
    root = ET.fromstring(out)
    for d in root.findall("default"):
        hoisted = True
        while hoisted:
            hoisted = False
            for sub in list(d):
                if sub.tag == "default" and not sub.attrib.get("class"):
                    idx = list(d).index(sub)
                    d.remove(sub)
                    for k, child in enumerate(list(sub)):
                        d.insert(idx + k, child)
                    hoisted = True
    out = ET.tostring(root, encoding="unicode")
    mujoco.MjModel.from_xml_string(out, assets)  # raises if the output does not reload
    return out


def clone_native_subtree(scene_xml, body_name, new_names, *,
                         base_assets=None) -> str:
    """Recompose ``scene_xml`` with one renamed copy of free body ``body_name`` per new name.

    For a task that needs N of a prop the native scene has one of. Copies
    are staged in a row just past the scene's max x, spaced by the donor's
    measured extent and shifted by its in-scene offset (an extracted donor
    keeps its pose). Placing them on surfaces is left to the task."""
    import numpy as np
    base = _strip_keyframes(_scene_doc(scene_xml))
    donor = extract_body_mjcf(base, body_name, base_assets=base_assets)
    bb = _compiled_aabb(base, assets=base_assets)
    if bb is None:  # degenerate base (plane-only): stage from the origin
        bb = (np.zeros(3), np.zeros(3))
    db = _compiled_aabb(donor, assets=base_assets)
    if db is None:
        raise ValueError(f"clone_native_subtree: donor {body_name!r} has no "
                         f"measurable geoms")
    half = 0.5 * (np.asarray(db[1], float) - np.asarray(db[0], float))
    center = 0.5 * (np.asarray(db[1], float) + np.asarray(db[0], float))
    margin = max(0.05, float(half[:2].max()))
    x_cursor = float(bb[1][0])
    stage_y = 0.5 * (float(bb[0][1]) + float(bb[1][1]))
    attachments = []
    for nn in new_names:
        cx = x_cursor + margin + float(half[0])
        attachments.append((str(nn), donor,
                            (cx - float(center[0]),
                             stage_y - float(center[1]),
                             margin - float(db[0][2]))))
        x_cursor = cx + float(half[0])
    return compose_scene_mjcf(attachments, base_xml=base,
                              base_assets=base_assets)


def _scene_doc(xml) -> str:
    """Scene XML string; a path is read with its asset refs absolutized."""
    import os
    b = str(xml)
    if len(b) < 4096 and "<" not in b and os.path.exists(b):
        return load_asset_mjcf(b, ensure_freejoint=False)
    return b


def _strip_keyframes(xml: str) -> str:
    """Drop every ``<keyframe>``: adding or deleting bodies changes nq, so they would not fit.

    Drops rather than pads; pad to the new qpos layout if a framework
    reset ever needs its home keyframe on a composed scene."""
    if "<keyframe" not in xml and "nkey" not in xml:
        return xml
    root = ET.fromstring(xml)
    for kf in list(root.findall("keyframe")):
        root.remove(kf)
    # A <size nkey="N"/> hint would re-allocate the keyframes at compile.
    for sz in list(root.findall("size")):
        sz.attrib.pop("nkey", None)
        if not sz.attrib and len(sz) == 0:
            root.remove(sz)
    return ET.tostring(root, encoding="unicode")


def _compiled_aabb(xml, *, assets=None):
    """World AABB ``(lo, hi)`` of an MJCF string or path, planes excluded.

    ``assets`` is an in-memory VFS ({name: bytes}). Returns None when no geom is bounded."""
    import os

    import mujoco

    from robocommons.core.control import geoms_world_aabb
    b = str(xml)
    if len(b) < 4096 and "<" not in b and os.path.exists(b):
        model = mujoco.MjModel.from_xml_path(b)
    else:
        model = mujoco.MjModel.from_xml_string(b, dict(assets or {}))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    gids = [g for g in range(model.ngeom)
            if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_PLANE]
    return geoms_world_aabb(model, data, gids)


def apply_scene_physics(target):
    """OR the active descriptor's ``scene_disableflags`` into an MjSpec
    (``.option``) or MjModel (``.opt``). Applied where composed scenes are
    built, re-committed or exported, so every copy of the scene agrees."""
    try:
        from robocommons.core.framework import active_framework
        flags = int(getattr(active_framework(), "scene_disableflags", 0) or 0)
    except Exception:
        return target
    if flags:
        opt = target.option if hasattr(target, "option") else target.opt
        opt.disableflags |= flags
    return target


def unportable_asset_refs(spec) -> list:
    """Relative asset files that do not resolve against ``spec``'s own dirs.

    An attached donor keeps its files relative to ITS MJCF directory; the live
    spec compiles, but ``to_xml()`` drops that directory, so every reload
    fails to open them. ``file`` only; texture cube-face files unchecked.
    """
    import os
    base = spec.modelfiledir or ""
    assets = spec.assets or {}
    out = []
    for kind, subdir in (("meshes", spec.meshdir), ("hfields", spec.meshdir),
                         ("skins", spec.meshdir), ("textures", spec.texturedir)):
        for el in getattr(spec, kind, None) or ():
            f = getattr(el, "file", "") or ""
            if f and not os.path.isabs(f) and f not in assets \
                    and not os.path.exists(os.path.join(base, subdir or "", f)):
                out.append(f)
    return out


# ── Boot inputs for composed scenes ──────────────────────────────────────────


def build_preset_env_kwargs(preset, *, robot=None, donor_sources=(),
                            seed=0, fixtures=(), scene_props=(),
                            clone_sources=(), prune_native_clutter=False,
                            aliases=None, donor_rest_quats=None):
    """Build ``ROBOCOMMONS_ENV_KWARGS`` for a preset scene with the task's donors composed in.

    Resolves ``preset`` and ``robot`` through the active framework's
    optional ``scene_for_preset``, composes the donor MJCFs into that scene
    and returns ``{"scene_xml", "aliases"}`` for the descriptor's boot, plus
    ``"donors"``, ``"joint_qpos"``, ``"native_scene_path"``,
    ``"scene_props"`` and ``"removed_objects"`` when they apply. Returns
    None when ``preset`` is empty, the framework has no ``scene_for_preset``
    (as with RoboEval, which boots presets from YAML), or the scene has no
    XML. Results are cached on disk for 2 h; ``ROBOCOMMONS_SCENE_CACHE=0``
    turns the cache off.

    ``donor_sources`` are ``(name, xml_path)`` pairs or ``{"cls",
    "xml_path"}`` dicts; relative paths resolve against the framework's
    source roots. Donors are staged in a row inside the scene's bounding
    box, just above z = 0, each spaced by its own measured extent. Placing
    them on surfaces is the emitted task's job.

    ``donor_rest_quats`` maps donor names to measured root quaternions
    (wxyz); other donors keep their native orientation.

    ``clone_sources`` are ``(alias, native_word)`` pairs: each word's free
    body in the base scene is extracted and composed back in as a donor
    named ``alias``.

    ``aliases`` are the session's explicit word → body bindings (from the
    manifest's ``properties.body``); they override the framework's.
    ``prune_native_clutter`` deletes free bodies whose names contain no
    alias word and reports them as ``removed_objects``."""
    import inspect

    explicit_aliases = {str(w): str(b) for w, b in dict(aliases or {}).items()}

    from robocommons.core.framework import active_framework

    fw = active_framework()
    gen = getattr(fw, "scene_for_preset", None)
    if not callable(gen) or not preset:
        return None
    # Disk cache: every sandbox process rebuilds this from cold (several large
    # compiles). The 2 h TTL covers drift the key can't see; ROBOCOMMONS_SCENE_CACHE=0 disables it.
    from robocommons.core.env import genv as _genv_sc
    _cache_on = _genv_sc("SCENE_CACHE", "1") != "0"
    _sc_key = None
    if _cache_on:
        _sc_key = _scene_cache_key(
            preset=preset, robot=robot, seed=seed,
            fixtures=tuple(fixtures or ()),
            scene_props=tuple(scene_props or ()),
            clone_sources=tuple(tuple(c) for c in (clone_sources or ())),
            prune_native_clutter=bool(prune_native_clutter),
            aliases=sorted(explicit_aliases.items()),
            donor_sources=donor_sources,
            donor_rest_quats=donor_rest_quats or {},
        )
        if _sc_key is not None:
            _cached = _scene_cache_load(_sc_key)
            if _cached is not None:
                return _cached
    try:
        params = inspect.signature(gen).parameters
        var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD
                     for p in params.values())
    except (TypeError, ValueError):
        params, var_kw = {}, True
    scene = None
    _bp_key = _base_preset_cache_key(fw, preset, robot=robot, seed=seed) if _cache_on else None
    if _bp_key is not None:
        scene = _base_preset_cache_load(_bp_key)
    if scene is None:
        base_kwargs = {k: v for k, v in (("robot", robot), ("seed", seed))
                       if var_kw or k in params}
        raw_scene = gen(preset, **base_kwargs)
        if not isinstance(raw_scene, dict):
            return None
        base_doc = (raw_scene.get("base_xml") or raw_scene.get("scene_xml")
                    or raw_scene.get("scene_xml_path") or "")
        scene = {
            "base_xml": base_doc,
            "aliases": dict(raw_scene.get("aliases") or {}),
            "joint_qpos": dict(raw_scene.get("joint_qpos") or {}),
        }
        if raw_scene.get("scene_xml_path"):
            scene["scene_xml_path"] = str(raw_scene["scene_xml_path"])
        if _bp_key is not None and base_doc:
            _base_preset_cache_store(_bp_key, scene)
    base = (scene.get("base_xml") or scene.get("scene_xml")
            or scene.get("scene_xml_path") or "")
    aliases = dict(scene.get("aliases") or {})
    if not base:
        return None
    # fixtures: surface words the task fetches (e.g. 'counter'), resolved onto
    # the cached base_xml without re-booting the native preset scene.
    if fixtures and (var_kw or "fixtures" in params):
        _missing_fx = [str(fx) for fx in fixtures
                       if str(fx) not in aliases and str(fx) not in explicit_aliases]
        if _missing_fx:
            _m_fx, _ = _compile_raw_model_cached(base)
            for _fx in _missing_fx:
                try:
                    aliases.update(resolve_fixture_bodies(None, _m_fx, (_fx,)))
                except KeyError:
                    _cands = _scene_bodies_for_word(_m_fx, _fx)
                    if not _cands:
                        _tok = _fx.lower()
                        _cands = [
                            b for b in _scene_bodies_for_word(_m_fx, _fx, near=True)
                            if _tok in b.lower().replace("-", "_").split("_")
                        ]
                    if not _cands:
                        raise
                    _main = next((b for b in _cands
                                  if b.lower().startswith(f"{_fx.lower()}_main")), None)
                    aliases[_fx] = _main or _cands[0]
    # Identity-seed fixture and scene-prop words so the boot's
    # bind_placeable_aliases has something to rebind; some frameworks (molmo
    # ithor) return no aliases at all.
    for fx in (fixtures or ()):
        aliases.setdefault(str(fx), str(fx))
    for pn in (scene_props or ()):
        aliases.setdefault(str(pn), str(pn))
    aliases.update(explicit_aliases)  # the session's exact bodies win
    if clone_sources:
        # Clone each word's native body as a donor named by its alias.
        # Strip keyframes first: cloning changes nq.
        import mujoco
        base = _strip_keyframes(_scene_doc(base))
        _m = mujoco.MjModel.from_xml_string(base)
        extra = []
        for alias, word in clone_sources:
            body = (_match_scene_body(_m, aliases.get(str(word), word))
                    or str(word))
            extra.append((str(alias), extract_body_mjcf(base, body)))
            # Pin the word, or the boot's substring rebind may match the
            # clone ('egg_1') and collapse word and clone into one body.
            aliases[str(word)] = body
        donor_sources = tuple(donor_sources or ()) + tuple(extra)
    # Optional prune: delete free bodies no task word could bind to (the boot
    # binder's case-insensitive substring rule). Removed names are exported as
    # scene_modifications.removed_objects so the eval consumer prunes the same.
    removed_native: list = []
    if prune_native_clutter:
        import mujoco
        # Strip keyframes first: deleting bodies changes nq.
        base = _strip_keyframes(_scene_doc(base))
        _spec = mujoco.MjSpec.from_string(base)
        _keep_words = [str(w).lower() for w in aliases.keys()]
        _keep_names = {str(v) for v in aliases.values()}
        for _b in list(_spec.bodies):
            _nm = str(_b.name or "")
            if not _nm or _nm in _keep_names:
                continue
            if not any(int(_j.type) == int(mujoco.mjtJoint.mjJNT_FREE)
                       for _j in (_b.joints or [])):
                continue  # welded / hinge fixture — never touched
            if any(w and w in _nm.lower() for w in _keep_words):
                continue  # a task word could bind here — the binder decides
            _spec.delete(_b)
            removed_native.append(_nm)
        if removed_native:
            base = _spec.to_xml()
            print(f"[scene_prune] {len(removed_native)} native movable(s) "
                  f"removed (interactables-only scene): "
                  f"{[n[:32] for n in removed_native[:8]]}"
                  f"{'...' if len(removed_native) > 8 else ''}",
                  file=sys.stderr, flush=True)
    # Stage inside the scene: a kitchen's local lights don't reach past its walls.
    out = _stage_donors_onto_base(base, aliases, donor_sources,
                                  stage_inside=True, rest_quats=donor_rest_quats)
    if scene.get("joint_qpos"):
        out["joint_qpos"] = dict(scene["joint_qpos"])
    if scene.get("scene_xml_path"):
        # Retain native map/resource provenance after composing the XML.
        out["native_scene_path"] = str(scene["scene_xml_path"])
    if scene_props:
        out["scene_props"] = tuple(str(p) for p in scene_props)
    if removed_native:
        out["removed_objects"] = tuple(removed_native)
    if _sc_key is not None:
        _scene_cache_store(_sc_key, out)
    return out


def build_scaffold_env_kwargs(surface_name, *, workspace=None, donor_sources=(),
                              seed=0, table_top_z=0.4, donor_rest_quats=None):
    """Build the ``ROBOCOMMONS_ENV_KWARGS`` dict for a framework with no scene of its own.

    For an empty env that boots from a ``scene_xml``. Synthesizes a base
    scene (ground plane, key light and one box support body named
    ``surface_name`` with its top at ``table_top_z`` m) and composes the
    donors into it as :func:`build_preset_env_kwargs` does, staged just past
    the box's max x. The box covers the manifest ``workspace``
    (``.x_range``/``.y_range`` or a dict with those keys; default x ±0.55 m,
    y ±0.45 m), so every in-workspace placement lands on it. ``seed`` is
    unused; it matches :func:`build_preset_env_kwargs`'s signature."""
    def _range(ws, attr, default):
        v = None
        if ws is not None:
            v = getattr(ws, attr, None)
            if v is None and isinstance(ws, dict):
                v = ws.get(attr)
        if not v or len(v) != 2:
            return default
        return (float(v[0]), float(v[1]))

    xr = _range(workspace, "x_range", (-0.55, 0.55))
    yr = _range(workspace, "y_range", (-0.45, 0.45))
    hx = max(0.05, 0.5 * (xr[1] - xr[0]))
    hy = max(0.05, 0.5 * (yr[1] - yr[0]))
    cx = 0.5 * (xr[0] + xr[1])
    cy = 0.5 * (yr[0] + yr[1])
    th = max(0.02, 0.5 * float(table_top_z))  # box half-height; top at table_top_z
    # Own ground texture, surface material and key light: unlit, it renders black.
    scaffold = (
        '<geom name="ground" type="plane" size="5 5 0.1" material="grid"/>'
        f'<body name="{surface_name}" pos="{cx} {cy} {th}">'
        f'<geom type="box" size="{hx} {hy} {th}" material="surf"/></body>')
    base = (
        '<mujoco><option gravity="0 0 -9.81"/>'
        '<asset>'
        '<texture name="grid" type="2d" builtin="checker" '
        'rgb1="0.2 0.28 0.36" rgb2="0.1 0.14 0.2" width="300" height="300"/>'
        '<material name="grid" texture="grid" texrepeat="8 8" reflectance="0.15"/>'
        '<material name="surf" rgba="0.82 0.71 0.55 1"/>'
        '</asset>'
        '<worldbody>'
        '<light name="scaffold_key" directional="true" pos="0 0 4" '
        'dir="0.3 0.3 -1" diffuse="0.9 0.9 0.9"/>'
        f'{scaffold}</worldbody></mujoco>')
    aliases = {str(surface_name): str(surface_name)}
    return _stage_donors_onto_base(base, aliases, donor_sources,
                                  rest_quats=donor_rest_quats)


def parse_preset_spec(preset, params: dict) -> dict:
    """Turn a human preset string such as ``"layout1,style=2"`` into boot kwargs.

    ``params`` maps each scene-selecting parameter found in the framework's
    examples to an example value. Tokens are split on ``,`` or ``-``; each
    is ``key=value`` or ``key<digits>`` (``layout1`` means ``layout=1``). A
    key binds to the one parameter it equals or prefixes (``layout`` →
    ``layout_ids``). The value is coerced to the example's type (bool, int
    or float) and wrapped in a list when the example is a list. Raises
    ValueError for a malformed token or a key matching zero or several
    parameters."""
    import os
    import re
    out: dict = dict(params)
    if not preset or str(preset).strip().lower() == "default":
        return out
    s = str(preset).strip()
    if len(params) == 1 and "=" not in s:
        only_key, only_ex = next(iter(params.items()))
        if isinstance(only_ex, str) and (os.path.exists(s) or s.endswith((".bddl", ".xml"))):
            out[only_key] = s
            return out
    for tok in re.split(r"[,\-]", s):
        tok = tok.strip()
        if not tok:
            continue
        m = re.fullmatch(r"([A-Za-z_]+)\s*=\s*(.+)", tok) or \
            re.fullmatch(r"([A-Za-z_]+?)(\d+)", tok)
        if not m:
            raise ValueError(
                f"preset token {tok!r}: expected 'key=value' or 'key<N>' "
                f"(discovered scene params: {sorted(params)})")
        key, val = m.group(1), m.group(2)
        bound = [p for p in params if p == key or p.startswith(key)]
        if len(bound) != 1:
            raise ValueError(
                f"preset token {tok!r}: key {key!r} matches {bound or 'none'} "
                f"of the discovered scene params {sorted(params)}")
        p = bound[0]
        ex = params[p]
        v: object = val
        probe = ex[0] if isinstance(ex, (list, tuple)) and ex else ex
        if isinstance(probe, bool):
            v = str(val).lower() in ("1", "true", "yes")
        elif isinstance(probe, int):
            v = int(val)
        elif isinstance(probe, float):
            v = float(val)
        out[p] = [v] if isinstance(ex, (list, tuple)) else v
    return out


def _stage_donors_onto_base(base, aliases, donor_sources, *,
                            stage_inside=False, rest_quats=None):
    """Stage donor MJCFs in a measured row just above the ground and compose them into ``base``.

    ``stage_inside`` keeps the row inside the base AABB (preset scenes with
    local lights); otherwise it sits just beyond the AABB's max x. ``rest_quats``
    maps donor names to wxyz root quaternions. Returns the ``ROBOCOMMONS_ENV_KWARGS``
    dict the composed-scene boot consumes."""
    if not donor_sources:
        return {"scene_xml": base, "aliases": aliases}

    import numpy as np

    # Donors arrive as {'cls', 'xml_path'} dicts or (name, xml_path) pairs;
    # unpacking a dict would silently yield its keys.
    donor_sources = tuple(
        ((d.get("cls") or d.get("name"), d.get("xml_path") or d.get("xml"))
         if isinstance(d, dict) else tuple(d))
        for d in donor_sources
    )

    bb = _compiled_aabb(base)
    if bb is None:  # degenerate base (plane-only): stage from the origin
        bb = (np.zeros(3), np.zeros(3))
    lo_x, hi_x = float(bb[0][0]), float(bb[1][0])
    # Inside: start 15% into the AABB and keep the row within it. Outside:
    # start at the AABB's max x.
    x_cursor = (lo_x + 0.15 * (hi_x - lo_x)) if stage_inside else hi_x
    stage_y = 0.5 * (float(bb[0][1]) + float(bb[1][1]))
    attachments = []
    for name, xml_path in donor_sources:
        p = str(xml_path)
        is_mjcf = "<" in p  # an extracted MJCF string (native clone), not a path
        if is_mjcf:
            donor_xml = p
        else:
            donor_xml = load_asset_mjcf(_resolve_donor_path(p))
        if str(name) in (rest_quats or {}):
            donor_xml = _with_root_quat(donor_xml, rest_quats[str(name)])
        db = _compiled_aabb(donor_xml)
        if db is None:
            raise ValueError(
                f"_stage_donors_onto_base: donor {name!r} "
                f"({'inline mjcf' if is_mjcf else xml_path}) has no "
                f"measurable geoms")
        half = 0.5 * (np.asarray(db[1], float) - np.asarray(db[0], float))
        # An extracted donor keeps its in-scene pose, so re-center its AABB on
        # the slot; a file asset already sits at its origin.
        off = (0.5 * (np.asarray(db[0], float) + np.asarray(db[1], float))
               if is_mjcf else np.zeros(3))
        # Clear neighbours and the scene edge by the largest horizontal half-extent.
        margin = max(0.05, float(half[:2].max()))
        px = x_cursor + margin + float(half[0])
        if stage_inside:  # keep the donor's right edge inside the lit AABB
            px = min(px, hi_x - float(half[0]))
        # bottom seated a small drop above the ground plane
        pz = margin - float(db[0][2])
        attachments.append((str(name), donor_xml,
                            (px - float(off[0]), stage_y - float(off[1]), pz)))
        x_cursor = px + float(half[0])
    composed = compose_scene_mjcf(attachments, base_xml=base)
    # Donors become identity aliases too: the feasibility gate enumerates
    # placement subjects from the alias map.
    for n, _ in donor_sources:
        aliases.setdefault(str(n), str(n))
    return {"scene_xml": composed, "aliases": aliases,
            "donors": [str(n) for n, _ in donor_sources]}


def _with_root_quat(mjcf: str, quat) -> str:
    """Apply a measured wxyz rest pose without changing the native geometry."""
    import math
    values = tuple(float(v) for v in quat)
    if len(values) != 4 or not all(math.isfinite(v) for v in values) or math.hypot(*values) < 1e-12:
        raise ValueError("donor rest quaternion requires four finite, nonzero-norm wxyz values")
    root = ET.fromstring(mjcf)
    body = root.find("worldbody/body")
    if body is None:
        raise ValueError("donor rest quaternion requires a root body")
    # MJCF permits only one orientation representation on an element.
    for attr in ("axisangle", "euler", "xyaxes", "zaxis"):
        body.attrib.pop(attr, None)
    norm = math.hypot(*values)
    body.set("quat", " ".join(str(v / norm) for v in values))
    return ET.tostring(root, encoding="unicode")


def _resolve_donor_path(xml_path):
    """Absolute path of a donor MJCF.

    A relative path is looked up under the framework source roots (the
    package it names first) and the framework's asset library; when none has
    the file, the first root is used."""
    from pathlib import Path

    from robocommons import _detect_pkg_root
    from robocommons.core.sandbox import framework_source_roots

    import os
    path = Path(os.path.expandvars(os.path.expanduser(str(xml_path))))
    if path.is_absolute():
        return path
    # The active descriptor's root precedes generator-local resources. A
    # package-prefixed donor may belong to another installed native framework.
    roots = list(reversed(framework_source_roots()))
    owner = _detect_pkg_root(path.parts[0]) if path.parts else None
    if owner is not None:
        roots.insert(0, owner)
    # The framework's native asset library (MolmoSpaces ASSETS_DIR holds the
    # manifest's objects/thor|objaverse/... donors) is a donor root too.
    try:
        from robocommons.core.framework import active_framework
        asset_root = getattr(active_framework(), "asset_root", lambda: None)()
    except Exception:
        asset_root = None
    if asset_root:
        roots.append(Path(asset_root))
    for root in list(roots):
        for anc in root.parents:
            if anc not in roots and (anc / path).is_file():
                roots.append(anc)
    return next((root / path for root in roots if (root / path).is_file()),
                roots[0] / path)


def _scene_cache_key(**inputs):
    """Hash of the args, the active framework and each donor file's bytes.

    Returns None (no caching) when a donor file is unreadable."""
    import hashlib
    import json
    from robocommons.core.framework import framework_name

    donors = []
    for d in (inputs.pop("donor_sources", ()) or ()):
        name, p = ((d.get("cls") or d.get("name"),
                    d.get("xml_path") or d.get("xml"))
                   if isinstance(d, dict) else tuple(d))
        p = str(p)
        if "<" in p:  # inline MJCF string (native clone donor)
            donors.append((str(name), hashlib.sha256(
                p.encode("utf-8")).hexdigest()))
            continue
        try:
            donors.append((str(name), hashlib.sha256(
                _resolve_donor_path(p).read_bytes()).hexdigest()))
        except OSError:
            return None
    blob = json.dumps({"format": 3, "framework": framework_name(),
                       "fw_content": _framework_content_token(),
                       "donors": donors,
                       **inputs}, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:32]


_FW_CONTENT_TOKEN_CACHE: dict[str, str | None] = {}
_BASE_PRESET_MEM_CACHE: dict[str, dict] = {}
_RAW_MODEL_CACHE: dict[str, tuple] = {}
_RAW_MODEL_CACHE_MAX = 8


def _framework_content_token():
    """Git HEAD of the active framework's package repo, or None if dirty or unresolvable.

    With None the scene cache relies on its TTL alone."""
    import os
    env_tok = os.environ.get("ROBOCOMMONS_FW_CONTENT_TOKEN")
    if env_tok:
        return env_tok
    try:
        import importlib.util
        import subprocess
        from pathlib import Path as _P

        from robocommons.core.framework import active_framework
        fn = getattr(active_framework(), "project_namespaces", None)
        ns = next(iter(fn() or ()), None) if callable(fn) else None
        if not ns:
            return None
        spec = importlib.util.find_spec(str(ns))
        origin = getattr(spec, "origin", None) or next(
            iter(getattr(spec, "submodule_search_locations", None) or ()),
            None) if spec else None
        if not origin:
            return None
        _dir = str(_P(origin).parent.resolve())
        if _dir in _FW_CONTENT_TOKEN_CACHE:
            return _FW_CONTENT_TOKEN_CACHE[_dir]
        head = subprocess.run(
            ["git", "-C", _dir, "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5)
        if head.returncode != 0:
            _FW_CONTENT_TOKEN_CACHE[_dir] = None
            return None
        # Untracked files count as dirty: a new asset changes output without moving HEAD.
        dirty = subprocess.run(
            ["git", "-C", _dir, "status", "--porcelain"],
            capture_output=True, text=True, timeout=10)
        if dirty.returncode != 0 or dirty.stdout.strip():
            _FW_CONTENT_TOKEN_CACHE[_dir] = None
            return None
        tok = head.stdout.strip() or None
        _FW_CONTENT_TOKEN_CACHE[_dir] = tok
        if tok:
            os.environ.setdefault("ROBOCOMMONS_FW_CONTENT_TOKEN", tok)
        return tok
    except Exception:
        return None


def _base_preset_cache_key(fw, preset, *, robot=None, seed=0):
    import hashlib
    import json
    if not preset or str(preset).strip().lower() == "user":
        return None
    fw_name = str(getattr(fw, "name", "") or "")
    blob = json.dumps({
        "format": 1,
        "framework": fw_name,
        "preset": str(preset),
        "robot": robot,
        "seed": int(seed),
        "fw_content": _framework_content_token(),
    }, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _base_preset_cache_path(key: str):
    d = cache_dir() / "base_preset"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def _base_preset_cache_load(key: str, *, max_age_s: float = 7200.0):
    import copy
    import json
    import time
    mem = _BASE_PRESET_MEM_CACHE.get(key)
    if mem is not None and (time.time() - float(mem.get("ts", 0))) <= max_age_s:
        return copy.deepcopy(mem["out"])
    try:
        p = _base_preset_cache_path(key)
        if not p.exists():
            return None
        rec = json.loads(p.read_text())
        age = time.time() - float(rec.get("ts", 0))
        if age > max_age_s:
            return None
        out = rec["out"]
        _BASE_PRESET_MEM_CACHE[key] = {"ts": float(rec.get("ts", 0)), "out": out}
        print(f"[base_preset_cache] hit key={key[:16]} age_s={age:.0f} "
              f"xml_chars={len(out.get('base_xml') or '')}",
              file=sys.stderr, flush=True)
        return copy.deepcopy(out)
    except Exception:
        return None


def _base_preset_cache_store(key: str, out: dict) -> None:
    import copy
    import json
    import time
    now = time.time()
    _BASE_PRESET_MEM_CACHE[key] = {"ts": now, "out": copy.deepcopy(out)}
    with suppress(Exception):
        _base_preset_cache_path(key).write_text(
            json.dumps({"ts": now, "out": out}, default=str))


def _compile_raw_model_cached(doc: str):
    """Return ``(proto_model, scene_dir)`` from the bounded in-process prototype cache."""
    import hashlib
    import os
    import mujoco

    doc = str(doc)
    is_path = len(doc) < 4096 and "<" not in doc and os.path.exists(doc)
    if is_path:
        abs_path = os.path.abspath(doc)
        scene_dir = os.path.dirname(abs_path)
        doc_bytes = abs_path.encode("utf-8") + b"\0" + Path(abs_path).read_bytes()
    else:
        abs_path = None
        scene_dir = None
        doc_bytes = doc.encode("utf-8")
    digest = hashlib.sha256(doc_bytes).hexdigest()
    hit = _RAW_MODEL_CACHE.get(digest)
    if hit is not None:
        # Refresh insertion order for LRU-like eviction.
        _RAW_MODEL_CACHE[digest] = _RAW_MODEL_CACHE.pop(digest)
        return hit
    proto = (mujoco.MjModel.from_xml_path(abs_path)
             if is_path else mujoco.MjModel.from_xml_string(doc))
    if len(_RAW_MODEL_CACHE) >= _RAW_MODEL_CACHE_MAX:
        _RAW_MODEL_CACHE.pop(next(iter(_RAW_MODEL_CACHE)))
    entry = (proto, scene_dir)
    _RAW_MODEL_CACHE[digest] = entry
    return entry


def _scene_cache_path(key):
    d = cache_dir() / "scene_xml"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{key}.json"


def _scene_cache_load(key, *, max_age_s=7200.0):
    import json
    import time
    try:
        p = _scene_cache_path(key)
        if not p.exists():
            return None
        rec = json.loads(p.read_text())
        age = time.time() - float(rec.get("ts", 0))
        if age > max_age_s:
            return None
        out = rec["out"]
        # restore the tuple-shaped fields JSON flattened
        for k in ("scene_props", "removed_objects"):
            if k in out:
                out[k] = tuple(out[k])
        print(f"[scene_cache] hit key={key} age_s={age:.0f} "
              f"xml_chars={len(out.get('scene_xml') or '')}",
              file=sys.stderr, flush=True)
        return out
    except Exception:
        return None


def _scene_cache_store(key, out) -> None:
    import json
    import time
    with suppress(Exception):  # a failed write only costs a rebuild
        _scene_cache_path(key).write_text(
            json.dumps({"ts": time.time(), "out": out}, default=str))


# ── RawSceneEnv and rendering ────────────────────────────────────────────────


class RawSceneEnv:
    """Minimal env over a composed scene document.

    Exposes ``mj_model``, ``current_data``, ``object_manager`` and
    ``donors``, the attribute names the measured placement path reads
    without descriptor code. Built from exactly one of ``scene_xml`` (an XML string
    or path) or ``scene_spec`` (a ``mujoco.MjSpec``, copied).
    ``joint_qpos`` ({joint name: qpos}) is reapplied on every
    :meth:`reset`."""

    # Emitted code checks this attr (not an env type): reset() here does not
    # return gym's (obs, info).
    _robocommons_raw_scene = True

    def __init__(self, scene_xml: str | None = None, *, scene_spec=None,
                 aliases: dict | None = None, donors: tuple = (),
                 joint_qpos: dict | None = None):
        import os

        import mujoco
        if (scene_xml is None) == (scene_spec is None):
            raise ValueError("Supply exactly one of scene_xml or scene_spec")
        if scene_spec is not None and not isinstance(scene_spec, mujoco.MjSpec):
            raise TypeError("scene_spec must be a native mujoco.MjSpec")
        doc = str(scene_xml)
        # A native preset boot with nothing composed passes a path, not XML.
        self.scene_dir = None  # source dir of a path-booted scene (mesh hint)
        if scene_spec is not None:
            # XML would lose attached children's resources and defaults; copy
            # so independent boots never share edits.
            self._scene_spec = apply_scene_physics(scene_spec.copy())
            self.mj_model = self._scene_spec.compile()
            self._scene_spec_model = self.mj_model
        else:
            import copy
            proto, self.scene_dir = _compile_raw_model_cached(doc)
            self.mj_model = copy.copy(proto)
        apply_scene_physics(self.mj_model)
        self.current_data = mujoco.MjData(self.mj_model)
        # The native reset's joint state (e.g. a mobile base driven into place),
        # by name: the scene document carries none of it.
        self.joint_qpos = dict(joint_qpos or {})
        self._apply_joint_qpos()
        mujoco.mj_forward(self.mj_model, self.current_data)
        self.object_manager = AliasObjectManager(self.mj_model, aliases)
        # The prop census scopes to the task's donors: native scenes carry
        # dozens of background free bodies too costly to measure at boot.
        self.donors = tuple(donors or ())

    def _apply_joint_qpos(self) -> None:
        import mujoco
        import numpy as np
        for name, values in self.joint_qpos.items():
            jid = mujoco.mj_name2id(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid >= 0:
                adr = int(self.mj_model.jnt_qposadr[jid])
                self.current_data.qpos[adr:adr + len(values)] = values
                if hasattr(self.mj_model, "qpos_spring"):
                    self.mj_model.qpos_spring[adr:adr + len(values)] = values
        for jid in range(int(self.mj_model.njnt)):
            jtype = int(self.mj_model.jnt_type[jid])
            if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                continue
            jname = str(mujoco.mj_id2name(self.mj_model, mujoco.mjtObj.mjOBJ_JOINT, jid) or "")
            is_robot = jname.startswith(("robot", "gripper", "mount", "arm", "mobilebase"))
            is_vert_slide = (
                jtype == int(mujoco.mjtJoint.mjJNT_SLIDE)
                and abs(float(self.mj_model.jnt_axis[jid, 2])) > 0.1
            )
            if is_robot or is_vert_slide:
                adr = int(self.mj_model.jnt_qposadr[jid])
                dadr = int(self.mj_model.jnt_dofadr[jid])
                if hasattr(self.mj_model, "qpos_spring"):
                    self.mj_model.qpos_spring[adr] = float(self.current_data.qpos[adr])
                self.mj_model.jnt_stiffness[jid] = max(
                    float(self.mj_model.jnt_stiffness[jid]), 5000.0
                )
                self.mj_model.dof_damping[dadr] = max(
                    float(self.mj_model.dof_damping[dadr]), 200.0
                )

    def reset(self):
        import mujoco
        mujoco.mj_resetData(self.mj_model, self.current_data)
        self._apply_joint_qpos()
        mujoco.mj_forward(self.mj_model, self.current_data)
        return self

    def step(self, n_steps: int = 1) -> None:
        import mujoco
        for _ in range(int(n_steps)):
            mujoco.mj_step(self.mj_model, self.current_data)


class AliasObjectManager:
    """``get_object_body_id`` over a composed model, with human fixture aliases.

    An alias maps a word to a body ('counter' →
    'counter_main_main_group_main'). An unresolved name raises KeyError
    listing near-matches instead of returning -1, which would silently read
    the wrong body. Used by any descriptor that serves composed scene
    documents."""

    def __init__(self, model, aliases: dict | None = None):
        self._model = model
        self._aliases = dict(aliases or {})

    def rebind(self, alias: str, body_name: str) -> None:
        """Point ``alias`` at another body; the boot's placeability check uses
        this to override a name-based pick."""
        self._aliases[str(alias)] = str(body_name)

    def get_object_body_id(self, name) -> int:
        import mujoco
        n = self._aliases.get(str(name), str(name))
        bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, n)
        if bid < 0:
            frag = str(name).lower()
            near = [
                mujoco.mj_id2name(self._model, mujoco.mjtObj.mjOBJ_BODY, i)
                for i in range(self._model.nbody)]
            near = [b for b in near if b and frag in b.lower()][:6]
            raise KeyError(
                f"no body named {n!r} (for {name!r}) in the composed scene; "
                f"aliases={sorted(self._aliases)}; near-matches={near}")
        return bid


def render_raw_env_rgb(env, *, size: Tuple[int, int] = (1200, 900),
                       azimuth: float = 135.0, elevation: float = -35.0,
                       view=None):
    """RGB image of a raw env, such as a ``RawSceneEnv`` with no framework ``env.render()``.

    Renders through the manifest ``view`` camera, else the framework's own
    exocentric camera when the model has one (robosuite agentview,
    MolmoSpaces DROID exo, RoboEval external). Otherwise frames a free
    camera on the AABB of the movable props (else all props) plus the robot
    base, at 2.5x its diagonal, trying other azimuths, elevations and closer
    distances until the line of sight is clear. With no props, frames the
    whole scene from ``model.stat``. Angles are in degrees."""
    import numpy as np

    from robocommons.core.measured_prop import _raw_data, _raw_model
    from robocommons.core.scene_context import actuated_tree_root

    model = _raw_model(None, env)
    data = _raw_data(None, env)
    cam = _resolve_scene_camera(model, prefer=view)
    if cam is not None:
        return _render_raw_rgb(model, data, camera=cam, size=size)
    lookat = distance = None
    # A bound support fixture can span the room (a native counter group's
    # AABB reaches the ceiling), so frame what the task moves, then the robot.
    aabb = scene_prop_aabb(env, movable_only=True) or scene_prop_aabb(env)
    base = actuated_tree_root(model)
    if aabb is not None and base is not None:
        aabb = (np.minimum(aabb[0], data.xpos[base]), np.maximum(aabb[1], data.xpos[base]))
    if aabb is not None:
        mn, mx = aabb
        lookat = (mn + mx) / 2.0
        extent = float(np.linalg.norm(mx - mn))
        if extent > 0.0:
            # 2.5x prop-diagonal frames props + their support
            # with margin; tune per-domain if a preset needs a wider shot.
            distance = 2.5 * extent
    if lookat is not None and distance:
        # Indoors the default eye can sit inside a wall: keep the lookat and take
        # the first viewpoint with a clear line of sight (visual geoms count).
        def _los_clear(az_deg, el_deg, dist):
            try:
                return free_camera_line_of_sight(model, data, lookat=lookat,
                    distance=dist, azimuth=az_deg, elevation=el_deg)
            except Exception:
                return True  # fail-open: keep the candidate

        _found = False
        for _d in (distance, 0.72 * distance, 0.5 * distance):
            for _az in (azimuth, azimuth - 90, azimuth + 90, azimuth + 180,
                        azimuth - 45, azimuth + 45, azimuth + 135,
                        azimuth - 135):
                for _el in (elevation, -55.0):
                    if _los_clear(_az, _el, _d):
                        azimuth, elevation = float(_az), float(_el)
                        distance = float(_d)
                        _found = True
                        break
                if _found:
                    break
            if _found:
                break
        if not _found:
            print("[scene_assembly][render] no clear viewpoint found — "
                  "keeping default oblique frame", file=sys.stderr)
    return _render_raw_rgb(model, data, lookat=lookat, distance=distance,
                           azimuth=azimuth, elevation=elevation, size=size)


def _render_raw_rgb(model, data, *, lookat=None, distance=None,
                    azimuth: float = 135.0, elevation: float = -30.0,
                    camera=None, size: Tuple[int, int] = (960, 720)):
    """RGB array of raw ``(model, data)``.

    ``camera`` (MJCF camera name or id) renders through that camera and ignores
    the free-camera args. Otherwise a free camera looks at ``lookat`` from
    ``distance`` (defaults from ``model.stat``); angles are in degrees."""
    import os

    import mujoco
    import numpy as np
    # The offscreen renderer needs a GL backend; undo an inherited MUJOCO_GL=disable/disabled.
    if os.environ.get("MUJOCO_GL", "").strip().lower() in ("disable", "disabled"):
        os.environ.pop("MUJOCO_GL", None)
    # Grow the offscreen framebuffer when needed so native aspect ratio and
    # snapshot resolution are preserved instead of clamping down to 640x480.
    w, h = int(size[0]), int(size[1])
    with suppress(Exception):
        model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), w)
        model.vis.global_.offheight = max(int(model.vis.global_.offheight), h)
    r = mujoco.Renderer(model, height=h, width=w)
    try:
        # Shadows on, headlight left alone: without it ithor kitchens render mostly black.
        with suppress(Exception):
            r.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 1
        if camera is not None:
            r.update_scene(data, camera=camera)
        else:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = (np.asarray(lookat, float) if lookat is not None
                             else np.asarray(model.stat.center, float))
            cam.distance = float(distance if distance is not None
                                 else 1.6 * float(model.stat.extent))
            cam.azimuth = float(azimuth)
            cam.elevation = float(elevation)
            r.update_scene(data, cam)
        px = r.render()
    finally:
        # MuJoCo 2.3.x releases owned contexts on disposal, but has no close().
        close = getattr(r, "close", None)
        if callable(close):
            close()
    return px


_EXO_CAMERA_HINTS = ("agentview", "external", "exo", "frontview", "overhead",
                     "top", "track", "birdview", "sideview", "cam")


_EGO_CAMERA_HINTS = ("wrist", "hand", "gripper", "eye_in_hand", "ego")


def _model_has_mobile_base(model) -> bool:
    import mujoco
    with suppress(Exception):
        for b in range(int(model.nbody)):
            bnm = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
            if "mobilebase" in bnm:
                return True
        horiz_slides: dict[int, int] = {}
        for j in range(int(model.njnt)):
            jnm = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or "").lower()
            if "mobilebase" in jnm:
                return True
            if int(model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_SLIDE):
                if abs(float(model.jnt_axis[j, 2])) < 0.5:
                    bid = int(model.jnt_bodyid[j])
                    if bid > 0:
                        horiz_slides[bid] = horiz_slides.get(bid, 0) + 1
        if any(cnt >= 2 for cnt in horiz_slides.values()):
            return True
        from robocommons.core.scene_context import actuated_tree_root, planar_base
        root = actuated_tree_root(model)
        if root is not None and planar_base(model, int(root)) != int(root):
            return True
    return False


def _resolve_scene_camera(model, prefer=None):
    """Name of the framework camera to render through, or None for the auto-frame.

    Tries ``prefer`` (exact, then substring), then scores all non-egocentric
    cameras. On mobile-base models, robot-mounted agent/external cameras rank
    above fixed room cameras; stereo ``center`` beats ``left``/``right``; and
    exocentric name hints rank in ``_EXO_CAMERA_HINTS`` order."""
    import mujoco
    ncam = int(getattr(model, "ncam", 0) or 0)
    if ncam <= 0:
        return None
    indexed = [(i, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i))
               for i in range(ncam)]
    indexed = [(i, n) for i, n in indexed if n]
    if not indexed:
        return None
    if prefer:
        p = str(prefer)
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, p) >= 0:
            return p
        hit = next((n for _, n in indexed if p.lower() in n.lower()), None)
        if hit:
            return hit
    non_ego = [(cid, n) for cid, n in indexed
               if not any(eh in n.lower() for eh in _EGO_CAMERA_HINTS)]
    if not non_ego:
        return None
    has_mobile = _model_has_mobile_base(model)
    robot_sub: set[int] = set()
    if has_mobile:
        with suppress(Exception):
            from robocommons.core.control import _subtree_body_ids
            from robocommons.core.scene_context import actuated_tree_root, planar_base
            root = actuated_tree_root(model)
            if root is not None:
                robot_sub.update(_subtree_body_ids(model, int(planar_base(model, int(root)))))
            for b in range(1, int(model.nbody)):
                bnm = str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or "").lower()
                if bnm.startswith(("robot", "mobilebase")):
                    robot_sub.update(_subtree_body_ids(model, b))

    def _score(item: tuple[int, str]):
        cid, name = item
        low = name.lower()
        hint_rank = 0
        for idx, h in enumerate(_EXO_CAMERA_HINTS):
            if h in low:
                hint_rank = len(_EXO_CAMERA_HINTS) - idx
                break
        if "center" in low:
            stereo_rank = 2
        elif "left" in low or "right" in low:
            stereo_rank = 0
        else:
            stereo_rank = 1
        mobile_robot_cam = 0
        if has_mobile:
            bid = int(model.cam_bodyid[cid])
            is_robot_mounted = (
                (bid > 0 and bid in robot_sub)
                or low.startswith(("robot", "mobilebase"))
            )
            if is_robot_mounted and any(
                h in low for h in ("agentview", "external", "exo", "frontview", "overhead", "top")
            ):
                mobile_robot_cam = 1
        return (mobile_robot_cam, hint_rank, stereo_rank, -cid)

    scored = [(_score(it), it[1]) for it in non_ego]
    scored.sort(key=lambda t: t[0], reverse=True)
    return scored[0][1]


def scene_prop_aabb(env, *, movable_only=False):
    """World AABB ``(min_corner, max_corner)`` around the env's raw props, or None if none.

    Props come from ``scene_context.raw_prop_candidates``; ``movable_only``
    skips welded ones, and a prop whose AABB cannot be read is skipped. Used
    for camera framing and robot base placement."""
    import numpy as np

    from robocommons.core.scene_context import raw_prop_candidates
    try:
        boxes = [p._aabb() for _, p in raw_prop_candidates(env)
                 if not movable_only or not p.is_welded]
        boxes = [b for b in boxes if b is not None]
    except Exception:
        boxes = []
    if not boxes:
        return None
    return (np.min([b[0] for b in boxes], axis=0), np.max([b[1] for b in boxes], axis=0))


def free_camera_line_of_sight(model, data, *, lookat, distance, azimuth, elevation):
    """True when a free camera with these settings has a clear ray to ``lookat``.

    Angles in degrees. A hit within ``min(0.05, 0.05 * distance)`` m of the
    target counts as clear. Scene geoms are never hidden to clear a view."""
    import mujoco
    import numpy as np
    az, el = np.radians(azimuth), np.radians(elevation)
    forward = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    eye = np.asarray(lookat, dtype=float) - float(distance) * forward
    hit = mujoco.mj_ray(model, data, eye, forward, None, 1, -1, np.zeros(1, np.int32))
    # A wall just before the target still occludes it. A small endpoint
    # allowance covers the target surface; it does not certify every object.
    return hit < 0 or hit >= float(distance) - min(0.05, 0.05 * float(distance))


# ── Binding task words to scene bodies ───────────────────────────────────────


def bind_placeable_aliases(descriptor, env, aliases, donors,
                           scene_props=()) -> None:
    """At boot, rebind alias words to bodies that can hold the task's props.

    ``scene_props`` are placement subjects the framework's own scene
    provides (an 'apple' in a native kitchen). Each is bound by name to a
    scene body: its alias, an exact body name, or ``<word>_<suffix>``
    (free-jointed first), never by substring. An unresolved word raises
    UnboundSceneWordError (MisfiledDonorError when the manifest declares it
    as a donor) listing near-matches. ``donors`` are placement subjects too.

    The other alias words are surfaces. A surface word whose alias already
    names a body keeps it, except the workspace word
    (``env._workspace_binding["word"]``). The workspace word and unresolved
    words go through :func:`bind_placeable_surface`, with the donors and
    bound scene props as probes (welded ones excluded). Candidates are the
    body the human chose for the workspace, then the alias's body and other
    bodies whose names contain the word, then the scene's other support
    surfaces by footprint, each group ordered by distance to the task's
    already-bound fixtures. The fallback matters because some THOR wall
    counters are blocked by clutter and the clear surface is the island.
    For the workspace word every holder is stored in
    ``env._workspace_candidates`` for ``attach_robot_into_env`` to choose
    from.

    Other failures are logged and the descriptor's own picks stand;
    placement then reports its own error."""
    if not aliases or not (donors or scene_props):
        return
    try:
        import mujoco

        from robocommons.core.measured_prop import measured_prop_for
        from robocommons.core.scene_context import raw_scene_context

        model = env.mj_model
        names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
                 for i in range(model.nbody)]

        # Donor words are placement subjects too; unless bound here as props, the
        # fixture loop below would treat e.g. a tray as a surface word.
        prop_words = list(dict.fromkeys(
            [str(w) for w in (scene_props or ())]
            + [str(d) for d in (donors or ())]))
        _sp_words = {str(w) for w in (scene_props or ())}
        bound_props = []
        _prop_bound = {}
        for word in prop_words:
            aliased = dict(aliases).get(word, word)
            if aliased in names:
                bound_props.append(aliased)  # identity alias already resolves
                _prop_bound[word] = aliased
                continue
            pick = _match_scene_body(model, word)
            if pick is None:
                if word not in _sp_words:
                    # An unresolved donor word fails loudly at the measured fetch.
                    continue
                near = _scene_bodies_for_word(model, word, near=True)
                fix = (f"bind it explicitly — scene_props=('<exact body>',) "
                       f"or aliases={{{word!r}: '<exact body>'}} (compile "
                       f"lane: manifest properties.body), or donor_sources "
                       f"if the manifest declares an xml_path")
                _xml = _manifest_donor_xml(word)
                if _xml:
                    raise MisfiledDonorError(
                        f"{word!r} is a manifest donor (xml_path={_xml}): "
                        f"list it in donor_sources, not scene_props — no "
                        f"scene body is named {word!r}; near-matches "
                        f"{near} are NOT it")
                raise UnboundSceneWordError(
                    f"scene_props word {word!r} names no scene body (exact "
                    f"or {word}_<hash>); near-matches (free-jointed first): "
                    f"{near} — {fix}")
            env.object_manager.rebind(word, pick)
            bound_props.append(pick)
            _prop_bound[word] = pick

        ctx = raw_scene_context(descriptor, env)
        # Bound scene props are probes too: the task re-scatters them onto the
        # surface. A donors-only retry below handles fixture-scale props.
        donor_names = [str(d) for d in (donors or ())]
        probe_names = list(dict.fromkeys(donor_names + bound_props))
        if not probe_names:
            return
        probes = [measured_prop_for(descriptor, env, n, context=ctx)
                  for n in probe_names]
        # Fallback surfaces; no probe (even a fixture) is a surface candidate.
        surf_by_area = _surface_bodies_by_footprint(
            model, env.current_data, exclude=set(probe_names))
        # Welded fixtures (a referenced sink) are never re-scattered, so they
        # are not hold probes. No probes left means a plateau-only bind.
        _kept = [(n, p) for n, p in zip(probe_names, probes)
                 if not getattr(p, "is_welded", False)]
        probe_names = [n for n, _ in _kept]
        probes = [p for _, p in _kept]
        donor_probes = [p for n, p in zip(probe_names, probes)
                        if n in donor_names]
        # Welded scene props keep their bound body: a support trial must not
        # pick the part that articulation or containment predicates use.
        _welded_fixture_words = set()
        for _w4, _n in _prop_bound.items():
            with suppress(Exception):
                if getattr(measured_prop_for(descriptor, env, _n,
                                             context=ctx),
                           "is_welded", False):
                    _welded_fixture_words.add(_w4)
        skip = set(prop_words) - _welded_fixture_words
        print(f"[scene_assembly][bind] prop-lane={_prop_bound} "
              f"fixture-lane-words={sorted(_welded_fixture_words)}",
              file=sys.stderr, flush=True)

        _verified = {}  # word -> exact identity or trial-seat-verified body

        def _accept(word, aliased, bound):
            # Sole writer of the workspace body (read by stance, camera and
            # goals); a second writer could split them across two islands.
            if bound != aliased:
                env.object_manager.rebind(word, bound)
            # The winner may itself be an alias; store the resolved body.
            _body = str(getattr(env.object_manager, "_aliases", {})
                        .get(str(bound), bound))
            _verified[word] = _body
            _wb = getattr(env, "_workspace_binding", None)
            if isinstance(_wb, dict) and str(_wb.get("word", "")) == str(word):
                _wb["body"] = _body

        for word, aliased in dict(aliases).items():
            if word in _welded_fixture_words:
                _accept(word, aliased, _prop_bound[word])
                continue
            if word in skip:
                continue
            # Exact/unambiguous native names stay as-is when there is no other
            # fixture anchor; ambiguous surface words or words co-anchored with
            # a welded fixture (e.g. a sink) run the placement + proximity trial.
            workspace_word = (getattr(env, "_workspace_binding", None) or {}).get("word")
            _unambiguous = (
                aliased == word
                or len([b for b in names if b and str(word).lower() in b.lower()]) <= 1
            )
            if (aliased in names and word != workspace_word
                    and _unambiguous and not _welded_fixture_words):
                _accept(word, aliased, aliased)
                continue
            named = [aliased] + sorted(
                b for b in names
                if b and b != aliased and str(word).lower() in b.lower())
            # Try candidates nearest the task's other fixtures first: a
            # fixed-base arm must reach them all from one stance.
            _adj = None
            try:
                import mujoco as _mj

                from robocommons.core import control as _ctl
                m = getattr(env, "mj_model", None)
                _d = getattr(env, "current_data", None)
                _others = []
                # Anchors are verified bindings only (trial-seated or the
                # human-chosen workspace); movable props get re-seated, so they
                # don't count.
                wb = getattr(env, "_workspace_binding", None) or {}
                _anchor_bodies = set(_verified.values())
                if wb.get("body"):
                    _anchor_bodies.add(str(wb["body"]))
                # Welded scene-prop fixtures (the task's sink) anchor too, or
                # 'counter' may bind a segment far from the sink.
                for _w4x in _welded_fixture_words:
                    if (_w4x != word and _w4x not in _verified
                            and _w4x in _prop_bound):
                        _anchor_bodies.add(str(_prop_bound[_w4x]))
                for _w, t in dict(aliases).items():
                    # An alias whose word names exactly one body is an anchor;
                    # ambiguous and movable words are not.
                    if _w == word or _w in _verified or _w in skip:
                        continue
                    if str(t) not in names:
                        continue
                    if len([b for b in names
                            if b and str(_w).lower() in b.lower()]) <= 1:
                        _anchor_bodies.add(str(t))
                if m is not None and _d is not None:
                    for t in _anchor_bodies:
                        _b = _mj.mj_name2id(
                            m, _mj.mjtObj.mjOBJ_BODY, str(t))
                        if _b < 0:
                            continue
                        ab = _ctl.body_world_aabb(m, _d, int(_b))
                        if ab is not None:
                            _others.append((
                                (float(ab[0][0]) + float(ab[1][0])) / 2,
                                (float(ab[0][1]) + float(ab[1][1])) / 2))
                _surf_order = surf_by_area
                if _others:
                    def _adj(nm):
                        _b3 = _mj.mj_name2id(
                            m, _mj.mjtObj.mjOBJ_BODY, str(nm))
                        if _b3 < 0:
                            return 1e9
                        _ab = _ctl.body_world_aabb(m, _d, int(_b3))
                        if _ab is None:
                            return 1e9
                        cx = (float(_ab[0][0]) + float(_ab[1][0])) / 2
                        cy = (float(_ab[0][1]) + float(_ab[1][1])) / 2
                        return min((cx - ox) ** 2 + (cy - oy) ** 2
                                   for ox, oy in _others)
                    # The alias's own body ranks like the rest (stable sort keeps
                    # it first on ties); only the human-chosen workspace below
                    # overrides it.
                    named = sorted(named, key=_adj)
                    _surf_order = sorted(surf_by_area, key=_adj)
            except Exception:
                _surf_order = surf_by_area
            # The human's workspace choice is tried first, still trial-verified.
            _wb = getattr(env, "_workspace_binding", None) or {}
            _pinned_wb = (str(_wb.get("word", "")) == str(word)
                          and _wb.get("body") and _wb.get("anchor"))
            if str(_wb.get("word", "")) == str(word) and _wb.get("body"):
                named = [str(_wb["body"])] + \
                    [n for n in named if n != str(_wb["body"])]
            # Named candidates first when adjacent to other task fixtures; when
            # all name-matched segments lie far from the anchor fixture (e.g. a
            # sink mounted in an island_* Counter while wall counters are named
            # counter_*), order by proximity to the anchor fixture.
            seen = set()
            cands = [c for c in named + _surf_order
                     if c and not (c in seen or seen.add(c))]
            if callable(_adj) and not _pinned_wb:
                _named_set = set(named)
                cands = sorted(
                    cands,
                    key=lambda c: (0 if (c in _named_set and _adj(c) <= 1.5) else 1,
                                   _adj(c)),
                )
            # For the workspace word, collect every holder so attach can pick
            # the one the robot base reaches best.
            _wsw = getattr(env, "_workspace_binding", None) or {}
            _collect = ([] if str(_wsw.get("word", "")) == str(word)
                        else None)
            try:
                bound, _, _ = bind_placeable_surface(
                    descriptor, env, cands, probes, context=ctx,
                    collect=_collect)
            except LookupError as e:
                # Retry with donors alone so a fixture-scale prop can't block it.
                if donor_probes and len(donor_probes) < len(probes):
                    with suppress(LookupError):
                        bound, _, _ = bind_placeable_surface(
                            descriptor, env, cands, donor_probes, context=ctx)
                        _accept(word, aliased, bound)
                        continue
                # Without donors the probes are scene-native props that already
                # rest in the scene (a microwave can exceed every clear rect), so
                # bind by name and plateau. Donors must really fit.
                if not donors:
                    with suppress(LookupError):
                        bound, _, _ = bind_placeable_surface(
                            descriptor, env, named, [], context=ctx)
                        print(f"[scene_assembly][bind] {word!r} bound by "
                              f"name+plateau fallback -> {bound!r} "
                              f"(probe set unplaceable)", file=sys.stderr)
                        _accept(word, aliased, bound)
                        continue
                print(f"[scene_assembly][bind] no placeable candidate for "
                      f"{word!r}: {e}", file=sys.stderr)
                continue
            _accept(word, aliased, bound)
            if _collect:  # stash the interchangeable holders for attach
                with suppress(Exception):
                    _als = getattr(env.object_manager, "_aliases", {}) or {}
                    _cand_bodies = list(dict.fromkeys(
                        str(_als.get(str(cn), cn)) for cn, _, _ in _collect))
                    if not hasattr(env, "_workspace_candidates"):
                        env._workspace_candidates = {}
                    env._workspace_candidates[str(word)] = _cand_bodies
                    # Also stash the name-matched holders so attach can flag a
                    # win by a differently named body (an island for 'counter').
                    if not hasattr(env, "_workspace_candidates_named"):
                        env._workspace_candidates_named = {}
                    env._workspace_candidates_named[str(word)] = list(
                        dict.fromkeys(str(_als.get(str(cn), cn))
                                      for cn in named))
                    print(f"[scene_assembly][bind] co-selection pool for "
                          f"{word!r}: {_cand_bodies}", file=sys.stderr)
    except Exception as e:
        if isinstance(e, UnboundSceneWordError):
            raise
        # Fail open (the reset fetch reports the failure), but log it.
        print(f"[scene_assembly][bind] alias bind sweep aborted: "
              f"{type(e).__name__}: {e}", file=sys.stderr)


def bind_placeable_surface(descriptor, env, candidates, probes, *,
                           context=None, z_band=(0.3, 1.5), collect=None):
    """Return the first of ``candidates`` (body names, best first) that can hold ``probes``.

    A name match is only a guess: some THOR counter segments are structural
    panels, and a cluttered counter's clear area can be smaller than a tray.
    A candidate qualifies when:

      1. its measured top plateau lies inside ``z_band`` (world z, m);
      2. with a ``context``, every probe's footprint fits one of the
         surface's measured clear rects at 0 or 90 degrees yaw; and
      3. the largest probe, seated on it with physics, passes ``is_on``.

    ``probes`` are the donor MeasuredProps; the seated probe's pose is
    restored after each trial. With no probes, the first candidate with a
    plateau in ``z_band`` wins. Returns ``(body_name, surface_prop, plane)``;
    raises ``LookupError`` listing every rejection.

    Pass a list as ``collect`` to find up to 6 holders instead of stopping
    at the first; each is appended as ``(body_name, prop, plane)`` and the
    first is returned. ``attach_robot_into_env`` then keeps the surface whose
    best robot base pose needs the least reach."""
    import numpy as _np

    from robocommons.core.measured_prop import measured_prop_for
    from robocommons.core.placement_ops import is_on, scatter_on
    from robocommons.core.placement_sampling import _prop_world_aabb

    exts = []
    for p in probes:
        ex = ey = 2.0 * float(getattr(p, "footprint_radius", 0.0) or 0.0)
        with suppress(Exception):
            bb = _prop_world_aabb(p)
            if bb is not None:
                e = _np.asarray(bb[1], float) - _np.asarray(bb[0], float)
                if _np.all(_np.isfinite(e[:2])) and e[0] > 0 and e[1] > 0:
                    ex, ey = float(e[0]), float(e[1])
        exts.append((ex, ey))
    # No probes (alias-bind of scene-native fixtures): the first candidate
    # with a plateau inside z_band wins.
    big = (max(range(len(probes)), key=lambda i: exts[i][0] * exts[i][1])
           if probes else None)

    # A trial seat is only a probe: restore the big probe's pose after every
    # trial so it does not leak into the boot as the prop's initial state.
    bp = None
    if big is not None:
        try:
            bp = ([float(v) for v in probes[big].body.get_position()],
                    [float(v) for v in probes[big].body.get_quaternion()])
        except Exception:
            bp = None

    def _restore_probe():
        if bp is not None:
            with suppress(Exception):
                probes[big].set_pose(position=bp[0], quat=bp[1])

    tried = []
    for cand in candidates:
        try:
            c = measured_prop_for(descriptor, env, cand, context=context)
            plane = c.get_affordance("top_surface")
        except Exception as e:
            tried.append(f"{cand}: {type(e).__name__}: {e}")
            continue
        if plane is None or not (z_band[0] < float(plane[2]) < z_band[1]):
            tried.append(f"{cand}: no plateau inside z_band {z_band} "
                         f"(plane={plane})")
            continue
        if big is None:
            if collect is not None:
                collect.append((cand, c, plane))
                if len(collect) >= 6:  # Bound boot-trial cost
                    break
                continue
            return cand, c, plane  # plateau-only bind — nothing to hold
        if context is not None:
            try:
                rects = context._resolve_placement_regions(c)
                spans = [(float(rx1 - rx0), float(ry1 - ry0))
                         for (rx0, rx1), (ry0, ry1) in rects]
            except Exception as e:
                tried.append(f"{cand}: region unresolvable ({e})")
                continue
            # Each probe must fit some clear rect at 0 or 90 deg yaw.
            if not all(any((sx >= ex and sy >= ey) or (sx >= ey and sy >= ex)
                           for sx, sy in spans) for ex, ey in exts):
                tried.append(
                    f"{cand}: clear rects "
                    f"{[f'{sx:.2f}x{sy:.2f}' for sx, sy in spans]} cannot "
                    f"hold the probe set")
                continue
        # Trial seat: sample inside the measured clear rects first, since a
        # random scatter on a cluttered counter is a coin flip; else scatter.
        try:
            _seated = False
            if context is not None:
                bx, by = exts[big]
                from robocommons.core.placement_ops import place_on
                from robocommons.core.placement_ops._shared import _occupied_circles
                _occ = _occupied_circles(probes[big], c)
                for _rect in rects:  # area-descending, from check 2
                    (rx0, rx1), (ry0, ry1) = _rect
                    if not ((rx1 - rx0 >= bx and ry1 - ry0 >= by)
                            or (rx1 - rx0 >= by and ry1 - ry0 >= bx)):
                        continue
                    # Rects clear static structure only; the sampler avoids
                    # movable occupants. Fixed seed keeps the trial deterministic.
                    try:
                        _pose = context.sample_placement_poses(
                            c, [probes[big]], region=_rect,
                            occupied=_occ or None,
                            rng=_np.random.default_rng(0))[0]
                    except Exception:
                        continue  # rect too tight/dense for the probe → next
                    place_on(probes[big], c,
                             position=(float(_pose[0]), float(_pose[1])),
                             settle=True)
                    _seated = True
                    break
            if not _seated:
                # A yes/no probe needs few attempts; overflow=False makes the
                # candidate itself hold the probe.
                scatter_on([probes[big]], c, settle=True,
                           rng=_np.random.default_rng(0), max_attempts=200,
                           overflow=False)
        except Exception as e:
            tried.append(f"{cand}: trial seat failed "
                         f"({type(e).__name__}: {str(e)[:100]})")
            _restore_probe()
            continue
        _held = is_on(probes[big], c)
        _restore_probe()
        if _held:
            if tried:
                # Say why earlier candidates failed: the word bound further down the list.
                import sys as _sys
                print("[scene_assembly][bind] "
                      f"{cand} holds after rejecting: " + "; ".join(tried),
                      file=_sys.stderr, flush=True)
            if collect is not None:
                collect.append((cand, c, plane))
                if len(collect) >= 6:  # Bound boot-trial cost
                    break
                continue
            return cand, c, plane
        tried.append(f"{cand}: trial seat did not hold")
    if collect:
        return collect[0]  # co-selection scan: first holder is the default
    raise LookupError(
        "bind_placeable_surface: no candidate physically holds the donor "
        "set — tried: " + "; ".join(tried))


def resolve_fixture_bodies(env, model, names, *, resolver=None) -> dict:
    """Map human fixture words to compiled body names, as ``{word: body}``.

    For each word, the first that applies: an explicit
    ``resolver(env, word)``; the framework's ``env.get_fixture(word)``; an
    exact body name; the one body whose name contains the word. A resolver
    result's name must equal or prefix a body name. Raises KeyError naming
    candidates on a miss or an ambiguous match, so a guess never binds
    silently."""
    import mujoco
    bodies = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
              for i in range(model.nbody)]
    bodies = [b for b in bodies if b]

    def _bind(label) -> str:
        lbl = str(label)
        if lbl in bodies:
            return lbl
        pref = [b for b in bodies if b.startswith(lbl)]
        if pref:
            return pref[0]
        raise KeyError(
            f"fixture label {lbl!r} binds to no compiled body "
            f"(near: {[b for b in bodies if lbl.lower() in b.lower()][:6]})")

    out: dict = {}
    for name in names:
        n = str(name)
        if resolver is not None:
            out[n] = _bind(resolver(env, n))
            continue
        fn = getattr(env, "get_fixture", None)
        if callable(fn):
            try:
                fx = fn(n)
                out[n] = _bind(getattr(fx, "name", fx))
                continue
            except KeyError:
                raise
            except Exception:
                pass  # resolver exists but rejects this word → fall through
        if getattr(env, "workspace_name", None) == n:
            arena = getattr(getattr(env, "model", None), "mujoco_arena", None)
            tb = getattr(arena, "table_body", None)
            tb_name = tb.get("name") if hasattr(tb, "get") else None
            if tb_name:
                out[n] = _bind(tb_name)
                continue
        fx_dict = getattr(env, "fixtures_dict", None)
        if isinstance(fx_dict, dict) and fx_dict:
            hit = fx_dict.get(n)
            if hit is None:
                cands = [
                    v for k, v in fx_dict.items()
                    if str(k).lower().startswith(n.lower())
                    or type(v).__name__.lower() == n.lower()
                ]
                if len(cands) == 1:
                    hit = cands[0]
            if hit is not None:
                out[n] = _bind(getattr(hit, "root_body", None) or getattr(hit, "name", hit))
                continue
        if n in bodies:
            out[n] = n
            continue
        sub = [b for b in bodies if n.lower() in b.lower()]
        if len(sub) == 1:
            out[n] = sub[0]
        else:
            raise KeyError(
                f"fixture {n!r}: {'ambiguous' if sub else 'no'} body match "
                f"{sub[:6]} — name it via the framework's resolver or an "
                f"explicit alias")
    return out


def _scene_bodies_for_word(model, word, *, near=False):
    """Bodies named ``<word>_<suffix>`` (case-insensitive), free-jointed first, then sorted.

    ``near=True`` returns every case-insensitive substring hit instead, for
    error messages only."""
    import mujoco
    w = str(word).lower()
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
             for i in range(model.nbody)]

    def _free(body_name):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        adr, num = model.body_jntadr[bid], model.body_jntnum[bid]
        return any(model.jnt_type[adr + j] == mujoco.mjtJoint.mjJNT_FREE
                   for j in range(num))

    def _depth(body_name):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        d = 0
        while bid > 0:
            bid = int(model.body_parentid[bid])
            d += 1
        return d

    def _geom_count(body_name):
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        return int(model.body_geomnum[bid]) if bid >= 0 else 0

    cands = [b for b in names if b and (
        w in b.lower() if near else b.lower().startswith(w + "_"))]
    free_cands = sorted(b for b in cands if _free(b))
    fixed_cands = sorted(
        (b for b in cands if not _free(b)),
        key=lambda b: (
            _depth(b),
            not b.lower().endswith(("_main", "_root", "_base")),
            -_geom_count(b),
            b,
        ),
    )
    return free_cands + fixed_cands


def _match_scene_body(model, word):
    """The body named ``word``, else the first ``<word>_<suffix>`` body, else None.

    Never a substring match ('toast' must not bind 'toaster_*'); other bindings
    are the session's explicit aliases."""
    import mujoco
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(word)) >= 0:
        return str(word)
    return next(iter(_scene_bodies_for_word(model, word)), None)


def _manifest_donor_xml(word):
    """``xml_path`` when ``word`` is a donor asset of the active domain manifest, else None.

    The domain comes from the ROBOCOMMONS_DOMAIN env var; any failure returns None.
    Env var only; add a DomainRegistry fallback if an in-process boot
    runs without it."""
    try:
        import yaml
        from robocommons.core.env import genv
        from robocommons.domains.manifest import loader
        dom = genv("DOMAIN")
        path = loader.resolve_manifest_path(dom) if dom else None
        if path is None:
            return None
        for a in (yaml.safe_load(path.read_text()) or {}).get("assets") or []:
            if (isinstance(a, dict)
                    and str(a.get("class") or a.get("cls")) == str(word)):
                return a.get("xml_path") or None
    except Exception:
        return None
    return None


class UnboundSceneWordError(ValueError):
    """A ``scene_props`` word that names no scene body, exactly or as ``<word>_<suffix>``.

    The boot does not guess by substring; the session has to bind the word
    explicitly. :func:`bind_placeable_aliases` re-raises it past its
    catch-all so it stops the boot."""


class MisfiledDonorError(UnboundSceneWordError):
    """The unbound word is a manifest donor (it has an ``xml_path``) put in ``scene_props``."""


# ── The work-surface catalog ─────────────────────────────────────────────────


def enumerate_work_surfaces(env, *, z_band=(0.1, 2.2), top_k=72,
                            min_extent=0.10, progress=None) -> list:
    """Measured catalog of a booted scene's work surfaces: top plateaus and cavity floors.

    Lists the choices for the interactive workspace menu. Unlike
    :func:`bind_placeable_surface` it seats no probe prop. A top needs a
    measured clear rect near its plateau that a downward ray confirms at the
    plateau height; interiors come from ``cavity.interior_cavity_of``, which
    finds no cavity in an open-bottom shell. ``z_band`` (world z, m) is
    wider than the binder's (0.3, 1.5) so base-cabinet interiors and
    wall-mounted fixtures (a microwave near z = 2.0) are listed. Bodies whose
    AABB is narrower than ``2 * min_extent`` and rects narrower than
    ``min_extent`` are skipped. ``progress`` is called with each body name
    before it is measured.

    Returns tops, then interiors, each largest first, with coincident
    duplicates removed. Each record is
      {"body", "kind": "top"|"interior_floor", "plane_z", "rect", "area_m2"}
    Interior records also have ``"articulated"`` (a hinge or slide joint in
    the subtree, such as a door to open first) and, when articulated, the
    ``_swing_clearance`` fields."""
    import mujoco

    from robocommons.core.measured_prop import MeasuredProp
    from robocommons.core.scene_context import SceneContext
    from robocommons.core.framework import active_framework
    from robocommons.core.measured_prop import _raw_model, _raw_data
    fw = active_framework()
    m, d = _raw_model(fw, env), _raw_data(fw, env)
    ctx = SceneContext(m, d)
    hinge_slide = (int(mujoco.mjtJoint.mjJNT_HINGE),
                   int(mujoco.mjtJoint.mjJNT_SLIDE))

    def _in_subtree(b: int, root: int) -> bool:
        while b != 0:
            if b == root:
                return True
            b = int(m.body_parentid[b])
        return False

    from robocommons.core import control
    tops, interiors = [], []
    for name in _surface_bodies_by_footprint(m, d, z_band=z_band,
                                             top_k=top_k):
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            continue
        # Skip small clutter by footprint before the expensive probes; size,
        # not jointing, decides (a wall microwave may have a free joint).
        ab = control.body_world_aabb(m, d, bid)
        if ab is None or min(float(ab[1][0] - ab[0][0]),
                             float(ab[1][1] - ab[0][1])) < 2 * min_extent:
            continue
        if callable(progress):
            progress(name)
        prop = MeasuredProp(m, d, bid, env=ctx)
        with suppress(Exception):
            plane = prop.get_affordance("top_surface")
            if plane is not None and z_band[0] < float(plane[2]) < z_band[1]:
                rects_all = ctx._resolve_placement_regions(prop)
                # A row needs: a successful ray-grid measurement (a raw-AABB
                # fallback rect is not "clear"); a clear rect near the plateau
                # anchor (drops bodies like an L-shaped backsplash whose flat
                # plane lies elsewhere in its AABB); and no sliver shape.
                measured = getattr(prop, "_free_rects_cache", None)
                px, py = float(plane[0]), float(plane[1])

                def _anchor_dist(r):
                    (rx0, rx1), (ry0, ry1) = r
                    return max(rx0 - px, px - rx1, 0.0) + max(
                        ry0 - py, py - ry1, 0.0)
                # Strict containment is grid-cell brittle, so the largest rect
                # within 2*min_extent of the anchor qualifies.
                rect = next((r for r in rects_all
                             if measured
                             and _anchor_dist(r) <= 2 * min_extent), None)
                if rect is not None:
                    (x0, x1), (y0, y1) = rect
                    # A ray must hit the claimed plateau height inside the rect;
                    # any of 3 rays will do, so clutter on one spot can't
                    # reject a real counter.
                    pz = float(plane[2])
                    pts = [((x0 + x1) / 2.0, (y0 + y1) / 2.0),
                           (x0 + 0.25 * (x1 - x0), y0 + 0.25 * (y1 - y0)),
                           (x0 + 0.75 * (x1 - x0), y0 + 0.75 * (y1 - y0))]
                    on_plane = False
                    for xy in pts:
                        hit = control.support_top_hit(
                            m, d, xy, z_start=pz + 0.2, collidable_only=True)
                        if hit is not None and abs(float(hit[0]) - pz) <= 0.03:
                            on_plane = True
                            break
                    if min(x1 - x0, y1 - y0) >= min_extent and on_plane:
                        tops.append({"body": name, "kind": "top",
                                     "plane_z": pz,
                                     "rect": rect,
                                     "area_m2": float((x1 - x0)
                                                      * (y1 - y0))})
        with suppress(Exception):
            from robocommons.core.cavity import interior_cavity_of
            cav = interior_cavity_of(prop)
            if cav is not None:
                rect = ctx._resolve_placement_regions(prop, interior=True)[0]
                (x0, x1), (y0, y1) = rect
                floor_z = (float(cav["center"][2])
                           - float(cav["half_extents"][2]))
                # The floor must be in the band too: the void under a stool or
                # counter run is a cavity but not a workspace.
                if (min(x1 - x0, y1 - y0) >= min_extent
                        and z_band[0] < floor_z < z_band[1]):
                    art = any(
                        int(m.jnt_type[j]) in hinge_slide
                        and _in_subtree(int(m.jnt_bodyid[j]), bid)
                        for j in range(int(m.njnt)))
                    row = {"body": name, "kind": "interior_floor",
                           "plane_z": floor_z, "rect": rect,
                           "area_m2": float((x1 - x0) * (y1 - y0)),
                           "articulated": art}
                    if art:
                        row.update(_swing_clearance(m, d, prop))
                    interiors.append(row)
    tops.sort(key=lambda r: r["area_m2"], reverse=True)
    interiors.sort(key=lambda r: r["area_m2"], reverse=True)
    return _dedup_coincident_rows(tops) + _dedup_coincident_rows(interiors)


def describe_work_surfaces(env, rows) -> list:
    """Give each :func:`enumerate_work_surfaces` row a steering ``ref`` and a ``label``.

    Lets the interactive menu, the human review gate and the authoring agent
    tell look-alike fixture segments apart by the same names. A ``ref`` such
    as ``'counter#2'`` is a family and a number. The family is the shortest
    session alias word contained in the body name, else the body name's
    leading letters. The number is the row's position among its family
    sorted by rect center (x, then y), so it is stable for a given scene.
    The label holds measured facts only; each extra is left out when it
    cannot be measured, and row order is unchanged:
      * distance to the nearest alias landmark of another family
        ('0.4 m from sink'), between AABB centers;
      * 'left/center/right of view', from the rig camera's lateral
        projection of the rect center (camera +x is image-right);
      * '(articulated)', from the row.
    Mutates and returns ``rows``."""
    import re

    import mujoco
    import numpy as np

    from robocommons.core import control
    from robocommons.core.framework import robocommons_stash

    try:
        from robocommons.core.framework import active_framework
        from robocommons.core.measured_prop import _raw_model, _raw_data
        fw = active_framework()
        m, d = _raw_model(fw, env), _raw_data(fw, env)
    except (AttributeError, TypeError):
        m = d = None  # labels can still use supplied rectangles without physics
    aliases = dict(getattr(getattr(env, "object_manager", None),
                           "_aliases", None) or {})

    def _family(body):
        words = sorted((str(w) for w in aliases
                        if str(w).lower() in str(body).lower()), key=len)
        if words:
            return words[0]
        mm = re.match(r"[A-Za-z]+", str(body))
        return mm.group(0) if mm else str(body)

    def _center(r):
        (x0, x1), (y0, y1) = r["rect"]
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    fams: dict = {}
    for r in rows:
        fams.setdefault(_family(r["body"]), []).append(r)
    for fam, group in fams.items():
        group = sorted(group, key=lambda r: (round(_center(r)[0], 3),
                                             round(_center(r)[1], 3)))
        for i, r in enumerate(group):
            r["ref"] = f"{fam}#{i + 1}"

    lms = []
    if m is not None and d is not None:
        for w, b in aliases.items():
            try:
                bid = mujoco.mj_name2id(
                    m, mujoco.mjtObj.mjOBJ_BODY, str(b))
                ab = (control.body_world_aabb(m, d, bid)
                      if bid >= 0 else None)
                if ab is not None:
                    lms.append((str(w),
                                ((float(ab[0][0]) + float(ab[1][0])) / 2.0,
                                 (float(ab[0][1]) + float(ab[1][1])) / 2.0)))
            except Exception:
                continue
    _cam = (robocommons_stash(env, "_robocommons_rig_view") or {}).get("camera")
    basis = (control.camera_basis(m, d, _cam)
             if (m is not None and d is not None and _cam) else None)

    for r in rows:
        cx, cy = _center(r)
        (x0, x1), (y0, y1) = r["rect"]
        fam = str(r["ref"]).rsplit("#", 1)[0]
        parts = [
            f"{r['ref']} — "
            f"{'top' if r['kind'] == 'top' else 'interior floor'} "
            f"@ z={float(r['plane_z']):.2f}",
            f"clear {x1 - x0:.2f}×{y1 - y0:.2f} m",
        ]
        near = [(w, float(np.hypot(cx - lx, cy - ly)))
                for w, (lx, ly) in lms
                if w.lower() != fam.lower()
                and w.lower() not in str(r["body"]).lower()]
        if near:
            w, dist = min(near, key=lambda t: t[1])
            parts.append(f"{dist:.1f} m from {w}")
        if basis is not None:
            with suppress(Exception):
                cpos, R, _h = basis
                v = (np.asarray(R, float).T
                     @ (np.array([cx, cy, float(r["plane_z"])])
                        - np.asarray(cpos, float)))
                if float(v[2]) < -1e-6:  # in front of the camera (-z look)
                    lat = float(v[0]) / max(1e-6, -float(v[2]))
                    parts.append(
                        ("center" if abs(lat) < 0.15
                         else "right" if lat > 0 else "left") + " of view")
        if r.get("articulated"):
            parts.append("(articulated)")
        r["label"] = ", ".join(parts)
    return rows


def resolve_work_surface_token(rows, token):
    """Find the catalog row for a human steering token, ignoring case.

    The token may be a ``ref`` ('counter#2'), a body name, or a family word,
    which takes the lowest-numbered row of that family. Returns None when
    nothing matches; the caller then keeps only the word, and the boot
    binder picks and verifies the body."""
    tok = str(token or "").strip().lower()
    if not tok:
        return None
    for r in rows or []:
        if tok in (str(r.get("ref", "")).lower(),
                   str(r.get("body", "")).lower()):
            return r
    fam = [r for r in rows or []
           if str(r.get("ref", "")).lower().startswith(tok + "#")]
    if fam:
        return min(fam,
                   key=lambda r: int(str(r["ref"]).rsplit("#", 1)[1]))
    return None


def _dedup_coincident_rows(rows):
    """Drop rows that repeat a surface exported as several coincident bodies.

    ``rows`` are area-descending; a row whose rect lies at least 70% inside a
    kept row at the same height is dropped.
    Pairwise O(n²), fine for top_k rows; index by height if that grows."""
    kept = []
    for r in rows:
        (x0, x1), (y0, y1) = r["rect"]
        dup = False
        for k in kept:
            if abs(float(k["plane_z"]) - float(r["plane_z"])) > 0.03:
                continue
            (a0, a1), (b0, b1) = k["rect"]
            ox = max(0.0, min(x1, a1) - max(x0, a0))
            oy = max(0.0, min(y1, b1) - max(y0, b0))
            if r["area_m2"] > 0 and ox * oy >= 0.7 * r["area_m2"]:
                dup = True
                break
        if not dup:
            kept.append(r)
    return kept


def _surface_bodies_by_footprint(model, data, exclude=(), *,
                                 z_band=(0.3, 1.5), top_k=8) -> list:
    """Names of up to ``top_k`` bodies with a top inside ``z_band``, largest xy footprint first.

    A cheap pre-filter that drops floor, walls and ceiling before the expensive
    binding trials. ``exclude`` names bodies to skip (donors, robot)."""
    import mujoco
    import numpy as _np
    ex = set(exclude or ())
    xpos = _np.asarray(data.geom_xpos, float)
    rb = _np.asarray(model.geom_rbound, float)
    gbody = _np.asarray(model.geom_bodyid, int)
    gcoll = (_np.asarray(model.geom_contype, int) != 0) | (
        _np.asarray(model.geom_conaffinity, int) != 0
    )
    out = []
    for bid in range(int(model.nbody)):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if not nm or nm in ex:
            continue
        gids = _np.nonzero(gbody == bid)[0]
        if gids.size == 0:
            continue
        cgids = gids[gcoll[gids]]
        if cgids.size > 0:
            gids = cgids
        # Plateau proxy: keep geoms whose center lies inside z_band so a stray
        # high marker/group geom on a counter or island does not lift the body
        # out of the band.
        in_band = (z_band[0] < xpos[gids, 2]) & (xpos[gids, 2] < z_band[1])
        gids = gids[in_band]
        if gids.size == 0:
            continue
        lo = (xpos[gids, :2] - rb[gids, None]).min(axis=0)
        hi = (xpos[gids, :2] + rb[gids, None]).max(axis=0)
        area = float((hi[0] - lo[0]) * (hi[1] - lo[1]))
        out.append((area, nm))
    out.sort(reverse=True)
    return [nm for _, nm in out[:top_k]]


def _swing_clearance(m, d, prop) -> dict:
    """Measure how far an articulated prop can actually open.

    Teleports to the open extreme, notes the deepest penetrating outside body,
    settles briefly so a blocked door is pushed back, reads the achieved open
    fraction, then restores the state. Returns ``{"open_achievable_frac",
    "open_blocked_by"?}``, or {} for a body without limited joints or on error."""
    import mujoco

    from robocommons.core.measured_prop import articulation_probe_state
    from robocommons.core.placement_ops._shared import t0_contact_offenders
    try:
        with articulation_probe_state(m, d):
            prop.set_state(1.0)
            blocked = None
            off = t0_contact_offenders([prop])
            det = getattr(off[0], "_t0_offense", None) if off else None
            if det:
                blocked = det[1]  # partner body name, deepest contact
            # 50 steps is about one solver push-back; lengthen if a
            # blocked door needs longer to reach its rest angle.
            # Only the open extreme is tested, so a mid-swing
            # obstacle is missed; sweep the swing if a fixture hits one.
            for _ in range(50):
                mujoco.mj_step(m, d)
            fracs = prop.get_state().values()
            if not fracs:
                return {}
            # Min over joints so a free lid can't mask a blocked one; clipped
            # because the solver can overshoot the range.
            frac = min(1.0, max(0.0, min(fracs)))
            out = {"open_achievable_frac": round(frac, 3)}
            # Report a blocker only if the extreme was not reached (cavity
            # contents touch at full open). 0.95 is stricter than any open check.
            if blocked is not None and frac < 0.95:
                out["open_blocked_by"] = blocked
            return out
    except Exception:
        return {}


# ── Reading a booted scene back ──────────────────────────────────────────────


def extract_scene_xml(env) -> str:
    """The booted env's compiled scene XML.

    Tries, in order: a native ``_scene_spec`` that still matches
    ``mj_model`` (on ``env`` or ``env._env``); ``env.model.get_xml()``
    (robosuite) and ``env.sim.model.get_xml()``, also under ``env._env``;
    then ``mj_saveLastXML`` over ``env.mj_model`` or ``env.model``. Raises
    RuntimeError when none works."""
    # MjSpec.compile() does not populate mj_saveLastXML's process-global
    # parser state. Use the native specification belonging to this model.
    for owner in (env, getattr(env, "_env", None)):
        spec = getattr(owner, "_scene_spec", None)
        if (spec is not None and getattr(owner, "_scene_spec_model", None)
                is getattr(owner, "mj_model", None)):
            return spec.to_xml()
    for chain in (("model", "get_xml"), ("sim", "model", "get_xml"),
                  ("_env", "model", "get_xml"), ("_env", "sim", "model", "get_xml")):
        obj = env
        try:
            for attr in chain[:-1]:
                obj = getattr(obj, attr)
            fn = getattr(obj, chain[-1], None)
            if callable(fn):
                xml = fn()
                if xml:
                    return str(xml)
        except Exception:
            continue
    import os
    import tempfile

    import mujoco
    for attr in ("mj_model", "model"):
        m = getattr(env, attr, None)
        if m is None:
            continue
        m = getattr(m, "ptr", m)
        try:
            with tempfile.NamedTemporaryFile(
                    suffix=".xml", delete=False) as fh:
                path = fh.name
            try:
                mujoco.mj_saveLastXML(path, m)
                xml = Path(path).read_text(encoding="utf-8")
            finally:
                with suppress(OSError):
                    os.unlink(path)
            if xml:
                return xml
        except Exception:
            continue
    raise RuntimeError(
        "extract_scene_xml: no convention matched (env.model.get_xml / "
        "env.sim.model.get_xml / mj_saveLastXML over env.mj_model|model)")


def reset_joint_qpos(model, data) -> dict:
    """Named non-free joints a native reset moved off the model default, as
    {name: [qpos...]}. An extracted scene document carries no joint state, so a
    reset that drives a body into place (RoboCasa parks its mobile base at
    (10, 10) and moves it with joints) must ride beside the document."""
    import mujoco
    import numpy as np
    out = {}
    for j in range(model.njnt):
        jtype = model.jnt_type[j]
        if jtype == mujoco.mjtJoint.mjJNT_FREE or not model.joint(j).name:
            continue
        adr = int(model.jnt_qposadr[j])
        width = 4 if jtype == mujoco.mjtJoint.mjJNT_BALL else 1
        q = data.qpos[adr:adr + width]
        if not np.allclose(q, model.qpos0[adr:adr + width], atol=1e-9):
            out[model.joint(j).name] = [float(v) for v in q]
    return out


def scene_joint_qpos(env, descriptor) -> dict:
    """``{joint name: qpos}`` for each non-free scene joint outside the robot, for native replay.

    Raises ValueError on an unnamed joint."""
    import mujoco
    from robocommons.core.control import _subtree_body_ids
    from robocommons.core.measured_prop import _raw_data, _raw_model
    model, data = _raw_model(descriptor, env), _raw_data(descriptor, env)
    base_fn = getattr(descriptor, "robot_base_body_id", None)
    base = base_fn(env) if callable(base_fn) else None
    excluded = set(_subtree_body_ids(model, int(base))) if base is not None else set()
    values = {}
    for joint in range(model.njnt):
        if (model.jnt_bodyid[joint] in excluded
                or model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE):
            continue
        name = model.joint(joint).name
        if not name:
            raise ValueError("Native episode export requires named articulated scene joints")
        width = 4 if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_BALL else 1
        start = int(model.jnt_qposadr[joint])
        values[name] = list(map(float, data.qpos[start:start + width]))
    return values


def scene_export_state(env, descriptor) -> dict:
    """The scene without its robot, with its qpos, for native episode replay.

    Returns ``{"scene_xml", "qpos", "scene_joint_qpos"}`` plus whatever the
    descriptor's ``export_scene_metadata`` adds; ``qpos`` follows the
    exported model's joints. Native consumers attach the robot themselves.
    The robot subtree (from ``robot_base_body_id``) is deleted from a copy of
    the spec through MjSpec, which also removes its actuators and sensors;
    nothing is removed by name pattern. ``qpos`` is copied joint by joint, so
    the robot need not be the last block of coordinates. Raises ValueError
    when the robot or a joint cannot be matched to the live scene.
    """
    import mujoco
    import numpy as np
    from robocommons.core.measured_prop import _raw_data, _raw_model
    from robocommons.core.robot_attach import _restore_spec_meshdir

    model, data = _raw_model(descriptor, env), _raw_data(descriptor, env)
    owner = getattr(env, "_env", env)
    native = getattr(owner, "_scene_spec", None)
    if native is not None and getattr(owner, "_scene_spec_model", None) is model:
        spec = native.copy()  # retains native attached-resource ownership
    else:
        spec = mujoco.MjSpec.from_string(extract_scene_xml(env))
        _restore_spec_meshdir(spec, owner)
    base_fn = getattr(descriptor, "robot_base_body_id", None)
    base = base_fn(env) if callable(base_fn) else None
    if base is not None:
        root = int(base)
        if not 0 < root < model.nbody:
            raise ValueError("Scene export requires a non-world robot body")
        # Same ownership rule as robot_geom_ids: no shared scene ancestors.
        while not int(model.body_jntnum[root]):
            parent = int(model.body_parentid[root])
            if (parent == 0 or int(model.body_jntnum[parent])
                    or np.count_nonzero(model.body_parentid[1:] == parent) != 1):
                break
            root = parent
        name = model.body(root).name
        if not name:
            raise ValueError("Scene export requires a named robot assembly")
        robot = spec.body(name)
        if robot is None and native is not None and getattr(owner, "_scene_spec_model", None) is model:
            raise ValueError("Bound native specification lost the measured robot assembly")
        if robot is not None:
            # MuJoCo 3.3 names native body deletion detach_body; newer bindings
            # expose delete. Both remove the subtree and dependent elements.
            delete_body = getattr(spec, "delete", None) or spec.detach_body
            delete_body(robot)
            # Deletion leaves the robot's defaults and assets behind; the consumer
            # rebuilds the robot from native config, so prune what nothing uses.
            document = ET.fromstring(spec.to_xml())
            defaults = document.find("default")
            if defaults is not None:
                document.remove(defaults)
                classes = {node.get(attr) for node in document.iter()
                           for attr in ("class", "childclass") if node.get(attr)}
                for default in list(defaults.findall("default")):
                    if not any(node.get("class") in classes for node in default.iter("default")):
                        defaults.remove(default)
                document.insert(1, defaults)
            # Child specs own their main defaults; flatten before removing
            # unused definitions so native delete never targets a child's main.
            assets = document.find("asset")
            if assets is not None:
                for tag in ("mesh", "material", "texture"):
                    used = {node.get(tag) for node in document.iter() if node.get(tag)}
                    for asset in list(assets.findall(tag)):
                        if (asset.get("name") not in used
                                and not (tag == "texture" and asset.get("type") == "skybox")):
                            assets.remove(asset)
            spec = mujoco.MjSpec.from_string(ET.tostring(document, encoding="unicode"))
            _restore_spec_meshdir(spec, owner)
    exported = apply_scene_physics(spec).compile()  # exported XML keeps scene flags
    qpos = []
    for joint in range(exported.njnt):
        name = exported.joint(joint).name
        if name:
            source = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        else:
            body = int(exported.jnt_bodyid[joint])
            body_name = exported.body(body).name
            source_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
            if not body_name or source_body < 0:
                raise ValueError("Cannot map unnamed exported joint to the live scene")
            ordinal = joint - int(exported.body_jntadr[body])
            source = int(model.body_jntadr[source_body]) + ordinal
        if (source < 0 or source >= model.njnt
                or model.jnt_type[source] != exported.jnt_type[joint]):
            raise ValueError(f"Exported joint {name!r} does not match the live scene")
        width = (7 if exported.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE else
                 4 if exported.jnt_type[joint] == mujoco.mjtJoint.mjJNT_BALL else 1)
        start = int(model.jnt_qposadr[source])
        qpos.extend(map(float, data.qpos[start:start + width]))
    state = {"scene_xml": spec.to_xml(), "qpos": qpos,
             "scene_joint_qpos": scene_joint_qpos(env, descriptor)}
    metadata = getattr(descriptor, "export_scene_metadata", None)
    if callable(metadata):
        state.update(metadata(env, exported))
    return state


# ── Robot placement, re-exported from robot_attach ───────────────────────────


# Re-exports from robot_attach for existing importers.
# Cycle-safe: robot_attach imports scene_assembly only inside functions.
from robocommons.core.robot_attach import (  # noqa: E402,F401
    robot_base_pose_from_props,
    _base_pose_from_workspace_anchor,
    _workspace_anchor_boxes,
    _stand_spot_candidates,
    _pose_facing,
    _base_pose_from_cloud,
    render_robot_rig_rgb,
    _restore_spec_meshdir,
    _carry_named_qpos,
    _move_body_pose,
    _stance_reach_report,
    _anchor_xy_bounds,
    attach_robot_into_env,
    _stance_line_blocker,
    _robot_penetration,
    _joints_to_root,
    _best_rig_cam,
    rig_visibility,
    _audit_rig_view,
    _hold_robot_init_qpos,
)

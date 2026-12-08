"""Asset provisioning for :class:`ManifestExpander`: adds and sizes assets so
the scene can satisfy the declarations (group sizes, ``count`` params,
``<handle>_k`` instances, letter sequences, named scene fixtures)."""
from __future__ import annotations

import re
import sys
from typing import Any, Dict, List, Optional, Sequence

from robocommons.core.compiler.constraint_templates import get_template
from robocommons.core.compiler.task_plan import AssetDescriptor
# Circular import: manifest_expander imports this module after defining its helpers.
from robocommons.core.intake.manifest_expander import (
    _target_sequence_from_intent,
)


def _sequence_param_names(kind: str) -> tuple:
    """The template's declared ``sequence_params`` for ``kind``; () if unknown or none."""
    try:
        t = get_template(kind)
        return tuple(getattr(t, "sequence_params", ()) or ()) if t else ()
    except Exception:
        return ()


def _all_sequence_param_names() -> tuple:
    """The union of all templates' ``sequence_params``, for predicates of unknown kind."""
    try:
        from robocommons.core.compiler.constraint_templates import get_template, list_kinds
        keys: list = []
        for kind in list_kinds():
            t = get_template(kind)
            for k in (getattr(t, "sequence_params", ()) or ()):
                if k not in keys:
                    keys.append(k)
        return tuple(keys)
    except Exception:
        return ()


def _word_from_spelling_predicate(predicates: Sequence[Any]) -> Optional[str]:
    """The first word found in a predicate's sequence params, else None.

    The interpreter's captured word is preferred over re-parsing the raw intent.
    """
    for p in predicates or ():
        params = getattr(p, "params", None) or {}
        keys = (_sequence_param_names(getattr(p, "kind", "") or "")
                or _all_sequence_param_names())
        for key in keys:
            w = params.get(key)
            if isinstance(w, str) and w.strip():
                return w.strip()
    return None


class _ProvisioningMixin:

    # Predicate-kind tokens that denote a grouping/partition arrangement.
    _GROUPING_TOKENS = (
        "group", "partition", "pile", "cluster", "bunch", "sort", "heap",
    )
    _PARTITION_KEYS = ("partition_by", "group_by", "sort_by", "order_by")
    # A pile needs 3 objects to read as a cluster (2 is a pair); a group needs 2.
    _HEAP_TOKENS = ("compact", "pile", "heap", "mound", "bunch")
    _MIN_PER_GROUP = 2
    _MIN_PER_HEAP = 3

    # Grouping params that request a subset of the asset's variants: a group
    # count ("sort into 3 colors") or explicit values. Without either, all
    # variants are provisioned.
    _SUBSET_COUNT_KEYS = ("n_groups", "num_groups", "group_count", "n_values")
    _SUBSET_VALUES_KEYS = ("values", "group_values", "partition_values")

    @staticmethod
    def _intent_requested_subset(params: Dict[str, Any], distinct: List[str]):
        """The requested proper subset of ``distinct`` variants, or None for all of them.

        An explicit values list (matched case-insensitively, declared order)
        wins over a count N, which keeps the first N variants.
        """
        for key in _ProvisioningMixin._SUBSET_VALUES_KEYS:
            raw = params.get(key)
            if isinstance(raw, (list, tuple)) and raw:
                wanted = {str(v).strip().lower() for v in raw}
                subset = [d for d in distinct if d.strip().lower() in wanted]
                if subset and len(subset) < len(distinct):
                    return subset
                return None
        for key in _ProvisioningMixin._SUBSET_COUNT_KEYS:
            raw = params.get(key)
            try:
                n = int(raw)
            except (TypeError, ValueError):
                continue
            if 0 < n < len(distinct):
                return distinct[:n]
            break
        return None

    def _provision_for_grouping(
        self,
        asset_descs: List[AssetDescriptor],
        predicates: tuple,
    ) -> None:
        """Size variant-carrying assets for a grouping task, in place.

        Each partition value gets at least ``_MIN_PER_GROUP`` (``_MIN_PER_HEAP``
        for piles) instances, recorded as a balanced ``partition_assignment``.
        Values are the asset's own declared variants.
        """
        wants_grouping = False
        min_per = self._MIN_PER_GROUP
        # The last grouping predicate's params win; they share one partition key.
        grouping_params: Dict[str, Any] = {}
        for p in predicates:
            kind = str(getattr(p, "kind", "") or "").lower()
            params = getattr(p, "params", None) or {}
            if any(t in kind for t in self._GROUPING_TOKENS) and any(
                params.get(k) for k in self._PARTITION_KEYS
            ):
                wants_grouping = True
                grouping_params = params
                if any(t in kind for t in self._HEAP_TOKENS):
                    min_per = self._MIN_PER_HEAP
        if not wants_grouping:
            return

        import dataclasses
        for i, a in enumerate(asset_descs):
            props = dict(a.properties or {})
            variants = props.get("variants")
            if not isinstance(variants, (list, tuple)) or len(variants) < 2:
                continue  # not a partition-value carrier
            distinct = list(dict.fromkeys(str(v) for v in variants))
            available = len(distinct)
            requested = self._intent_requested_subset(grouping_params, distinct)
            if requested is not None:
                distinct = requested
            needed = min_per * len(distinct)
            print(
                f"[intent][provision] handle={a.handle_name} "
                f"variants_available={available} "
                f"requested={len(distinct) if requested is not None else 'all'} "
                f"provisioned={len(distinct)} min_per={min_per}",
                file=sys.stderr, flush=True,
            )
            # Never shrink a larger declared count; round-robin keeps each value >= min_per.
            target = max(needed, int(a.count or 1))
            assignment = [distinct[j % len(distinct)] for j in range(target)]
            props["partition_assignment"] = assignment
            props["min_per_group"] = min_per
            # AssetDescriptor is frozen; count > 1 needs a list handle (container_attr).
            asset_descs[i] = dataclasses.replace(
                a, count=len(assignment), properties=props,
                container_attr=a.container_attr or a.handle_name,
            )

    def _provision_for_scene_fixtures(
        self,
        asset_descs: List[AssetDescriptor],
        decls: Sequence[Any],
        manifest: Any,
    ) -> None:
        """Add a scene-fixture descriptor for each unknown relation reference, in place.

        Only for native-preset domains: a word such as "sink" names a fixture
        of the scene, bound by name at boot (an unknown word raises KeyError at
        reset). Otherwise the user's named fixture would be dropped.
        """
        preset = str(getattr(manifest, "preset", "") or "").strip()
        if not preset:
            return
        try:
            from robocommons.core.framework import active_framework
            if not callable(getattr(active_framework(),
                                    "scene_for_preset", None)):
                return
        except Exception:
            return
        from robocommons.core.compiler.spec_builder import _RELATION_PARAMS
        from robocommons.core.compiler.constraint_templates import match_asset
        for decl in decls:
            kind = str(getattr(decl, "kind", "") or "")
            slots = _RELATION_PARAMS.get(kind)
            if not slots:
                continue
            params = getattr(decl, "params", None) or {}
            for slot in slots:
                ref = params.get(slot)
                refs = ref if isinstance(ref, (list, tuple)) else [ref]
                for r in refs:
                    if not isinstance(r, str) or not r.strip():
                        continue
                    s = r.strip()
                    if s.startswith("self."):
                        s = s[5:]
                    if s.startswith("all_"):
                        s = s[4:]
                    if any(a.handle_name == s or a.role == s
                           for a in asset_descs):
                        continue
                    if match_asset(s, asset_descs) is not None:
                        continue
                    word = s.lower()
                    print(f"[intent][provision-fixture] word={word!r} "
                          f"kind={kind} slot={slot} -> scene_native "
                          f"candidate (name-bound at boot)",
                          file=sys.stderr, flush=True)
                    asset_descs.append(AssetDescriptor(
                        cls=word, count=1,
                        # scene_fixture: derive_layout must not move a welded
                        # fixture. role=word because roles must be unique.
                        properties={"scene_fixture": True}, role=word,
                        handle_name=word))

    def _provision_for_instance_suffixes(
        self,
        asset_descs: List[AssetDescriptor],
        decls: tuple,
    ) -> None:
        """Provision the k-th instances named as ``<handle>_k`` in decl params, in place.

        Lets one class appear as distinct members ("a slice of toast on another
        slice"). A registered class grows its count to the highest k; an
        xml_path asset is cloned per suffix, since each donor body needs its own
        name. Existing handles are left alone. Must run before _expand_constraints.
        """
        import dataclasses
        import re
        existing = {a.handle_name for a in asset_descs}
        refs: List[str] = []
        for decl in decls:
            params = getattr(decl, "params", None) or {}
            for v in params.values():
                for x in (v if isinstance(v, (list, tuple)) else [v]):
                    if isinstance(x, str) and x.strip():
                        s = x.strip()
                        if s.startswith("self."):
                            s = s[5:]
                        refs.append(s)
        for ref in refs:
            m = re.fullmatch(r"([a-z][a-z0-9_]*?)_(\d+)", ref)
            if not m or ref in existing:
                continue
            from robocommons.core.compiler.constraint_templates import match_asset
            base = (next((a for a in asset_descs
                          if a.handle_name == m.group(1)), None)
                    or match_asset(m.group(1), asset_descs))
            if base is None:
                continue
            if not (base.properties or {}).get("xml_path"):
                desired = int(m.group(2))
                if desired > int(base.count or 1):
                    i = asset_descs.index(base)
                    asset_descs[i] = dataclasses.replace(
                        base, count=desired,
                        container_attr=base.container_attr or base.handle_name)
                    print(
                        f"[intent][provision-instance] handle={base.handle_name} "
                        f"count={desired} (registered instances)",
                        file=sys.stderr, flush=True,
                    )
                continue
            # cls=ref: an xml_path donor's cls is its body name, which must be unique.
            asset_descs.append(dataclasses.replace(
                base, cls=ref, count=1, handle_name=ref, role=ref,
                container_attr=""))
            existing.add(ref)
            print(
                f"[intent][provision-instance] handle={ref} "
                f"cloned_from={base.handle_name} (xml_path donor)",
                file=sys.stderr, flush=True,
            )

    def _provision_for_property_assignments(
        self,
        asset_descs: List[AssetDescriptor],
        decls: tuple,
    ) -> None:
        """Turn per-instance variant maps in decl params into ``partition_assignment``, in place.

        A map such as ``{cube: blue, cube_2: red}`` counts only when every key
        resolves to one variant-carrying asset and every value is one of its
        declared variants. Conflicting or partial maps are ignored.
        """
        import dataclasses
        from robocommons.core.compiler.constraint_templates import match_asset

        assigned: Dict[int, Dict[int, str]] = {}
        conflicted = set()

        def record(mapping: Dict[str, str]) -> None:
            """Merge one ref->variant map when it resolves unambiguously."""
            pairs = []
            for ref, value in mapping.items():
                if not isinstance(ref, str) or not isinstance(value, str):
                    return
                clean = ref.removeprefix("self.").removeprefix("all_")
                base = re.sub(r"_\d+$", "", clean)
                asset = match_asset(base, asset_descs)
                if asset is None:
                    return
                variants = [str(v) for v in
                            ((asset.properties or {}).get("variants") or [])]
                canonical = next((v for v in variants
                                  if v.lower() == value.lower()), None)
                if canonical is None:
                    return
                suffix = re.search(r"_(\d+)$", clean)
                pairs.append((asset_descs.index(asset),
                              int(suffix.group(1)) if suffix else 1,
                              canonical))
            if not pairs or len({i for i, _, _ in pairs}) != 1:
                return
            asset_i = pairs[0][0]
            if asset_i in conflicted:
                return
            target = assigned.setdefault(asset_i, {})
            for _, index, value in pairs:
                if index in target and target[index].lower() != value.lower():
                    # One handle given two values: do not guess, drop the asset's map.
                    assigned.pop(asset_i, None)
                    conflicted.add(asset_i)
                    return
                target[index] = value

        for decl in decls:
            params = getattr(decl, "params", None) or {}
            for mapping in params.values():
                if not isinstance(mapping, dict) or not mapping:
                    continue
                record(mapping)

            # Scalar selectors (``prop_color=blue`` + ``prop=cube``, or
            # ``color=blue`` + ``props=[...]``) bind by the key's prefix.
            for key, value in params.items():
                if not isinstance(value, str):
                    continue
                stem = key.rsplit("_", 1)[0] if "_" in key else ""
                # A bare selector applies to the subject (prop/props) only, or
                # it would conflict with e.g. ``reference_color`` on the anchor.
                preferred = ({stem, stem + "s"} if stem
                             else {"prop", "props"})
                for asset in asset_descs:
                    variants = [str(v) for v in
                                ((asset.properties or {}).get("variants") or [])]
                    canonical = next((v for v in variants
                                      if v.lower() == value.lower()), None)
                    if canonical is None:
                        continue
                    refs: List[str] = []
                    for ref_key, raw_refs in params.items():
                        if (ref_key == key or (preferred
                                and ref_key not in preferred
                                and not (stem and ref_key.startswith(
                                    stem + "_")))):
                            continue
                        candidates = raw_refs if isinstance(raw_refs, (list, tuple)) \
                            else [raw_refs]
                        for ref in candidates:
                            if not isinstance(ref, str):
                                continue
                            clean = ref.removeprefix("self.").removeprefix("all_")
                            base = re.sub(r"_\d+$", "", clean)
                            if match_asset(base, asset_descs) is asset:
                                refs.append(ref)
                    if refs:
                        record({ref: canonical for ref in refs})

        for asset_i, values in assigned.items():
            asset = asset_descs[asset_i]
            count = max(int(asset.count or 1), max(values))
            if set(values) != set(range(1, count + 1)):
                continue  # partial map: never invent the missing values
            props = dict(asset.properties or {})
            props["partition_assignment"] = [values[i] for i in range(1, count + 1)]
            asset_descs[asset_i] = dataclasses.replace(
                asset, count=count, properties=props,
                container_attr=asset.container_attr or asset.handle_name,
            )
            print(
                f"[intent][provision-properties] handle={asset.handle_name} "
                f"assignment={props['partition_assignment']}",
                file=sys.stderr, flush=True,
            )

    def _provision_for_cardinality(
        self,
        asset_descs: List[AssetDescriptor],
        goal_decls: tuple,
    ) -> None:
        """Grow the referenced asset to a decl's ``params.count``, in place; never shrink.

        Only for kinds whose template accepts ``count``. A scene_native asset
        is not special-cased; task_ir rejects count > 1 for it later.
        """
        import dataclasses
        from robocommons.core.compiler.constraint_templates import match_asset
        for decl in goal_decls:
            params = getattr(decl, "params", None) or {}
            try:
                n = int(params.get("count"))
            except (TypeError, ValueError):
                continue
            if n <= 1:
                continue
            kind = str(getattr(decl, "kind", "") or "")
            try:
                if "count" not in get_template(kind).optional_fields:
                    continue  # count is not part of this kind's vocabulary
            except Exception:
                continue
            ref = params.get("props") or params.get("prop")
            refs = list(ref) if isinstance(ref, (list, tuple)) else [ref]
            refs = [x.strip() for x in refs
                    if isinstance(x, str) and x.strip()]
            if not refs:
                continue
            target_indices = set()
            for s in refs:
                if s.startswith("self."):
                    s = s[5:]
                if s.startswith("all_"):
                    s = s[4:]
                # foo, foo_2, ... all name one descriptor with count=N.
                base = re.sub(r"_\d+$", "", s)
                target_i = next((i for i, a in enumerate(asset_descs)
                                 if a.handle_name in (s, base)
                                 or a.role in (s, base)), None)
                if target_i is None:
                    a = match_asset(base, asset_descs)
                    if a is not None:
                        target_i = asset_descs.index(a)
                if target_i is not None:
                    target_indices.add(target_i)
            # Across classes the count is a total, not N each; leave it to later gates.
            if len(target_indices) != 1:
                continue
            target_i = target_indices.pop()
            a = asset_descs[target_i]
            highest_suffix = max(
                [int(m.group(1)) for s in refs
                 if (m := re.search(r"_(\d+)$", s))] or [1])
            desired = max(n, len(refs), highest_suffix)
            if desired <= int(a.count or 1):
                continue  # never shrink a larger provisioned/declared count
            print(
                f"[intent][provision-count] handle={a.handle_name} "
                f"kind={kind} count={desired} (was {a.count})",
                file=sys.stderr, flush=True,
            )
            # count > 1 needs a list handle.
            asset_descs[target_i] = dataclasses.replace(
                a, count=desired,
                container_attr=a.container_attr or a.handle_name,
            )

    def _provision_for_labeled_sequence(
        self,
        asset_descs: List[AssetDescriptor],
        intent: str,
        predicates: Sequence[Any] = (),
    ) -> None:
        """Point sequence predicates at the labelled asset and size it to the word, in place.

        A labelled asset (one whose idiom marks declare identity_check and
        orientation) carries one label per body, so a K-letter word needs K
        instances, recorded in ``label_assignment``. The word comes from a
        predicate's sequence param, else from the intent, uppercased. No-op
        without a sequence predicate or a word.
        """
        # Sequence predicates are found by template metadata; one may carry no
        # word yet still needs the retarget below.
        _seq_carrier = lambda _p: any(
            isinstance(getattr(_p, "params", None), dict)
            and _p.params.get(_k)
            for _k in _sequence_param_names(getattr(_p, "kind", "") or ""))
        spelling = [
            _p for _p in (predicates or ())
            if _sequence_param_names(getattr(_p, "kind", "") or "")
            or _seq_carrier(_p)
        ]
        # The word is optional; it sets the count and labels.
        word = (_word_from_spelling_predicate(predicates)
                or _target_sequence_from_intent(intent))
        if not spelling and not word:
            return
        try:
            from robocommons.assets.capability import idiom_roles
            from robocommons.assets.resolve import resolve_prop_class
            from robocommons.core.compiler.constraint_templates import match_asset
        except Exception:
            return
        import dataclasses
        qualified = []
        for i, a in enumerate(asset_descs):
            # Labelled assets are found by their own @authoring_idiom marks, not by name.
            try:
                _cls, _ = resolve_prop_class(a.cls)
                roles = idiom_roles(_cls) if _cls is not None else {}
            except Exception:
                roles = {}
            if "identity_check" not in roles or "orientation" not in roles:
                continue
            qualified.append((i, a, roles))

        # Keep each predicate on the readable asset it originally named, so
        # multi-asset domains do not let one readable class win for all.
        targets: Dict[int, List[Any]] = {}
        qualified_indices = {i for i, _, _ in qualified}
        for pred in spelling:
            params = getattr(pred, "params", None) or {}
            ref = params.get("props")
            if not isinstance(ref, str):
                continue
            clean = ref.removeprefix("self.").removeprefix("all_")
            # Prefer an exact handle (a cloned donor); an index into a list
            # asset cannot be expressed by this check, so it raises.
            asset = next((a for a in asset_descs
                          if clean in (a.handle_name, a.role)), None)
            suffix = re.search(r"_\d+$", clean)
            if asset is None and suffix:
                base = re.sub(r"_\d+$", "", clean)
                if match_asset(base, asset_descs) is not None:
                    raise ValueError(
                        f"indexed sequence selector {ref!r} cannot preserve "
                        "instance identity; use a distinct measured selector"
                    )
            if asset is None:
                asset = match_asset(clean, asset_descs)
            if asset is None:
                continue
            index = asset_descs.index(asset)
            if (index not in qualified_indices and ref.startswith("all_")
                    and len(qualified) == 1):
                # A generic all_<x> may match an unlabelled sibling; with one
                # labelled asset, that asset is the only valid target.
                index = qualified[0][0]
            if index in qualified_indices:
                targets.setdefault(index, []).append(pred)
        # A word with no predicate is only safe with exactly one labelled asset.
        if not spelling and word and len(qualified) == 1:
            targets[qualified[0][0]] = []

        for i, a, roles in qualified:
            selected = targets.get(i)
            if selected is None:
                continue
            asset_word = (_word_from_spelling_predicate(selected) or word)
            # .upper() assumes A-Z glyphs; use an asset-declared
            # alphabet if a non-letter labelled asset ships.
            labels = list(asset_word.upper()) if asset_word else None
            # (1) Always retarget props at this labelled collection: only it
            # defines identity_check, and a generic all_cubes could match an
            # unlabelled sibling and crash at spawn. Runs before cardinality
            # provisioning so that sizes this asset.
            _ref = f"all_{a.handle_name}"
            for _p in selected:
                _pa = getattr(_p, "params", None)
                if isinstance(_pa, dict):
                    _pa["props"] = _ref
                    # Stamp the asset's idiom method names and labels, so all
                    # consumers read the same data instead of naming methods.
                    _pa.setdefault("verify", roles["identity_check"])
                    _pa.setdefault("orient", roles["orientation"])
                    if "identity" in roles:
                        _pa.setdefault("identity", roles["identity"])
                    own_word = _word_from_spelling_predicate((_p,))
                    if own_word:
                        _pa.setdefault("labels", list(own_word.upper()))
                    elif labels:
                        _pa.setdefault("labels", list(labels))
                    elif isinstance((a.properties or {}).get(
                            "label_assignment"), list):
                        _pa.setdefault(
                            "labels",
                            [str(x) for x in a.properties["label_assignment"]])
            # (2) With a word: one instance per character.
            if labels:
                props = dict(a.properties or {})
                props.setdefault("label_verifier", roles["identity_check"])
                props.setdefault("label_orienter", roles["orientation"])
                target = max(int(a.count or 1), len(labels))
                if target == len(labels):
                    props["label_assignment"] = list(labels)
                else:
                    # Extra instances stay unlabelled (e.g. A, B plus "another
                    # letter block"); never invent their glyphs.
                    props["required_labels"] = list(labels)
                print(
                    f"[intent][provision-seq] handle={a.handle_name} cls={a.cls} "
                    f"word={''.join(labels)!r} count={target} (was {a.count})",
                    file=sys.stderr, flush=True,
                )
                asset_descs[i] = dataclasses.replace(
                    a, count=target, properties=props,
                    container_attr=a.container_attr or a.handle_name,
                )

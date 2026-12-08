# Compose a missing form or repeated instance

A live census establishes what the current scene contains; it does not exhaust
the native registry or asset library. First compare the missing property/count
against compatible native assets, constructor variants or scene configuration.
Donor composition is an available construction route, not a required replacement
for native asset APIs.

For the shared donor path, create each required MJCF in unique permitted scratch
before spawning anything that imports it. Reuse source-backed geometry and the
native material/texture convention; change only the requested property.
Source trees stay read-only. Inspect renderer/resource limits for the chosen
composition rather than assuming another asset's texture budget.

The current export contract requires one schema asset entry per instance with an
absolute `xml_path`, distinct instance names, and corresponding `donor_sources=`
pairs. Preserve declared class strings and the exact XML paths in emitted code.
For plain multiplicity, the same native source XML can supply distinct donor pairs;
distinct handles must not restrict property-based eligibility.

Donor asset files must be absolute too. An attached child's mesh/texture files stay
relative to its own MJCF directory, and robot attach and export reload the scene
through `MjSpec.to_xml()`, which drops that directory. Before `attach_body`, set
`m.file = os.path.join(child.modelfiledir, child.meshdir, m.file)` for each
`child.meshes` entry, and likewise textures with `child.texturedir`.

An uninstalled library object (for example an objaverse uid) is installed with the
`install_native_asset` MCP tool. Bash and task code run without network access.

Probe the composed result: required bodies/parts and properties, physical
placement/settling, captures and actual exported dependency resolution. A generated
lookalike or successful XML parse does not establish the requested affordance.
Keep donor artifacts needed at runtime in declared exports; lost scratch paths
are not portable resources.

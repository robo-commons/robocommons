# Adding a Framework

RoboCommons talks to a simulation framework through an adapter class called a **descriptor**. It tells RoboCommons how to boot a scene, find objects, step the simulator and check success. RoboCommons ships descriptors for RoboEval, LIBERO and MolmoSpaces, and can connect to other frameworks built on **MuJoCo**. Frameworks built on other simulators (Isaac Sim, SAPIEN, PyBullet, CoppeliaSim) are not supported in this release.

## Choose an approach

| Your framework | What you write | Where to start |
|---|---|---|
| A fork or new scene set of RoboEval, LIBERO or MolmoSpaces that keeps the original's package names and APIs | Only a domain file with `framework: roboeval`, `libero` or `molmospaces`. For a fork in another folder, point `ROBOEVAL_REPO_ROOT`, `LIBERO_REPO_ROOT` or `MOLMOSPACES_REPO_ROOT` at it. A fork that renames packages or changes APIs needs a descriptor that subclasses the original (below). | [Writing a domain file](task_generation.md#writing-a-domain-file) |
| A MuJoCo framework whose examples build an environment with one constructor call, or a `make()` call whose keyword arguments pick the scene | A domain file that points at the framework's classes and examples. RoboCommons generates the descriptor. A framework that picks scenes only by a registered environment ID, such as `make("Stack-v0")`, needs a hand-written descriptor to switch between IDs. | [Generate a descriptor](#generate-a-descriptor), using RoboCasa |
| A MuJoCo framework that needs custom setup, such as a hard-coded arena, two robot arms, or a scene built outside Python | A descriptor class you write yourself, named in the domain file | [Write a descriptor by hand](#write-a-descriptor-by-hand) |

If you are not sure, try generating one first. When generation cannot complete the descriptor, the onboarding agent stops and names the parts it could not fill.

## Generate a descriptor

This walkthrough uses **RoboCasa**, which RoboCommons connects to with no patches and no hand-written adapter code.

### 1. Install the framework and RoboCommons together

Install the framework in its own Conda environment, then install RoboCommons into the same environment. For RoboCasa:

```bash
# Fetch RoboEval for its YCB download tools
git submodule update --init thirdparty/RoboEval

# Clone robosuite and RoboCasa next to the robocommons checkout, at the tested commits
git clone https://github.com/ARISE-Initiative/robosuite ../robosuite
git -C ../robosuite checkout 85abee228d1c43ab1939bce33028099945d453b4
git clone https://github.com/robocasa/robocasa ../robocasa
git -C ../robocasa checkout b4684e6ee37d377cc392e98302a6b916d588b415

conda create -n robocommons-robocasa python=3.11 pip -y
conda activate robocommons-robocasa
# RoboCasa pins its own MuJoCo (3.3.1) and NumPy (2.2.5)
python -m pip install -e ../robosuite -e ../robocasa -e .

# RoboCasa's own setup, then the YCB objects
python ../robocasa/robocasa/scripts/setup_macros.py
python ../robocasa/robocasa/scripts/download_kitchen_assets.py
python thirdparty/RoboEval/tools/ycb_downloader.py
python thirdparty/RoboEval/tools/ycb_converter.py
```

### 2. Write a domain file with discovery pointers

Create a folder for the domain and add a `manifest.yaml`. Instead of `framework:`, add a `metadata` block that tells the onboarding agent where to look:

| Key | What to point at |
|---|---|
| `framework_env_class` | The framework's environment class, as `module:Class`. Required. |
| `framework_prop_classes` | Classes used to load movable objects. |
| `framework_surface_class` | The class for work surfaces such as counters. |
| `framework_example_roots` | Folders of example tasks the agent can learn from. |

The shipped [`kitchen_robocasa` manifest](../robocommons/domains/kitchen_robocasa/manifest.yaml) sets these RoboCasa-specific fields; its objects and workspace follow the usual format:

```yaml
name: kitchen_robocasa
preset: layout7-style4
robot: PandaOmron
metadata:
  framework_env_class: robocasa.environments.kitchen.kitchen:Kitchen
  framework_example_roots:
    - ./examples
  framework_prop_classes:
    - robocasa.models.objects.objects:MJCFObject
  framework_surface_class: robocasa.models.fixtures.counter:Counter
```

See [Writing a domain file](task_generation.md#writing-a-domain-file) for every field.

### 3. Generate the descriptor

Draft the descriptor and list what is still missing:

```bash
# Crawl the framework, write robocommons_descriptor.py next to manifest.yaml, and report any gaps
python -m robocommons.frameworks.onboarding.auto_register robocommons/domains/kitchen_robocasa/manifest.yaml
```

It prints `{"ok": ..., "spec": ..., "gaps": [...]}`. `spec` is the descriptor's `module:Class` name. A non-empty `gaps` list (with exit status 1) is normal for a new framework; the next command fills the gaps. If nothing is printed, read the error above it, for example a wrong manifest path.

Then start authoring. If the descriptor still has gaps, RoboCommons first runs an onboarding agent that fills them from the framework's code, then generates a task you can use in the next step:

```bash
robocommons-author --domain kitchen_robocasa -i
```

### 4. Verify the descriptor

```bash
# Check the generated descriptor against the framework contract
python -c '
from robocommons.core.framework import validate_descriptor
res = validate_descriptor("robocommons.domains.kitchen_robocasa.robocommons_descriptor:KitchenRobocasaDescriptor")
assert res["ok"], res["errors"]
'

# Re-validate a generated task bundle through the adapter.
# The first argument is the adapter class, the second a bundle folder from step 3.
python scripts/check_native_tools.py \
  robocommons.domains.kitchen_robocasa.robocommons_descriptor:KitchenRobocasaDescriptor \
  results/sessions/SESSION_ID/TASK_NAME
```

For the first argument, run the `auto_register` command from step 3 again and use the `spec` from the run that reports `"ok": true`. The second argument is the task folder that `robocommons-author` printed. If your domain folder is outside the robocommons checkout, first add the folder that contains the spec's top-level package (the part before the first `.`) to `PYTHONPATH`.

The generated `robocommons_descriptor.py` belongs to your machine: it is rebuilt from the domain file's `metadata` pointers, so it is not committed (see `.gitignore`). If you change a pointer, delete the file and run step 3 again. Hand edits are lost when the file is regenerated, so put lasting changes in the domain file or switch to a hand-written descriptor.

Once the descriptor passes, the new framework works with every command in [Task Generation](task_generation.md).

## Write a descriptor by hand

Use this route when the framework builds its scene in a way the generator cannot follow.

1. **Start from the closest shipped descriptor.** The protocol and its optional members are in [`robocommons/core/framework.py`](../robocommons/core/framework.py) (`FrameworkDescriptor`, `OPTIONAL_MEMBERS`). Complete examples are in [`robocommons/frameworks/`](../robocommons/frameworks/) for RoboEval, LIBERO and MolmoSpaces. A fork can subclass the original descriptor and override only what changed.
2. **Make it importable** from the framework's environment, for example by running `python -m pip install -e .` in your package's folder.
3. **Name it in the domain file.** Any `module:Class` path works, and RoboCommons code does not need to change:

   ```yaml
   name: my_framework_tabletop
   framework: my_package.descriptor:MyFrameworkDescriptor
   preset: tabletop
   assets:
     - class: table
       role: surface
     - class: Mug
       role: prop
   ```

4. **Check its shape**, then verify it as in [step 4 above](#4-verify-the-descriptor):

   ```bash
   python -c '
   from robocommons.core.framework import validate_descriptor
   res = validate_descriptor("my_package.descriptor:MyFrameworkDescriptor")
   assert res["ok"], res["errors"]
   '
   ```

## When is a framework connected?

A descriptor that passes `validate_descriptor` has the right shape. That alone does not show that the scene contains the intended robot, that goals can be scored, or that saved tasks load in the framework. Treat a framework as connected when all of these pass in its environment:

1. `robocommons-author --domain path/to/manifest.yaml --check`
2. One generated task that passes all six checks, for example `robocommons-author --domain path/to/manifest.yaml --prompt "Put the mug on the table"`
3. `python scripts/check_native_tools.py SPEC TASK_FOLDER` on that task

Write down which goal kinds work and which do not.

## Contributing a framework to this repository

Open a pull request with the domain file under `robocommons/domains/<domain>/`, the descriptor under `robocommons/frameworks/<name>/` if you wrote one (plus a line in `_NAMED_DESCRIPTORS` in `robocommons/core/framework.py` so domain files can say `framework: <name>`), and `requirements/<name>.txt` pinning the framework's commit. Add a patch under `thirdparty/patches/` only if the framework needs a source change. In the pull request, give the framework's source and commit, how to download its assets, which goal kinds work, and the output of [the checks above](#when-is-a-framework-connected).

<p align="center">
  <img src="docs/images/banner.jpg" alt="RoboCommons: Open, Evolving Evaluation for Generalist Robot Policies" width="100%"/>
</p>

<p align="center">
  <a href="https://robo-commons.github.io/"><b>Website</b></a> ·
  <a href="https://robo-commons.github.io/static/robocommons.pdf"><b>Paper</b></a> ·
  <a href="https://robo-commons.github.io/tasks.html"><b>Tasks</b></a> ·
  <a href="https://robo-commons.github.io/leaderboard.html"><b>Leaderboard</b></a>
</p>

Generalist robot policies keep gaining capabilities, but their evaluation is still tied to fixed benchmarks that test only what their designers anticipated. **RoboCommons** is a language-driven harness for open-ended evaluation. You describe the behavior you want to test, and RoboCommons handles the framework-specific task implementation. It generates executable, verified tasks in existing manipulation frameworks and collects them in a task bank that keeps growing, so evaluation can keep pace with the policies it tests.

RoboCommons supports three frameworks: **[RoboEval](https://github.com/robo-commons/RoboEval)**, **[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)** and **[MolmoSpaces](https://github.com/allenai/molmospaces)**.

| 300+ | 3 | 98.5% | 121,191 | 83.4 |
| :---: | :---: | :---: | :---: | :---: |
| executable tasks generated from language | manipulation frameworks, one authoring workflow | of verified tasks judged correct by human reviewers | evaluation episodes across 63 leaderboard entries | System Usability Scale score (out of 100) in a 26-participant study |

<div align="center">
  <img src="docs/images/overview.jpg" alt="Language requests become tasks in MolmoSpaces, LIBERO and RoboEval" width="800"/>
</div>

## Key Features

- **Language in, framework-native task out**: Pick a domain (a framework, scene and set of objects) and describe the behavior to evaluate, for example *"put the banana on the plate in the sink"*. A Claude Code agent with simulator tools writes the success check and a randomized starting layout in the framework's own task format.
- **Three frameworks, one workflow**: The same commands work for RoboEval, LIBERO and MolmoSpaces, and each task runs in its framework's own simulator.
- **Automatic verification**: Before a task is marked as validated, it must load and reset in the simulator, settle without unintended overlaps, stay within the robot's reach, and have a success check that is true in a staged goal state and false at the start under different random seeds. Failed checks are repaired and rerun. In the paper, human reviewers judged 98.5% of verified tasks correct.
- **You stay in control**: Interactive mode shows the plan before any code is written and the result afterwards, and you can steer a finished task with a follow-up request.
- **Extensible**: Write your own domain in a short YAML file, or connect another MuJoCo framework with an onboarding agent that reads its code.

## Getting Started

You need:

- x86-64 Linux or macOS with `git` and [Conda](https://github.com/conda-forge/miniforge) (Miniforge recommended)
- [Claude Code](https://code.claude.com/docs/en/setup) 2.1.280 or newer, signed in with a Claude subscription. RoboCommons uses it to write tasks.
- On Linux only: `bubblewrap` and `socat` for Claude Code's sandbox, plus a C compiler and kernel headers for building `evdev`: `sudo apt-get install bubblewrap socat build-essential linux-libc-dev` on Debian or Ubuntu. On Ubuntu, also follow the sandbox guide's [AppArmor step](https://code.claude.com/docs/en/sandboxing#add-an-apparmor-profile-for-bubblewrap).

| Framework | Domains | Environment | Python | Simulator |
|---|---|---|---|---|
| RoboEval | `blocks`, `kitchen` | `robocommons-roboeval` | 3.10 | MuJoCo 3.3.3 |
| LIBERO | `kitchen_libero` | `robocommons-libero` | 3.10 | MuJoCo 2.3.7, robosuite 1.4.0 |
| MolmoSpaces | `kitchen_molmo` | `robocommons-molmo` | 3.11 | MuJoCo 3.5 |

Each framework pins its own MuJoCo and NumPy versions, so each gets its own Conda environment. Set up only the frameworks you need, and run every command from the root of your checkout.

### 1. Clone RoboCommons

```bash
git clone https://github.com/robo-commons/robocommons.git
cd robocommons
```

### 2. Set up rendering and Claude Code

Add the lines for your platform to your shell profile:

```bash
# macOS
export MUJOCO_GL=glfw

# Linux
export MUJOCO_GL=egl                          # headless machine; on a desktop, glfw also works
export ROBOCOMMONS_SANDBOX_MEMORY_MB=49152
```

On Linux, GPU drivers reserve tens of GB of virtual address space while the simulator uses only a few GB of memory, so the default per-run limit makes validation fail with `Could not allocate memory` or hang. `49152` clears the largest scene, a MolmoSpaces kitchen.

Then sign in to Claude Code once:

```bash
claude --version          # needs 2.1.280 or newer
claude                    # run /login with your Claude subscription, then exit
```

On a headless machine, run `claude setup-token` and export the token as `CLAUDE_CODE_OAUTH_TOKEN`; do the same if generation reports no subscription sign-in after `/login` (for example with a custom `CLAUDE_CONFIG_DIR`). RoboCommons needs subscription sign-in, so unset `ANTHROPIC_API_KEY`.

### 3. Set up a framework

Each block ends with `--check`, which imports the framework, confirms that the files the domain declares exist and checks that the simulation tool server can be built. It does not start Claude.

**RoboEval**

```bash
git submodule update --init thirdparty/RoboEval
git -C thirdparty/RoboEval submodule update --init thirdparty/mujoco_menagerie thirdparty/tsr

conda create -n robocommons-roboeval python=3.10 pip -y
conda activate robocommons-roboeval
python -m pip install -r requirements/roboeval.txt

# YCB objects for the kitchen domain. Rerun both if the check reports missing files.
python thirdparty/RoboEval/tools/ycb_downloader.py
python thirdparty/RoboEval/tools/ycb_converter.py

robocommons-author --domain blocks --check
robocommons-author --domain kitchen --check
```

**LIBERO** (on Linux, LIBERO's robosuite replaces `glfw` with `egl`, so a Linux desktop that uses `glfw` should set `MUJOCO_GL=glx` before these steps)

```bash
git submodule update --init thirdparty/LIBERO
git -C thirdparty/LIBERO apply ../patches/libero-native.patch

conda create -n robocommons-libero python=3.10 pip -y
conda activate robocommons-libero
python -m pip install -r requirements/libero.txt

robocommons-author --domain kitchen_libero --check
```

The patch keeps the object samplers RoboCommons passes in when LIBERO rebuilds a scene. RoboCommons writes `~/.libero/config.yaml` on first use (set `LIBERO_CONFIG_PATH` to keep it elsewhere).

**MolmoSpaces** (x86-64 Linux or Apple Silicon only: `decord` has no ARM64 Linux build and PyTorch 2.7 has no Intel Mac build)

```bash
git submodule update --init thirdparty/molmospaces
git -C thirdparty/molmospaces apply ../patches/molmospaces-native.patch

conda create -n robocommons-molmo python=3.11 pip -y
conda activate robocommons-molmo
python -m pip install -r requirements/molmospaces.txt

# Where MolmoSpaces stores scenes and objects (add both to your shell profile)
export MLSPACES_CACHE_DIR="$HOME/.cache/molmo-spaces-resources"
export MLSPACES_ASSETS_DIR="$HOME/.cache/molmo-spaces-assets"

# Download the FloorPlan1 kitchen and the objects kitchen_molmo lists
python -m molmo_spaces.molmo_spaces_constants
python scripts/install_molmospaces_assets.py

robocommons-author --domain kitchen_molmo --check
```

The patch lets an episode set the robot's mount height to the measured work surface. For your own MolmoSpaces domain, pass its file: `python scripts/install_molmospaces_assets.py path/to/domain.yaml`.

To check whether a patch is already applied, run for example `git -C thirdparty/LIBERO apply --reverse --check ../patches/libero-native.patch`. To use a framework checkout outside `thirdparty/`, see `*_REPO_ROOT` in the [environment variables](docs/task_generation.md#environment-variables).

## Generate Tasks

Activate the environment of the framework you want and pick a domain.

```bash
# Interactive: review the plan before any code is written and the result afterwards
conda activate robocommons-molmo
robocommons-author --domain kitchen_molmo -i

# One-shot, one per framework
conda activate robocommons-roboeval && robocommons-author --domain blocks --prompt "Stack the red cube on the blue cube"
conda activate robocommons-libero   && robocommons-author --domain kitchen_libero --prompt "Put the ketchup in the basket"
conda activate robocommons-molmo    && robocommons-author --domain kitchen_molmo --prompt "Put the apple on the plate"

# Change the most recent task
robocommons-author --domain kitchen_molmo --modify "Also place the mug beside the plate"

# Search your saved tasks
robocommons-search "apple on plate"
```

Each task is saved to `results/sessions/<session_id>/<TaskName>/` with its code, plan, start and goal renders, and validation results. The [Task Generation Guide](docs/task_generation.md) covers every option, the checks, the saved files and search.

## Use Your Own Domain

A domain file names the framework, the scene, the objects the agent may use and where it may place them. This is [`examples/manifests/roboeval_tabletop.yaml`](examples/manifests/roboeval_tabletop.yaml), with comments added:

```yaml
name: example_roboeval_tabletop  # lowercase letters, digits and underscores
framework: roboeval              # roboeval, libero or molmospaces
preset: bimanual_setup           # a scene from that framework
description: Tabletop manipulation with colored cubes, a plate and a banana.
assets:                          # the objects the agent may use
  - class: Table                 # a framework class or a scene fixture name
    role: surface                # surface, container, prop, tool or target_zone
  - class: ColoredCube
    role: prop
    count: 3
    variants: [red, blue, green]
  - class: Plate
    role: prop
  - class: YcbBanana
    role: prop
    xml_path: ycb/011_banana/model.xml   # an MJCF file, relative to the framework's asset folder
workspace:                       # where objects may be placed, in metres
  x_range: [0.30, 0.88]
  y_range: [-0.30, 0.30]
  reference_frame: world
```

```bash
conda activate robocommons-roboeval
robocommons-author --domain examples/manifests/roboeval_tabletop.yaml --check
robocommons-author --domain examples/manifests/roboeval_tabletop.yaml -i
```

Copy the example for your framework from [`examples/manifests/`](examples/manifests) and edit it. The [guide](docs/task_generation.md#writing-a-domain-file) lists every field.

## Add a Framework

RoboCommons talks to a framework through an adapter class, a *descriptor*. MuJoCo frameworks can be connected in three ways:

- **A fork of RoboEval, LIBERO or MolmoSpaces** that keeps the original's package names and APIs needs only a domain file.
- **Generated**: point a domain file at the framework's environment class and examples. RoboCommons drafts the descriptor, and an onboarding agent completes it the first time you run `robocommons-author` on that domain.
- **Hand-written**: write the class in your own package and name it in the domain file as `framework: your_package.module:YourDescriptor`.

Frameworks built on other simulators, such as Isaac Sim or SAPIEN, are not supported in this release. [Adding a Framework](docs/framework_onboarding.md) walks through RoboCasa as an example.

<details>
<summary>Code layout</summary>

```
robocommons/cli/            robocommons-author: loads the domain, runs a session, prints the result
robocommons/authoring/      the Claude Code agent, its prompts and the generation loop
robocommons/core/           scene assembly, placement, the task compiler and the sandbox
robocommons/tools/          the simulator tools the agent calls (MCP server)
robocommons/validation/     the six checks, run in a resource-limited subprocess
robocommons/frameworks/     one descriptor per framework, plus framework onboarding
robocommons/domains/        shipped domains and the domain-file schema
robocommons/bank/           saved-task bundles and robocommons-search
robocommons/skills/         the skills and role agents the Claude Code agent loads
scripts/                    tool-server launcher, MolmoSpaces downloads, saved-task re-check
thirdparty/                 framework submodules and the LIBERO and MolmoSpaces patches
```

</details>

## License

RoboCommons is released under the [MIT License](LICENSE). The frameworks in `thirdparty/` keep their own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

```bibtex
@article{robocommons2026,
  title   = {RoboCommons: Open, Evolving Evaluation for Generalist Robot Policies},
  author  = {Wang, Yi Ru and Ung, Carter and Gubarev, Evan and Tan, Christopher and Argus, Max and Shkurti, Florian and Bharadhwaj, Homanga and Srinivasa, Siddhartha and Fox, Dieter},
  journal = {arXiv preprint},
  year    = {2026}
}
```

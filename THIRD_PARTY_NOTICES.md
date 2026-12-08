# Third-Party Notices

RoboCommons is released under the [MIT License](LICENSE). It does not copy framework code into this repository. The frameworks below are git submodules under `thirdparty/`, pinned to tested commits, and keep their own licenses. The setup commands apply the LIBERO and MolmoSpaces patches in `thirdparty/patches/` before installing those frameworks.

| Framework | Source | License |
|---|---|---|
| RoboEval | [robo-commons/RoboEval](https://github.com/robo-commons/RoboEval) | Apache License 2.0 |
| LIBERO | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | MIT License |
| MolmoSpaces | [allenai/molmospaces](https://github.com/allenai/molmospaces) | Apache License 2.0 |

The optional RoboCasa example in [Adding a Framework](docs/framework_onboarding.md) clones [robosuite](https://github.com/ARISE-Initiative/robosuite) and [RoboCasa](https://github.com/robocasa/robocasa) next to this repository. They are not distributed with RoboCommons.

Object models and scenes downloaded by the setup scripts, such as the [YCB](https://www.ycbbenchmarks.com/) objects and MolmoSpaces scenes, are covered by their providers' terms.

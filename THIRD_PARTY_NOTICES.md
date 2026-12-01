# Third-Party Notices

VersaCamVLA builds on three upstream projects. Each directory keeps its upstream license. Files that VersaCamVLA adds
or changes are released under the license of the directory that contains them, unless the file header says otherwise.

| Directory | Upstream project | Base commit | License |
| --- | --- | --- | --- |
| `LVSM/` | [LVSM](https://github.com/Haian-Jin/LVSM) | `ef1dff3` | CC BY-NC-SA 4.0 ([LVSM/LICENSE.md](LVSM/LICENSE.md)) |
| `openpi/` | [openpi](https://github.com/Physical-Intelligence/openpi) | `215abfb` | Apache-2.0 ([openpi/LICENSE](openpi/LICENSE)) |
| `Benchmark/RoboTwin/` | [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin) | `ea8b211` | MIT ([Benchmark/RoboTwin/LICENSE](Benchmark/RoboTwin/LICENSE)) |
| Repository root, `tools/` | VersaCamVLA | | Apache-2.0 ([LICENSE](LICENSE)) |

The Git history imports each upstream tree unmodified in its own commit, followed by one commit with the VersaCamVLA
changes to that directory. Comparing the two commits shows every change made to the upstream project.

## LVSM-derived code in `openpi/`

The following files port or adapt LVSM. They are licensed under CC BY-NC-SA 4.0, not Apache-2.0, and say so in their
headers:

- `openpi/src/openpi/models_pytorch/scene_encoder.py`
- `openpi/src/openpi/models_pytorch/transformer.py`
- `openpi/src/openpi/models/scene.py`

Using the VersaCamVLA scene encoder is therefore limited to non-commercial purposes, and adaptations of these files
must be shared under the same license.

## Model weights

- **π0.5 base weights** are provided by Physical Intelligence under the openpi terms, including the Gemma terms in
  [openpi/LICENSE_GEMMA.txt](openpi/LICENSE_GEMMA.txt).
- **LVSM checkpoint.** Stage I starts from the upstream LVSM checkpoint
  [`scene_encoder_decoder_256.pt`](https://huggingface.co/coast01/LVSM). VersaCamVLA Stage I and Stage II checkpoints
  contain weights derived from it and are released for non-commercial use under CC BY-NC-SA 4.0.

## RoboTwin version used for evaluation

`Benchmark/RoboTwin/` is based on upstream commit `ea8b211` (2026-09-24). Besides the VersaCamVLA client in
`policy/versacam/`, it differs from that commit as follows:

- Task configs live in `task_config/` and helper scripts in `script/`, the layout RoboTwin 2.0 used before upstream
  commit `4f00483`. `envs/_GLOBAL_CONFIGS.py` points to these directories.
- The instruction templates in `description/task_instruction/` are those of upstream commit `e9c4604` (2025-08-22).
  Their wording differs from `ea8b211`, and evaluation prompts are drawn from them.
- The instruction-generation utilities under `description/` are removed.
- `envs/` contains the eight-camera rig and other simulator changes for VersaCamVLA.

The results in the README were produced with this tree. `git log -- Benchmark/RoboTwin` lists the import and change
commits.

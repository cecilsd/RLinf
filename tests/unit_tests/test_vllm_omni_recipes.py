# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import ast
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "examples/embodiment/config"
ENGINE = CONFIG / "hybrid_engines/vllm_omni.yaml"
DEPLOY = ENGINE.with_name("vllm_omni_pi05_deploy.yaml")
GOAL = CONFIG / "libero_goal_ppo_openpi_pi05_vllm_omni.yaml"
SPATIAL = CONFIG / "libero_spatial_ppo_openpi_pi05_vllm_omni.yaml"
CI = ROOT / "tests/e2e_tests/embodied" / f"{SPATIAL.stem}_ci.yaml"


@pytest.mark.parametrize(
    "path", [ENGINE, DEPLOY, GOAL, SPATIAL, CI], ids=lambda p: p.stem
)
def test_portable_yaml(path):
    source = path.read_text(encoding="utf-8")
    assert isinstance(yaml.safe_load(source), dict)
    for local_path in (
        "/mnt/",
        "/home/",
        "/root/",
        ".venv-omni",
        "pi05_rlinf_libero_goal_deploy.yaml",
    ):
        assert local_path not in source


def test_pi05_deploy():
    deploy = yaml.safe_load(DEPLOY.read_text(encoding="utf-8"))
    assert deploy["pipeline"] == "pi05"
    assert deploy["dtype"] == "float32"
    (stage,) = deploy["stages"]
    assert stage["model_class_name"] == "Pi05Pipeline"
    model = stage["model_config"]
    policy = model["policy_server_config"]
    assert (
        policy["action_horizon"] == model["n_action_steps"] == model["chunk_size"] == 10
    )
    assert policy["max_action_dim"] == model["max_action_dim"] == 32
    assert policy["max_cameras"] == len(model["image_feature_keys"]) == 3


@pytest.mark.parametrize("recipe", [GOAL, SPATIAL, CI], ids=lambda p: p.stem)
def test_composed_recipe(recipe, monkeypatch):
    hydra = pytest.importorskip("hydra")
    pytest.importorskip("omegaconf")
    monkeypatch.setenv("REPO_PATH", ROOT.as_posix())
    if recipe == CI:
        monkeypatch.delenv("EMBODIED_PATH", raising=False)
    else:
        monkeypatch.setenv("EMBODIED_PATH", CONFIG.parent.as_posix())
    with hydra.initialize_config_dir(version_base="1.1", config_dir=str(recipe.parent)):
        cfg = hydra.compose(config_name=recipe.stem)

    assert cfg.rollout.rollout_backend == "vllm_omni"
    engine = cfg.rollout.vllm_omni
    deploy = Path(engine.deploy_config)
    assert deploy.resolve() == DEPLOY
    assert yaml.safe_load(deploy.read_text(encoding="utf-8"))["pipeline"] == "pi05"
    assert engine.image_transport_dtype == "float32"
    assert engine.server_bin == "vllm"
    assert engine.server_urls is None
    assert engine.ipc_device_indices is None
    assert cfg.algorithm.importance_sampling_fix is True
    assert cfg.algorithm.recompute_logprobs is True
    assert cfg.algorithm.importance_sampling_clip == 1.0
    assert cfg.runner.logger.log_path == (
        f"../results/{CI.stem}" if recipe == CI else "../results"
    )
    placement = {
        component: devices
        for group, devices in cfg.cluster.component_placement.items()
        for component in group.split(",")
    }
    assert placement == {"actor": "all", "env": "all", "rollout": "all"}
    assert cfg.rollout.model.num_steps == cfg.actor.model.num_steps
    assert cfg.rollout.model.num_action_chunks == cfg.actor.model.num_action_chunks


@pytest.mark.parametrize(
    ("recipe", "reference"),
    [
        (GOAL, CONFIG / "libero_goal_ppo_openpi_pi05.yaml"),
        (SPATIAL, CONFIG / "libero_spatial_ppo_openpi_pi05_phyai.yaml"),
        (CI, CI.with_name("libero_spatial_ppo_openpi_pi05_phyai_ci.yaml")),
    ],
)
def test_libero_environment_settings(recipe, reference):
    assert (
        yaml.safe_load(recipe.read_text(encoding="utf-8"))["env"]
        == yaml.safe_load(reference.read_text(encoding="utf-8"))["env"]
    )


def test_eval_launches_vllm_omni_group():
    source = (ROOT / "evaluations/eval_embodied_agent.py").read_text(encoding="utf-8")
    (branch,) = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.If)
        and ast.unparse(node.test) == "rollout_backend == 'vllm_omni'"
    ]
    statements = [ast.unparse(stmt) for stmt in branch.body]
    assert (
        "from rlinf.workers.rollout.vllm_omni import VllmOmniRolloutWorker"
        in statements
    )
    assert (
        "rollout_group = VllmOmniRolloutWorker.create_group(cfg).launch("
        "cluster, name=cfg.rollout.group_name, placement_strategy=rollout_placement)"
    ) in statements

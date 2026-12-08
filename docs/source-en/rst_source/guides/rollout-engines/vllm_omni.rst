vLLM-Omni Rollout Backend
=========================

Use vLLM-Omni to sample OpenPI π₀.₅ actions on LIBERO-Goal or LIBERO-Spatial.
RLinf runs the environments and the FSDP actor. During PPO training, the actor
sends updated weights to the policy server through the Weight Transfer Engine
(WTE). Standalone evaluation uses the same policy server.

Prerequisites
-------------

Use a Linux host with NVIDIA GPUs. For the default CUDA IPC weight transfer,
place each rollout worker and its server on the same GPU. The commands below
assume one rollout rank and one server on port 8200.

Installation
------------

Install the training environment from the RLinf repository root:

.. code-block:: bash

   bash requirements/install.sh --install-rlinf embodied --model openpi --env libero
   source .venv/bin/activate

Install a compatible vLLM-Omni build in a separate serving environment. The
build must support π₀.₅ batched policy inference and native WTE. Training also
requires the server to advertise both ``train_trace`` and ``weight_reload`` at
``/v1/rl/capabilities``. The
`server-side integration <https://github.com/vllm-project/vllm-omni/pull/11466>`_
provides these APIs.

Prepare the Checkpoint
----------------------

Download the checkpoint to a directory accessible to both environments. Keep
its LIBERO normalization statistics with the weights.

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir RLinf-Pi05-LIBERO-SFT

Configure the Backend
---------------------

Both recipes select ``rollout_backend: vllm_omni`` and load
``hybrid_engines/vllm_omni@rollout.vllm_omni``. Under ``rollout.vllm_omni``,
``deploy_config`` points to the shipped single-stage π₀.₅ deployment.

Keep ``weight_transfer_backend: ipc`` for colocated training. A deployment with
separate actor and server nodes needs NCCL on both sides. Image transport uses
``float32`` to preserve the actor's observation precision. Setting
``image_transport_dtype`` to ``float16`` halves the image payload and rounds the
values before the server sees them.

For an externally managed server, run the following in the serving environment
from the repository root. Leave it running while RLinf uses it.

.. code-block:: bash

   vllm serve "$PWD/RLinf-Pi05-LIBERO-SFT" --omni --host 127.0.0.1 --port 8200 \
     --deploy-config examples/embodiment/config/hybrid_engines/vllm_omni_pi05_deploy.yaml \
     --weight-transfer-config '{"backend":"ipc"}' --enforce-eager

The launch commands below select this server with ``auto_launch=False``. For
worker-managed startup, ``server_bin`` must resolve to the serving environment's
``vllm`` executable on each rollout node. For multiple rollout ranks on one
node, assign each server a distinct port and list its URL in rank order under
``server_urls``.

Correct Rollout and Actor Differences
-------------------------------------

Under ``algorithm``, ``recompute_logprobs`` makes the actor rescore the sampled
actions before the PPO update. The server's log probabilities describe the
policy that actually collected those actions. With ``importance_sampling_fix``,
PPO uses the actor probability divided by the server probability to weight each
sample. Both recipes cap that weight at 1.0 with ``importance_sampling_clip``.
See :doc:`PPO <../../reference/algorithms/ppo>` for the correction metrics.

Run Training and Evaluation
---------------------------

In the RLinf environment, run the Spatial recipe from the repository root.
Use ``libero_goal_ppo_openpi_pi05_vllm_omni`` for Goal.

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh libero_spatial_ppo_openpi_pi05_vllm_omni \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT" rollout.vllm_omni.auto_launch=False

To evaluate the SFT checkpoint after training, restart the server with the
downloaded weights, then run the evaluation launcher.

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_ppo_openpi_pi05_vllm_omni \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT" rollout.vllm_omni.auto_launch=False

Check the Run
-------------

Check ``logs/<timestamp>-<config-name>/`` for the server connection message and
``env/success_once`` for LIBERO task success. During training, monitor
``actor/importance_sampling_weight`` and ``actor/importance_sampling_clip_fraction``
together to see how often the cap affects the PPO update. Worker-managed
servers write per-rank logs to ``/tmp/rlinf_vllm_omni_servers``.

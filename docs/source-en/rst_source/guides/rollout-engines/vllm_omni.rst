vLLM-Omni Rollout Backend
=========================

Use vLLM-Omni to sample OpenPI π₀.₅ actions on LIBERO-Goal or LIBERO-Spatial.
RLinf runs the environments and the FSDP actor. After each PPO update, the
actor broadcasts weights to rollout workers via BucketWeightSyncer. Each worker
then sends the weights to its vLLM-Omni policy server through the Weight
Transfer Engine (WTE). Standalone evaluation uses the same policy server.

Prerequisites
-------------

For Ascend, follow :ref:`vllm-omni-ascend`. The CUDA examples use a Linux
host with NVIDIA GPUs. For the default CUDA IPC weight transfer,
place each rollout worker and its policy server on the same GPU. The actor
can run on another node. The commands below assume one rollout rank and one
server on port 8200.

Installation
------------

Install the training environment from the RLinf repository root:

.. code-block:: bash

   pip install rlinf-cli
   rlinf install --install-rlinf embodied --model openpi --env libero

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

The checkpoint ``RLinf/RLinf-Pi05-LIBERO-SFT`` lacks ``tokenizer_config.json``,
so vLLM-Omni falls back to ``google/paligemma-3b-pt-224``. Either copy the
PaliGemma tokenizer files into the local checkpoint directory or grant the
serving environment access to that model with a Hugging Face token.

Configure the Backend
---------------------

Both recipes select ``rollout_backend: vllm_omni`` and load
``hybrid_engines/vllm_omni@rollout.vllm_omni``. Under ``rollout.vllm_omni``,
``deploy_config`` points to the shipped single-stage π₀.₅ deployment.

To switch from IPC to NCCL, set
``rollout.vllm_omni.weight_transfer_backend=nccl`` in RLinf and start an
externally managed server with ``--weight-transfer-config '{"backend":"nccl"}'``
or a deploy YAML that selects NCCL. For worker-managed startup
(``auto_launch=True``), also point ``rollout.vllm_omni.deploy_config`` at a copy
of the deploy YAML with ``weight_transfer_config.backend: nccl`` instead of the
shipped IPC file.

Image transport uses ``float32`` to preserve the actor's observation precision. Setting
``image_transport_dtype`` to ``float16`` halves the image payload and rounds the
values before the server sees them.

.. warning::

   vLLM's CUDA IPC engine requires ``VLLM_ALLOW_INSECURE_SERIALIZATION=1`` to
   deserialize ``ipc_handles_pickled``. Only enable this setting if the server listens
   on loopback on a trusted host or is isolated so only trusted clients can connect.

For an externally managed server, run the following in the serving environment
from the repository root. Leave it running while RLinf uses it.

.. code-block:: bash

   VLLM_ALLOW_INSECURE_SERIALIZATION=1 vllm serve "$PWD/RLinf-Pi05-LIBERO-SFT" --omni --host 127.0.0.1 --port 8200 \
     --deploy-config examples/embodiment/config/hybrid_engines/vllm_omni_pi05_deploy.yaml \
     --weight-transfer-config '{"backend":"ipc"}' --enforce-eager

The launch commands below select this server with ``auto_launch=False``. For
worker-managed startup, ``server_bin`` must resolve to the serving environment's
``vllm`` executable on each rollout node.

For more than one rollout rank, override ``cluster.component_placement`` to
assign the rollout GPUs. Start one external server per rank, each with its
own ``stages[0].devices`` GPU binding and port. List the URLs in rank order in
``rollout.vllm_omni.server_urls``.

Set ``rollout.vllm_omni.ipc_device_indices`` in the same order using CUDA
ordinals as seen by each worker. With RLinf's default GPU isolation, each
worker typically sees its GPU as device 0, so two ranks use ``[0, 0]``.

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

   rlinf train libero_spatial_ppo_openpi_pi05_vllm_omni \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT" rollout.vllm_omni.auto_launch=False

To evaluate the SFT checkpoint after training, restart the server with the
downloaded weights, then run the evaluation launcher.

.. code-block:: bash

   rlinf eval libero_spatial_ppo_openpi_pi05_vllm_omni \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT" rollout.vllm_omni.auto_launch=False

Check the Run
-------------

Check ``logs/<timestamp>-<config-name>/`` for the server connection message.
Worker-managed servers write per-rank logs to ``/tmp/rlinf_vllm_omni_servers``.

In TensorBoard, ``eval/success_once`` shows the LIBERO success rate.
``train/actor/importance_sampling_weight`` shows the mean importance weight and
``train/actor/importance_sampling_clip_fraction`` shows the fraction of samples
whose weights exceed the cap.

.. _vllm-omni-ascend:

Run LIBERO-Goal on Two Ascend NPUs
----------------------------------

Use two Ascend 950DT NPUs on one Linux host. RLinf runs the unsharded FSDP
actor, environment and rollout worker on device 0. An external vLLM-Omni
server runs on device 1 with tensor parallel size 1. Both processes use eager
execution. The rollout worker stages weights in host memory for the HCCL
sender. Leave enough space in ``/dev/shm`` for the staged weights.

Start with the :doc:`OpenPI LIBERO setup <../../examples/embodied/pi0>` for
Ascend and the checkpoint above. The RLinf build must support HCCL weight
transfer for vLLM-Omni. In the serving environment, install matching builds of
vLLM-Ascend and vLLM-Omni with HCCL weight transfer and π₀.₅ training support.

From the repository root in the serving environment, start the server. The
server sees physical device 1 as logical device 0.

.. code-block:: bash

   export ASCEND_RT_VISIBLE_DEVICES=1
   export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=180
   vllm serve "$PWD/RLinf-Pi05-LIBERO-SFT" --omni --host 127.0.0.1 --port 18290 \
     --deploy-config examples/embodiment/config/hybrid_engines/vllm_omni_pi05_ascend_deploy.yaml \
     --dtype bfloat16

In a second shell, activate the RLinf environment and return to the repository
root. Replace ``<sender-python>`` with the absolute path to the serving Python
executable. If the two environments require different import paths, use an
executable wrapper that sets up the serving environment and passes all
arguments to Python.

.. code-block:: bash

   export ASCEND_RT_VISIBLE_DEVICES=0
   export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
   export HCCL_CONNECT_TIMEOUT=120 HCCL_EXEC_TIMEOUT=180
   export RLINF_HCCL_PYTHON="<sender-python>"
   rlinf train libero_goal_ppo_openpi_pi05_vllm_omni_ascend \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT"

The recipe runs three PPO steps with one LIBERO-Goal environment. Check the
training log for successive weight updates and completion of all three steps.
This run checks weight synchronization and training. Evaluation and checkpoint
saving are disabled.

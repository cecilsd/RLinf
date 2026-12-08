vLLM-Omni 具身推理后端
======================

在 LIBERO-Goal 或 LIBERO-Spatial 上训练 OpenPI π₀.₅ 时，vLLM-Omni 根据观测生成动作，RLinf 运行 LIBERO 环境，FSDP actor 负责训练。每轮 PPO 更新后，actor 通过权重传输引擎（WTE）把新权重发给推理服务。单独评测也使用这个服务。

运行条件
--------

准备一台配备 NVIDIA GPU 的 Linux 主机。默认使用 CUDA IPC 同步权重，每个 rollout worker 和对应的服务进程需要使用同一块 GPU。下面的命令以一个 rollout rank 为例，服务监听本机的 8200 端口。

安装
----

在 RLinf 仓库根目录安装并激活训练环境：

.. code-block:: bash

   bash requirements/install.sh --install-rlinf embodied --model openpi --env libero
   source .venv/bin/activate

在独立的推理环境中安装支持 π₀.₅ 批量推理和原生 WTE 的 vLLM-Omni 版本。训练还要求服务的 ``/v1/rl/capabilities`` 接口返回 ``train_trace`` 和 ``weight_reload``\ ，且两项均为真。所需接口见\ `服务端实现 <https://github.com/vllm-project/vllm-omni/pull/11466>`_\ 。

准备 checkpoint
---------------

把 checkpoint 下载到训练和推理环境都能访问的目录，保留其中的 LIBERO 归一化统计文件。

.. code-block:: bash

   hf download RLinf/RLinf-Pi05-LIBERO-SFT --local-dir RLinf-Pi05-LIBERO-SFT

配置推理后端
------------

两个示例都选择 ``rollout_backend: vllm_omni``\ ，并通过 ``hybrid_engines/vllm_omni@rollout.vllm_omni`` 加载公共配置。\ ``rollout.vllm_omni.deploy_config`` 指向仓库自带的单阶段 π₀.₅ 部署文件。

同机同卡训练使用 ``weight_transfer_backend: ipc``\ 。如果 actor 和服务分属不同节点，两端都需要配置 NCCL。图像默认按 ``float32`` 传输，以保留 actor 使用的观测精度。把 ``image_transport_dtype`` 改为 ``float16`` 可将图像传输量减半，服务收到的像素值也会损失精度。

要自行管理服务，在推理环境中进入仓库根目录，运行以下命令，并在训练或评测期间保持服务运行：

.. code-block:: bash

   vllm serve "$PWD/RLinf-Pi05-LIBERO-SFT" --omni --host 127.0.0.1 --port 8200 \
     --deploy-config examples/embodiment/config/hybrid_engines/vllm_omni_pi05_deploy.yaml \
     --weight-transfer-config '{"backend":"ipc"}' --enforce-eager

下文的启动命令通过 ``auto_launch=False`` 连接这个服务。若由 worker 启动服务，每个 rollout 节点上的 ``server_bin`` 都应指向推理环境的 ``vllm`` 可执行文件。同一节点有多个 rollout rank 时，为每个服务分配不同端口，并在 ``server_urls`` 中按 rank 顺序填写地址。

校正 rollout 与 actor 的概率差异
---------------------------------

服务返回采样动作的对数概率。在 ``algorithm`` 中启用 ``recompute_logprobs`` 后，actor 会在更新前重新计算这些动作的对数概率。启用 ``importance_sampling_fix`` 后，PPO 按 actor 与服务端的动作概率之比给样本加权。两个示例均通过 ``importance_sampling_clip`` 将权重上限设为 1.0。相关指标见 :doc:`PPO <../../reference/algorithms/ppo>`\ 。

训练与评测
----------

回到 RLinf 训练环境，在仓库根目录运行 Spatial 示例。训练 Goal 时，将示例名换成 ``libero_goal_ppo_openpi_pi05_vllm_omni``\ 。

.. code-block:: bash

   bash examples/embodiment/run_embodiment.sh libero_spatial_ppo_openpi_pi05_vllm_omni \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT" rollout.vllm_omni.auto_launch=False

训练结束后，如需评测 SFT checkpoint，先用下载的权重重启服务，再运行评测命令。

.. code-block:: bash

   bash evaluations/run_eval.sh libero libero_spatial_ppo_openpi_pi05_vllm_omni \
     actor.model.model_path="$PWD/RLinf-Pi05-LIBERO-SFT" rollout.vllm_omni.auto_launch=False

检查运行结果
------------

在 ``logs/<timestamp>-<config-name>/`` 中检查服务连接记录，通过 ``env/success_once`` 查看 LIBERO 任务成功率。训练时结合 ``actor/importance_sampling_weight`` 和 ``actor/importance_sampling_clip_fraction`` 判断有多少样本触发了权重裁剪。由 worker 启动服务时，各 rank 的服务日志保存在 ``/tmp/rlinf_vllm_omni_servers``\ 。

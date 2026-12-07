# GLM-5.3 W4A8：提前 Indexer、精确 TopK、静态专家均衡

基于 `maxiaobetter/sglang-das` 的 `glm5.3-w4a8` 分支，基线提交为 `e3fd5934e7ded5cc914973cf38da6898e8f54e20`。本目录对应已验证的 40 卡 3P24＋D16 配置，P 为三个 CP8/EP8 实例，D 为 DP16/EP16。

## 三项优化

1. **Indexer 提前下发**：缓存前缀提前发送、DSA Index-K 流式发送。基线已包含该实现，相关文件与实测源码哈希一致，本提交不重复修改。
2. **精确 TopK hybrid**：P 端 ragged Top2048 使用有界直方图候选筛选。候选容量或形状不满足条件时回退到 LightOP 精确实现；不使用近似索引集合。新增两个 HIP/C++ 头文件和 Python JIT 包装，按需编译。
3. **静态专家均衡与 canonical combine**：加载随附旧映射表，平衡 EP8 专家分布；combine 使用原逻辑专家组进行 BF16 部分和归约，保留原始归约分组。恒等映射仍走快速路径。这是静态映射，不开启在线 EPLB。

## 启用

在原有 W4A8 启动配置上保留以下变量，P、D 均启用提前发送：

```bash
export SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX=1
export SGLANG_DISAGG_STREAM_DSA_INDEX_K=1
```

P 端三个实例的所有节点均增加：

```bash
export SGLANG_HCU_EXACT_TOPK_HYBRID=1
MAP=/absolute/path/to/sglang-das/examples/glm53_w4a8_three_opts/offline_expert_map.json
# 在原 python3 -m sglang.launch_server 命令中增加：
# --init-expert-location "$MAP"
```

映射文件须在各 P 节点同路径可读。保留原 CP8/EP8、LayerSplit、MegaMoE、W4A8 shared-expert overlap 和 `--disable-cuda-graph` 配置；不要增加 `--enable-eplb`。

D 端保持原 DP16/EP16 配置，不加载此 EP8 映射：

```bash
export SGLANG_HCU_EXACT_TOPK_HYBRID=0
```

`SGLANG_HCU_EXACT_TOPK_VERIFY_CALLS` 默认是 0，不需要显式设置。它只控制可选索引一致性诊断，不是精确性开关。TopK hybrid 默认关闭。

## 运行环境与验证范围

实测使用 SGLang 0.5.18、DTK 26041、LightOP `0.6.0.dev20261117+das.dtk26041`，以及支持 `megamoe.w4a8.w4a8_mega_moe(combine_group_map=...)` 的 MegaMoE。该外部内核接口必须存在；仅更新框架源码不会升级镜像中的 MegaMoE、LightOP 或编译工具链。

该三项叠加版本在 40 卡 3P24＋D16 上通过固定五问输出 token／文本一致性检查，并完成 64K、128K、256K 的同事口径评测：约 90% cache、输出 1024、waves=8、请求数=并发×8。Mean SLO 为 TTFT≤10s、TPOT≤50ms。不同并发使用 `42+并发` 的输入种子，跨并发吞吐比较不是同请求配对 A/B。高并发曾出现调度停滞，异常尝试单独保留，不作为有效性能轮次。

`source_manifest.json` 记录框架文件与旧映射的 SHA256。除 Python TopK 包装文件末尾空行规范化为一个 LF 外，列出的源码与实测文件逐字节一致；清单同时保留该文件的实测原始哈希，规范化前后 Python AST 相同。这里不包含镜像包、模型权重、BLAS 调优二进制或运行日志。本次为源码同步，不声称在新检出目录重新完成整模型评测。

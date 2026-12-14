"""Describe test changes using both source hunks and syntax trees (downstream -> upstream)."""

import ast
import difflib
import json
import re
from collections import Counter
from pathlib import PurePosixPath

# Module responsibility and the behavior exercised by each upstream-only file in this baseline.
MISSING = {
    "test_gpu_job_lock.py": ("CI runner", "并发任务的设备锁、资源占用与释放"),
    "test_kimi_k3_4layer_nvfp4_w4a16.py": ("Megatron / Kimi K3", "四层模型的 NVFP4 W4A16 训练配置及验证条件"),
    "test_session_server_routing_replay_forcing.py": ("SGLang session", "路由重放的端到端行为"),
    "test_backend_parity.py": ("集群后端 / Ray", "短程训练的后端一致性"),
    "test_backend_parity_k8s.py": ("集群后端 / Kubernetes", "同一短程训练在 Kubernetes 的执行路径"),
    "test_torchtitan_host_adamw.py": ("TorchTitan", "主机 AdamW 的快速设备测试"),
    "test_chunked_optimizer_state_offload.py": ("Megatron", "分块卸载优化器状态"),
    "test_torchtitan_allgather_token_dispatcher.py": ("TorchTitan", "all-gather token dispatcher"),
    "test_torchtitan_tpu_fp8.py": ("TorchTitan / TPU", "CPU 上验证 TPU FP8 配置与参数约束"),
    "test_zero_advantage_gradient.py": ("训练损失", "零优势输入的梯度语义"),
    "test_tpu_sync.py": ("权重同步", "TPU 权重更新协议"),
    "test_rdma.py": ("Helm chart", "RDMA 资源和渲染配置"),
    "test_kda_tp_sync.py": ("GLM5 Next", "KDA 张量并行同步"),
    "test_rows_without_gradient.py": ("Ray rollout", "无梯度样本行的处理"),
    "test_token_space.py": ("session rollout", "token 空间中的会话处理"),
    "test_token_space_images.py": ("session rollout / 图像", "带图像输入的 token 空间"),
    "test_token_space_images_inkling.py": ("session rollout / Inkling", "Inkling 图像会话的 token 行为"),
    "test_native_generate.py": ("Dynamo router", "原生 generate 路径"),
    "test_tpu_shared_slice.py": ("TPU 拓扑", "共享 slice 的配置与校验"),
    "test_lint_backend_parity.py": ("工具 / lint", "集群后端一致性检查器"),
    "test_ci_gate_environment.py": ("启动工具 / CI 指标", "CI gate 环境变量传递"),
    "test_routed_experts.py": ("MoE / routed experts", "路由专家数据的处理"),
}

FUNC = (ast.AsyncFunctionDef, ast.FunctionDef, ast.ClassDef)
HW = re.compile(r"cuda|rocm|gpu|tpu|ppu|device|kubernetes|blackwell|hopper|parallel.size|nvfp4|precision", re.I)


def facts(node, scope="<module>"):
    """Keep the enclosing symbol so identical assertions in two tests do not cancel out."""
    if isinstance(node, FUNC):
        scope += "." + node.name
        if node.name.startswith("test_"):
            yield "测试函数", scope, node.name
    key = None
    if isinstance(node, ast.Assert):
        key = "断言"
    if isinstance(node, ast.Call):
        call = ast.unparse(node.func)
        if call == "register_ci_gate":
            key = "指标断言"
        elif call.rsplit(".", 1)[-1].startswith(("assert", "check_")) or call in (
            "pytest.raises",
            "pytest.warns",
            "AssertionError",
        ):
            key = "断言或校验调用"
        elif "parametrize" in call or call in ("pytest.param", "pytest.fixture") and node.keywords:
            key = "参数化或夹具"
        elif call.rsplit(".", 1)[-1] in ("skip", "skipif", "importorskip", "xfail", "skipIf", "skipUnless"):
            key = "跳过或预期失败"
        elif call.startswith("register_") and call.endswith("_ci"):
            key = "CI 注册声明"
    if key:
        yield key, scope, ast.unparse(node)
    for child in ast.iter_child_nodes(node):
        yield from facts(child, scope)


class DropDocstrings(ast.NodeTransformer):
    def generic_visit(self, node):
        super().generic_visit(node)
        body = getattr(node, "body", None)
        if isinstance(node, (ast.Module, *FUNC)) and body and ast.get_docstring(node, clean=False) is not None:
            del body[0]
        return node


def review(path, down_text, up_text, metadata):
    if down_text is None or up_text is None:
        module, behavior = MISSING[PurePosixPath(path).name]
        task = (
            "第 2 节核对产品/工具依赖并恢复 CPU 断言"
            if "/fast/" in path or "/ci/" in path
            else "第 4 节验证 PPU 对应断言及硬件要求"
        )
        return [path, module, "上游独有", behavior, task, "", ""]
    down_lines, up_lines = down_text.splitlines(), up_text.splitlines()
    trees = [ast.parse(source) for source in (down_text, up_text)]
    old_facts, new_facts = [Counter(facts(t)) for t in trees]
    delta = old_facts - new_facts + (new_facts - old_facts)
    flags = {key for key, _, _ in delta}
    evidence = []
    for sign, items in (("-", old_facts - new_facts), ("+", new_facts - old_facts)):
        for key, scope, code in sorted(items):
            evidence.append(f"{sign}{key} {scope}: {' '.join(code.split())[:160]}")
    hunks, lines, excerpt = [], [], []
    for op, a, b, c, d in difflib.SequenceMatcher(None, down_lines, up_lines, autojunk=False).get_opcodes():
        if op != "equal":
            hunks.append(f"-{a+1},{b-a} +{c+1},{d-c}")
            lines.extend(down_lines[a:b] + up_lines[c:d])
            for sign, part in (("-", down_lines[a:b]), ("+", up_lines[c:d])):
                excerpt.extend(
                    sign + line.strip() for line in part if line.strip() and not line.lstrip().startswith("#")
                )
    if metadata:
        flags.add("注册字段 " + ",".join(metadata))
    if HW.search("\n".join(lines)):
        flags.add("涉及硬件或后端字样")
    text = "\n".join(lines)
    for pattern, meaning in (
        ("ScriptArgs.from_env", "启动参数改从环境读取"),
        ("adapter_no_load_optim", "适配器加载优化器状态的输入变化"),
        ("sglang_attn_dp_size|--sglang-attn-dp-size", "SGLang attention DP 参数变化"),
        ("PYTHONPATH|extra_python_paths", "依赖搜索路径或传递方式变化"),
        ("command_env_vars|harbor_env_vars", "子进程环境变量的传递变化"),
        ("reachable_host", "推理服务可达地址输入变化"),
        ("register_ci_gate", "训练指标检查项变化"),
        ("--entropy-coef|--train-gc-freeze|--no-skip-actor-forward-only", "训练参数变化"),
        ("ExplicitlyDroppedSamplesEvent", "断点恢复校验中样本集合的构造变化"),
        ("qwen25", "工具调用解析器配置变化"),
        ("routed-experts-encoding", "路由专家编码配置变化"),
        ("chunked_optimizer_state_offload", "优化器卸载参数变化"),
        ("event_sinks|Timer\\(\\)", "计时器或事件接收器的测试准备变化"),
        ("test_hot_restart_checkpointed.py", "禁用清单的预期文件和阶段变化"),
        ("inner_param_to_orig_param", "优化器主参数与原参数的映射夹具变化"),
        ("cross_entropy_(loss_fusion|fusion_impl)", "Bridge 配置的交叉熵融合选项变化"),
        ("clock, .timers", "删除测试对时钟内部状态的补丁"),
        ("tmp_path|init_process_group", "临时路径或进程组的测试准备变化"),
        ("make_tensor_reader", "权重更新测试的 tensor reader mock 变化"),
        ("SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2", "chart 快照的通信环境准备变化"),
        ("timeout_seconds", "请求超时参数或 mock 签名变化"),
        ("merge_sampling_masks", "采样 mask 合并的输入结构变化"),
        ("attn_dp_size", "attention DP 输入变化"),
        ("shared_media_dir", "共享媒体目录及多模态配置变化"),
        ("inference_controller", "推理控制器或模型初始化参数变化"),
        ("save_weights_for_sampler", "保存采样权重的请求体变化"),
        ("INDEXER_STREAMS", "索引器回放的测试输入变化"),
        ("sample_without_loss_has_no_gradient", "无损失样本和零优势梯度的配置变化"),
    ):
        if re.search(pattern, text):
            flags.add(meaning)
    shapes = [ast.dump(DropDocstrings().visit(t)) for t in trees]
    if shapes[0] == shapes[1]:
        description = "可执行 AST 相同，差异为格式、注释或文档字符串"
    else:
        # Include a real changed line even when only helper implementation, imports or path literals differ.
        description = " / ".join(sorted(flags)) or "测试体、导入或辅助逻辑变化"
    module = str(PurePosixPath(path).parent)
    return [
        path,
        module,
        "共有文件有差异",
        description,
        "按行号复查两侧源码",
        " | ".join(hunks),
        json.dumps({"symbols": evidence, "changed_lines_sample": excerpt[:12]}, ensure_ascii=False),
    ]

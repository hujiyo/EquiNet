"""
信号流诊断 - 各路线 std

手动展开前向传播，记录每条路线的 std。不做分析。
层栈多遍执行时按“有效层号 = 遍号 × 层数 + 层号”逐次展开，遍与遍之间只传递隐状态。
"""

import os
import torch
from collections import OrderedDict

from config import ModelConfig, DataConfig, DeviceConfig
from data import (
    load_and_preprocess_data,
    create_fixed_evaluation_dataset,
    eval_window_bounds,
)
from training_utils import create_eval_criterion
from run import list_available_models, select_model, load_model, load_feature_normalizer


def _s2(v):
    """2位有效数字"""
    if v == 0:
        return "      0"
    return f"{v:.2g}".rjust(7)


def _std(x):
    return x.detach().reshape(-1).std().item()


def _register_gradient_hooks(model):
    """在 embed_proj、各层 Attn/FFN 归一化、head_norm 上挂反向钩子。

    层栈多遍执行时同一模块一次前向被调用 num_loops 次，full_backward_hook 对
    每次调用各触发一次；反向按前向的逆序执行，因此某模块第 k 次触发对应前向
    里的第 num_loops-1-k 遍。有效层号（遍号 × 层数 + 层号）与前向表同一口径，
    labels 按反向触发顺序排列，越界会直接 IndexError 而不是静默错位。
    """
    hooks = []
    grad_stats = OrderedDict()
    num_layers = len(model.layers)
    num_loops = model.num_loops

    def _effective_name(pass_idx, layer_idx, sublayer):
        return f"L{pass_idx * num_layers + layer_idx + 1}.{sublayer}"

    def _make_hook(labels):
        state = {"calls": 0}

        def hook(module, grad_input, grad_output):
            name = labels[state["calls"]]
            state["calls"] += 1
            if grad_output[0] is None:
                return
            grad_stats[name] = _std(grad_output[0])

        return hook

    # 先按前向顺序占位，打印顺序即前向顺序
    grad_stats["embed_proj"] = None
    for pass_idx in range(num_loops):
        for i in range(num_layers):
            for sublayer in ("attn_norm", "ffn_norm"):
                grad_stats[_effective_name(pass_idx, i, sublayer)] = None
    grad_stats["head_norm"] = None

    targets = [(model.embed_proj, ["embed_proj"])]
    for i, layer in enumerate(model.layers):
        reversed_passes = range(num_loops - 1, -1, -1)
        targets.append((layer.attn_norm,
                        [_effective_name(p, i, "attn_norm") for p in reversed_passes]))
        targets.append((layer.ffn_norm,
                        [_effective_name(p, i, "ffn_norm") for p in reversed_passes]))
    targets.append((model.head_norm, ["head_norm"]))

    for module, labels in targets:
        hooks.append(module.register_full_backward_hook(_make_hook(labels)))

    return hooks, grad_stats


def _print_forward_flow(model, eval_inputs, device):
    model.eval()
    batch = torch.tensor(eval_inputs[:32], dtype=torch.float32, device=device)

    print("\n前向信号流 std")
    print("─" * 72)

    with torch.no_grad():
        # Embedding (与 model.py 一致: proj → mlp, 无残差)
        x = model.embed_proj(batch)
        proj = _std(x)
        x = model.embed_mlp(x)
        mlp = _std(x)
        x = model.pos_encoding(x)
        after_pos = _std(x)
        x = model.dropout(x)

        print(f"  proj {_s2(proj)}  mlp输出 {_s2(mlp)}  +pos {_s2(after_pos)}")

        # Transformer layers (Post-Norm: sublayer → +residual → norm)
        # Post-Norm 每层输出经 LayerNorm，std 恒≈1，无诊断价值
        # 只记录归一化前各子层的信号强度
        # 层栈多遍执行时同一层被调用多次，按“有效层号 = 遍号 × 层数 + 层号”逐次记录，
        # 否则第二遍起只能覆盖写同一个层号。
        num_layers = len(model.layers)
        num_loops = model.num_loops
        rows = []
        for pass_idx in range(num_loops):
            for i, layer in enumerate(model.layers):
                entry = _std(x)
                attn_out = layer.attn(x, attn_mask=None)
                attn = _std(attn_out)
                x = layer.attn_norm(x + attn_out)
                ffn_gated = torch.nn.functional.silu(layer.ffn_w1(x)) * layer.ffn_w3(x)
                ffn_out = layer.ffn_dropout(layer.ffn_w2(ffn_gated))
                ffn = _std(ffn_out)
                x = layer.ffn_norm(x + ffn_out)
                rows.append((pass_idx, i, entry, attn, ffn))

        print()
        print(f"       {'res_in':>7}  {'attn':>7}  {'ffn':>7}")
        print(f"  {'─' * 36}")
        current_pass = None
        for (pass_idx, layer_idx, entry, attn, ffn) in rows:
            if num_loops > 1 and pass_idx != current_pass:
                if current_pass is not None:
                    print(f"  {'─' * 36}")
                print(f"  ── 第 {pass_idx + 1} 遍 ──")
                current_pass = pass_idx
            li = pass_idx * num_layers + layer_idx + 1
            print(f"  L{li:<3} {_s2(entry)}  {_s2(attn)}  {_s2(ffn)}")

        # Head
        pooled = model.attention_pooling(x)
        pool = _std(pooled)
        out = model.output_projection(model.head_norm(pooled))
        output = _std(out)

        print()
        print(f"  pool {_s2(pool)}  output {_s2(output)}")

    print("─" * 72)


def _print_gradient_flow(grad_stats):
    print("\n梯度流 std")
    print("─" * 40)
    for name, std_val in grad_stats.items():
        if std_val is None:
            continue
        print(f"  {name:<18} {_s2(std_val)}")
    print("─" * 40)


def _print_weight_stats(model):
    """打印各层权重 std（多遍共享同一套权重，按实际层打印一次）。"""
    print("\n权重 std")
    print("─" * 45)
    print(f"  embed_proj        {_s2(model.embed_proj.weight.std().item())}")
    print(f"  embed_mlp[0]      {_s2(model.embed_mlp[0].weight.std().item())}")
    print(f"  embed_mlp[2]      {_s2(model.embed_mlp[2].weight.std().item())}")
    for i, layer in enumerate(model.layers):
        mha = layer.attn
        # 兼容两种实现：nn.MultiheadAttention（in_proj_weight/out_proj）
        # 与 EquiNet 自定义 MultiHeadAttention（分离的 q/k/v/o_proj）。
        # EquiNet MHA 没有 in_proj_weight 属性，原 hasattr 守卫会静默跳过
        # 所有 Q/K/V 投影打印，使注意力权重 std 在诊断输出中完全缺失。
        if hasattr(mha, 'in_proj_weight') and mha.in_proj_weight is not None:
            print(f"  L{i+1}.in_proj      {_s2(mha.in_proj_weight.std().item())}")
        elif hasattr(mha, 'q_proj'):
            print(f"  L{i+1}.q_proj       {_s2(mha.q_proj.weight.std().item())}")
            print(f"  L{i+1}.k_proj       {_s2(mha.k_proj.weight.std().item())}")
            print(f"  L{i+1}.v_proj       {_s2(mha.v_proj.weight.std().item())}")
        if hasattr(mha, 'out_proj'):
            out_w = mha.out_proj.weight if hasattr(mha.out_proj, 'weight') else None
            if out_w is not None:
                print(f"  L{i+1}.out_proj     {_s2(out_w.std().item())}")
        elif hasattr(mha, 'o_proj'):
            print(f"  L{i+1}.o_proj       {_s2(mha.o_proj.weight.std().item())}")
        print(f"  L{i+1}.ffn_w1       {_s2(layer.ffn_w1.weight.std().item())}")
        print(f"  L{i+1}.ffn_w3       {_s2(layer.ffn_w3.weight.std().item())}")
        print(f"  L{i+1}.ffn_w2       {_s2(layer.ffn_w2.weight.std().item())}")
    pool_mha = model.attention_pooling.cross_attn
    # AttentionPooling 使用标准 nn.MultiheadAttention（有 in_proj_weight）；
    # 走 in_proj_weight 路径打印 Q/K/V 合并权重与 out_proj
    if hasattr(pool_mha, 'in_proj_weight') and pool_mha.in_proj_weight is not None:
        print(f"  pool.in_proj      {_s2(pool_mha.in_proj_weight.std().item())}")
        if hasattr(pool_mha, 'out_proj') and pool_mha.out_proj.weight is not None:
            print(f"  pool.out_proj     {_s2(pool_mha.out_proj.weight.std().item())}")
    print(f"  output            {_s2(model.output_projection.weight.std().item())}")
    print("─" * 45)


def main():
    device = DeviceConfig.get_device()
    if device.type == "cuda":
        print(f"设备: GPU ({torch.cuda.get_device_name()})")
    else:
        print(f"设备: CPU")

    models = list_available_models()
    if not models:
        print("\n没有可用的模型，请先训练。")
        return

    model_idx = select_model(models)
    selected_file = models[model_idx]
    model_path = os.path.join(DataConfig.OUTPUT_DIR, selected_file)
    run_dir = os.path.dirname(model_path)

    print(f"加载模型: {selected_file}")
    model, metadata = load_model(model_path, device)

    if metadata and metadata.get("model_arch"):
        arch = metadata["model_arch"]
        nhead = arch.get("nhead", ModelConfig.NHEAD)
        num_layers = arch.get("num_layers", ModelConfig.NUM_LAYERS)
    else:
        nhead = ModelConfig.NHEAD
        num_layers = ModelConfig.NUM_LAYERS

    num_loops = model.num_loops
    print(f"架构: {num_layers}层 x {nhead}头, {num_loops} 遍"
          f"（有效层 {num_layers * num_loops} 次层计算，权重共享）")

    # 目录即模型：归一化器只认所选模型所在 run 目录归档的副本，缺失即报错。
    feature_normalizer, _ = load_feature_normalizer(run_dir)

    print("加载数据集...")
    train_stock_info, val_stock_info, test_stock_info = load_and_preprocess_data()
    # 与 train.py 的验证集同口径：按日期窗口，首个预测日 = VAL_START_DATE 当天
    # （或其后的第一个交易日），末个预测日的标签窗口不越过 VAL_END_DATE。
    eval_inputs, eval_targets, _, _, _, _ = create_fixed_evaluation_dataset(
        val_stock_info, feature_normalizer,
        start_date=DataConfig.VAL_START_DATE, end_date=DataConfig.VAL_END_DATE
    )
    _first, _last = eval_window_bounds(val_stock_info,
                                       DataConfig.VAL_START_DATE,
                                       DataConfig.VAL_END_DATE)
    print(f"验证集预测日范围: {_first} ~ {_last}（配置 {DataConfig.VAL_START_DATE} ~ "
          f"{DataConfig.VAL_END_DATE}）")
    print(f"验证集: {len(eval_inputs)} 样本")

    # 前向信号流
    _print_forward_flow(model, eval_inputs, device)

    # 梯度流
    grad_hooks, grad_stats = _register_gradient_hooks(model)
    model.train()
    eval_criterion = create_eval_criterion(eval_targets)
    grad_batch = torch.tensor(eval_inputs[:64], dtype=torch.float32, device=device)
    grad_targets = torch.tensor(eval_targets[:64], dtype=torch.float32, device=device)
    model.zero_grad()
    logits = model(grad_batch)
    loss = eval_criterion(logits.squeeze(-1), grad_targets)
    loss.backward()
    for h in grad_hooks:
        h.remove()
    _print_gradient_flow(grad_stats)
    model.eval()

    # 权重统计
    _print_weight_stats(model)


if __name__ == "__main__":
    main()

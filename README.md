# 六子棋 AI 系统设计文档 (Connect6 AI)

## 1. 项目概述

本项目实现了一个**六子棋**（Connect6）的人工智能程序，核心采用 **蒙特卡洛树搜索 (MCTS)** 与 **神经网络** 相结合的方法。神经网络作为策略价值网络，为 MCTS 提供先验概率和局面评估，显著提升搜索效率。系统还包含自对弈数据收集功能，可用于后续的强化学习训练。
使用了eigen外部库
**主要特性**：
- 完整的六子棋规则实现（黑先下1子，之后每方每回合下2子）
- MCTS 搜索算法（上限置信区间 UCB 选择、扩展、模拟、反向传播）
- 自定义神经网络结构（残差塔 + 策略头 + 价值头）
- 支持从二进制文件加载模型权重
- 可输出 MCTS 访问概率分布，用于训练数据生成

---

## 2. 数学结构建模

### 2.1 棋盘状态表示

棋盘大小为 `19×19`，用整数向量表示：
- `1`：当前玩家棋子
- `-1`：对方棋子
- `0`：空位

规范化处理（`get_canonical_board`）后，输入神经网络的张量维度为 `(1, 19, 19)`。

### 2.2 神经网络架构

神经网络 `Connect6Net` 接收上述棋盘张量，输出：
- **策略向量 `p`**：长度为 361（`19×19`），每个位置的下子概率（softmax 前）
- **价值标量 `v`**：在 `[-1, 1]` 范围内，表示当前玩家胜率

网络结构：

| 层 | 输入 → 输出 | 说明 |
|----|------------|------|
| 输入卷积 | `(1,19,19) → (32,19,19)` | 卷积核 3×3，步长1，填充1，批归一化 + ReLU |
| 残差块 ×3 | `(32,19,19) → (32,19,19)` | 每个块：2 个 3×3 卷积 + BN + ReLU，残差连接 |
| 策略头卷积 | `(32,19,19) → (32,19,19)` | 1×1 卷积，BN + ReLU |
| 策略头全连接 | `(32×19×19) → 361` | 线性层（无 softmax，输出 logits） |
| 价值头卷积 | `(32,19,19) → (1,19,19)` | 1×1 卷积，BN + ReLU |
| 价值头全连接1 | `361 → 64` | 线性层 + ReLU |
| 价值头全连接2 | `64 → 1` | 线性层，`tanh` 激活输出 `v` |

### 2.3 MCTS 算法公式

每个节点 `s` 维护：
- `N(s)`：访问次数
- `W(s)`：累计价值（从当前玩家视角）
- `Q(s) = W(s) / N(s)`：平均价值

#### 选择策略（UCB）
在扩展阶段，选择子节点 `a` 最大化：
```
UCB(a) = Q(a) + c_puct * P(a) * sqrt(N(parent)) / (1 + N(a))
```
其中：
- `c_puct = 0.3`（探索常数）
- `P(a)` 是神经网络输出的策略概率（在先验中固定）

#### 反向传播
模拟结束后，得到结果 `r ∈ {+1, -1, 0}`（从当前模拟起点视角）。沿路径更新：
```
W(node) += r
N(node) += 1
r = -r   # 传递给父节点时取反
```

#### 最终决策
根节点下选择**访问次数最多**的子动作。

### 2.4 动作空间

六子棋特殊规则：
- 第一回合（黑棋）：只下 **1 个子**
- 其余回合：下 **2 个子**

因此，MCTS 节点中的 `move` 是 `vector<pair<int,int>>`，长度为 1 或 2。

### 2.5 数据收集格式

每局结束后生成 `HistoryItem`：
```cpp
struct HistoryItem {
    std::vector<int> state;      // 361 个 int（1,-1,0）
    std::vector<float> policy;   // 361 个 float（MCTS 访问概率分布）
    int player;                  // 当前玩家
    // 实际存储时还会根据胜负写入 value
};
```

写入二进制文件时，每条样本包含：
- `state`：361 个 `int`（可转为 `float`）
- `policy`：361 个 `float`
- `value`：1 个 `float`（根据最终胜负，对应当前玩家视角）

---

## 3. 模块用途与作者意图

| 模块 | 用途 | 作者意图 |
|------|------|----------|
| `Connect6Game` | 实现六子棋完整规则：落子、胜负判定、合法动作生成 | 提供可克隆、可回放的环境，供 MCTS 模拟 |
| `Connect6Net` | 神经网络推理：加载权重、前向传播（卷积 + 残差 + 策略/价值头） | 作为策略价值网络，指导 MCTS 搜索 |
| `MCTS` | 蒙特卡洛树搜索：选择、扩展、模拟、反向传播 | 利用神经网络提升搜索效率，输出最优动作及访问分布 |
| `main` | 自对弈循环：AI vs AI 或 AI vs 随机，收集训练数据 | 生成强化学习训练样本（状态 → 策略 + 价值） |

**作者意图总结**：  
实现一个**基于深度强化学习的六子棋 AI**，通过 MCTS + 神经网络的自对弈生成数据，后续可用这些数据训练更强大的网络。当前代码已包含完整的推理和自对弈流程，但训练循环（更新网络权重）需另外实现。

---

## 4. 使用方法

### 4.1 编译依赖

- C++17 或更高版本
- Eigen 3.4+（矩阵运算）
- unsupported/Eigen/CXX11/Tensor（张量支持）

编译命令示例（g++）：
```bash
g++ -std=c++17 -O3 -march=native -I/path/to/eigen connect6_ai.cpp -o connect6_ai
```

### 4.2 准备权重文件

需要预先训练好的模型权重，以二进制格式存储（`model_weights1.bin`）。权重顺序需与 `assign_weights` 函数中的解析顺序一致。

### 4.3 运行自对弈

```bash
./connect6_ai
```

程序将：
1. 加载 `model_weights1.bin`
2. 进行 100 局自对弈（默认 AI 先手，对手也是 AI，但代码中对手调用的是 `mcts.search`，实际上是 AI vs AI）
3. 每局结束后将历史数据追加写入 `training_data1.bin`
4. 输出胜率统计

### 4.4 调整搜索参数

在 `main` 中修改：
```cpp
MCTS mcts(100, &model);  // 第一个参数是模拟次数
```
模拟次数越多，AI 棋力越强，但耗时更长。

### 4.5 单独使用 AI 下棋

```cpp
Connect6Game game;
Connect6Net model;
model.load_weights_binary("model_weights1.bin");
MCTS mcts(800, &model);

while (!game.is_done()) {
    auto action = mcts.search(game);
    game.make_move(action);
    game.print();
}
```

---

## 5. 主要函数说明

### 5.1 `Connect6Game`

| 函数 | 说明 |
|------|------|
| `clone()` | 深拷贝当前局面（用于 MCTS 模拟） |
| `get_canonical_board()` | 返回从当前玩家视角的棋盘向量（1/-1/0） |
| `get_valid_moves()` | 返回所有合法动作，并截断至 `MAX_CAND`（200）个，优先保留中心附近的动作 |
| `make_move(moves)` | 执行一个或多个落子，自动切换玩家并检查胜负 |
| `stones_to_place()` | 返回本回合需要下的棋子数（1 或 2） |
| `print()` | 打印棋盘（X=黑棋，O=白棋） |

### 5.2 `Connect6Net`

| 函数 | 说明 |
|------|------|
| `load_weights_binary(path)` | 从二进制文件加载权重，按列优先顺序填充 Eigen 矩阵 |
| `predict(board)` | 输入 `vector<int>` 棋盘（361 个元素，值为 1/-1/0），返回 `(policy, value)` |
| `conv_bn_relu()` | 卷积 + 批归一化 + ReLU，支持 1×1 和 3×3 卷积，使用 im2col 优化 |
| `res_block()` | 残差块：两个 3×3 卷积 + BN + ReLU，最后与输入相加并再次 ReLU |

### 5.3 `MCTS`

| 函数 | 说明 |
|------|------|
| `search(root_game)` | 执行 MCTS，返回最优动作（`vector<pair<int,int>>`） |
| `get_visit_distribution()` | 返回根节点子动作的访问概率分布（映射到 361 维向量） |
| `select_ucb(node)` | UCB 公式选择子节点 |
| `get_untried_actions()` | 返回所有尚未扩展的子动作（长度为 1 或 2） |

### 5.4 辅助结构

- `ActionCompare`：为 `map` 提供自定义比较，支持 `vector<pair<int,int>>` 作为键。
- `HistoryItem`：存储自对弈的一步数据（状态、策略、玩家）。

---

## 6. 内部工作机制

```
主循环 (main)
    │
    ├─► 加载模型权重
    │
    └─► 对弈 games 局
          │
          ├─► 每步：
          │     │
          │     ├─► MCTS.search()
          │     │      ├─► 重复 sim_limit 次：
          │     │      │    ├─► Select（UCB）
          │     │      │    ├─► Expand（使用神经网络获取先验概率）
          │     │      │    ├─► Simulate（直接使用神经网络评估）
          │     │      │    └─► Backpropagate
          │     │      └─► 返回访问次数最多的动作
          │     │
          │     ├─► 记录 HistoryItem（state, policy, player）
          │     └─► 执行动作
          │
          ├─► 对局结束
          │     └─► 根据胜负，为每个 HistoryItem 计算 value
          │         并写入 training_data1.bin
          │
          └─► 输出胜率
```

---

## 7. 性能与扩展建议

- **搜索速度**：神经网络推理是瓶颈。当前 `conv_bn_relu` 对 3×3 卷积使用 `im2col` + 矩阵乘法，对 1×1 使用优化循环。可进一步使用 GPU 加速。
- **动作截断**：`MAX_CAND = 200` 限制每回合考虑的动作数，加快搜索。可根据局面动态调整。
- **训练数据**：生成的 `training_data1.bin` 可直接用于 PyTorch 或 TensorFlow 的训练，需注意数据格式（`int` → `float` 转换）。
- **多线程 MCTS**：可改为并行 MCTS（根节点加锁，每个线程独立模拟），提升利用率。

---

## 8. 注意事项

- 权重文件必须与代码中的 `assign_weights` 顺序完全匹配，否则会得到错误推理结果。
- 棋盘状态使用 `int` 表示（节省内存），但神经网络需要 `float` 输入，注意类型转换。
- 默认自对弈是 AI vs AI（双方都使用 MCTS），若需 AI vs 随机，将对手分支改为 `random_move`。
- 确保 Eigen 的 Tensor 模块可用（某些版本需要手动包含 `unsupported/Eigen/CXX11/Tensor`）。

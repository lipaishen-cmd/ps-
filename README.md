# PCB 动态重调度双 Actor PPO 论文项目

基于分层双 Actor PPO（AD-HG-DAPPO）的 PCB 钻孔车间事件驱动动态重调度求解与评测代码库。

## 目录结构

```text
├── agent/            # 异构图构建、HGNN 编码器、双 Actor 策略、Critic、经验池与 HPPO 训练器
├── baselines/        # 事件级迭代贪婪（IG）、外部 RL 基线（AM-A2C / ET-DQN / IDDQN / Transformer-A3C）与统一评估器
├── common/           # 公共路径、原子 I/O、SHA-256 校验、统计校正与 RNG 工具
├── configs/          # 实验协议、随机种子、IG 与出表配置文件
├── data/             # 动态场景数据集、资格策略与场景生成器
├── environment/      # PCB 钻孔物理工时模型、数据校验、解生命周期与统一解码器
├── experiments/      # 消融实验（单 Actor）、运行耗时统计、配对统计检验与自动出表
├── result/           # 训练权重、日志、对比结果与综合报告
├── scripts/          # TensorBoard 启动与参数/结构协议校验脚本
├── tests/            # 集中单元测试与回归测试套件
├── run_experiments.py
├── train.py
├── train_stage1.py
├── train_stage2.py
└── train_stage3.py
```

## 常用命令

### 训练主算法

```bash
python train.py --stage 1 --seed 1
python train.py --stage 2 --seed 1
python train.py --stage 3 --seed 1
# 或直接运行分阶段脚本
python train_stage1.py
```

### 统一实验调度

```bash
python run_experiments.py --dry-run
python run_experiments.py --seeds 1,2,3 --only build_tables
```

### 单元测试与协议检查

```bash
python -m unittest discover -s tests -p "test_*.py" -v
python scripts/calibration/run_validation_suite.py
```

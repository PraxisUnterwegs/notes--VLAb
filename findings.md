# 发现与决策

## 需求
- 用户希望像导师一样，逐步理解一个全新的代码仓库。
- 目标不是高层总结，而是理解“项目怎么运行起来”。
- 需要重点回答入口、第一行执行代码、多个入口的区别、以及最小学习路径。

## 研究发现
- 初步发现仓库根目录有 `README.md`。
- 发现了训练入口相关文件：`src/lerobot/scripts/train.py`、`src/lerobot/configs/train.py`。
- 还有 `examples/README.md`，说明仓库可能同时包含主流程和示例流程。
- README 推荐的标准运行方式是用 `accelerate launch ... src/lerobot/scripts/train.py ...` 启动训练，而不是 `python main.py`。
- `src/lerobot/scripts/` 目录下只有一个真实脚本入口：`train.py`。
- `examples/scripts/*.slurm` 是集群提交脚本，属于外层包装；它们最终还是会调用 `src/lerobot/scripts/train.py`。
- README 明确说明该仓库专注于 pretraining；fine-tuning 和 inference 建议迁移到 LeRobot 处理，因此这里没有面向用户的推理入口脚本。
- `train.py` 底部的 `if __name__ == "__main__": init_logging(); train()` 是 Python 层真正开始执行的位置。
- `train()` 使用 `@parser.wrap()` 装饰器，因此命令行参数会先经过 `src/lerobot/configs/parser.py` 中的封装逻辑，再传入 `TrainPipelineConfig`。
- `train()` 进入后的主顺序是：`cfg.validate()` → 分布式初始化 → `make_dataset(cfg)` → `make_policy(...)` → `make_optimizer_and_scheduler(...)` → 构建 `DataLoader` → 进入训练循环。
- 第一批真正“做项目核心工作”的代码是：
  - `src/lerobot/scripts/train.py` 中的 `cfg.validate()`、`make_dataset(cfg)`、`make_policy(...)`
  - 对应深入点分别在 `src/lerobot/configs/train.py`、`src/lerobot/datasets/factory.py`、`src/lerobot/policies/factory.py`

## 技术决策
| 决策 | 理由 |
|------|------|
| 先分析 README 和脚本入口，再追踪函数调用 | 更符合初学者建立整体执行链路的方式 |
| 将入口分成“命令行入口、Python 脚本入口、核心业务第一跳”三层解释 | 这样更容易理解“程序从哪里开始执行”这个问题 |

## 遇到的问题
| 问题 | 解决方案 |
|------|---------|
| 入口可能不止一个 | 后续按“训练 / 推理 / 示例”分别梳理 |

## 资源
- `README.md`
- `examples/README.md`
- `src/lerobot/scripts/train.py`
- `src/lerobot/configs/parser.py`
- `src/lerobot/configs/train.py`
- `src/lerobot/datasets/factory.py`
- `src/lerobot/policies/factory.py`

## 视觉/浏览器发现
- 当前任务以本地代码阅读为主，暂无浏览器内容。

---
*每执行2次查看/浏览器/搜索操作后更新此文件*
*防止视觉信息丢失*

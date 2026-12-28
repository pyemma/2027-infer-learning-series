# 2027 Infra 学习系列

本仓库收录 2027 年系统与推理基础设施相关的系列学习作业，各作业以独立目录存放，便于按顺序完成与对照。

当前作业：

- [**Assignment 1：推理引擎与 GPU Kernels**](assignment1-inference/) — Mini-SGLang 推理引擎与 MoE/FP8 GPU Kernels（CS336 风格 starter）
  - 讲义 PDF：[assignment1-inference/docs/infra2027_assignment1.pdf](assignment1-inference/docs/infra2027_assignment1.pdf)（含完整接口签名与契约）
  - Markdown 讲义：[assignment1-inference/docs/assignment1_handout.md](assignment1-inference/docs/assignment1_handout.md)
  - 学生文件仅列出待实现名称；在 `tests/adapters.py` 中接线你的实现后再跑测试

请在对应作业目录内安装依赖并运行命令，例如：

```bash
cd assignment1-inference
uv sync --extra dev
uv run pytest -v -m cpu
```

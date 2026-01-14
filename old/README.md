# 历史文件归档 (Old Files Archive)

本目录包含项目开发过程中的历史文件和临时脚本，已被新版本替代或不再需要。

## 📁 文件分类

### 文档类 (Documentation)

- `RESUME_TRAINING.md` - 断点续训功能说明（功能未最终实现）
- `LONG_TRAINING_GUIDE.md` - 长时间训练指南
- `TRAINING_CONFIG.md` - 训练配置详解
- `REPORT_README.md` - 报告文档说明
- `REPORT_FIGURES_SUMMARY.md` - 报告图表总结
- `REPORT_OPTIMIZATION_COMPLETE.md` - 报告优化完成总结
- `FINAL_REPORT_SUMMARY.md` - 最终报告总结

### 测试脚本 (Test Scripts)

- `demo_quick_test.py` - 快速功能测试脚本

### 超参数调优脚本 (Hyperparameter Tuning)

- `tune_dqn_hyperparams.py` - DQN 超参数调优
- `tune_ppo_hyperparams.py` - PPO 超参数调优
- `visualize_tuning_results.py` - 调优结果可视化

### 临时脚本 (Temporary Scripts)

- `ppo_optimized_config.py` - PPO 优化配置
- `compare_algorithms.py` - 算法对比
- `check_model_progress.py` - 模型进度检查
- `optimize_gifs.py` - GIF 优化

### Shell 脚本 (Shell Scripts)

- `run_simple_tuning.sh` - 简单调优实验
- `run_tuning_experiments.sh` - 调优实验
- `train_all_ppo_optimized.sh` - PPO 批量训练
- `train_dqn_v5.sh` - DQN v5 训练
- `train_ppo_optimized.sh` - PPO 优化训练
- `eval_all_dqn_v5.sh` - DQN v5 批量评估
- `resume_all_training.sh` - 批量续训
- `monitor_progress.sh` - 进度监控

## 📝 说明

这些文件被移至此目录的原因：

1. **功能已整合**: 相关功能已整合到主脚本中
2. **文档已过时**: 对应的文档内容已更新到主 README
3. **临时性质**: 开发过程中的临时工具和测试代码
4. **已被替代**: 有更好的新版本或新方法

## ⚠️ 注意

- 这些文件仅供参考，不保证可用性
- 如需使用，请先检查依赖和配置是否正确
- 建议优先使用主目录中的最新版本脚本

## 🗑️ 清理建议

如果确认不再需要这些文件，可以安全删除整个 `old/` 目录：

```bash
rm -rf old/
```

---

**归档时间**: 2026-01-14  
**归档原因**: 项目整理和代码清理

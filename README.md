# SelfOptimizePrompt

面向英语作文的词汇降级优化工具。项目会检测文本中的超纲词，检索允许词表中的候选替换词，并调用大模型在尽量保持原意、语法、时态和连贯性的前提下完成改写。

## 功能概览

- 支持初中、高中、四级三个词表等级：`junior`、`high`、`cet4`。
- 支持 API 超纲词检测和本地词表检测。
- 支持手动传入超纲词 `--oov-words` 作为第一轮优化目标。
- 使用 SentenceTransformer embedding + FAISS 为超纲词召回候选允许词。
- 支持 `jina-embeddings-v5-text-nano` retrieval 模式和 `jina-embeddings-v5-text-nano-text-matching` matching 模式。
- 输入文本会先做中文/全角标点转英文/半角标点的规范化。
- 向量索引会记录模型和 encode 配置；模型或 encode 方式变化时会自动重建缓存。

## 目录约定

本地 embedding 模型统一放在：

```text
models/jinaai/
```

例如：

```text
models/jinaai/jina-embeddings-v5-text-nano-text-matching
models/jinaai/jina-embeddings-v5-text-nano
```

`--embedding-model` 必须传本地模型路径，不使用远程模型名兜底。

## 快速运行

可以直接运行示例脚本：

```bash
sh run.sh
```

也可以手动运行：

```bash
python example_run.py \
  --vocab-level high \
  --top-n 10 \
  --max-rounds 3 \
  --oov-ratio-threshold 0.05 \
  --oov-detector-mode api \
  --model-name gpt-5.2 \
  --embedding-model models/jinaai/jina-embeddings-v5-text-nano-text-matching \
  --log-level info \
  --rebuild-index \
  --bus-key YOUR_BUS_KEY \
  --text "I have long been fascinated by Australia's unique natural beauty." \
  --task-prompt ""
```

## 常用参数

`--vocab-level`

目标词表等级。可选值：`junior`、`high`、`cet4`，也支持 `1`、`2`、`3`。

`--embedding-model`

本地 SentenceTransformer 模型路径。必填。模型应放在 `models/jinaai/` 下。

`--oov-detector-mode`

超纲词检测模式。可选值：

- `api`：调用超纲词检测服务。
- `local`：使用本地词表和简单词形还原逻辑检测。

只要传入的是 `api`，优化过程后续检测会一直走 API；不会因为传入 `--oov-words` 而切到本地检测。

`--oov-words`

手动指定第一轮要优化的超纲词。支持空格或逗号分隔：

```bash
--oov-words grateful selflessness pandemic sacrificing
```

提供该参数时，第一轮直接使用这些词作为优化目标；后续轮次仍按 `--oov-detector-mode` 重新检测。

`--top-n`

每个超纲词召回的候选词数量。

`--max-rounds`

最多优化轮数。

`--oov-ratio-threshold`

剩余超纲词数量 / 原始英文词数小于等于该阈值时，认为文本达标。

`--rebuild-index`

强制重建 FAISS 向量索引。切换词表、模型或 encode 逻辑后建议使用一次。

## Embedding 逻辑

`jina-embeddings-v5-text-nano-text-matching`

- 按官方 text matching 用法直接调用 `model.encode(texts)`。
- 不传 `task` 或 `prompt_name`。
- 检索 query 直接使用超纲词本身，例如 `sacrificing`。

`jina-embeddings-v5-text-nano`

- 使用 retrieval 模式。
- query 使用 `prompt_name="query"`。
- 词表文档向量使用 `prompt_name="document"`。
- 检索 query 使用固定描述模板，以表达“寻找更简单候选表达”的意图。

其他模型

- 直接调用 `model.encode(texts)`。
- 不传 Jina 专用参数。

## 向量缓存

向量索引缓存在：

```text
.<vocab-level>_vocab_cache/
```

缓存 metadata 会记录：

- embedding 模型路径
- encode 模式
- retrieval task
- document prompt name
- truncate dimension

如果当前配置和缓存 metadata 不一致，程序会自动重建索引。

## 输入文本规范化

`--text` 进入流程前会调用 `normalize_input_text()`：

- 中文标点转英文标点，例如 `，。！？；：、` 转为 `,.!?;:,`。
- 中文括号、引号转英文括号、引号。
- 全角英文字母、数字和常见全角符号转半角。

该规范化也会在直接调用 `optimize_to_junior_vocab()` 时执行。

## 输出内容

脚本会打印：

- 加载的词表数量
- 当前词表等级
- embedding 模型路径
- 每轮超纲词
- 每个超纲词召回的候选词
- 每轮改写结果
- 最终文本
- 是否达标和停止原因

## API 说明

超纲词检测 API 默认地址在 `junior_vocab_agent/api_oov_detector.py` 中配置。

大模型改写 API 默认地址在 `junior_vocab_agent/llm_gateway.py` 中配置，运行时需要提供 `--bus-key`。

## 开发检查

不写入 `__pycache__` 的语法检查：

```bash
python -c "import ast, pathlib; [ast.parse(pathlib.Path(p).read_text(encoding='utf-8')) for p in ['example_run.py','junior_vocab_agent/optimizer.py','junior_vocab_agent/retriever.py','junior_vocab_agent/vector_store.py']]"
```

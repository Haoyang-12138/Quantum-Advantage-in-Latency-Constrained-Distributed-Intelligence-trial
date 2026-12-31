# 原始资料与复核入口

下列资料用于设计对照和界定已有工作。设计期做了来源核对，尚未开展系统性优先权审查或复现实验。

## 数据

- [Lewis Carroll, Alice’s Adventures in Wonderland](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11/blob/7f18748e114b994d5d9454d5793581bc0b9cf9d7/11.txt)。原始 Git blob 为 `9d73b1d7447b7ddc158b1b157f5f700d21bd2fb7`。仅取第一章标题起至最后 THE END 之前的正文，将连续空白合并成一个空格。设计期已校验预处理得到 142401 个 ASCII 字符。未训练或评分。可选 [预处理脚本](trial/prepare.py) 支持本地原始文本路径。
- [Lewis Carroll, Through the Looking-Glass](https://github.com/GITenberg/Through-the-Looking-Glass_12/blob/46dc9d18c6a61f94f15e9fb8977416c167fb3415/12.txt)。文件 Git blob 为 `4a23d60bb40bda76bf4e5b208f7966adc424f094`。用于结构复核。属同作者文本，不能用作跨领域证明。
- [Rastogi 等，Schema-Guided Dialogue 论文](https://arxiv.org/abs/1909.05855) · [固定版本的数据与格式](https://github.com/google-research-datasets/dstc8-schema-guided-dialogue/tree/e852981ae34990f4358979625854259302feaa78)。采用官方原始语料及评测约定。该语料来自模拟生成并经人工改写的任务型对话，具有多服务、跨轮状态和标注，不是带网络时钟的线上生产日志。站点切分、回放时间与干预均为实验处理。设计期查验了说明及训练文件入口，尚未检验合格干预数量。
- 保留来源、修订、下载脚本及文件校验值，原文和原始对话无需提交。数据不可用时报告缺失，不得用编造输入顶替主任务。

## 经典对照

- [Leviathan, Kalman & Matias, ICML 2023](https://proceedings.mlr.press/v202/leviathan23a.html)。推测解码可以在其采样规则下保持目标分布。这里的逐随机带核对更严格，不将两种承诺混为一谈。
- [Distributed Inference and Fine-tuning of Large Language Models Over The Internet](https://arxiv.org/abs/2312.08361)。分散部署已有实证工作。区分多请求吞吐与单请求时延。
- [Privacy-Aware Split Inference with Speculative Decoding for Large Language Models over Wide-Area Networks](https://arxiv.org/abs/2602.16760)。已有跨广域网切分与前瞻工作。用简单逐步方案做唯一对照不足以主张新颖性。
- [DSSD](https://arxiv.org/abs/2507.12000)。检查验证在设备与边缘端间如何分配。迁移前重新核对带宽、模型驻留和时延假设。

## 量子与因果

- [Ding 等，Quantum Nonlocality under Latency Constraints](https://arxiv.org/abs/2510.26349)。用于区分通信时序与关联集合。须另行处理连续生成、读出和历史反馈。
- [Beigi & König，非局域量子计算](https://arxiv.org/abs/1101.1065)。关注预共享纠缠与一轮经典通信之间的资源关系。不能据此断言任意经典神经网络可廉价移植，也不能把一种构造的资源成本当作全部协议的下界。

未来每轮给文献结论补充原文版本、页码或定理编号、适用场景和本轮不同处。预印本按预印本引用。

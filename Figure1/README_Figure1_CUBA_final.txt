Figure 1 CUBA final / 第一张图定稿代码 — 2026-11-30

已完成 / Completed
- 原生 BrainPy 2.4.4 / CPU，15种子×3输入条件=45次；每次重新运行，不复用旧COBA的输出。
- I/J固定使用种子1–5的平均原始曲线；所有15种子的原始输出同时保留，不按结果挑选。
- 独立原Notebook AST执行的种子1三条件，共110项连接、初始V、spike、firing_rate及末态数组比较完全相同。
- 45组原始npz与连接图SHA逐项校验；另从spike计数独立复算51采样点的5ms平滑firing rate。

模型敲定 / Fixed model
- 输出算子 CUBA；LIF求解 exp_auto，与后续代码统一这两项。
- Figure1权重=33，由旧COBA权重0.6、Erev=0、固定参考V=-55得到。
  它不是后续图的数值0.6，也不是精确COBA等效；没有按原图曲线拟合或继续搜索权重。
- dt=0.1ms；100ms；恒定输入25；5ms BrainPy firing_rate；真实毫秒DSRunner时钟。
- 神经元数、三种输入条件、类构造顺序、更新顺序及原先下游参数保留。
- local_connection_prob.csv原始字节保持。模型实际使用的8种投射均按CSV的source/target直接读取，无round。
  SGC/SAC-P→TPN-E: 0.070硬编码改为源表0.067985512；Other-RGC→E/O改为源表0.015269302/0.014352390。
  下游TPN→M/nMLF也直接读对应源表；保留原简化拓扑，没有补建CSV内所有可能连接。

图及计算 / Panels and readout
- 数据需更新：G（源表概率；0.070改为0.068）、I（新CUBA曲线）、J（对应面积占比）。C及解剖面板未改。
- I：先平均固定5次原始曲线，同一输入下E/O共同除以一个TPN峰值，显示归一化纵轴；原Hz版同时保留。
- J：A_E=sum(r_E)*dt_sec，A_O=sum(r_O)*dt_sec；P_E=A_E/(A_E+A_O)，P_O=A_O/(A_E+A_O)。
  从未缩放的平均每细胞群体Hz曲线计算；不是峰值占比，也不是按细胞数加权的总spike占比。
  没有分母补值。I的共同显示比例不改变J。
- n=5 J E/O: S56/SGC/SAC-P=0.877761/0.122239；SO-A=0.092440/0.907560；All RGCs=0.504506/0.495494。
- 15种子的选择性方向均保留；原COBA与最终CUBA并非逐点等效，不作逐点复现声明。

快速使用 / Rerun
1. 建立Python 3.12环境，安装 requirements_figure1_verified.txt，Notebook另需Jupyter/IPython。
2. 在Figure1目录执行：
   python figure1_final.py --output results/Figure1_CUBA_final_20261130 --workers 4
3. 仅复核并重新出图（要求完整15种子原始输出及相同源码）：
   python figure1_final.py --output results/Figure1_CUBA_final_20261130 --plot-only
4. 或打开Figure1_TwoPathway.ipynb按顺序Run All。FIGURE1_OUTPUT环境变量可指向现有结果目录。
   如修改模型/配置/CSV或本runner，必须指定新的输出目录；禁止改写旧hash强行复用。

保留和边界 / Preservation and limits
- 旧Figure1 Notebook及CSV已逐文件校验归档为 archives/Figure1_before_final_CUBA_20261130.zip。
- 先前COBA/模型比较/失败记录均留在outputs；本定稿有独立版本目录。
- 原FixedProb小群体固定出度取整行为保留：2个M-cell对应TPN-E→M-cell实际0条边。
  本次只验证TPN输出偏向，不能当作M-cell功能输出已验证。下游没有反馈到TPN。
- 物理毫秒时钟遵循原Figure1；后续whole-OT历史步索引问题未在本次改动中处理。
- 全部F3/robustness/组合筛选任务维持暂停；Figure2及原稿文字未改；没有上传GitHub。
- 已核验的源代码、环境与结果hash见 RELEASE_MANIFEST.json / protocol.json / INDEPENDENT_NOTEBOOK_PARITY.json。

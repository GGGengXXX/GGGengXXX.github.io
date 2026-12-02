/* ==========================================================================
   Mobile Manipulation Survey — Minimal Interactive Monograph Logic
   ========================================================================== */

const PAPERS_BY_ID = {};
let TABLES = { datasets: [], benchmarks: [], industry: [] };
let CURRENT_LANG = 'en';

const state = {
  savedIds: new Set(JSON.parse(localStorage.getItem('mm_survey_saved') || '[]')),
  activeScenario: 'door',
  activeStack: 's2_swallow_s1',
  openChallenge: 'c1',
  simMode: 'coordinated',
  simT: 1.0,
  simAnimId: null,
  lbScale: 1,
  openDatasetSource: null,
  benchEmbFilter: 'ALL',
  indSectorFilter: 'ALL',
  indEvFilter: 'ALL',
};

/* ---------- Bilingual Copy ---------- */
const I18N = {
  en: {
    brandTitle: 'Mobile Manipulation Survey',
    greetMorphi: 'Click to turn the Morphi cursor on or off. Double-click or press Shift+Enter to greet Morphi.',
    greetMorphiTouch: 'Tap to change expression. Double-tap to greet Morphi.',
    morphiExpressions: ['Smiling', 'Winking', 'Starry-eyed', 'Surprised', 'Shy', 'Curious', 'Grumpy', 'Teary', 'Sleepy'],
    dossierLeft: 'SURVEY MONOGRAPH · 2026',
    dossierRight: 'MOBILITY × MANIPULATION',
    coverTitleMain: 'Mobile Manipulation',
    coverTitleSub: 'A Survey from a Coordination Perspective',
    coverAffil: 'Vision and Learning Laboratory',
    btnAbstract: 'Abstract',
    abstractBody: 'When robots move beyond fixed workspaces, their position and body configuration shape what they can see, reach, and manipulate, while contact and geometry constrain how they can move. This survey organizes that coordination into three functional layers: task planning (S2), action generation (S1), and feedback control (S0). It compares how systems share these responsibilities, how representations and training data support coordination and transfer across embodiments, and what benchmarks and real deployments reveal about the gap between demonstrated skills and sustained operation.',
    btnCode: 'GitHub',
    plateHint: 'Click figure to inspect full resolution',
    modeFixed: 'Fixed-Base',
    modeSeq: 'Move-then-Manipulate',
    modeCoord: 'Coordinated',
    tocPerspective: 'Why Coordination',
    tocFramework: 'System Framework',
    tocStacks: 'Redrawing Boundaries',
    tocTimeline: 'Evolution Timeline',
    tocRepr: 'Representations & Data',
    tocDatasets: 'Public Datasets',
    tocEval: 'Benchmarks & Progress',
    tocFrontiers: 'Shifts & Bottlenecks',
    tocCite: 'Citation',
    s1Title: 'Why Coordination Is the Core Problem',
    s1P1: 'In fixed-base manipulation, the workspace is static; in “move-then-manipulate” pipelines, a locally valid base pose often becomes an obstruction the moment a door swings or a contact force shifts balance. Because mobility and manipulation share a single kinematic chain, every base displacement simultaneously alters <strong>camera viewpoints, arm reachability, and physical stability</strong>.',
    s1P2: 'Rather than fragmenting the field by hardware platform (wheeled vs. quadrupedal vs. humanoid), this survey organizes mobile manipulation around three interconnected guiding questions:',
    q1Head: '1. How is coordination achieved?',
    q1Body: 'Distinguishing task planning (S2), action generation (S1), and feedback control (S0)—and how layer boundaries shift under the two-sided squeeze on S1.',
    q2Head: '2. How do frames & data support it?',
    q2Body: 'Aligning dynamic viewpoints, coordinate frames ({W}/{B}/{E}/{O}), heterogeneous action encodings, and multi-source robot/human datasets.',
    q3Head: '3. How is it evaluated & deployed?',
    q3Body: 'Looking past binary task success to isolate coordination quality across simulation benchmarks and real-world industry deployments.',
    fig1Lbl: 'Fig. 1.',
    fig1Cap: 'Overview of mobility–manipulation coordination across system architectures (§3), representations & data (§4–5), evaluation (§6), applications (§7), and open frontiers (§8). Click to inspect full resolution.',
    s2Title: 'System Framework: S2, S1, and S0',
    s2Mechanisms: 'Coordination Mechanisms',
    s2Lead: 'A manipulation requirement enters decision-making at three distinct timescales. Select an everyday task below to trace how <strong>S2</strong> (planning), <strong>S1</strong> (action generation), and <strong>S0</strong> (feedback control) divide responsibility.',
    s2StacksTitle: 'Redrawing the Boundaries of Coordination: Emerging Trends across S2, S1, and S0',
    s2StacksLead: 'In contemporary systems, the boundaries among S2, S1, and S0 are no longer static. Agentic VLMs (S2) push high-level reasoning downward into execution, while whole-body trackers and compliant controllers (S0) expand upward—squeezing the learned policy layer (S1) from both ends. Explore the two central questions framing this shift below.',
    s2TimelineTitle: 'Evolution by Coordination Layer',
    s2TimelineLead: 'Rather than replacing one another, explicit optimization, learned policies, foundation models, and whole-body controllers address mobility–manipulation coupling through complementary mechanisms.',
    fig2Lbl: 'Fig. 2.',
    fig2Cap: 'Representative methods in task planning (S2), action generation (S1), and feedback control (S0).',
    fig3Lbl: 'Fig. 3.',
    fig3Cap: 'Three rows pair each coordination decision with methods that implement it. S2 can send a subtask to S1 or an action directly to S0. S1 can send S0 a motion reference.',
    fig4Lbl: 'Fig. 4.',
    fig4Cap: 'Three routes for coordination: direct S2 → S0 when a task can pause, S1 under S2 when long-horizon planning meets continuous visual and contact control, and standalone S1 when planning is light.',
    s3Title: 'Representations and Data Foundations',
    s3Lead: 'When the robot base moves, onboard camera views shift, reference frames rotate, and fixed-arm datasets lose alignment. Explore the four core design layers that make coordinated learning physically consistent.',
    tabRepr: 'Obs & Action Interfaces',
    tabFrames: 'Reference Frames',
    tabSources: 'Data Sources',
    tabPipeline: 'Processing & Integration',
    r1Head: 'Multi-View & Active Memory',
    r1Body: 'Head cameras map workspaces while wrist views align contact. Because motion occludes past targets, spatial and process memory become essential.',
    r2Head: 'Unified, Factorized, or WBC',
    r2Body: 'Policies either emit one flat vector, exchange features across mobility/arm branches, or output task targets delegated to whole-body control.',
    r3Head: 'Timing & Action Encoding',
    r3Body: 'Chunking must compensate for slower base dynamics, while discrete tokenizers and latent actions connect human videos to physical execution.',
    fig5Lbl: 'Fig. 5.',
    fig5Cap: 'Observation views, action parameterization, reference frames, and action encoding illustrated on mobile peg-in-hole insertion.',
    fwTitle: 'Global Anchor',
    fwDesc: 'Static scenes stay fixed; suited to multi-room navigation but sensitive to localization drift.',
    fbTitle: 'Body-Centric',
    fbDesc: 'Separates arm reach from platform travel (Mobile UMI, Pixel pseudo-base, MoF).',
    feTitle: 'Translation-Invariant',
    feDesc: 'Targets expressed relative to current gripper pose (UMI, HoMMI) aid cross-embodiment transfer.',
    foTitle: 'Contact Geometry',
    foDesc: 'Aligns axes with hole or handle geometry to isolate lateral error from axial force.',
    fig6Lbl: 'Fig. 6.',
    fig6Cap: 'The exact same grasp-and-depart demonstration expressed in four coordinate frames—showing how frame choice governs trajectory invariance.',
    d1Head: 'Alignment vs. Scale',
    d1Body: 'Moving from teleoperation to simulation, sensorized capture, and human videos scales diversity while widening the morphology and action-label gap.',
    d2Head: 'Robot-Free Sensing',
    d2Body: 'Handheld grippers, head-hand rigs, tactile gloves, and wearable MoCap capture real-world kinematics and contact without teleoperating a robot.',
    d3Head: 'Commands ≠ States',
    d3Body: 'Wheel slip and latency separate commanded velocities from measured motion—recording both is critical for closed-loop coordination.',
    datasetsTitle: 'Public Datasets',
    datasetCount: count => `${count} ${count === 1 ? 'dataset' : 'datasets'}`,
    datasetSources: {
      'Human Videos': { hint: 'Human–object interaction' },
      'Sensorized Demonstrations': { hint: 'Handheld sensors · Gripper pose' },
      'Robot Teleoperation': { hint: 'Joint state · Base commands' },
      'Simulation Data': { hint: 'Simulated states · Expert trajectories' },
    },
    datasetsNote: '<strong>Legend:</strong> <em>ego+exo</em> = synchronized egocentric and external views; W2 = wheeled dual-arm robot; M = measured state; C = control command; Base ✓/✗/? = separate base-velocity command present/absent/unverified; cam-h sums hours across cameras.',
    s4Title: 'Benchmarks and Real-World Progress',
    s4Lead: 'High aggregate task success on “drive, stop, grasp” benchmarks does not isolate whether base–arm coordination actually helped. Compare benchmark evaluation coverage alongside real-world deployments across homes, logistics, manufacturing, and dynamic sports.',
    tabBench: 'Evaluation Benchmarks',
    tabIndustry: 'Real-World & Industry Progress',
    legExplicit: 'Explicit',
    legPartial: 'Partial',
    legNone: 'Not reported',
    thEmb: 'Embodiment',
    thBench: 'Benchmark',
    thBenchTasks: 'Tasks',
    thBenchScenes: 'Scenes',
    thComp: 'Completion',
    thEff: 'Efficiency',
    thSafe: 'Safety',
    thMetrics: 'Metrics',
    benchNote: '<strong>How to read this table:</strong> The ratings describe reported evaluation coverage. Three measurements still lack common standards: whether planning goals can become executable actions, how reliably low-level control executes them, and what benefit base–arm coordination provides. *HumanoidBench and ManipArena are shown only for their mobile manipulation tasks.',
    fig9Cap: 'Processing mobile manipulation data, from motion reconstruction and sensor alignment to action retargeting, task annotation, and data curation.',
    fig11Lbl: 'Fig. 11.',
    fig11Cap: 'Representative mobile manipulation applications across everyday services, professional operations, and public and recreational applications.',
    industryEvidenceNote: 'Demo denotes a controlled or research demonstration, Trial an on-site pilot, and Deployed operational use.',
    applicationRequirementsTitle: 'Emerging Application Requirements',
    requirementWorkflowTitle: 'Integrated workflows',
    requirementWorkflowBody: 'Maintain a work objective as objects, resources, and workspaces change. Laundry management, for example, depends on which garments need processing and which appliances are available.',
    requirementContactTitle: 'Context-dependent interaction',
    requirementContactBody: 'Adjust the base, body, or hand as contact and geometry change. In surface finishing, tool contact must follow the shape and extent of the work surface.',
    requirementOperationTitle: 'Sustained operation',
    requirementOperationBody: 'Assess throughput, safety, recovery from interruptions, and how often people must intervene during ongoing work.',
    conclusionTitle: 'Conclusion',
    conclusionBody: 'Effective coordination depends on how task planning, action generation, and feedback control handle the dependencies between moving and manipulating. The right configuration varies with the task, the robot, and the available control interfaces. To move from isolated skills to sustained operation, the survey identifies four priorities: coordination across layers, knowledge transfer across data sources and robot embodiments, consistent spatial and temporal representations, and evaluation that measures the contribution of coordination beyond overall task success.',
    citationDraftNote: 'Draft citation. The author list and publication identifier are pending.',
    thDomain: 'Domain',
    thSystem: 'System',
    thDemoTask: 'Demonstrated / Deployed Task',
    thReadiness: 'Readiness',
    s5Title: 'Paradigm Shifts and Open Bottlenecks',
    s5Lead: 'Four trends trace changes in mobility, action models, training data and long-horizon autonomy. Six open challenges connect these developments to deployment.',
    s5BottlenecksTitle: 'Six Open Challenges',
    citeTitle: 'Citation',
    copyBib: 'Copy BibTeX',
    footerNote: 'Synced from Overleaf LaTeX & BibTeX source',
    backTop: '↑ Top',
    lbFit: 'Fit',
    drawerTitle: 'Reading List',
    copySavedBib: 'Copy All BibTeX',
    downloadBib: '.bib',
    clearSaved: 'Clear',
  },
  zh: {
    brandTitle: '移动操作综述',
    greetMorphi: '单击开启或关闭墨奇光标。双击或按 Shift+Enter 和墨奇打招呼。',
    greetMorphiTouch: '轻触换表情。双击和墨奇打招呼。',
    morphiExpressions: ['笑眯眯', '眨眼', '星星眼', '惊讶', '害羞', '好奇', '气鼓鼓', '泪汪汪', '打哈欠'],
    dossierLeft: '领域综述 · 2026',
    dossierRight: '移动 × 物理操作协调',
    coverTitleMain: '移动操作综述',
    coverTitleSub: '从“协调视角”统一任务规划、动作生成与全身控制',
    coverAffil: 'Vision and Learning Laboratory',
    btnAbstract: '摘要',
    abstractBody: '机器人走出固定工位后，位置与身体构型会改变视野、可达范围和操作条件；接触与几何约束又会反过来限制移动方式。本文从任务规划（S2）、动作生成（S1）和反馈控制（S0）三个功能层梳理这种协调，比较不同系统如何分配协调职责、表征与数据如何支持学习及跨本体迁移，以及评测与真实部署揭示了单项能力演示距离持续运行还有多远。',
    btnCode: 'GitHub',
    plateHint: '点击插图全屏缩放查看',
    modeFixed: '固定基座',
    modeSeq: '先走后抓',
    modeCoord: '车臂协同',
    tocPerspective: '为什么需要协调',
    tocFramework: '系统参考框架',
    tocStacks: '层间边界与趋势',
    tocTimeline: '技术演进脉络',
    tocRepr: '表征与数据基座',
    tocDatasets: '公开数据集',
    tocEval: '基准与产业进展',
    tocFrontiers: '迁移与开放瓶颈',
    tocCite: '引用',
    s1Title: '为什么“协调”是移动操作的核心问题',
    s1P1: '固定基座的工作空间是静态的；而在“先走后抓”的串行流水线中，停在门前的底盘往往在门板摆动或接触力变化时变成障碍。由于移动与操作共享同一运动学链，底盘每一次移动都会同时改变<strong>相机视角、手臂可达空间与物理稳定性</strong>。',
    s1P2: '本综述不按硬件本体把领域割裂成碎片，而是围绕三个彼此关联的核心问题建立统一框架：',
    q1Head: '1. 系统内部如何实现协调？',
    q1Body: '区分任务规划 (S2)、动作生成 (S1) 与反馈控制 (S0)，并剖析在 S2 下压与 S0 上扩的双向挤压下各层边界如何重划。',
    q2Head: '2. 表征与数据如何支撑？',
    q2Body: '对齐动态视角、参考坐标系（{W}/{B}/{E}/{O}）、异构动作编码，以及人/仿真/真机多源数据。',
    q3Head: '3. 如何科学评测与落地？',
    q3Body: '超越单一二值成功率，诊断跨层目标可行性，并梳理家庭、仓储、制造与动态场景的产业进展。',
    fig1Lbl: '图 1.',
    fig1Cap: '移动操作协调全景图：系统架构（§3）、表征与数据对齐（§4–5）、评测体系（§6）、真实应用（§7）与开放挑战（§8）。点击可全屏缩放查看。',
    s2Title: '系统框架：S2、S1 与 S0',
    s2Mechanisms: '分层协调机制',
    s2Lead: '操作约束在三个不同时间尺度上进入系统决策。点击下方日常任务，直观查看 <strong>S2</strong>（任务规划）、<strong>S1</strong>（动作生成）与 <strong>S0</strong>（反馈控制）如何分工。',
    s2StacksTitle: '重划协调边界：S2、S1 与 S0 的演进趋势',
    s2StacksLead: '在当代移动操作系统中，S2、S1 与 S0 之间的边界已不再静止。智能体视觉语言模型（S2）把高层推理向下推入执行层，而通用全身跟踪器与柔顺控制器（S0）也在向上扩张以吸收底层协调，从两端夹击中间的学习策略层（S1）。下方围绕两个紧密相连的核心问题展开分析。',
    s2TimelineTitle: '按协调层划分的演进脉络',
    s2TimelineLead: '显式优化、学习策略、基础模型与全身控制并非简单替代关系，而是分别在不同层级处理移动与操作的相互制约。',
    fig2Lbl: '图 2.',
    fig2Cap: '按任务规划（S2）、动作生成（S1）和反馈控制（S0）梳理代表性方法。',
    fig3Lbl: '图 3.',
    fig3Cap: '图中三行分别列出各层的协调决策与代表方法。S2 可将子任务交给 S1，也可直接向 S0 下发动作。S1 则可向 S0 提供运动参考。',
    fig4Lbl: '图 4.',
    fig4Cap: '三种协调路径：任务可以暂停时由 S2 直连 S0；长程规划与连续视觉、接触控制并存时让 S1 在 S2 引导下执行；规划较简单时则由 S1 独立运行。',
    s3Title: '表征与数据基座',
    s3Lead: '一旦机器人开始移动，机载视角漂移、参考系旋转、固定臂示教无法直接复用。切换下方标签，依次查看支撑协调学习的四个关键设计层。',
    tabRepr: '观测与动作接口',
    tabFrames: '参考坐标系',
    tabSources: '数据来源',
    tabPipeline: '处理与多源融合',
    r1Head: '多视角与时空记忆',
    r1Body: '头部相机提供全局导航线索，腕部相机保证精细接触对准；自运动导致目标反复出画，必须依赖空间记忆与任务进度记忆。',
    r2Head: '统一、分支或 WBC 接口',
    r2Body: '策略既可以输出扁平联合向量，也可以在移动与手臂分支间交互特征，或仅输出任务空间目标交由全身控制器分配冗余自由度。',
    r3Head: '时序对齐与动作编码',
    r3Body: '动作块预测需补偿底盘与手臂的响应延迟差，离散分词与隐动作编码则打通人类视频与真机控制之间的语义鸿沟。',
    fig5Lbl: '图 5.',
    fig5Cap: '以移动插孔任务为例，展示观测视角、动作参数化、参考坐标系与动作编码四个耦合维度。',
    fwTitle: '全局锚点',
    fwDesc: '静止场景坐标不变，适合跨房间导航，但强依赖无漂移的全局定位。',
    fbTitle: '本体中心',
    fbDesc: '将手臂伸展与底盘行进解耦（Mobile UMI、Pixel 伪底盘系、MoF）。',
    feTitle: '平移不变',
    feDesc: '以当前夹爪位姿为原点预测相对轨迹（UMI、HoMMI），跨本体迁移性极强。',
    foTitle: '接触几何',
    foDesc: '将坐标轴对齐孔口或把手几何，清晰分离侧向偏移与轴向力控。',
    fig6Lbl: '图 6.',
    fig6Cap: '同一段抓取与转身轨迹在四个坐标系下的形态对比——参考系选择直接决定策略需要学习的轨迹不变性。',
    d1Head: '本体对齐 vs. 规模多样性',
    d1Body: '从真机遥操到仿真、穿戴传感示教与人类视频，数据规模呈数量级放大，但形态与动作标签鸿沟同步加深。',
    d2Head: '无真机传感采集',
    d2Body: '手持夹爪、头手同步套件、触觉手套与动捕服可在无真机条件下获取精准运动学与接触力信号。',
    d3Head: '下发指令 ≠ 实测状态',
    d3Body: '轮底盘打滑与响应延迟使下发速度指令不同于实测运动，同时记录两者是学习闭环协调的前提。',
    datasetsTitle: '公开数据集',
    datasetCount: count => `${count} 个数据集`,
    datasetSources: {
      'Human Videos': { label: '人类视频', hint: '人与物体的交互' },
      'Sensorized Demonstrations': { label: '传感器示范', hint: '手持传感器 · 夹爪位姿' },
      'Robot Teleoperation': { label: '机器人遥操作', hint: '关节状态 · 底盘指令' },
      'Simulation Data': { label: '仿真数据', hint: '仿真状态 · 专家轨迹' },
    },
    datasetsNote: '<strong>图例说明：</strong><em>ego+exo</em> = 同步第一人称与外部视角；W2 = 轮式双臂机器人；M = 实测状态；C = 控制指令；Base ✓/✗/? = 是否包含独立底盘速度指令（有 / 无 / 未核实）；cam-h 为多相机累计时长。',
    s4Title: '基准评测与真实世界进展',
    s4Lead: '在“走过去、停下、再抓”任务上取得高成功率，并不能证明系统真正学会了车臂协调。下方对比现有评测基准的能力覆盖，以及真实世界落地进展。',
    tabBench: '评测基准覆盖',
    tabIndustry: '产业与真实场景进展',
    legExplicit: '明确覆盖',
    legPartial: '部分/间接',
    legNone: '未显式覆盖',
    thEmb: '本体',
    thBench: '基准',
    thBenchTasks: '任务数',
    thBenchScenes: '场景数',
    thComp: '完成度',
    thEff: '效率',
    thSafe: '安全',
    thMetrics: '主要指标',
    benchNote: '<strong>表格说明：</strong>表中的等级表示基准已报告的评测覆盖范围。三项指标仍缺少统一标准：规划目标能否转化为可执行动作、底层控制能否稳定执行，以及车臂协调带来多少收益。*HumanoidBench 和 ManipArena 仅列出与移动操作相关的任务。',
    fig9Cap: '移动操作数据的处理流程，从运动重建、传感器对齐，到动作重定向、任务标注和数据筛选。',
    fig11Lbl: '图 11.',
    fig11Cap: '移动操作在日常服务、专业作业及公共与休闲场景中的代表性应用。',
    industryEvidenceNote: 'Demo 指受控或研究演示，Trial 指现场试点，Deployed 指已投入实际运行。',
    applicationRequirementsTitle: '新兴应用需求',
    requirementWorkflowTitle: '组织完整工作流程',
    requirementWorkflowBody: '当物品、资源和工作空间变化时，机器人要持续围绕工作目标调整任务。以洗衣为例，它需要判断哪些衣物待处理、哪些设备可用。',
    requirementContactTitle: '适应具体场景的物理交互',
    requirementContactBody: '随着接触和几何条件变化，机器人需要调整底盘、机身或末端动作。例如做表面加工时，工具要沿着工件表面的形状与范围保持可行接触。',
    requirementOperationTitle: '维持连续运行',
    requirementOperationBody: '评估应覆盖持续作业的吞吐量、安全性、中断后的恢复能力，以及需要人工干预的频率。',
    conclusionTitle: '结论',
    conclusionBody: '有效协调取决于任务规划、动作生成和反馈控制分别如何处理移动与操作之间的依赖。合适的系统组成随任务、机器人本体和控制接口而变。为了从单项技能走向持续作业，综述提出四项重点：跨层协调、跨数据源与本体的知识迁移、一致的时空表征，以及能够衡量协调具体贡献的评测。',
    citationDraftNote: '以下为草稿引用，作者名单和正式发表编号待补。',
    thDomain: '应用领域',
    thSystem: '系统 / 模型',
    thDemoTask: '演示或部署任务',
    thReadiness: '成熟度',
    s5Title: '范式迁移与开放瓶颈',
    s5Lead: '四条趋势分别涉及移动方式、动作建模、训练数据和长程自主。下方六个开放问题梳理了这些进展走向实际部署时面临的困难。',
    s5BottlenecksTitle: '六个开放问题',
    citeTitle: '引用',
    copyBib: '复制 BibTeX',
    footerNote: '同步自 Overleaf LaTeX 与 BibTeX 源码',
    backTop: '↑ 顶部',
    lbFit: '适应窗口',
    drawerTitle: '阅读清单',
    copySavedBib: '复制全部 BibTeX',
    downloadBib: '下载 .bib',
    clearSaved: '清空',
  }
};

/* ---------- Domain Knowledge Data ---------- */
const SCENARIOS = [
  {
    id: 'door',
    labelEn: 'Open a Door',
    labelZh: '打开柜门 / 房门',
    layers: {
      S2: {
        en: 'Chooses approach side so the open door does not block subsequent inner access, and replans stance if unreachable.',
        zh: '提前决定从哪一侧停靠（避免打开外门后挡住后续操作），若站位不可达则触发重规划。',
        mechEn: 'Explicit TAMP & lookahead · Stance feasibility scoring',
        mechZh: '显式 TAMP 与多步前瞻 · 可达停靠位姿打分',
        papers: ['jiao2025smmp', 'ch3ref02', 'ch3ref06', 'ch3v2ref186']
      },
      S1: {
        en: 'Outputs synchronized pulling and base-retreat actions (or a world-frame handle trajectory) adapting to door angle.',
        zh: '依据视觉观测联合输出“拉门 + 底盘后撤/转向”动作块，或预测世界系手柄轨迹。',
        mechEn: 'Joint base–arm policies · Trajectory world models',
        mechZh: '车臂联合策略 · 轨迹世界模型择优',
        papers: ['fu2025mobilealoha', 'yang2024harmonicmm', 'chen2026mopa', 'ch3ref21']
      },
      S0: {
        en: 'Tracks the handle under obstacles and contact forces—shifting motion between base and arm, or switching priority to hold the door.',
        zh: '在实时障碍与接触力下动态分配底盘与关节运动，必要时切换任务优先级用机身抵门。',
        mechEn: 'Operational-space control · Whole-body MPC',
        mechZh: '操作空间控制 · 全身 MPC 优先级切换',
        papers: ['khatib1999mobile', 'ch3ref29', 'ch3ref28']
      }
    }
  },
  {
    id: 'kitchen',
    labelEn: 'Tidy a Kitchen',
    labelZh: '跨房整理厨房',
    layers: {
      S2: {
        en: 'Sequences multi-room skills (clear table → load dishwasher), plans waypoint chains, and updates spatial/process memory.',
        zh: '将高层指令拆解为多房间技能链，联合优化多站点停靠并持续维护空间与过程记忆。',
        mechEn: 'VLM task agents · 3D interaction chains · Spatial memory',
        mechZh: 'VLM 任务智能体 · 3D 交互链 · 空间记忆',
        papers: ['ichter2023saycan', 'liu2024okrobot', 'ch3ref07', 'ch3ref08']
      },
      S1: {
        en: 'Executes visually guided clearing, crouching, and bimanual loading via mobile VLAs or world-action models.',
        zh: '基于多视角视觉与子目标，通过移动 VLA 或世界动作模型输出协调的躯干、双臂与底盘动作。',
        mechEn: 'Mobile VLAs · World-action models',
        mechZh: '移动 VLA · 世界动作模型',
        papers: ['pi2025pi05', 'figure2026helix02', 'jiang2026wholebodyvla', 'fan2026mobilewam']
      },
      S0: {
        en: 'Maintains bipedal balance or smooth wheeled tracking while realizing high-frequency joint commands from sparse hand/head targets.',
        zh: '在下蹲、转向与起身过程中保持平衡，高频跟踪稀疏头手目标并输出底层关节力矩。',
        mechEn: 'Whole-body IK · General motion trackers',
        mechZh: '全身逆解 · 通用全身运动跟踪器',
        papers: ['sundaresan2026homer', 'xu2026hommi', 'ha2025umionlegs']
      }
    }
  },
  {
    id: 'obstructed',
    labelEn: 'Obstructed Grasp',
    labelZh: '抓取遮挡物体',
    layers: {
      S2: {
        en: 'Detects blocking geometry, inserts an obstacle-clearing step, or switches to another reachable object satisfying the goal.',
        zh: '当几何约束回传当前目标无可行站位时，插入移障步骤或改选同类可达物体。',
        mechEn: 'Constraint-coupled TAMP · Feasible-stance revision',
        mechZh: '几何约束回传规划 · 可行站位修正',
        papers: ['ch3ref02', 'ch3ref08', 'ch3v2ref186', 'ch3v2ref181']
      },
      S1: {
        en: 'Actively adjusts gaze/head viewpoint to resolve occlusion while conditioning arm predictions on base motion.',
        zh: '主动调节头部视角消除遮挡，并让手臂动作预测显式条件化于底盘运动趋势。',
        mechEn: 'Active gaze · Cross-branch motion conditioning',
        mechZh: '主动视角控制 · 车臂双向条件化',
        papers: ['xu2026hommi', 'ch3ref13', 'sec4liu2026incom', 'chen2025acdit']
      },
      S0: {
        en: 'Exploits kinematic redundancy (torso pitch/yaw, leg posture) to reach around clutter without violating joint or collision limits.',
        zh: '利用躯干俯仰偏航与下肢姿态等冗余自由度绕开杂物，严格满足关节限位与无碰撞约束。',
        mechEn: 'Posture-aware WBC interfaces',
        mechZh: '姿态感知全身控制接口',
        papers: ['ch3v2ref183', 'ch3v2ref184', 'fu2023deepwholebody', 'ch3ref31']
      }
    }
  },
  {
    id: 'cart',
    labelEn: 'Push Heavy Load',
    labelZh: '推拉与搬运重物',
    layers: {
      S2: {
        en: 'Plans payload-aware corridors and selects keyframes or hand–body coupling modes (hand fixed in space vs. following torso).',
        zh: '按负载包络规划通行走廊，并选择关键帧或“手固定空间 / 手随躯干”等协同模式。',
        mechEn: 'Keyframe selection · Hand–body mode orchestration',
        mechZh: '关键帧调度 · 手身耦合模式选择',
        papers: ['ch3ref05', 'ch3v2ref183', 'dyna2026dyna21']
      },
      S1: {
        en: 'Generates synchronized locomotion velocity, torso posture, and contact-aware bimanual trajectories using force/tactile cues.',
        zh: '融合力与触觉历史观测，同步生成行进速度、躯干姿态与双臂接触轨迹。',
        mechEn: 'Contact-aware & multi-frame policies',
        mechZh: '接触感知与多坐标系策略',
        papers: ['sec4jang2026wtumi', 'sec4wang2026mof', 'dyna2026dyna21']
      },
      S0: {
        en: 'Estimates hand loading and gait disturbances online to regulate leg, waist, and arm forces without internal hand fighting or tipping.',
        zh: '在线估计双臂载荷与步态扰动，协调腰腿与双臂施力，避免双手内耗抵消或机身倾倒。',
        mechEn: 'Force-aware WBC · Closed-loop gait response MPC',
        mechZh: '力感知全身控制 · 闭环步态响应 MPC',
        papers: ['zou2026forpc', 'ch3ref34', 'ma2022combining']
      }
    }
  }
];

const BOUNDARY_TRENDS = [
  {
    id: 's2_swallow_s1',
    tabEn: '3.3.1 Will System 2 Swallow System 1?',
    tabZh: '3.3.1 S2 会吞并 S1 吗？',
    nodes: ['S2', 'IFACE', 'S0'],
    headingEn: 'Direct S2 → S0 works when a task can pause—then hits the visuo-contact gap',
    headingZh: '任务可暂停时 S2 可直连 S0，但在高频视觉与接触耦合处触及硬上限',
    leadEn: 'Whenever S0 can keep the body and contact stable across S2’s inference interval (e.g., pausing to inspect a jammed plug), slow VLM reasoning can guide S0 directly. Under continuous body–hand motion and complex contact, however, each link in the S2 → interface/code → S0 chain runs into a distinct wall.',
    leadZh: '只要 S0 能在 S2 的推理间隙稳住机身平衡或柔顺接触（例如卡住插头时暂停观察），慢速 VLM 推理就能直接接管协调；但一旦进入连续手身耦合与复杂接触，S2 → 接口/代码 → S0 链条的每一环都会撞上硬天花板。',
    calloutLabelEn: 'Why S2 is taking on a larger role',
    calloutLabelZh: '为什么 S2 正在承担更大的协调角色',
    calloutItems: [
      {
        titleEn: 'Global spatial lookahead',
        titleZh: '全局空间前瞻',
        bodyEn: 'Small stopping errors leave targets unreachable; with persistent spatial memory, S2 picks manipulation-familiar stances or switches to an alternative reachable object.',
        bodyZh: '局部策略微小的停步误差就会导致目标不可达；借助持久空间记忆，S2 可选择符合操作视角的站位，或在无可行站位时改选替代物体。',
        papers: ['jiang2026wholebodyvla', 'sec4liu2025dynamem', 'ch3ref06', 'ch3v2ref186']
      },
      {
        titleEn: 'Closed-loop failure recovery',
        titleZh: '闭环失败恢复',
        bodyEn: 'S2 monitors execution progress and triggers stance replanning or retries; ablations confirm removing reachability checks or stance replanning sharply cuts long-horizon success.',
        bodyZh: '执行受阻或抓取落空时，S2 监控进度并触发站位重规划与重试；消融实验表明去掉可达校验或站位重规划会显著拉低长程成功率。',
        papers: ['ch3v2ref185', 'ch3v2ref181']
      }
    ],
    points: [
      {
        tagEn: 'Direct S2 → S0 · Action Interface & Code as Policy',
        tagZh: '直连路径 S2 → S0 · 动作接口与代码即策略',
        bodyEn: 'Direct control fills a compact S0 interface with motion keyframes, body targets, or compliant trajectories. Code-as-policy systems turn tasks into programs that call perception checks and control primitives. METATRON illustrates how an agent can write and revise control code over S0.',
        bodyZh: '直接控制通过运动关键帧、身体目标或柔顺轨迹向 S0 下发指令。代码即策略把任务编译成可调用感知检查与控制原语的程序。以 METATRON 为例，智能体可以在 S0 之上编写并修订控制代码。',
        papers: ['ch3ref05', 'ch3v2ref183', 'ch3v2ref184', 'ch3v2ref201', 'contactharness2026', 'ch3ref08', 'cybowaiter2026', 'ch3v2ref194']
      },
      {
        tagEn: 'Ceiling 1 · S2 is too slow for real-time body–hand coupling',
        tagZh: '上限 1 · S2 速度不足以支撑实时手身耦合',
        bodyEn: 'During simultaneous base motion and manipulation, base sway, camera shifts, and hand position interact dozens of times per second—far faster than second-scale VLM reasoning or code loops can close before an object slips.',
        bodyZh: '边移动边操作时，底盘晃动、视角变化与手部位姿每秒相互影响数十次；哪怕切断单向车臂实时反馈都会拉低成功率，秒级 VLM 推理或代码执行无法在物体滑落前闭合高频回路。',
        papers: ['sec4liu2026incom', 'ch3ref13', 'su2026dspv2']
      },
      {
        tagEn: 'Ceiling 2 · Fixed interfaces and code break down on complex contact',
        tagZh: '上限 2 · 固定接口与规则代码在复杂接触下失效',
        bodyEn: 'Pre-designed knobs omit critical DoFs (removing torso pitch/yaw immediately degrades low reaches and box carrying), while deformable objects and continuous two-hand force balancing defy static rules and stop-and-go code.',
        bodyZh: '预设计指令接口一旦缺少关键自由度（如去掉 HITCH 躯干俯仰/偏航）就会立即损害低位抓取与搬箱；面对柔性物体或推车双臂连续力平衡，固定规则与走停式代码均难以为继。',
        papers: ['ch3v2ref183', 'cybowaiter2026', 'zou2026forpc']
      },
      {
        tagEn: 'Ceiling 3 · S0 lacks scene perception and general contact handling',
        tagZh: '上限 3 · S0 缺乏场景感知与通用接触处理（视觉–接触断层）',
        bodyEn: 'Universal trackers rely only on proprioception and degrade under payloads or contact switches. Because S0 cannot see an occluded or deforming object and S2 cannot react fast enough, open-world mobile manipulation leaves a visuo-contact gap that keeps learned S1 indispensable.',
        bodyZh: '通用全身跟踪器仅依赖本体感知、看不到外部场景，且在负载或接触切换时精度下降。由于 S0 看不见遮挡/形变而 S2 反应不够快，开放世界移动操作留下一道“视觉–接触断层（visuo-contact gap）”，令学习型 S1 不可替代。',
        papers: ['ch3v15source2', 'ch3v2ref174', 'dynamimic2026', 'ch3v2ref179', 'ch3ref33', 'sec4chen2026m3tele']
      }
    ]
  },
  {
    id: 's1_evolve',
    tabEn: '3.3.2 How Should System 1 Evolve?',
    tabZh: '3.3.2 S1 应该如何演进？',
    nodes: ['S2', 'S1', 'S0'],
    headingEn: 'Two paths for S1: under an external planner or in a standalone loop',
    headingZh: 'S1 的两条路径：由外部规划引导，或独立闭环',
    leadEn: 'Under S2, S1 focuses on fast local hand–body coordination while S0 handles whole-body control. When planning is lightweight, S1 can incorporate subtask breakdown and memory into its own fast loop and drive S0 directly.',
    leadZh: '在 S2 引导下，S1 专注于快速的局部手身协同，S0 负责全身控制。规划较轻时，S1 可以把子任务拆解和记忆纳入自身的快速闭环，直接驱动 S0。',
    calloutLabelEn: 'Where monolithic end-to-end S1 falls short',
    calloutLabelZh: '现有单体端到端 S1 的两端瓶颈',
    calloutItems: [
      {
        titleEn: 'Downward embodiment coupling',
        titleZh: '向下与硬件本体紧耦合',
        bodyEn: 'Predicting hardware-specific base velocities, timing offsets, and joint targets locks platform dynamics into policy weights, blocking transfer of expensive whole-body teleoperation across morphologies.',
        bodyZh: '直接输出特定机型的底盘速度、时序偏置与关节目标会把硬件动力学锁死在权重中，令昂贵的全身遥操作数据难以跨本体迁移。',
        papers: ['fu2025mobilealoha', 'ch3ref04']
      },
      {
        titleEn: 'Upward shortcut overfitting & brittle grounding',
        titleZh: '向上过拟合捷径与语义退化',
        bodyEn: 'Fine-tuning on narrow demos induces absolute-pose overfitting and erodes VLM semantic grounding unless carefully co-trained; S2 cannot rescue out-of-distribution S1 execution failures.',
        bodyZh: '在窄分布示教上微调容易诱发绝对位姿过拟合与视觉捷径并侵蚀底层 VLM 语义落地；当 S1 在分布外执行失败时，S2 推理无法突破其物理上限。',
        papers: ['pi2025pi05']
      }
    ],
    points: [
      {
        tagEn: 'Core Mandate · High-rate visuo-motor & tactile/force coordination',
        tagZh: '核心定位 · 高频视觉–运动与触觉/力反馈闭环',
        bodyEn: 'Given a local subgoal from S2, S1 synchronizes hand and body motion through shifting viewpoints and occlusions (subsystem-aligned visual queries, multi-frame denoising), and fuses high-frequency tactile and force cues when vision hides slip or deformation.',
        bodyZh: '在 S2 给出的局部子目标下，S1 借助子系统对齐视觉查询与多坐标系去噪应对视角漂移与遮挡，并在视觉被遮挡时直接融合高频触觉与力信号实时修正抓取与机身姿态。',
        papers: ['chen2026mopa', 'sec4wang2026mof', 'sec4jang2026wtumi', 'new25arxiv261012558']
      },
      {
        tagEn: 'Shift 1 · Decouple the S1–S0 action interface',
        tagZh: '方向 1 · 解耦 S1–S0 动作接口',
        bodyEn: 'Output intermediate motion targets—explicit task-space hand/gaze trajectories or sparse body poses and whole-body latent tokens decoded by a matched tracker—so one mature S0 serves many tasks while human-centered demonstrations transfer across platforms.',
        bodyZh: '不再直接预测本体专属关节指令，而是输出任务空间手部/视线轨迹，或稀疏机身姿态与全身隐动作 token 交由匹配跟踪器解码，实现同一成熟 S0 跨任务复用与跨平台示教共享。',
        papers: ['ha2025umionlegs', 'xu2026hommi', 'ch3v2ref170', 'ch3v2ref178', 'ch3v2ref171']
      },
      {
        tagEn: 'Shift 2 · Make S1 steerable and correctable for S2',
        tagZh: '方向 2 · 让 S1 对 S2 可引导、可打断、可纠错',
        bodyEn: 'Move beyond vague text prompts and uninterruptible black-box skills: accept structured spatial goals from S2, support mid-skill interruption, and feed whole-body takeover corrections back into S1 to turn recovery into a learned local capability.',
        bodyZh: '告别模糊文本提示与不可打断的黑盒技能：接收 S2 下发的结构化空间目标，支持技能中途打断与接管，并将全身人工纠错回流训练为本地恢复能力而非整任务重启。',
        papers: ['ch3ref24']
      },
      {
        tagEn: 'Shift 3 · Move beyond pure imitation with world models, RL, and scalable data',
        tagZh: '方向 3 · 超越纯模仿：世界预测、RL 后训练与可扩展数据',
        bodyEn: 'Overcome behavior-cloning compounding errors via world–action future prediction, RL post-training, and web co-training, while decoupled interfaces unlock egocentric human video, counterfactual augmentation, and contact-preserving simulation rollouts.',
        bodyZh: '结合世界动作模型的未来状态预测、强化学习后训练与网络多模态联合训练突破离线模仿上限；解耦接口进一步释放第一人称人类视频、反事实视频增强与保接触仿真等无真机数据。',
        papers: ['fan2026mobilewam', 'ch3ref21', 'sec4li2026omega0', 'ch3ref18', 'dyna2026dyna21', 'sec4wang2026prism', 'new25arxiv250926633', 'ch3v2ref198']
      },
      {
        tagEn: 'Standalone S1 → S0 · Lightweight planning and memory',
        tagZh: '独立 S1 → S0 · 轻量规划与记忆',
        bodyEn: 'Keeping subtask breakdown and execution in one fast loop reduces planner–skill handoffs. Optional S2 support remains useful for open-ended reasoning, search across unfamiliar rooms, or recovery from unexpected logical failures.',
        bodyZh: '把子任务拆解与执行放进同一个快速闭环，可以减少规划与技能之间的交接。面对开放式推理、陌生房间间的搜索，或意外逻辑错误后的恢复，仍可按需调用 S2。',
        papers: ['pi2025pi05', 'ch3v2ref171', 'ch3v15source2']
      }
    ]
  }
];

const SHIFTS = [
  {
    fromEn: 'Collision-free arrival',
    fromZh: '仅追求无碰撞到达',
    toEn: 'Manipulation-aware stance & trajectory',
    toZh: '面向可见性与可达性的停靠与轨迹',
    papers: ['ch3ref06', 'wu2025moto', 'jiao2025smmp', 'jiang2026wholebodyvla']
  },
  {
    fromEn: 'Flat concatenated action vector',
    fromZh: '简单拼接的扁平动作向量',
    toEn: 'Phase- & expert-structured coordination',
    toZh: '分阶段坐标系与多专家解耦协同',
    papers: ['chen2026mopa', 'fan2026mobilewam', 'chen2026abotm05', 'chen2025acdit']
  },
  {
    fromEn: 'Per-robot whole-body teleoperation',
    fromZh: '逐机型从零全身遥操作采集',
    toEn: 'Cross-embodiment & human-video transfer',
    toZh: '复用固定臂 VLA、人手与跨本体先验',
    papers: ['wu2025momanipvla', 'ha2025umionlegs', 'xu2026hommi', 'fu2025mobilealoha']
  },
  {
    fromEn: 'Open-loop skill sequences',
    fromZh: '预先排定的技能序列',
    toEn: 'Long-horizon autonomy with memory and replanning',
    toZh: '用记忆追踪进度，遇到失败重新规划',
    papers: ['serf', 'most', 'owmmagent', 'emmoe']
  }
];

const CHALLENGES = [
  {
    id: 'c1',
    num: '01',
    titleEn: 'Architecture and Skill Composition',
    titleZh: '系统架构与技能组合',
    qEn: 'Who takes over when a high-level plan violates physical balance or reachability?',
    qZh: '高层规划违反平衡或可达约束时，如何闭环接管与修正？',
    nowEn: 'Isolated S2 planners, S1 policies, and S0 controllers each work reliably within fixed interfaces.',
    nowZh: 'S2 规划、S1 策略与 S0 控制器在各自固定接口内均已能稳定执行典型技能。',
    gapEn: 'One-way handoffs fail silently under contact loads, balance shifts, or unreachable stances.',
    gapZh: '单向层级接口僵硬：遭遇外力接触、失衡或站位不可达时缺少底层向高层的实时回传。',
    dirEn: 'Bidirectional feasibility feedback letting S0/S1 physical boundaries reshape S2 stances and subgoals online.',
    dirZh: '构建双向可行性反馈回路，让底层物理与视觉边界实时反哺高层站位与子目标修正。',
    papers: ['ch3v2ref181', 'ch3ref08', 'chen2026mopa', 'jiang2026wholebodyvla']
  },
  {
    id: 'c3',
    num: '02',
    titleEn: 'Spatial Intelligence and Long-Horizon Autonomy',
    titleZh: '空间智能与长程自主',
    qEn: 'How should a moving robot remember occluded objects and completed subtasks?',
    qZh: '边移动边遮挡时，如何同时维持空间位置记忆与任务进度记忆？',
    nowEn: 'Short observation histories and wrist cameras handle single-station local manipulation well.',
    nowZh: '短时历史帧与局部腕部相机已足以支撑单一工位上的短程精细操作。',
    gapEn: 'Self-motion shifts camera extrinsics, accumulates localization drift, and makes identical views ambiguous across long horizons.',
    gapZh: '底盘自运动导致视角剧变与定位漂移，长程任务中“相同画面对应不同阶段”极易混淆。',
    dirEn: 'Unified spatial + process memory coupled with phase-adaptive coordinate frames.',
    dirZh: '融合环境空间记忆与任务进度记忆，并随交互阶段动态切换最优参考坐标系。',
    papers: ['serf', 'most', 'sec4wang2026mof']
  },
  {
    id: 'physical',
    num: '03',
    titleEn: 'Reliable Physical Interaction',
    titleZh: '可靠的物理交互',
    qEn: 'How does a robot keep its balance when a heavy door starts to move?',
    qZh: '沉重的门开始转动时，机器人怎样控制接触力并保持平衡？',
    nowEn: 'Whole-body controllers distribute forces across contacts and track a desired pose.',
    nowZh: '全身控制器可以在多个接触点间分配力，同时跟踪目标姿态。',
    gapEn: 'Unexpected friction or payload changes can disturb both the hand and the base.',
    gapZh: '摩擦或负载变化会同时扰动手部接触与底盘运动。',
    dirEn: 'Use force and tactile feedback to adapt contact and balance during execution.',
    dirZh: '结合力与触觉反馈，在执行中同时调节接触与平衡。',
    papers: ['zou2026forpc']
  },
  {
    id: 'transfer',
    num: '04',
    titleEn: 'Data Scaling and Sim-to-Real Transfer',
    titleZh: '数据扩展与仿真到真机迁移',
    qEn: 'Which examples teach the robot to recover when an approach leaves the hand short of its target?',
    qZh: '底盘到位后手仍够不到目标，哪些训练样本能教会机器人恢复？',
    nowEn: 'Simulation can generate approach and manipulation trajectories across many scenes.',
    nowZh: '仿真可以在多种场景中生成接近目标与操作的轨迹。',
    gapEn: 'Demonstrations often omit transitions and recovery. Small localization errors can make a simulated grasp unreachable on hardware.',
    gapZh: '示教常常缺少阶段切换与失败恢复。微小的定位偏差就可能让仿真中可达的抓取在真机上落空。',
    dirEn: 'Record failures and corrections, and use grasp outcomes to evaluate the preceding approach.',
    dirZh: '记录失败与纠正过程，并用抓取结果检验此前的接近动作。',
    papers: ['fu2025mobilealoha', 'robocasa365']
  },
  {
    id: 'c2',
    num: '05',
    titleEn: 'Cross-Embodiment Generalization',
    titleZh: '跨本体泛化',
    qEn: 'How can skills transfer cleanly across human hands, wheeled bases, and humanoids?',
    qZh: '如何在人手示教、轮式平台与人形机器人之间稳定复用技能？',
    nowEn: 'UMI grippers, human videos, and simulation cheaply scale task and scene diversity.',
    nowZh: '手持 UMI、人类视频与仿真已大幅降低场景与任务多样性的采集成本。',
    gapEn: 'Differences in kinematics, support dynamics, and missing base labels break direct deployment.',
    gapZh: '本体动力学差异与缺失底盘动作标签，导致跨形态直接部署时接触与轨迹失真。',
    dirEn: 'Shared task-space or latent motion interfaces paired with embodiment-specific S0 adapters.',
    dirZh: '以共享任务空间或隐动作接口对齐运动语义，配合本体专属 S0 适配器落地执行。',
    papers: ['xu2026hommi', 'ha2025umionlegs', 'wu2025momanipvla', 'sec5nasiriany2026robocasa365']
  },
  {
    id: 'c4',
    num: '06',
    titleEn: 'Evaluation and Benchmarking',
    titleZh: '评测方法与基准',
    qEn: 'How do we prove gains come from coordination rather than more data or a better gripper?',
    qZh: '如何将“协调机制的真实增益”从数据规模、感知和硬件差异中剥离出来？',
    nowEn: 'Modern suites span hundreds of household activities and whole-body humanoid simulation.',
    nowZh: '最新基准已覆盖数百种家庭活动及双足/四足全身物理仿真环境。',
    gapEn: 'Binary task success conflates perception, data, and control, masking where coordination fails or helps.',
    gapZh: '单一二值成功率把感知、数据与控制混在一起，看不出协调机制究竟在哪个环节起作用。',
    dirEn: 'Matched-data controlled ablations measuring cross-layer target feasibility, efficiency, safety, and recovery.',
    dirZh: '固定本体与数据的受控对比协议，同步量化跨层目标可行性、效率、安全与失败恢复。',
    papers: ['yang2024harmonicmm', 'sec5zhang2025m3bench', 'sec5wei2026simple', 'sec5wang2026odyssey']
  }
];

/* ---------- Utilities ---------- */
let toastTimer = null;
function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  el.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove('show'), 2200);
}

function copyText(text, msg) {
  navigator.clipboard.writeText(text).then(
    () => showToast(msg || (CURRENT_LANG === 'zh' ? '已复制' : 'Copied')),
    () => showToast('Copy failed')
  );
}

function esc(s) {
  return String(s || '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function downloadFile(filename, content) {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

/* ---------- §1 Interactive Door-Opening Coordination Demo ---------- */
function solve2LinkIK(bx, by, tx, ty, l1, l2) {
  let dx = tx - bx, dy = ty - by;
  let dist = Math.hypot(dx, dy);
  const maxR = l1 + l2 - 1;
  if (dist > maxR) {
    dx = (dx / dist) * maxR;
    dy = (dy / dist) * maxR;
    dist = maxR;
  }
  dist = Math.max(dist, Math.abs(l1 - l2) + 2);
  const baseA = Math.atan2(dy, dx);
  const cosA = Math.max(-1, Math.min(1, (l1 * l1 + dist * dist - l2 * l2) / (2 * l1 * dist)));
  const aA = Math.acos(cosA);
  return {
    ex: bx + l1 * Math.cos(baseA + aA * 0.85),
    ey: by + l1 * Math.sin(baseA + aA * 0.85),
    gx: bx + dx,
    gy: by + dy
  };
}

function renderDoorSim(t) {
  state.simT = t;
  const mode = state.simMode;
  const hingeX = 270, hingeY = 40, handleOffset = 136;
  const L1 = 54, L2 = 52;

  let bx = 420, by = 224, bAngle = -90, doorAngle = 0;
  let showAlert = false, alertText = '', alertX = 360, alertY = 115, trail = '';

  if (mode === 'fixed') {
    bx = 425; by = 232; bAngle = -95;
    const tx = hingeX + handleOffset, ty = hingeY + 9;
    const rx = bx - 6, ry = by - 44;
    const ik = solve2LinkIK(bx, by, rx + (tx - rx) * t, ry + (ty - ry) * t, L1, L2);
    if (t > 0.7) {
      showAlert = true;
      alertText = CURRENT_LANG === 'zh' ? '超出臂展（不可达）' : 'OUT OF REACH';
      alertX = (ik.gx + tx) / 2; alertY = (ik.gy + ty) / 2;
    }
    paintSim(bx, by, bAngle, 0, ik, showAlert, alertText, alertX, alertY, '');
    return;
  }

  if (mode === 'sequential') {
    if (t <= 0.45) {
      const p = t / 0.45;
      bx = 420 - 38 * p; by = 232 - 102 * p; bAngle = -90 - 10 * p;
    } else {
      bx = 382; by = 130; bAngle = -100;
      const p = (t - 0.45) / 0.55;
      doorAngle = Math.min(39, p * 44);
      if (doorAngle >= 33) {
        showAlert = true;
        alertText = CURRENT_LANG === 'zh' ? '门板撞击静止底盘' : 'DOOR HITS PARKED BASE';
        alertX = 374; alertY = 110;
      }
    }
    trail = 'M 420 232 L 382 130';
  } else {
    if (t <= 0.30) {
      const p = t / 0.30;
      bx = 420 - 16 * p; by = 224 - 88 * p; bAngle = -90 - 8 * p;
    } else {
      const p = (t - 0.30) / 0.70;
      doorAngle = p * 82;
      const rad = (doorAngle * Math.PI) / 180;
      bx = 404 - 52 * Math.sin(rad) + 12 * p;
      by = 136 + 68 * p;
      bAngle = -98 - 44 * p;
    }
    trail = 'M 420 224 L 404 136 Q 372 176 364 204';
  }

  const rad = (doorAngle * Math.PI) / 180;
  const hx = hingeX + handleOffset * Math.cos(rad) - 9 * Math.sin(rad);
  const hy = hingeY + handleOffset * Math.sin(rad) + 9 * Math.cos(rad);
  const reachF = Math.min(1, t / (mode === 'sequential' ? 0.45 : 0.30));
  const rx = bx - 8, ry = by - 36;
  const ik = solve2LinkIK(bx, by, rx + (hx - rx) * reachF, ry + (hy - ry) * reachF, L1, L2);
  paintSim(bx, by, bAngle, doorAngle, ik, showAlert, alertText, alertX, alertY, trail);
}

function paintSim(bx, by, bAngle, doorAngle, ik, showAlert, alertText, alertX, alertY, trail) {
  const doorEl = document.getElementById('simDoorGroup');
  if (!doorEl) return;
  doorEl.setAttribute('transform', `rotate(${doorAngle} 270 40)`);
  document.getElementById('simRobotBase').setAttribute('transform', `translate(${bx.toFixed(1)}, ${by.toFixed(1)}) rotate(${bAngle.toFixed(1)})`);
  const ws = document.getElementById('simWorkspace');
  ws.setAttribute('cx', bx.toFixed(1));
  ws.setAttribute('cy', by.toFixed(1));
  const col = state.simMode === 'coordinated' ? '#23765b' : (state.simMode === 'fixed' ? '#b83232' : '#b25626');
  ws.setAttribute('stroke', col);
  ws.setAttribute('fill', state.simMode === 'coordinated' ? 'rgba(35,118,91,0.05)' : 'rgba(59,91,219,0.04)');

  const tr = document.getElementById('simBaseTrail');
  tr.setAttribute('d', trail);
  tr.setAttribute('stroke', col);

  const a1 = document.getElementById('simArm1');
  a1.setAttribute('x1', bx.toFixed(1)); a1.setAttribute('y1', by.toFixed(1));
  a1.setAttribute('x2', ik.ex.toFixed(1)); a1.setAttribute('y2', ik.ey.toFixed(1));
  const a2 = document.getElementById('simArm2');
  a2.setAttribute('x1', ik.ex.toFixed(1)); a2.setAttribute('y1', ik.ey.toFixed(1));
  a2.setAttribute('x2', ik.gx.toFixed(1)); a2.setAttribute('y2', ik.gy.toFixed(1));
  document.getElementById('simElbow').setAttribute('cx', ik.ex.toFixed(1));
  document.getElementById('simElbow').setAttribute('cy', ik.ey.toFixed(1));
  document.getElementById('simGripper').setAttribute('cx', ik.gx.toFixed(1));
  document.getElementById('simGripper').setAttribute('cy', ik.gy.toFixed(1));

  const ag = document.getElementById('simAlert');
  ag.setAttribute('opacity', showAlert ? '1' : '0');
  if (showAlert) {
    document.getElementById('simAlertRing').setAttribute('cx', alertX.toFixed(1));
    document.getElementById('simAlertRing').setAttribute('cy', alertY.toFixed(1));
    const ln = document.getElementById('simAlertLine');
    ln.setAttribute('x1', (alertX - 12).toFixed(1));
    ln.setAttribute('y1', (alertY + 8).toFixed(1));
    ln.setAttribute('x2', '230');
    ln.setAttribute('y2', '168');
    document.getElementById('simAlertText').textContent = alertText;
  }

}

function updateSimCopy() {
  const el = document.getElementById('simTakeaway');
  if (!el) return;
  const isZh = CURRENT_LANG === 'zh';
  const map = {
    fixed: {
      cls: 'st-fail',
      tag: isZh ? '不可达' : 'Unreachable',
      txt: isZh ? '机械臂固定在静态工作空间内，无法触及门把手。' : 'Arm workspace is locked in place; the door handle lies out of reach.'
    },
    sequential: {
      cls: 'st-warn',
      tag: isZh ? '发生碰撞' : 'Obstructed',
      txt: isZh ? '先停在门前再拉门，摆动的门板会直接撞上静止底盘。' : 'A locally valid grasping stance becomes an obstacle as the door swings inward.'
    },
    coordinated: {
      cls: 'st-good',
      tag: isZh ? '流畅可行' : 'Feasible',
      txt: isZh ? '底盘随门板弧线平滑后撤与转向，始终保持安全净空与手臂可达。' : 'Base retreats and rotates continuously along the door arc to preserve clearance and reach.'
    }
  };
  const info = map[state.simMode];
  el.innerHTML = `<span class="bubble-status ${info.cls}">${info.tag}</span>${esc(info.txt)}`;
}

function startDoorLoop() {
  cancelAnimationFrame(state.simAnimId);
  const start = performance.now();
  const motionMs = 2200;
  const holdMs = 800;
  function tick(now) {
    const elapsed = (now - start) % (motionMs + holdMs);
    const t = Math.min(1, elapsed / motionMs);
    const eased = t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2;
    if (eased !== state.simT) renderDoorSim(eased);
    state.simAnimId = requestAnimationFrame(tick);
  }
  renderDoorSim(0);
  state.simAnimId = requestAnimationFrame(tick);
}

/* ---------- §2 Framework Renderers ---------- */
function renderInlineRefs(ids) {
  return `<div class="inline-refs">${ids.map(pid => {
    const p = PAPERS_BY_ID[pid];
    return `<button type="button" class="ref-link" onclick="openPaperModal('${pid}')">${esc(p ? p.short : pid)}</button>`;
  }).join('')}</div>`;
}

function renderScenarios() {
  const isZh = CURRENT_LANG === 'zh';
  const tabs = document.getElementById('scenarioTabs');
  tabs.innerHTML = SCENARIOS.map(sc =>
    `<button type="button" class="sel-btn ${sc.id === state.activeScenario ? 'active' : ''}" data-sc="${sc.id}">${esc(isZh ? sc.labelZh : sc.labelEn)}</button>`
  ).join('');
  tabs.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.activeScenario = b.dataset.sc;
    renderScenarios();
  }));

  const sc = SCENARIOS.find(s => s.id === state.activeScenario) || SCENARIOS[0];
  const meta = [
    { key: 'S2', dot: 'dot-s2', nameEn: 'S2 · Task Planning', nameZh: 'S2 · 任务规划', freq: '0.1–1 Hz' },
    { key: 'S1', dot: 'dot-s1', nameEn: 'S1 · Action Generation', nameZh: 'S1 · 动作生成', freq: '5–30 Hz' },
    { key: 'S0', dot: 'dot-s0', nameEn: 'S0 · Feedback Control', nameZh: 'S0 · 反馈控制', freq: '50–500 Hz' }
  ];

  document.getElementById('layersStack').innerHTML = meta.map(m => {
    const d = sc.layers[m.key];
    return `
      <div class="layer-row">
        <div class="layer-id-col">
          <div class="layer-head-inline">
            <span class="layer-dot ${m.dot}"></span>
            <span class="layer-title-sm">${isZh ? m.nameZh : m.nameEn}</span>
          </div>
          <span class="layer-freq-sm">${m.freq}</span>
        </div>
        <div class="layer-body-col">
          <p>${esc(isZh ? d.zh : d.en)}</p>
          <div class="layer-mech-line">${esc(isZh ? d.mechZh : d.mechEn)}</div>
          ${renderInlineRefs(d.papers)}
        </div>
      </div>
    `;
  }).join('');
}

function renderStacks() {
  const isZh = CURRENT_LANG === 'zh';
  const tabs = document.getElementById('stackTabs');
  tabs.innerHTML = BOUNDARY_TRENDS.map(tr =>
    `<button type="button" class="sel-btn ${tr.id === state.activeStack ? 'active' : ''}" data-st="${tr.id}">${esc(isZh ? tr.tabZh : tr.tabEn)}</button>`
  ).join('');
  tabs.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.activeStack = b.dataset.st;
    renderStacks();
  }));

  const cur = BOUNDARY_TRENDS.find(t => t.id === state.activeStack) || BOUNDARY_TRENDS[0];
  const chain = cur.nodes.map((n, i) => {
    const cls = n === 'S2' ? 'n-s2' : n === 'S1' ? 'n-s1' : n === 'S0' ? 'n-s0' : 'n-ext';
    const lbl = n === 'IFACE' ? (isZh ? '接口 / 代码' : 'Interface / Code') : n;
    return `<span class="chain-node ${cls}">${lbl}</span>${i < cur.nodes.length - 1 ? '<span class="chain-sep">→</span>' : ''}`;
  }).join('');

  const callouts = cur.calloutItems.map(item => `
    <div class="trend-subcard">
      <div class="trend-subcard-title">${esc(isZh ? item.titleZh : item.titleEn)}</div>
      <p>${esc(isZh ? item.bodyZh : item.bodyEn)}</p>
      ${renderInlineRefs(item.papers)}
    </div>
  `).join('');

  const points = cur.points.map(pt => `
    <div class="stack-point">
      <div class="stack-point-label">${esc(isZh ? pt.tagZh : pt.tagEn)}</div>
      <p>${esc(isZh ? pt.bodyZh : pt.bodyEn)}</p>
      ${renderInlineRefs(pt.papers)}
    </div>
  `).join('');

  document.getElementById('stackDetailPanel').innerHTML = `
    <div class="stack-panel-grid trend-panel-grid">
      <div class="stack-visual-col">
        <div class="stack-chain">${chain}</div>
        <h4 class="stack-heading">${esc(isZh ? cur.headingZh : cur.headingEn)}</h4>
        <p class="stack-lead">${esc(isZh ? cur.leadZh : cur.leadEn)}</p>
        <div class="trend-callout-wrap">
          <div class="stack-point-label">${esc(isZh ? cur.calloutLabelZh : cur.calloutLabelEn)}</div>
          ${callouts}
        </div>
      </div>
      <div class="stack-points">
        ${points}
      </div>
    </div>
  `;
}

/* ---------- §3 & §4 Tables ---------- */
const datasetSourceIcons = {
  'Human Videos': '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="m10 9 5 3-5 3z"/>',
  'Sensorized Demonstrations': '<path d="M9 3v5l3 3 3-3V3M12 11v6m-5 4h10"/><path d="M5 4v4l2 2m12-6v4l-2 2"/>',
  'Robot Teleoperation': '<rect x="3" y="7" width="18" height="11" rx="4"/><path d="M7 12.5h4m-2-2v4m6-3h.01m3 2h.01"/>',
  'Simulation Data': '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Zm-8 4.5 8 4.5 8-4.5M12 12v9"/>',
};

function renderDatasetGroups() {
  const { datasetCount, datasetSources } = I18N[CURRENT_LANG];
  const container = document.getElementById('datasetGroups');
  const groups = new Map();
  for (const dataset of TABLES.datasets) {
    if (!groups.has(dataset.source)) groups.set(dataset.source, []);
    groups.get(dataset.source).push(dataset);
  }

  document.getElementById('datasetCount').textContent = TABLES.datasets.length ? datasetCount(TABLES.datasets.length) : '';
  const entries = [...groups];
  const cards = entries.map(([source, datasets], index) => {
    const { label = source, hint } = datasetSources[source] ?? {};
    const icon = datasetSourceIcons[source] ?? datasetSourceIcons['Simulation Data'];
    return `
      <button id="dataset-card-${index}" class="dataset-card" type="button" data-source="${esc(source)}"
              aria-expanded="false" aria-controls="dataset-panel-${index}">
        <span class="dataset-card-icon" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="20" height="20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round">${icon}</svg>
        </span>
        <span class="dataset-card-copy">
          <span class="dataset-card-name">${esc(label)}</span>
          ${hint ? `<span class="dataset-card-hint">${esc(hint)}</span>` : ''}
        </span>
        <span class="dataset-group-count">${datasets.length}</span>
        <span class="dataset-card-chevron" aria-hidden="true"></span>
        <span class="dataset-card-ripple" aria-hidden="true"></span>
      </button>`;
  }).join('');
  const panels = entries.map(([, datasets], index) => `
    <div id="dataset-panel-${index}" class="dataset-panel" role="region" aria-labelledby="dataset-card-${index}" hidden>
      <ul class="dataset-list" role="list">${datasets.map(d => `
        <li>
          <div class="dataset-row-heading">
            <strong>${d.url ? `<a href="${esc(d.url)}" target="_blank" rel="noopener noreferrer">${esc(d.name)} <span aria-hidden="true">↗</span></a>` : esc(d.name)}</strong>
            <span class="dataset-scale">${esc(d.scale)}</span>
          </div>
          <p class="dataset-meta">${[d.embodiment, d.tasks, d.signals].filter(Boolean).map(esc).join(' · ')}</p>
        </li>`).join('')}
      </ul>
    </div>
  `).join('');
  container.innerHTML = `<div class="dataset-card-grid">${cards}</div>${panels}`;
  updateDatasetSelection(container);
}

function updateDatasetSelection(container) {
  container.querySelectorAll('.dataset-card').forEach(card => {
    const expanded = card.dataset.source === state.openDatasetSource;
    card.setAttribute('aria-expanded', String(expanded));
    document.getElementById(card.getAttribute('aria-controls')).hidden = !expanded;
  });
}

function initDatasetCards() {
  const container = document.getElementById('datasetGroups');
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)');

  container.addEventListener('pointermove', event => {
    const card = event.target.closest('.dataset-card');
    if (!card || event.pointerType === 'touch' || reduceMotion.matches) return;
    const { left, top } = card.getBoundingClientRect();
    card.style.setProperty('--spot-x', `${event.clientX - left}px`);
    card.style.setProperty('--spot-y', `${event.clientY - top}px`);
  });

  container.addEventListener('click', event => {
    const card = event.target.closest('.dataset-card');
    if (!card) return;
    const { source } = card.dataset;
    state.openDatasetSource = state.openDatasetSource === source ? null : source;
    updateDatasetSelection(container);

    if (reduceMotion.matches) return;
    const ripple = card.querySelector('.dataset-card-ripple');
    const { left, top, width, height } = card.getBoundingClientRect();
    const x = event.detail ? event.clientX - left : width / 2;
    const y = event.detail ? event.clientY - top : height / 2;
    const diameter = 2 * Math.hypot(Math.max(x, width - x), Math.max(y, height - y));
    ripple.style.setProperty('--ripple-x', `${x}px`);
    ripple.style.setProperty('--ripple-y', `${y}px`);
    ripple.style.setProperty('--ripple-size', `${diameter}px`);
    for (const animation of ripple.getAnimations()) animation.cancel();
    ripple.animate([
      { opacity: .5, scale: .05 },
      { opacity: 0, scale: 1 },
    ], { duration: 480, easing: 'cubic-bezier(.18,.72,.25,1)' });
  });
}

function covDot(val) {
  const { legExplicit, legPartial, legNone } = I18N[CURRENT_LANG];
  const m = { full: ['cov-full', legExplicit], part: ['cov-part', legPartial], none: ['cov-none', legNone] };
  const [cls, t] = m[val] || m.none;
  return `<span class="cov-dot ${cls}" title="${t}"></span>`;
}

function renderBenchmarksTable() {
  const isZh = CURRENT_LANG === 'zh';
  const embs = ['ALL', ...Array.from(new Set(TABLES.benchmarks.map(b => b.embodiment)))];
  const wrap = document.getElementById('benchEmbPills');
  wrap.innerHTML = embs.map(e =>
    `<button type="button" class="sel-btn ${state.benchEmbFilter === e ? 'active' : ''}" data-be="${esc(e)}">${esc(e === 'ALL' ? (isZh ? '全部本体' : 'All') : e)}</button>`
  ).join('');
  wrap.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.benchEmbFilter = b.dataset.be;
    renderBenchmarksTable();
  }));

  const rows = state.benchEmbFilter === 'ALL' ? TABLES.benchmarks : TABLES.benchmarks.filter(b => b.embodiment === state.benchEmbFilter);
  document.getElementById('benchmarksTbody').innerHTML = rows.map(b => `
    <tr>
      <td style="color:var(--muted);font-size:12.5px;white-space:nowrap;">${esc(b.embodiment)}</td>
      <td style="white-space:nowrap;">${b.citeId && PAPERS_BY_ID[b.citeId]
        ? `<button type="button" class="ref-link" onclick="openPaperModal('${b.citeId}')">${esc(b.name)}</button>`
        : `<strong>${esc(b.name)}</strong>`}</td>
      <td class="td-c" style="font-family:var(--mono);font-size:12px;color:var(--muted);">${esc(b.tasks || '—')}</td>
      <td class="td-c" style="font-family:var(--mono);font-size:12px;color:var(--muted);">${esc(b.scenes || '—')}</td>
      <td class="td-c">${covDot(b.completion)}</td>
      <td class="td-c">${covDot(b.efficiency)}</td>
      <td class="td-c">${covDot(b.safety)}</td>
      <td class="td-c">${covDot(b.planning)}</td>
      <td class="td-c">${covDot(b.policy)}</td>
      <td class="td-c">${covDot(b.control)}</td>
      <td style="font-family:var(--mono);font-size:11.5px;color:var(--muted);white-space:nowrap;">${esc(b.metrics || '—')}</td>
    </tr>
  `).join('');
}

function readinessCls(ev) {
  const l = (ev || '').toLowerCase();
  if (l.includes('deployed')) return 'r-dep';
  if (l.includes('trial') || l.includes('pilot')) return 'r-tri';
  if (l.includes('proto') || l.includes('poc')) return 'r-pro';
  return 'r-dem';
}

function renderIndustryTable() {
  const isZh = CURRENT_LANG === 'zh';
  const sectors = ['ALL', ...Array.from(new Set(TABLES.industry.map(x => x.sector)))];
  const sp = document.getElementById('indSectorPills');
  sp.innerHTML = sectors.map(s =>
    `<button type="button" class="sel-btn ${state.indSectorFilter === s ? 'active' : ''}" data-sec="${esc(s)}">${esc(s === 'ALL' ? (isZh ? '全部领域' : 'All Domains') : s)}</button>`
  ).join('');
  sp.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.indSectorFilter = b.dataset.sec;
    renderIndustryTable();
  }));

  const reportedStages = new Set(TABLES.industry.map(x => x.evidence));
  const evs = [
    { k: 'ALL', l: isZh ? '全部阶段' : 'All Stages' },
    { k: 'Deployed', l: 'Deployed' },
    { k: 'Trial', l: 'Site Trial' },
    { k: 'Demo', l: 'Demo' },
    { k: 'Proto', l: 'Prototype' }
  ].filter(stage => stage.k === 'ALL' || reportedStages.has(stage.k));
  const ep = document.getElementById('indEvidencePills');
  ep.innerHTML = evs.map(g =>
    `<button type="button" class="sel-btn ${state.indEvFilter === g.k ? 'active' : ''}" data-ev="${g.k}">${g.l}</button>`
  ).join('');
  ep.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.indEvFilter = b.dataset.ev;
    renderIndustryTable();
  }));

  const rows = TABLES.industry.filter(x => {
    if (state.indSectorFilter !== 'ALL' && x.sector !== state.indSectorFilter) return false;
    if (state.indEvFilter !== 'ALL') {
      const l = x.evidence.toLowerCase();
      if (state.indEvFilter === 'Deployed' && !l.includes('deployed')) return false;
      if (state.indEvFilter === 'Trial' && !(l.includes('trial') || l.includes('pilot'))) return false;
      if (state.indEvFilter === 'Demo' && l !== 'demo') return false;
      if (state.indEvFilter === 'Proto' && !(l.includes('proto') || l.includes('poc'))) return false;
    }
    return true;
  });

  document.getElementById('industryTbody').innerHTML = rows.map(x => `
    <tr>
      <td style="color:var(--muted);font-size:12.5px;">${esc(x.application)}</td>
      <td style="white-space:nowrap;">${x.citeId && PAPERS_BY_ID[x.citeId]
        ? `<button type="button" class="ref-link" onclick="openPaperModal('${x.citeId}')">${esc(x.system)}</button>`
        : `<strong>${esc(x.system)}</strong>`}</td>
      <td style="color:var(--muted);font-size:12.5px;white-space:nowrap;">${esc(x.embodiment)}</td>
      <td>${esc(x.task)}</td>
      <td><span class="readiness-txt ${readinessCls(x.evidence)}">${esc(x.evidence)}</span></td>
    </tr>
  `).join('');
}

/* ---------- §5 Paradigm Shifts & + Accordions ---------- */
function renderFrontiers() {
  const isZh = CURRENT_LANG === 'zh';

  document.getElementById('shiftsStrip').innerHTML = SHIFTS.map(s => `
    <div class="h-col">
      <div class="shift-from-txt">${esc(isZh ? s.fromZh : s.fromEn)}</div>
      <div class="shift-to-txt">${esc(isZh ? s.toZh : s.toEn)}</div>
      ${renderInlineRefs(s.papers)}
    </div>
  `).join('');

  const acc = document.getElementById('challengesAccordion');
  acc.innerHTML = CHALLENGES.map(c => {
    const isOpen = state.openChallenge === c.id;
    return `
      <div class="acc-item ${isOpen ? 'open' : ''}">
        <button type="button" class="acc-trigger" data-cid="${c.id}" aria-expanded="${isOpen}">
          <span class="acc-num">${c.num}</span>
          <span class="acc-title-wrap">
            <span class="acc-title">${esc(isZh ? c.titleZh : c.titleEn)}</span>
            <span class="acc-sub">${esc(isZh ? c.qZh : c.qEn)}</span>
          </span>
          <span class="acc-plus" aria-hidden="true">+</span>
        </button>
        <div class="acc-body">
          <div class="acc-contrast">
            <div>
              <div class="acc-col-label lbl-now">${isZh ? '现状已做到' : 'Works Today'}</div>
              <p>${esc(isZh ? c.nowZh : c.nowEn)}</p>
            </div>
            <div>
              <div class="acc-col-label lbl-gap">${isZh ? '仍卡在哪里' : 'Core Bottleneck'}</div>
              <p>${esc(isZh ? c.gapZh : c.gapEn)}</p>
            </div>
          </div>
          <div class="acc-dir">
            <strong>${isZh ? '破局方向' : 'Direction'}:</strong>
            ${esc(isZh ? c.dirZh : c.dirEn)}
          </div>
          ${renderInlineRefs(c.papers)}
        </div>
      </div>
    `;
  }).join('');

  acc.querySelectorAll('.acc-trigger').forEach(btn => {
    btn.addEventListener('click', () => {
      state.openChallenge = state.openChallenge === btn.dataset.cid ? null : btn.dataset.cid;
      renderFrontiers();
    });
  });
}

window.copyPaperBib = function(id) {
  const p = PAPERS_BY_ID[id];
  if (p) copyText(p.bibtex, CURRENT_LANG === 'zh' ? `已复制 ${p.short} BibTeX` : `Copied BibTeX for ${p.short}`);
};

window.toggleSavePaper = function(id) {
  if (state.savedIds.has(id)) state.savedIds.delete(id);
  else state.savedIds.add(id);
  localStorage.setItem('mm_survey_saved', JSON.stringify(Array.from(state.savedIds)));
  updateSavedUI();
  const mBtn = document.getElementById('btnModalToggleSave');
  if (mBtn && mBtn.dataset.pid === id) {
    mBtn.textContent = state.savedIds.has(id) ? '✓ Saved in Reading List' : '+ Save to Reading List';
  }
};

function updateSavedUI() {
  const n = state.savedIds.size;
  const isZh = CURRENT_LANG === 'zh';
  document.getElementById('savedCountLabel').textContent = n;
  document.getElementById('drawerSubtitle').textContent = isZh ? `已收藏 ${n} 篇文献` : `${n} saved paper${n === 1 ? '' : 's'}`;

  const body = document.getElementById('drawerBody');
  if (n === 0) {
    body.innerHTML = `<p style="color:var(--muted);font-size:13.5px;padding:18px 0;">${isZh ? '点击正文中的论文名称，即可在详情页加入阅读清单。' : 'Open a paper cited in the survey to add it to your reading list.'}</p>`;
    return;
  }
  body.innerHTML = Array.from(state.savedIds).map(id => {
    const p = PAPERS_BY_ID[id];
    if (!p) return '';
    return `
      <div class="saved-row">
        <div>
          <div style="font-weight:600;font-size:14px;"><button type="button" class="ref-link" style="color:var(--ink);text-decoration:none;" onclick="openPaperModal('${p.id}')">${esc(p.short)}</button></div>
          <div style="font-size:12px;color:var(--muted);">${esc(p.venue)} ${p.year || ''} · ${esc(p.layers.slice(0, 2).join(', '))}</div>
        </div>
        <button type="button" class="text-act" onclick="toggleSavePaper('${p.id}')" title="Remove">×</button>
      </div>
    `;
  }).join('');
}

window.openPaperModal = function(id) {
  const p = PAPERS_BY_ID[id];
  if (!p) return;
  document.getElementById('modalMetaTop').textContent = `${p.layers.join(' · ')}  |  ${p.venue}${p.year ? ' ' + p.year : ''}`;
  document.getElementById('modalTitle').textContent = p.title;
  document.getElementById('modalAuthors').textContent = p.authors;

  let tk = '';
  if (p.summaryEn) tk += `<div style="margin-bottom:${p.summaryZh ? '8px' : '0'};">${esc(p.summaryEn)}</div>`;
  if (p.summaryZh) tk += `<div style="color:var(--muted);">${esc(p.summaryZh)}</div>`;
  document.getElementById('modalTakeawayBox').innerHTML = tk || `<span style="color:var(--muted);">Cited in ${esc(p.sections.join(', '))}</span>`;

  document.getElementById('modalMetaGrid').innerHTML = `
    <div><span style="font-family:var(--mono);font-size:11px;color:var(--faint);">EMBODIMENTS</span><br/>${esc(p.embodiments.join(', '))}</div>
    <div><span style="font-family:var(--mono);font-size:11px;color:var(--faint);">SURVEY CROSS-REF</span><br/>${esc(p.sections.join(', '))}</div>
  `;

  document.getElementById('modalBibtex').textContent = p.bibtex;
  document.getElementById('btnModalCopyBib').onclick = () => copyPaperBib(p.id);

  const linkEl = document.getElementById('modalUrlLink');
  if (p.url) { linkEl.href = p.url; linkEl.style.display = 'inline-flex'; }
  else linkEl.style.display = 'none';

  const saveBtn = document.getElementById('btnModalToggleSave');
  saveBtn.dataset.pid = p.id;
  saveBtn.textContent = state.savedIds.has(p.id) ? '✓ Saved in Reading List' : '+ Save to Reading List';
  saveBtn.onclick = () => toggleSavePaper(p.id);

  document.getElementById('paperModal').classList.add('open');
};

/* ---------- Morphi Avatar ---------- */
const morphiCursorMedia = window.matchMedia('(any-hover: hover) and (any-pointer: fine)');

function initMorphiHint(button) {
  const hint = button.querySelector('.morphi-hint');
  const firstDelay = 6000;
  const visibleDuration = 3000;
  const pauseDuration = 14000;
  let timer = null;

  function scheduleHint(delay) {
    window.clearTimeout(timer);
    hint.hidden = true;
    if (document.hidden) return;

    timer = window.setTimeout(() => {
      if (document.hidden) return;
      hint.hidden = false;
      timer = window.setTimeout(() => scheduleHint(pauseDuration), visibleDuration);
    }, delay);
  }

  button.addEventListener('click', () => {
    if (!hint.hidden) scheduleHint(pauseDuration);
  });
  document.addEventListener('visibilitychange', () => scheduleHint(firstDelay));
  scheduleHint(firstDelay);
}

function updateMorphiLabel() {
  const button = document.getElementById('greetMorphi');
  const dict = I18N[CURRENT_LANG];
  const expression = dict.morphiExpressions[Number(button.dataset.expression)];
  const instruction = morphiCursorMedia.matches ? dict.greetMorphi : dict.greetMorphiTouch;
  button.title = instruction;
  button.setAttribute('aria-label', `${expression} · ${instruction}`);
}

function drawMorphiCursor(sheet, index) {
  const canvas = document.createElement('canvas');
  canvas.width = 44;
  canvas.height = 32;
  const context = canvas.getContext('2d');
  if (!context) return '';

  const cellWidth = sheet.naturalWidth / 3;
  const cellHeight = sheet.naturalHeight / 3;
  context.drawImage(sheet, (index % 3) * cellWidth, Math.floor(index / 3) * cellHeight,
    cellWidth, cellHeight, 0, 0, canvas.width, canvas.height);
  return `url("${canvas.toDataURL('image/png')}") ${canvas.width / 2} ${canvas.height / 2}`;
}

/* ---------- Bilingual & Theme Switching ---------- */
function applyLanguage(lang) {
  CURRENT_LANG = lang;
  document.documentElement.lang = lang === 'zh' ? 'zh-CN' : 'en';
  document.getElementById('langPill').setAttribute('data-active', lang);
  document.querySelectorAll('#langPill button').forEach(b => b.classList.toggle('active', b.dataset.lang === lang));

  const dict = I18N[lang];
  updateMorphiLabel();
  document.querySelectorAll('[data-i18n]').forEach(el => {
    if (dict[el.dataset.i18n]) el.textContent = dict[el.dataset.i18n];
  });
  document.querySelectorAll('[data-i18n-html]').forEach(el => {
    if (dict[el.dataset.i18nHtml]) el.innerHTML = dict[el.dataset.i18nHtml];
  });

  updateSimCopy();
  renderDoorSim(state.simT);
  renderScenarios();
  renderStacks();
  renderFrontiers();
  renderDatasetGroups();
  renderBenchmarksTable();
  renderIndustryTable();
  updateSavedUI();
}

function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('mm_survey_theme', theme);
  document.getElementById('iconMoon').style.display = theme === 'dark' ? 'none' : 'block';
  document.getElementById('iconSun').style.display = theme === 'dark' ? 'block' : 'none';
}

/* ---------- Bootstrapping ---------- */
async function init() {
  try {
    const [pRes, tRes] = await Promise.all([fetch('data/papers.json?v=20261202-1'), fetch('data/tables.json?v=20261202-1')]);
    const pData = await pRes.json();
    TABLES = await tRes.json();
    for (const paper of pData.papers) PAPERS_BY_ID[paper.id] = paper;

    renderScenarios();
    renderStacks();
    renderFrontiers();
    renderDatasetGroups();
    renderBenchmarksTable();
    renderIndustryTable();
    updateSavedUI();
  } catch (err) {
    console.error(err);
    showToast(CURRENT_LANG === 'zh' ? '文献与表格数据加载失败，请刷新页面。' : 'Could not load references and tables. Please refresh the page.');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  initDatasetCards();
  const mascot = document.querySelector('.morphi-peek');
  const greetButton = document.getElementById('greetMorphi');
  initMorphiHint(greetButton);
  const otherControls = 'a, button, input, select, textarea, label, summary, [contenteditable], [data-lightbox], #door-demo, .modal-backdrop, .drawer-backdrop';
  const entrances = ['left', 'right', 'bottom'];
  const lastPositions = new Map();
  const cursorSheet = new Image();
  const faceCursors = [];
  const clickWindow = 400;
  let entranceIndex = 0;
  let faceIndex = 0;
  let cursorEnabled = false;
  let singleClickTimer = null;
  let lastMorphiClick = null;
  let lastTap = null;

  function updateMorphiCursor() {
    const rootStyle = document.documentElement.style;
    if (!cursorEnabled || !morphiCursorMedia.matches) {
      rootStyle.removeProperty('--morphi-cursor-default');
      rootStyle.removeProperty('--morphi-cursor-pointer');
      return;
    }
    if (!cursorSheet.getAttribute('src')) cursorSheet.src = 'assets/morphi-expressions.webp';
    if (!cursorSheet.naturalWidth) return;

    const cursor = faceCursors[faceIndex] ||= drawMorphiCursor(cursorSheet, faceIndex);
    if (!cursor) return;
    rootStyle.setProperty('--morphi-cursor-default', `${cursor}, auto`);
    rootStyle.setProperty('--morphi-cursor-pointer', `${cursor}, pointer`);
  }

  function syncCursorMode() {
    if (morphiCursorMedia.matches) greetButton.setAttribute('aria-pressed', String(cursorEnabled));
    else greetButton.removeAttribute('aria-pressed');
    updateMorphiLabel();
    updateMorphiCursor();
  }

  cursorSheet.addEventListener('load', updateMorphiCursor);
  morphiCursorMedia.addEventListener('change', syncCursorMode);
  syncCursorMode();

  function showFace(index) {
    faceIndex = index;
    greetButton.dataset.expression = index;
    greetButton.style.setProperty('--morphi-face-x', `${(index % 3) * 50}%`);
    greetButton.style.setProperty('--morphi-face-y', `${Math.floor(index / 3) * 50}%`);
    updateMorphiLabel();
    updateMorphiCursor();
  }

  function handleSingleClick(onMascot) {
    if (onMascot && morphiCursorMedia.matches) {
      cursorEnabled = !cursorEnabled;
      syncCursorMode();
    } else if (onMascot || cursorEnabled) {
      showFace((faceIndex + 1) % I18N[CURRENT_LANG].morphiExpressions.length);
    }
  }

  function cancelSingleClick() {
    window.clearTimeout(singleClickTimer);
    singleClickTimer = null;
  }

  function finishSingleClick() {
    cancelSingleClick();
    handleSingleClick(lastMorphiClick.onMascot);
  }

  function playGreeting() {
    const entrance = entrances[entranceIndex];
    entranceIndex = (entranceIndex + 1) % entrances.length;
    const previousPosition = lastPositions.get(entrance);
    // Leave at least a fifth of the edge between visits to the same side.
    const position = previousPosition === undefined
      ? Math.random()
      : (previousPosition + 0.2 + Math.random() * 0.6) % 1;
    lastPositions.set(entrance, position);
    mascot.dataset.entrance = entrance;
    mascot.style.setProperty('--peek-position', position);
    mascot.hidden = false;
    for (const animation of mascot.getAnimations({ subtree: true })) {
      animation.currentTime = 0;
      animation.play();
    }
  }

  greetButton.addEventListener('keydown', event => {
    if (event.key === 'Enter' && event.shiftKey) {
      event.preventDefault();
      if (!event.repeat) playGreeting();
    }
  });
  document.addEventListener('click', event => {
    const onMascot = greetButton.contains(event.target);
    if (!(event.target instanceof Element) || (!onMascot && event.target.closest(otherControls))) {
      lastTap = null;
      return;
    }

    const touch = event.pointerType === 'touch' || event.sourceCapabilities?.firesTouchEvents;
    const faceTarget = onMascot ? greetButton : event.target;
    if (onMascot && !touch && event.detail === 0) {
      cancelSingleClick();
      lastMorphiClick = null;
      lastTap = null;
      handleSingleClick(true);
      return;
    }

    // Native desktop click counts respect the user's double-click speed.
    // Touch browsers may report both taps as single clicks.
    const doubleTap = touch && lastTap && lastTap.onMascot === onMascot && event.timeStamp - lastTap.time < clickWindow
      && Math.hypot(event.pageX - lastTap.x, event.pageY - lastTap.y) <= 24;
    if (touch ? doubleTap : event.detail === 2) {
      lastTap = null;
      if (lastMorphiClick?.target === faceTarget) {
        cancelSingleClick();
        // Roll back only the first click of this gesture, even if its timer already fired.
        if (lastMorphiClick.previousEnabled !== cursorEnabled) {
          cursorEnabled = lastMorphiClick.previousEnabled;
          syncCursorMode();
        }
        if (lastMorphiClick.previousFace !== faceIndex) showFace(lastMorphiClick.previousFace);
        lastMorphiClick = null;
      }
      playGreeting();
      return;
    }

    lastTap = touch ? { time: event.timeStamp, x: event.pageX, y: event.pageY, onMascot } : null;
    const onReadingArea = cursorEnabled && !touch && morphiCursorMedia.matches && window.getSelection()?.isCollapsed !== false;
    if ((onMascot || onReadingArea) && (touch || event.detail === 1)) {
      if (singleClickTimer !== null) finishSingleClick();
      lastMorphiClick = { target: faceTarget, onMascot, previousFace: faceIndex, previousEnabled: cursorEnabled };
      singleClickTimer = window.setTimeout(finishSingleClick, clickWindow);
    } else if (!touch && event.detail === 1) {
      if (singleClickTimer !== null) finishSingleClick();
      lastMorphiClick = null;
    }
  }, { capture: true });
  mascot.addEventListener('animationend', event => {
    if (event.target === mascot && !event.pseudoElement) mascot.hidden = true;
  });

  // Restore saved theme
  const savedTheme = localStorage.getItem('mm_survey_theme') || 'light';
  applyTheme(savedTheme);
  document.getElementById('btnTheme').addEventListener('click', () => {
    const next = document.documentElement.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
    applyTheme(next);
  });

  // Language switcher (also respects ?lang=zh URL param!)
  document.querySelectorAll('#langPill button').forEach(btn => {
    btn.addEventListener('click', () => applyLanguage(btn.dataset.lang));
  });

  // §1 Interactive Door Demo controls
  const demo = document.getElementById('door-demo');
  renderDoorSim(0);
  updateSimCopy();
  const autoplay = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting) startDoorLoop();
    else cancelAnimationFrame(state.simAnimId);
  });
  autoplay.observe(demo);
  document.querySelectorAll('.mode-pill').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.mode-pill').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.simMode = btn.dataset.mode;
      updateSimCopy();
      startDoorLoop();
    });
  });
  // Pill Tabs (Representations & Evaluation)
  ['reprTabs', 'evalTabs'].forEach(id => {
    const wrap = document.getElementById(id);
    const btns = wrap.querySelectorAll('.sel-btn');
    btns.forEach(btn => btn.addEventListener('click', () => {
      btns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const sec = wrap.closest('section');
      sec.querySelectorAll('.tab-panel').forEach(p => p.classList.toggle('active', p.id === btn.dataset.tab));
    }));
  });

  // Keyboard shortcuts
  document.addEventListener('keydown', e => {
    if (e.key === 'Escape') {
      document.getElementById('paperModal').classList.remove('open');
      document.getElementById('lightboxModal').classList.remove('open');
      document.getElementById('readingDrawer').classList.remove('open');
    }
  });

  // Citation copy
  document.getElementById('btnCopySurveyBib').addEventListener('click', () => {
    copyText(document.getElementById('surveyBibtex').textContent, CURRENT_LANG === 'zh' ? '已复制 BibTeX' : 'Copied survey BibTeX');
  });

  // Figure Lightbox with zoom controls
  const lbImg = document.getElementById('lightboxImg');
  const setLbScale = s => {
    state.lbScale = Math.max(0.5, Math.min(2.6, s));
    lbImg.style.transform = `scale(${state.lbScale})`;
  };
  document.querySelectorAll('[data-lightbox]').forEach(el => {
    el.addEventListener('click', () => {
      lbImg.src = el.dataset.lightbox;
      document.getElementById('lightboxCap').textContent = el.dataset.caption || el.closest('figure')?.querySelector('figcaption')?.innerText || '';
      setLbScale(1);
      document.getElementById('lightboxModal').classList.add('open');
    });
  });
  document.getElementById('lbZoomIn').addEventListener('click', () => setLbScale(state.lbScale + 0.3));
  document.getElementById('lbZoomOut').addEventListener('click', () => setLbScale(state.lbScale - 0.3));
  document.getElementById('lbZoomFit').addEventListener('click', () => setLbScale(1));
  document.getElementById('btnCloseLightbox').addEventListener('click', () => document.getElementById('lightboxModal').classList.remove('open'));
  document.getElementById('lightboxModal').addEventListener('click', e => { if (e.target.id === 'lightboxModal') document.getElementById('lightboxModal').classList.remove('open'); });

  // Paper Modal & Reading Drawer
  document.getElementById('btnClosePaperModal').addEventListener('click', () => document.getElementById('paperModal').classList.remove('open'));
  document.getElementById('paperModal').addEventListener('click', e => { if (e.target.id === 'paperModal') document.getElementById('paperModal').classList.remove('open'); });

  const drawer = document.getElementById('readingDrawer');
  document.getElementById('btnOpenDrawer').addEventListener('click', () => drawer.classList.add('open'));
  document.getElementById('btnCloseDrawer').addEventListener('click', () => drawer.classList.remove('open'));
  drawer.addEventListener('click', e => { if (e.target.id === 'readingDrawer') drawer.classList.remove('open'); });

  document.getElementById('btnCopySavedBib').addEventListener('click', () => {
    const bibs = Array.from(state.savedIds).map(id => PAPERS_BY_ID[id]?.bibtex).filter(Boolean).join('\n\n');
    if (!bibs) return showToast('Reading list is empty');
    copyText(bibs, `Copied ${state.savedIds.size} BibTeX entries`);
  });
  document.getElementById('btnDownloadSavedBib').addEventListener('click', () => {
    const bibs = Array.from(state.savedIds).map(id => PAPERS_BY_ID[id]?.bibtex).filter(Boolean).join('\n\n');
    if (!bibs) return showToast('Reading list is empty');
    downloadFile(`reading_list_${state.savedIds.size}.bib`, bibs);
    showToast(`Downloaded ${state.savedIds.size} entries`);
  });
  document.getElementById('btnClearSaved').addEventListener('click', () => {
    state.savedIds.clear();
    localStorage.setItem('mm_survey_saved', '[]');
    updateSavedUI();
  });

  // Deterministic Sticky TOC Scrollspy + Reading Progress + Back-to-top
  const tocLinks = Array.from(document.querySelectorAll('#tocList a'));
  const tocIds = tocLinks.map(link => link.hash.slice(1));
  const tocEls = tocIds.map(id => document.getElementById(id)).filter(Boolean);

  const backTop = document.getElementById('btnBackTop');
  const progBar = document.getElementById('tocProgressBar');

  function updateScrollUI() {
    const y = window.scrollY;
    const h = document.documentElement.scrollHeight - window.innerHeight;
    if (progBar && h > 0) progBar.style.width = `${Math.min(100, Math.round((y / h) * 100))}%`;
    backTop.classList.toggle('visible', y > 480);

    // Pick the deepest heading that has crossed the top reading offset
    let activeId = tocIds[0];
    const threshold = y + 140;
    for (const el of tocEls) {
      const top = el.getBoundingClientRect().top + y;
      if (top <= threshold) activeId = el.id;
    }
    if (y + window.innerHeight >= document.documentElement.scrollHeight - 24) {
      activeId = 'cite';
    }
    tocLinks.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + activeId));
  }

  window.addEventListener('scroll', updateScrollUI, { passive: true });
  updateScrollUI();
  backTop.addEventListener('click', () => window.scrollTo({ top: 0, behavior: 'smooth' }));

  init().then(() => {
    const qp = new URLSearchParams(window.location.search);
    if (qp.get('lang') === 'zh') applyLanguage('zh');
  });
});

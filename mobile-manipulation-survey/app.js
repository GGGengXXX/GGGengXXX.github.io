/* ==========================================================================
   Mobile Manipulation Survey — Minimal Interactive Monograph Logic
   ========================================================================== */

const PAPERS_BY_ID = {};
let TABLES = { datasets: [], benchmarks: [], industry: [] };
let CURRENT_LANG = 'en';

const state = {
  savedIds: new Set(JSON.parse(localStorage.getItem('mm_survey_saved') || '[]')),
  activeScenario: 'door',
  activeStack: 'agent',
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
    abstractBody: "A robot can reach a door handle and still fail to open the door. As the handle swings out, the robot must make room for the door while keeping its grip. We use tasks like this to ask when mobility and manipulation need to work together, how robots coordinate them, and what that coordination buys in practice. We trace these decisions through Planning, Acting and Controlling (PAC), then examine the data, representations and evaluations needed to learn and test them across robot bodies.",
    btnCode: 'GitHub',
    plateHint: 'Click figure to inspect full resolution',
    modeFixed: 'Fixed-Base',
    modeSeq: 'Move-then-Manipulate',
    modeCoord: 'Coordinated',
    tocPerspective: 'Why Coordination',
    tocFramework: "The PAC Framework",
    tocStacks: "Overlapping Roles",
    tocTimeline: "Method Timeline",
    tocRepr: "Observations & Actions",
    tocDatasets: "Dataset Catalog",
    tocEval: "Evaluation & Applications",
    tocFrontiers: "Open Challenges",
    tocCite: 'Citation',
    s1Title: "When Does a Robot Need to Coordinate Its Whole Body?",
    s1P1: "Try the three approaches below. A poor starting position puts the handle out of reach as the door swings. A better stance may suffice for a short pull. To open the door wide, the robot can retreat and turn while pulling, keeping the arm within reach and the base clear of the door.",
    s1P2: "The same three questions arise for wheeled robots, quadrupeds and humanoids.",
    q1Head: "When is coordination essential?",
    q1Body: "Can one stance keep the target visible and within reach for the entire task?",
    q2Head: "How can the robot coordinate?",
    q2Body: "Who chooses where to stand, when to move and how to respond to contact?",
    q3Head: "What does coordination improve?",
    q3Body: "Can the robot finish faster, make fewer unsafe contacts or recover from a slip?",
    s2Title: "Planning, Acting and Controlling (PAC)",
    s2Mechanisms: "Coordination Mechanisms",
    s2Lead: "Choose a task to follow a decision from the first approach to the last correction at contact.",
    s2StacksTitle: "One Module Can Span Multiple Functional Layers",
    s2StacksLead: "Consider a drawer that jams halfway. Which part of the system notices that the drawer has stopped moving? Which part decides to stop pulling? The answers depend on what the modules exchange.",
    s2TimelineTitle: "How Coordination Methods Evolved",
    s2TimelineLead: "Planning selects subtasks and feasible approaches. Acting generates motion targets for the body. Controlling uses feedback to realize those targets as the world changes. A single model can perform several of these functions.",
    datasetsTitle: "Dataset Catalog",
    datasetCount: count => `${count} records`,
    datasetSources: {
      'Human Videos': { hint: 'Human–object interaction' },
      'Sensorized Demonstrations': { hint: 'Handheld sensors · Gripper pose' },
      'Robot Teleoperation': { hint: 'Joint state · Base commands' },
      'Simulation Data': { hint: 'Simulated states · Expert trajectories' },
    },
    datasetsNote: "Select a source to view its records and open a dataset name for the citation. Counts cover the versions reported by the authors and may include stationary segments. ✓ available · ✗ absent · ? unverified · — unspecified or unverified · † sum of distinct parts · ≈ approximate.",
    s4Title: "Benchmarks and Real-World Applications",
    s4Lead: "Two robots can both finish a task while taking different amounts of time and making very different contact with the environment. Which differences do current evaluations capture?",
    tabBench: "Benchmarks",
    tabIndustry: "Industry Applications",
    legExplicit: "Covered",
    legNone: "No report",
    thEmb: 'Embodiment',
    thBench: 'Benchmark',
    thBenchTasks: 'Tasks',
    thBenchScenes: 'Scenes',
    thComp: 'Completion',
    thEff: 'Efficiency',
    thSafe: 'Safety',
    benchNote: "A filled dot means the benchmark defines or reports a metric in that category, even for a subset of tasks. S = simulation · R = real robot · S+R = both · ᶠ = families · — = unreported.",
    industryEvidenceNote: 'Demo denotes a controlled or research demonstration, Trial an on-site pilot, and Deployed operational use.',
    applicationRequirementsTitle: 'Emerging Application Requirements',
    requirementWorkflowTitle: 'Integrated workflows',
    requirementWorkflowBody: 'Maintain a work objective as objects, resources, and workspaces change. Laundry management, for example, depends on which garments need processing and which appliances are available.',
    requirementContactTitle: 'Context-dependent interaction',
    requirementContactBody: 'Adjust the base, body, or hand as contact and geometry change. In surface finishing, tool contact must follow the shape and extent of the work surface.',
    requirementOperationTitle: 'Sustained operation',
    requirementOperationBody: 'Assess throughput, safety, recovery from interruptions, and how often people must intervene during ongoing work.',
    conclusionTitle: 'Conclusion',
    conclusionBody: "Opening a door shows how a decision made early can limit what happens later. Where the robot stops determines what it can reach, the pull changes its balance, and the next camera view may reveal a need to replan. Measuring each stage helps explain where coordination enables a robot to work reliably over time.",
    citationDraftNote: 'Draft citation. The author list and publication identifier are pending.',
    thDomain: 'Domain',
    thSystem: 'System',
    thDemoTask: 'Demonstrated / Deployed Task',
    thReadiness: 'Readiness',
    s5Title: "Six Open Challenges",
    plateTitle: "FIG. 01 — OVERVIEW",
    tocGeneral: "Generalists & Specialists",
    tocData: "Data Collection & Processing",
    generalTitle: "Generalist Agents or Robotics Specialists?",
    generalLead: "A generalist can call tools or write code to move the robot. A specialist learns to generate actions and can reconsider the task as it moves. Each approach raises a different question about where the robot learns to recover from mistakes.",
    toolHead: "What do the tools provide?",
    toolBody: "In PLAMI’s simulation study, the agent succeeded in 68% of trials with its full tool set. Adding a learned policy raised success to 80%.",
    policyHead: "When should a policy reconsider?",
    policyBody: "In a stacking demonstration, Ora saw that the middle block had fallen and rebuilt that layer. On long tasks, π1 reported 9.8 successes per hour with reasoning and 6.5 without it.",
    generalNote: "These studies change different parts of the system and use different tasks. Their scores cannot establish which approach wins on the same robot.",
    dataTitle: "Data Acquisition and Processing",
    dataLead: "A recording of someone carrying a tray contains a route, a grip and the moment the person slows down. Which of those signals can a robot learn from? The answer depends on the recording equipment and on how the streams are aligned.",
    tabSources: "Data Sources",
    tabPipeline: "Processing and Validation",
    sourcesBody: "Human video covers a wide range of settings. Wearable sensors add hand, body and contact measurements. Teleoperation records the robot’s own commands and responses. Simulation can repeat rare events and expose the full scene state.",
    processBody: "When wheels slip, the base travels less than the command suggests. Align commands with measured motion before reconstructing and retargeting a trajectory. A clip with unreliable action labels may still teach the robot what a successful grasp looks like.",
    s3Title: "Observation and Action Representations",
    s3Lead: "The head camera can locate a cup across a room. The wrist camera can show whether the fingers have reached its rim. As the robot turns, it needs to remember where the cup was and relate those earlier views to its current pose.",
    tabRepr: "Action Spaces",
    tabFrames: "Reference Frames",
    tabEncoding: "Action Encoding",
    actionBody: "A policy may specify joint targets directly or describe where a hand should go. With a hand target, the whole-body controller must decide how much to extend the arm, lean the torso or move the base.",
    frameBody: "Watch what stays fixed. A tray stays level in the world as the base tilts on a ramp. When pouring, the pitcher’s motion relative to the cup matters more than the distance both hands travel together.",
    encodingBody: "An action sequence can specify absolute targets, offsets from the starting pose or changes at each step. Timing matters too. A slower base may need its command earlier so the hand and base reach their targets together.",
    performanceTitle: "Seven Capabilities in Simulation",
    performanceBody: "The survey examines long-horizon tasks, active perception, memory, fine manipulation, whole-body coordination, human–robot interaction and instruction generalization. Compare methods within each setting, where the task and scoring rule are shared.",
    coverageTitle: "Which Metrics Do Benchmarks Report?",
    coverageBody: "All 39 benchmarks cover task completion. Only 9 cover safety. Select a robot type below to see which evaluations also track efficiency, accuracy and robustness.",
    thSetting: "Setting",
    thYear: "Year",
    thAcc: "Accuracy",
    thRob: "Robustness",
    industryTitle: "From Technical Releases to Field Use",
    industryBody: "The survey separates technical releases from evidence of use. Of 39 application records, 29 describe demonstrations, 6 describe field trials and 4 document deployment.",
    fig1Cap: "The door example links the need for coordination to system design, training data and practical benefits.",
    fig2Cap: "Follow each branch from its base to its tip to trace the development of planning, acting and controlling. Dots mark methods that span multiple functions.",
    fig2Lbl: "Fig. 2.",
    fig3Cap: "Planners and agents choose subtasks, policies produce motion targets, and model-based, learned or hybrid controllers use feedback to execute them.",
    fig3Lbl: "Fig. 3.",
    fig4Cap: "An agent can write motion code, a policy can reason about a subtask, and a controller can allocate motion across the body.",
    fig4Lbl: "Fig. 4.",
    fig5Cap: "Two ways to connect reasoning with motion. A generalist invokes tools, while a specialist learns actions as part of its training.",
    fig5Lbl: "Fig. 5.",
    fig6Cap: "Four data sources compared qualitatively by scale, diversity, reuse, alignment and fidelity.",
    fig6Lbl: "Fig. 6.",
    fig7Cap: "Carrying a tray illustrates what wearable cameras, handheld grippers, hand sensors and whole-body trackers can measure.",
    fig7Lbl: "Fig. 7.",
    fig8Cap: "Seven steps from filtering and synchronization to 3D reconstruction, motion adaptation, signal checks, annotation and final validation.",
    fig8Lbl: "Fig. 8.",
    fig9Cap: "Joint-space and task-space commands for the head, torso, arms, hands and base can be sent directly or through a whole-body controller.",
    fig9Lbl: "Fig. 9.",
    fig10Cap: "Base, gripper, hinge and initial camera frames reveal different motion patterns when carrying, pouring, opening a door and tracking two hands.",
    fig10Lbl: "Fig. 10.",
    fig11Cap: "The choice of target, command timing and continuous, discrete or latent encoding changes the sequence a policy learns.",
    fig11Lbl: "Fig. 11.",
    fig12Cap: "Task success for leading methods within each setting. Open markers at zero indicate missing results. BEHAVIOR-1K uses Q-score for selection and full-task success for display.",
    fig12Lbl: "Fig. 12.",
    fig13Cap: "Selected industry releases from 2022 to 2026. Release dates alone give no measure of deployment scale.",
    fig13Lbl: "Fig. 13.",
    fig14Cap: "Examples from everyday services, professional operations and dynamic interaction. The table below distinguishes demonstrations, field trials and deployments.",
    fig14Lbl: "Fig. 14.",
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
    coverTitleSub: '从全身协调看规划、动作生成与实时控制',
    coverAffil: 'Vision and Learning Laboratory',
    btnAbstract: '摘要',
    abstractBody: "机器人够得着门把手，却未必能把门拉开。门把手沿弧线移动时，机器人既要为门板让出空间，又要保持抓握。我们从这类任务出发，讨论移动与操作何时需要协调、机器人怎样实现协调，以及协调在实际任务中带来哪些收益。沿着规划、动作生成与实时控制（PAC）三个环节，本文梳理了不同机器人如何利用数据和表示学习全身协调，以及如何在评测与实际应用中检验成效。",
    btnCode: 'GitHub',
    plateHint: '点击插图全屏缩放查看',
    modeFixed: '固定基座',
    modeSeq: '先走后抓',
    modeCoord: '车臂协同',
    tocPerspective: '为什么需要协调',
    tocFramework: "PAC 协调框架",
    tocStacks: "模块如何跨层",
    tocTimeline: "方法演进",
    tocRepr: "观测与动作表示",
    tocDatasets: "数据集目录",
    tocEval: "评测与应用",
    tocFrontiers: "开放问题",
    tocCite: '引用',
    s1Title: "什么时候需要全身协调？",
    s1P1: "切换下方三种方式，观察门把手与机械臂可达范围的关系。起点没选好，门才开了一点，手就够不到了。换个站位，机器人可以原地把门拉开一条缝。要把门拉得更开，底盘可以一边后退一边转向，给门板让路，同时让手臂始终够得着把手。",
    s1P2: "从轮式机器人到四足和人形机器人，我们围绕三个问题展开讨论。",
    q1Head: "何时需要协调？",
    q1Body: "从开始到结束，机器人能否站在同一个位置看清目标、够到目标？",
    q2Head: "怎样实现协调？",
    q2Body: "站在哪里、何时移动、接触后如何调整，分别由谁决定？",
    q3Head: "协调带来哪些收益？",
    q3Body: "机器人能否更快完成任务，减少危险接触，或在打滑后恢复动作？",
    s2Title: "规划、动作生成与实时控制（PAC）",
    s2Mechanisms: "协调机制",
    s2Lead: "选择一个任务，看看机器人从接近目标到接触后调整动作，每一步都要做哪些决定。",
    s2StacksTitle: "一个模块可以承担多层功能",
    s2StacksLead: "假如抽屉拉到一半卡住了，哪个模块能发现抽屉没动？又由谁决定停止用力？答案取决于模块之间传递了什么信息。",
    s2TimelineTitle: "协调方法的演进",
    s2TimelineLead: "规划（Planning）选择子任务和可行的接近方式。动作生成（Acting）为身体各部分给出运动目标。实时控制（Controlling）根据反馈调整运动，使机器人在环境变化时仍能跟踪目标。一个模型可以承担其中多项工作。",
    datasetsTitle: "数据集目录",
    datasetCount: count => `${count} 条记录`,
    datasetSources: {
      'Human Videos': { label: '人类视频', hint: '人与物体的交互' },
      'Sensorized Demonstrations': { label: '传感器示范', hint: '手持传感器 · 夹爪位姿' },
      'Robot Teleoperation': { label: '机器人遥操作', hint: '关节状态 · 底盘指令' },
      'Simulation Data': { label: '仿真数据', hint: '仿真状态 · 专家轨迹' },
    },
    datasetsNote: "选择来源展开记录，点击数据集名称查看出处。规模按原作者报告的版本统计，可能包括静止片段。✓ 表示提供，✗ 表示缺失，? 表示待核实，— 表示未报告或未核实，† 表示分项相加，≈ 表示约数。",
    s4Title: "评测基准与实际应用",
    s4Lead: "两台机器人都完成了任务，一台平稳通过，另一台多次碰撞、反复调整。现有评测能区分这两种表现吗？",
    tabBench: "评测基准",
    tabIndustry: "产业应用",
    legExplicit: "已覆盖",
    legNone: "未报告",
    thEmb: '本体',
    thBench: '基准',
    thBenchTasks: '任务数',
    thBenchScenes: '场景数',
    thComp: '完成度',
    thEff: '效率',
    thSafe: '安全',
    benchNote: "实心点表示基准定义或报告了这类指标，可能只覆盖部分任务。S 表示仿真，R 表示实机，S+R 表示两者都有。ᶠ 按类别计数，— 表示未报告。",
    industryEvidenceNote: 'Demo 指受控或研究演示，Trial 指现场试点，Deployed 指已投入实际运行。',
    applicationRequirementsTitle: '新兴应用需求',
    requirementWorkflowTitle: '组织完整工作流程',
    requirementWorkflowBody: '当物品、资源和工作空间变化时，机器人要持续围绕工作目标调整任务。以洗衣为例，它需要判断哪些衣物待处理、哪些设备可用。',
    requirementContactTitle: '适应具体场景的物理交互',
    requirementContactBody: '随着接触和几何条件变化，机器人需要调整底盘、机身或末端动作。例如做表面加工时，工具要沿着工件表面的形状与范围保持可行接触。',
    requirementOperationTitle: '维持连续运行',
    requirementOperationBody: '评估应覆盖持续作业的吞吐量、安全性、中断后的恢复能力，以及需要人工干预的频率。',
    conclusionTitle: '结论',
    conclusionBody: "回到开门的例子。最初的站位决定手臂能伸到哪里，拉门时的受力会改变身体平衡，新的视角又可能让机器人重新规划。把这些环节分开观察，才能解释全身协调在哪一步发挥了作用，以及怎样让机器人长期可靠地工作。",
    citationDraftNote: '以下为草稿引用，作者名单和正式发表编号待补。',
    thDomain: '应用领域',
    thSystem: '系统 / 模型',
    thDemoTask: '演示或部署任务',
    thReadiness: '成熟度',
    s5Title: "六个开放问题",
    plateTitle: "图 1　移动操作中的全身协调",
    tocGeneral: "通用与专用模型",
    tocData: "数据采集与处理",
    generalTitle: "通用智能体还是机器人专用模型？",
    generalLead: "通用智能体可以调用工具或写程序来驱动机器人。专用模型则在训练中学习生成动作，并在执行时重新判断任务进度。遇到意外时，纠错能力来自工具、模型，还是两者的配合？",
    toolHead: "工具能提供什么？",
    toolBody: "在 PLAMI 的仿真实验中，智能体使用完整工具集时，成功率为 68%。加入学习得到的策略后，成功率升至 80%。",
    policyHead: "策略何时重新判断？",
    policyBody: "一次堆积木演示中，Ora 发现中间的积木掉回桌上，便先把这一层补好。π1 在长程任务上的实验显示，启用推理后每小时成功 9.8 次，关闭推理时为 6.5 次。",
    generalNote: "两组实验使用的任务和改动的系统部件都不同。要判断哪条路线更适合一台机器人，还需在相同条件下比较。",
    dataTitle: "数据采集与处理",
    dataLead: "一段端托盘走路的视频记录了人走过的路线、握住托盘的姿势和放慢脚步的时刻。机器人能从中学到什么，取决于采集设备记录了哪些信号，以及这些信号能否在时间和空间上对齐。",
    tabSources: "数据来源",
    tabPipeline: "处理与验证",
    sourcesBody: "人类视频覆盖的场景丰富。佩戴传感器可以进一步测量手部、身体和接触状态。遥操作能记录机器人收到的指令和实际响应。仿真则能反复生成罕见情形，并提供完整的场景状态。",
    processBody: "车轮打滑时，底盘的实际位移小于指令预期。重建和迁移动作轨迹前，需要先对齐控制指令与实测运动。即使一段视频的动作标签不够可靠，它仍可用来学习成功抓握时的视觉特征。",
    s3Title: "观测与动作表示",
    s3Lead: "头部相机能在房间另一端找到杯子，腕部相机能看清手指是否碰到了杯沿。机器人转身时，还需要记住杯子原来的位置，并把之前看到的画面与当前位姿对应起来。",
    tabRepr: "动作空间",
    tabFrames: "参考系",
    tabEncoding: "动作编码",
    actionBody: "策略可以直接给出各关节的目标，也可以只指定手要到哪里。只给定手部目标时，全身控制器还得决定手臂要伸多远、躯干要前倾多少、底盘要不要向前移动。",
    frameBody: "换个参考系，同一个动作的关键约束会更清楚。上坡时底盘倾斜，托盘却要相对地面保持水平。倒水时，更关键的是壶嘴相对杯口的运动，两只手一起移动了多远则可以忽略。",
    encodingBody: "一段动作可以写成绝对目标、相对起始位姿的偏移，或相邻时刻的增量。时序也很重要。如果底盘响应慢，就需要提前发出指令，才能让底盘和手臂同时到位。",
    performanceTitle: "仿真中的七项能力",
    performanceBody: "论文从长程任务、主动感知、记忆、精细操作、全身协调、人机交互和指令泛化七个方面整理仿真结果。对比方法时，请在任务和评分规则一致的同一评测设置内比较。",
    coverageTitle: "评测基准报告了哪些指标？",
    coverageBody: "39 个基准都考察任务完成情况，其中只有 9 个涉及安全性。选择机器人类型，可以进一步查看哪些基准还考察效率、准确性与鲁棒性。",
    thSetting: "环境",
    thYear: "年份",
    thAcc: "准确性",
    thRob: "鲁棒性",
    industryTitle: "从技术发布到现场应用",
    industryBody: "论文分别梳理技术发布和实际使用情况。39 条应用记录中，29 条属于演示，6 条属于现场试验，4 条有实际部署记录。",
    fig1Cap: "从拉门任务看何时需要协调、如何设计和训练系统，以及协调能带来什么收益。",
    fig2Cap: "从枝干向末端阅读，追踪规划、动作生成和实时控制三个方向的演进。圆点标出涉及多项功能的方法。",
    fig2Lbl: "图 2",
    fig3Cap: "规划器和智能体选择子任务，策略生成运动目标，基于模型、学习或两者结合的控制器利用反馈执行动作。",
    fig3Lbl: "图 3",
    fig4Cap: "智能体可以写程序生成动作，策略可以推理下一步子任务，控制器也可以决定身体各部分如何分担运动。",
    fig4Lbl: "图 4",
    fig5Cap: "推理如何转化为运动？通用智能体可以调用工具，专用模型则在训练中直接学习动作。",
    fig5Lbl: "图 5",
    fig6Cap: "从规模、多样性、复用性、对齐程度和保真度五个方面定性比较四类数据来源。",
    fig6Lbl: "图 6",
    fig7Cap: "以端托盘行走为例，比较穿戴式相机、手持夹爪、手部传感器和全身追踪设备能记录的信号。",
    fig7Lbl: "图 7",
    fig8Cap: "从筛选、时序对齐、三维重建、动作适配到信号检查、标注和最终验证，七个步骤将原始记录转化为训练样本。",
    fig8Lbl: "图 8",
    fig9Cap: "头部、躯干、双臂、手和底盘的动作可以在关节空间或任务空间表示，再交给相应的执行器或全身控制器。",
    fig9Lbl: "图 9",
    fig10Cap: "以底盘、夹爪、门铰链和初始相机为参考，分别观察端托盘、倒水、拉门与双手运动中的协调关系。",
    fig10Lbl: "图 10",
    fig11Cap: "目标的定义、指令发送的时机，以及连续、离散或潜在编码的选择，共同决定策略要学习的动作序列。",
    fig11Lbl: "图 11",
    fig12Cap: "各设置下领先方法的任务成功率。零点处的空心标记表示结果缺失。BEHAVIOR-1K 按 Q 分数筛选方法，图中展示完整任务成功率。",
    fig12Lbl: "图 12",
    fig13Cap: "2022 至 2026 年的代表性产业发布。仅凭发布时间无法判断实际部署规模。",
    fig13Lbl: "图 13",
    fig14Cap: "日常服务、专业作业和动态交互中的应用案例。下表进一步区分演示、现场试验和实际部署。",
    fig14Lbl: "图 14",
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
    labelZh: '开门',
    layers: {
      Planning: {
        en: 'Chooses approach side so the open door does not block subsequent inner access, and replans stance if unreachable.',
        zh: '提前决定从哪一侧停靠（避免打开外门后挡住后续操作），若站位不可达则触发重规划。',
        mechEn: 'Explicit TAMP & lookahead · Stance feasibility scoring',
        mechZh: '显式 TAMP 与多步前瞻 · 可达停靠位姿打分',
        papers: ['jiao2025smmp', 'ch3ref02', 'ch3ref06', 'ch3v2ref186']
      },
      Acting: {
        en: 'Outputs synchronized pulling and base-retreat actions (or a world-frame handle trajectory) adapting to door angle.',
        zh: '依据视觉观测联合输出“拉门 + 底盘后撤/转向”动作块，或预测世界系手柄轨迹。',
        mechEn: 'Joint base–arm policies · Trajectory world models',
        mechZh: '车臂联合策略 · 轨迹世界模型择优',
        papers: ['fu2025mobilealoha', 'yang2024harmonicmm', 'chen2026mopa', 'ch3ref21']
      },
      Controlling: {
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
    labelZh: '整理厨房',
    layers: {
      Planning: {
        en: 'Sequences multi-room skills (clear table → load dishwasher), plans waypoint chains, and updates spatial/process memory.',
        zh: '将高层指令拆解为多房间技能链，联合优化多站点停靠并持续维护空间与过程记忆。',
        mechEn: 'VLM task agents · 3D interaction chains · Spatial memory',
        mechZh: 'VLM 任务智能体 · 3D 交互链 · 空间记忆',
        papers: ['ichter2023saycan', 'liu2024okrobot', 'ch3ref07', 'ch3ref08']
      },
      Acting: {
        en: 'Executes visually guided clearing, crouching, and bimanual loading via mobile VLAs or world-action models.',
        zh: '基于多视角视觉与子目标，通过移动 VLA 或世界动作模型输出协调的躯干、双臂与底盘动作。',
        mechEn: 'Mobile VLAs · World-action models',
        mechZh: '移动 VLA · 世界动作模型',
        papers: ['pi2025pi05', 'figure2026helix02', 'jiang2026wholebodyvla', 'fan2026mobilewam']
      },
      Controlling: {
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
    labelZh: '抓取被遮挡的物体',
    layers: {
      Planning: {
        en: 'Detects blocking geometry, inserts an obstacle-clearing step, or switches to another reachable object satisfying the goal.',
        zh: '当几何约束回传当前目标无可行站位时，插入移障步骤或改选同类可达物体。',
        mechEn: 'Constraint-coupled TAMP · Feasible-stance revision',
        mechZh: '几何约束回传规划 · 可行站位修正',
        papers: ['ch3ref02', 'ch3ref08', 'ch3v2ref186', 'ch3v2ref181']
      },
      Acting: {
        en: 'Actively adjusts gaze/head viewpoint to resolve occlusion while conditioning arm predictions on base motion.',
        zh: '主动调节头部视角消除遮挡，并让手臂动作预测显式条件化于底盘运动趋势。',
        mechEn: 'Active gaze · Cross-branch motion conditioning',
        mechZh: '主动视角控制 · 车臂双向条件化',
        papers: ['xu2026hommi', 'ch3ref13', 'sec4liu2026incom', 'chen2025acdit']
      },
      Controlling: {
        en: 'Exploits kinematic redundancy (torso pitch/yaw, leg posture) to reach around clutter without violating joint or collision limits.',
        zh: '利用躯干俯仰偏航与下肢姿态等冗余自由度绕开杂物，严格满足关节限位与无碰撞约束。',
        mechEn: 'Posture-aware WBC interfaces',
        mechZh: '姿态感知全身控制接口',
        papers: ['ch3v2ref184', 'fu2023deepwholebody', 'ch3ref31']
      }
    }
  },
  {
    id: 'cart',
    labelEn: 'Push Heavy Load',
    labelZh: '推拉重物',
    layers: {
      Planning: {
        en: 'Plans payload-aware corridors and selects keyframes or hand–body coupling modes (hand fixed in space vs. following torso).',
        zh: '按负载包络规划通行走廊，并选择关键帧或“手固定空间 / 手随躯干”等协同模式。',
        mechEn: 'Keyframe selection · Hand–body mode orchestration',
        mechZh: '关键帧调度 · 手身耦合模式选择',
        papers: ['ch3ref08', 'dyna2026dyna21']
      },
      Acting: {
        en: 'Generates synchronized locomotion velocity, torso posture, and contact-aware bimanual trajectories using force/tactile cues.',
        zh: '融合力与触觉历史观测，同步生成行进速度、躯干姿态与双臂接触轨迹。',
        mechEn: 'Contact-aware & multi-frame policies',
        mechZh: '接触感知与多坐标系策略',
        papers: ['sec4jang2026wtumi', 'sec4wang2026mof', 'dyna2026dyna21']
      },
      Controlling: {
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
    id: 'agent', tabEn: 'Planning agent', tabZh: '规划智能体',
    titleEn: 'A program can close the loop', titleZh: '让程序根据反馈调整动作',
    en: 'In OpenRUA, an agent writes a program for opening a drawer. After each short pull, the program checks the gripper opening and how far the drawer has moved. It stops pulling if the drawer stalls.',
    zh: '在 OpenRUA 中，智能体为拉抽屉编写程序。每拉一小段，程序就检查夹爪开度和抽屉的位移。一旦发现抽屉卡住，就停止拉动。',
    papers: ['chu2026openrua', 'song2026mobilerua', 'tang2026pear']
  },
  {
    id: 'policy', tabEn: 'Learned policy', tabZh: '学习策略',
    titleEn: 'A policy can revise a plan', titleZh: '策略也能修改计划',
    en: 'After a missed grasp, should the robot move closer before trying again? A policy can make this decision while generating the next reach. In π0.5 the same model selects subtasks at a slower rate and generates continuous actions at a faster rate.',
    zh: '抓空后，机器人要不要先靠近一点再试？策略可以在生成下一次伸手动作时重新判断。π0.5 用同一个模型以较低频率选择子任务，以较高频率生成连续的全身动作。',
    papers: ['pi2025pi05', 'torne2026mem', 'cai2026tau0vla']
  },
  {
    id: 'controller', tabEn: 'Whole-body controller', tabZh: '全身控制器',
    titleEn: 'One hand target leaves several ways to move', titleZh: '给定手部目标，身体仍有多种走法',
    en: 'The controller can extend an arm, lean the torso or take a step. HoMeR uses constrained inverse kinematics to coordinate the arm and base. UMI-on-Legs learns how to coordinate the arm and legs.',
    zh: '为了把手送到指定位置，控制器可以伸臂、前倾或迈步。HoMeR 用带约束的逆运动学协调手臂和底盘，UMI-on-Legs 则通过学习协调手臂和腿。',
    papers: ['sundaresan2026homer', 'ha2025umionlegs', 'li2026polymorphwbc', 'nai2026wholebodyumi']
  }
];

const CHALLENGES = [
  {
    id: "c1",
    num: "01",
    titleEn: "Long-horizon coordination",
    titleZh: "长程任务中的移动与操作",
    qEn: "Will today’s stance still work for the next step?",
    qZh: "当前站位能否为下一步留出空间？",
    nowEn: "A spatial memory can guide a robot back to a cabinet.",
    nowZh: "空间记忆能引导机器人回到柜子前。",
    gapEn: "The door may have moved since the robot last saw it. An old pose can lead to a failed grasp.",
    gapZh: "机器人离开后，柜门可能被人移动。沿用旧位姿可能抓空。",
    dirEn: "Test which details the robot can reuse and when it needs a fresh view of the target.",
    dirZh: "检验哪些信息可以沿用，哪些细节需要在接触前重新观测。",
    papers: ["sec4liu2025dynamem", "sec4jauhri2024actpermoma"]
  },
  {
    id: "c2",
    num: "02",
    titleEn: "Whole-body motion and interaction",
    titleZh: "全身运动与接触交互",
    qEn: "How should the body share a load?",
    qZh: "推重物时，身体各部分怎样分担负载？",
    nowEn: "A controller can coordinate the base, torso and arm to follow a hand target.",
    nowZh: "控制器能协调底盘、躯干和手臂，跟踪手部目标。",
    gapEn: "The same hand path can produce very different contact forces and balance margins.",
    gapZh: "相同的手部轨迹可能对应完全不同的接触力和稳定裕度。",
    dirEn: "Vary load and friction and measure how motion, force and support change together.",
    dirZh: "改变负载和摩擦条件，同时测量运动、接触力与支撑状态。",
    papers: ["yamamoto1994coordinating", "zou2026forpc"]
  },
  {
    id: "c3",
    num: "03",
    titleEn: "Safety and efficiency under uncertainty",
    titleZh: "不确定环境下的安全与效率",
    qEn: "When should a robot slow down to look again?",
    qZh: "什么时候应该减速，重新观察？",
    nowEn: "A robot can approach a target while reaching for it.",
    nowZh: "机器人可以一边接近目标，一边伸手。",
    gapEn: "A blocked view or an unexpected contact can make the planned motion unsafe.",
    gapZh: "视野受阻或意外接触时，原定动作可能带来危险。",
    dirEn: "Compare continuous approaches with pauses for observation, recording time, clearance and recovery.",
    dirZh: "对比连续接近与停下观察两种方案，记录耗时、安全间距和恢复情况。",
    papers: ["zhang2025falcon", "kaelbling2013integrated"]
  },
  {
    id: "c4",
    num: "04",
    titleEn: "Representations across embodiments",
    titleZh: "跨本体泛化的表示",
    qEn: "What transfers from a wheeled robot to a humanoid?",
    qZh: "从轮式机器人换到人形机器人，哪些经验还能复用？",
    nowEn: "A hand trajectory can describe a task on robots with different joint layouts.",
    nowZh: "同一条手部轨迹可以为关节布局不同的机器人描述任务。",
    gapEn: "Reach, support and camera placement change what each body can execute.",
    gapZh: "臂展、支撑方式与相机位置都会改变可执行的动作。",
    dirEn: "Keep task geometry explicit and test how different controllers realize the same target.",
    dirZh: "明确表示任务的几何约束，检验不同控制器如何实现同一目标。",
    papers: ["xu2026hommi", "sundaresan2026homer"]
  },
  {
    id: "c5",
    num: "05",
    titleEn: "Data scaling and continual improvement",
    titleZh: "数据扩展与持续改进",
    qEn: "What should the next recording capture?",
    qZh: "下一次采集最值得记录什么？",
    nowEn: "Video and teleoperation provide examples of successful grasps.",
    nowZh: "视频与遥操作提供了大量成功抓握的示范。",
    gapEn: "A missed grasp may stem from an earlier approach. A short clip can omit the cause.",
    gapZh: "一次抓空可能源于之前的接近路线。只保留抓取片段会丢失原因。",
    dirEn: "Log the approach, intervention and outcome together, then test whether new data reduces repeated failures.",
    dirZh: "把接近过程、人工干预和最终结果关联起来，检验新增数据能否减少同类失败。",
    papers: ["m4m", "nav4manip"]
  },
  {
    id: "c6",
    num: "06",
    titleEn: "Diagnostic evaluation and attribution",
    titleZh: "诊断性评测与性能归因",
    qEn: "Which part of the system explains a gain?",
    qZh: "究竟是哪个环节改善了表现？",
    nowEn: "Benchmarks measure completion across many tasks and environments.",
    nowZh: "现有基准能在多种任务和环境中衡量完成情况。",
    gapEn: "Changes in perception, data and hardware can all improve success at the same time.",
    gapZh: "感知、数据与硬件的变化都可能同时提高成功率。",
    dirEn: "Hold the robot and data fixed, vary the need for coordination and track failures by stage.",
    dirZh: "固定本体与数据，逐步改变任务对协调的要求，并按阶段记录失败。",
    papers: ["sec5nasiriany2026robocasa365", "sec5wang2026humanoidarena"]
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
    `<button type="button" class="sel-btn ${sc.id === state.activeScenario ? 'active' : ''}" aria-pressed="${sc.id === state.activeScenario}" data-sc="${sc.id}">${esc(isZh ? sc.labelZh : sc.labelEn)}</button>`
  ).join('');
  tabs.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.activeScenario = b.dataset.sc;
    renderScenarios();
  }));

  const sc = SCENARIOS.find(s => s.id === state.activeScenario) || SCENARIOS[0];
  const meta = [
    { key: 'Planning', dot: 'dot-s2', nameEn: 'Planning', nameZh: '规划' },
    { key: 'Acting', dot: 'dot-s1', nameEn: 'Acting', nameZh: '动作生成' },
    { key: 'Controlling', dot: 'dot-s0', nameEn: 'Controlling', nameZh: '实时控制' }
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
    `<button type="button" class="sel-btn ${tr.id === state.activeStack ? 'active' : ''}" aria-pressed="${tr.id === state.activeStack}" data-st="${tr.id}">${esc(isZh ? tr.tabZh : tr.tabEn)}</button>`
  ).join('');
  tabs.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.activeStack = b.dataset.st;
    renderStacks();
  }));

  const cur = BOUNDARY_TRENDS.find(t => t.id === state.activeStack) || BOUNDARY_TRENDS[0];
  document.getElementById('stackDetailPanel').innerHTML = `
    <div class="layer-body-col">
      <h4>${esc(isZh ? cur.titleZh : cur.titleEn)}</h4>
      <p>${esc(isZh ? cur.zh : cur.en)}</p>
      ${renderInlineRefs(cur.papers)}
    </div>`;
  document.getElementById('toolRefs').innerHTML = renderInlineRefs(['pieri2026plami', 'song2026mobilerua']);
  document.getElementById('policyRefs').innerHTML = renderInlineRefs(['xue2026ora', 'pi2026pi1']);
}

/* ---------- Data, benchmarks and applications ---------- */
const datasetSourceIcons = {
  'Human Videos': '<rect x="3" y="5" width="18" height="14" rx="3"/><path d="m10 9 5 3-5 3z"/>',
  'Sensorized Demonstrations': '<path d="M9 3v5l3 3 3-3V3M12 11v6m-5 4h10"/><path d="M5 4v4l2 2m12-6v4l-2 2"/>',
  'Robot Teleoperation': '<rect x="3" y="7" width="18" height="11" rx="4"/><path d="M7 12.5h4m-2-2v4m6-3h.01m3 2h.01"/>',
  'Simulation Data': '<path d="m12 3 8 4.5v9L12 21l-8-4.5v-9L12 3Zm-8 4.5 8 4.5 8-4.5M12 12v9"/>',
};

const DATA_FIELDS = {
  view: ['View', '视角'], cameras: ['Cameras', '相机'], depth: ['Depth', '深度'],
  gaze: ['Gaze', '视线'], annotation: ['Annotation', '标注'], hand: ['Hand', '手部'],
  videos: ['Videos', '视频'], clips: ['Clips', '片段'], hours: ['Hours', '小时'],
  hands: ['Hands', '手'], sensors: ['Sensors', '传感器'], body: ['Body', '身体'],
  contact: ['Contact', '接触'], sequences: ['Trials / sequences', '试次或序列'],
  arms: ['Arms', '机械臂'], action: ['Action', '动作'], episodes: ['Episodes', '回合'],
  tasks: ['Tasks', '任务'], observations: ['Observations', '观测'],
  generation: ['Action source', '动作来源'], labels: ['Labels', '标签'],
  trajectories: ['Trajectories', '轨迹']
};

const DATA_NOTES = {
  'Human Videos': [
    'Ego / Exo = first-person / external view. * applies to some recordings. H2O clip and hour counts come from CHASE (ᵃ) and ParaHome (ᵇ). ᶜ covers ZEGO Core. ᵈ counts one EgoLive episode per clip.',
    'Ego 和 Exo 分别表示第一人称与外部视角。* 仅覆盖部分记录。H2O 的片段数与时长分别取自 CHASE（ᵃ）与 ParaHome（ᵇ）。ᶜ 覆盖整个 ZEGO Core，ᵈ 将 EgoLive 每个回合计为一个片段。'
  ],
  'Sensorized Demonstrations': [
    'S / B = single hand / both hands. ‡ covers the full ACE-Data-0 collection in the paper. Public portions may be smaller.',
    'S 和 B 分别表示单手与双手。‡ 为 ACE-Data-0 论文报告的完整采集规模，公开部分可能更小。'
  ],
  'Robot Teleoperation': [
    'S / B = single arm / both arms. EEF = end effector. ᵐ denotes a mixed collection. RoboMIND 2.0 includes fixed robots, with about 20K mobile trajectories.',
    'S 和 B 分别表示单臂与双臂。EEF 表示末端执行器。ᵐ 表示混合采集。RoboMIND 2.0 包含固定基座数据，其中移动操作轨迹约为 2 万条。'
  ],
  'Simulation Data': [
    'ᶠ counts task families. PC = point cloud. RL = reinforcement learning. MPC = model predictive control.',
    'ᶠ 按任务类别计数。PC 表示点云，RL 表示强化学习，MPC 表示模型预测控制。'
  ]
};

const LABELS_ZH = {
  'Bipedal / Humanoid': '双足或人形', Quadruped: '四足', Bimanual: '双臂',
  'Human / Cross-Emb.': '人类或跨本体', 'General / Multi': '通用或多种本体',
  Wheeled: '轮式', Bipedal: '双足', Quadrupedal: '四足', Mixed: '混合',
  'Handheld grippers': '手持夹爪', 'Hand tracking': '手部追踪', 'Whole-body tracking': '全身追踪',
  'Wheeled mobile manipulators': '轮式移动操作机器人', 'Bipedal humanoids': '双足人形机器人',
  'Mixed (wheeled and bipedal)': '轮式与双足混合', 'Everyday Services': '日常服务',
  'Professional Operations': '专业作业', 'Dynamic Interaction': '动态交互',
  Deployed: '已部署', Trial: '现场试验', Demo: '演示', Sports: '运动',
  'Construction and field operations': '建筑与野外作业', 'Healthcare and clinical assistance': '医疗与临床辅助',
  'Retail and convenience stores': '零售与便利店', 'Infrastructure and equipment maintenance': '基础设施与设备维护',
  'Public-space services': '公共空间服务', 'Household services': '家庭服务',
  'Industrial manufacturing': '工业制造', 'Warehousing and logistics': '仓储与物流', 'Food and beverage': '餐饮',
  'Wheeled single-arm': '轮式单臂', Humanoid: '人形', 'Wheeled manipulator': '轮式操作机器人',
  'Mixed platforms': '多种平台', 'Wheeled dual-arm': '轮式双臂', 'Wheeled humanoid': '轮式人形',
  'Mobile dual-arm': '移动双臂', 'Bipedal humanoid': '双足人形', 'Mobile manipulators': '移动操作机器人',
  'Mobile manipulator': '移动操作机器人', 'Quadruped + arm': '四足与机械臂',
  'Kitchen cleanup and dish handling': '清理厨房和收拾餐具',
  'Table clearing and dishwasher loading': '收拾餐桌并把餐具放入洗碗机',
  'Household tasks in unseen homes': '在陌生家庭环境中完成家务',
  'Tidying, folding, and bed-making': '收纳、叠衣和铺床',
  'Multi-station laundry workflow': '在多个工位间完成洗衣流程',
  'Laundry sorting and appliance interaction': '衣物分类和操作洗衣设备',
  'Object retrieval with repositioning and bracing': '调整站位、借力支撑并取物',
  'Litter collection and cleaning': '捡拾垃圾和清洁',
  'Shelf picking, bagging, and delivery': '货架拣货、装袋与配送',
  'Merchandise handling and packing': '商品搬运与包装',
  'Replenishment and store operations': '货架补货与门店作业',
  'Coffee preparation': '制作咖啡',
  'Trailer unloading and conveyor transfer': '卸载拖车货物并转移至传送带',
  'Box unloading from trailers and containers': '从拖车和集装箱中卸箱',
  'In-aisle order picking': '在货架通道内按订单拣货',
  'Tote transfer between equipment': '在设备间转运周转箱',
  'Tote transfer from stacks to conveyor': '从堆垛搬运周转箱至传送带',
  'Load carrying and navigation': '负载搬运与导航',
  'Mobile transport and stationary sorting': '移动运输和定点分拣',
  'Cart handling and part placement': '操作推车并放置零件',
  'Part sequencing and fixture interaction': '按顺序排列零件并操作夹具',
  'Material handling and assembly trials': '物料搬运与装配试验',
  'Multi-station part handling and inspection': '跨工位搬运和检查零件',
  'Door, switch, and facility interactions': '开关门、操作开关和使用设施',
  'Teleoperated optical module replacement': '遥操作更换光模块',
  'Server hard-drive replacement': '更换服务器硬盘',
  'Hospital supplies and facility access': '运送医院物资和进出院内设施',
  'Medical supply retrieval and delivery': '取送医疗用品',
  'Operating-room supply management': '管理手术室物资',
  'Sterile supply opening and handoff': '打开无菌物资包装并递交',
  'Teleoperated nursing assistance': '遥操作辅助护理',
  'Ceiling-board and raised-floor installation': '安装天花板和架空地板',
  'Wall and ceiling surface treatment': '墙面与天花板表面处理',
  'Greenhouse tomato harvesting': '温室番茄采摘',
  'Footwork and racket control': '步法与球拍控制',
  'Ball interception and whole-body striking': '拦截来球并全身协同击球',
  'Court repositioning and tennis strokes': '网球场上移动与挥拍',
  'Multi-floor parcel retrieval': '跨楼层取件',
  'Elevator and access-control interaction': '使用电梯与门禁'
};

function localLabel(label) {
  return CURRENT_LANG === 'zh' ? LABELS_ZH[label] ?? label : label;
}

function datasetRow(dataset) {
  const { citeId, name, year, group, fields } = dataset;
  const lang = CURRENT_LANG === 'zh' ? 1 : 0;
  const details = Object.entries(fields).map(([key, value]) =>
    `<span>${DATA_FIELDS[key][lang]} <b>${esc(value)}</b></span>`
  );
  return `<li>
    <div class="dataset-row-heading">
      <button type="button" class="ref-link" onclick="openPaperModal('${citeId}')">${esc(name)}</button>
      <span class="dataset-scale">${[localLabel(group), year].filter(Boolean).map(esc).join(' · ')}</span>
    </div>
    <p class="dataset-meta dataset-fields">${details.join('')}</p>
  </li>`;
}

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
    <div id="dataset-panel-${index}" class="dataset-panel" tabindex="0" role="region" aria-labelledby="dataset-card-${index}" hidden>
      <p class="dataset-meta dataset-key">${esc(DATA_NOTES[datasets[0].source][CURRENT_LANG === 'zh' ? 1 : 0])}</p>
      <ul class="dataset-list" role="list">${datasets.map(datasetRow).join('')}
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
  const { legExplicit, legNone } = I18N[CURRENT_LANG];
  const label = val === 'full' ? legExplicit : legNone;
  return `<span class="cov-dot cov-${val}" role="img" aria-label="${label}" title="${label}"></span>`;
}

function renderBenchmarksTable() {
  const isZh = CURRENT_LANG === 'zh';
  const embs = ['ALL', ...Array.from(new Set(TABLES.benchmarks.map(b => b.embodiment)))];
  const wrap = document.getElementById('benchEmbPills');
  wrap.innerHTML = embs.map(e =>
    `<button type="button" class="sel-btn ${state.benchEmbFilter === e ? 'active' : ''}" aria-pressed="${state.benchEmbFilter === e}" data-be="${esc(e)}">${esc(e === 'ALL' ? (isZh ? '全部本体' : 'All') : localLabel(e))}</button>`
  ).join('');
  wrap.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.benchEmbFilter = b.dataset.be;
    renderBenchmarksTable();
  }));

  const labels = I18N[CURRENT_LANG];
  const rows = state.benchEmbFilter === 'ALL' ? TABLES.benchmarks : TABLES.benchmarks.filter(b => b.embodiment === state.benchEmbFilter);
  document.querySelector('#panel-bench .table-wrap').scrollTop = 0;
  document.getElementById('benchmarksTbody').innerHTML = rows.map(b => `
    <tr>
      <td style="color:var(--muted);font-size:12.5px;white-space:nowrap;">${esc(localLabel(b.embodiment))}</td>
      <td style="white-space:nowrap;">${b.citeId && PAPERS_BY_ID[b.citeId]
        ? `<button type="button" class="ref-link" onclick="openPaperModal('${b.citeId}')">${esc(b.name)}</button>`
        : `<strong>${esc(b.name)}</strong>`}</td>
      <td class="td-c table-number">${esc(b.year)}</td>
      <td class="td-c table-number">${esc(b.setting)}</td>
      <td class="td-c table-number" data-label="${labels.thBenchTasks}">${esc(b.tasks)}</td>
      <td class="td-c table-number" data-label="${labels.thBenchScenes}">${esc(b.scenes)}</td>
      <td class="td-c" data-label="${labels.thComp}">${covDot(b.completion)}</td>
      <td class="td-c" data-label="${labels.thEff}">${covDot(b.efficiency)}</td>
      <td class="td-c" data-label="${labels.thSafe}">${covDot(b.safety)}</td>
      <td class="td-c" data-label="${labels.thAcc}">${covDot(b.accuracy)}</td>
      <td class="td-c" data-label="${labels.thRob}">${covDot(b.robustness)}</td>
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
    `<button type="button" class="sel-btn ${state.indSectorFilter === s ? 'active' : ''}" aria-pressed="${state.indSectorFilter === s}" data-sec="${esc(s)}">${esc(s === 'ALL' ? (isZh ? '全部领域' : 'All Domains') : localLabel(s))}</button>`
  ).join('');
  sp.querySelectorAll('.sel-btn').forEach(b => b.addEventListener('click', () => {
    state.indSectorFilter = b.dataset.sec;
    renderIndustryTable();
  }));

  const reportedStages = new Set(TABLES.industry.map(x => x.evidence));
  const evs = [
    { k: 'ALL', l: isZh ? '全部阶段' : 'All Stages' },
    { k: 'Deployed', l: localLabel('Deployed') },
    { k: 'Trial', l: localLabel('Trial') },
    { k: 'Demo', l: localLabel('Demo') },
    { k: 'Proto', l: 'Prototype' }
  ].filter(stage => stage.k === 'ALL' || reportedStages.has(stage.k));
  const ep = document.getElementById('indEvidencePills');
  ep.innerHTML = evs.map(g =>
    `<button type="button" class="sel-btn ${state.indEvFilter === g.k ? 'active' : ''}" aria-pressed="${state.indEvFilter === g.k}" data-ev="${g.k}">${g.l}</button>`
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

  document.querySelector('#panel-industry .table-wrap').scrollTop = 0;
  document.getElementById('industryTbody').innerHTML = rows.map(x => `
    <tr>
      <td style="color:var(--muted);font-size:12.5px;">${esc(localLabel(x.application))}</td>
      <td style="white-space:nowrap;">${x.citeId && PAPERS_BY_ID[x.citeId]
        ? `<button type="button" class="ref-link" onclick="openPaperModal('${x.citeId}')">${esc(x.system)}</button>`
        : `<strong>${esc(x.system)}</strong>`}</td>
      <td style="color:var(--muted);font-size:12.5px;white-space:nowrap;">${esc(localLabel(x.embodiment))}</td>
      <td>${esc(localLabel(x.task))}</td>
      <td><span class="readiness-txt ${readinessCls(x.evidence)}">${esc(localLabel(x.evidence))}</span></td>
    </tr>
  `).join('');
}

/* ---------- Open challenges ---------- */
function renderFrontiers() {
  const isZh = CURRENT_LANG === 'zh';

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
              <div class="acc-col-label lbl-now">${isZh ? '现有方法' : 'Works Today'}</div>
              <p>${esc(isZh ? c.nowZh : c.nowEn)}</p>
            </div>
            <div>
              <div class="acc-col-label lbl-gap">${isZh ? '主要难点' : 'Core Bottleneck'}</div>
              <p>${esc(isZh ? c.gapZh : c.gapEn)}</p>
            </div>
          </div>
          <div class="acc-dir">
            <strong>${isZh ? '研究方向' : 'Direction'}</strong>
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
    mBtn.textContent = state.savedIds.has(id) ? (CURRENT_LANG === 'zh' ? '✓ 已加入阅读清单' : '✓ Saved in Reading List') : (CURRENT_LANG === 'zh' ? '+ 加入阅读清单' : '+ Save to Reading List');
  }
};

function updateSavedUI() {
  const n = [...state.savedIds].filter(id => PAPERS_BY_ID[id]).length;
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

  const isZh = CURRENT_LANG === 'zh';
  let tk = '';
  if (p.summaryEn) tk += `<div style="margin-bottom:${p.summaryZh ? '8px' : '0'};">${esc(p.summaryEn)}</div>`;
  if (p.summaryZh) tk += `<div style="color:var(--muted);">${esc(p.summaryZh)}</div>`;
  const takeaway = document.getElementById('modalTakeawayBox');
  takeaway.innerHTML = tk;
  takeaway.hidden = !tk;

  document.getElementById('modalMetaGrid').innerHTML = `
    <div><span style="font-family:var(--mono);font-size:11px;color:var(--faint);">${isZh ? '本体类型' : 'EMBODIMENTS'}</span><br/>${esc(p.embodiments.map(localLabel).join(', '))}</div>
    <div><span style="font-family:var(--mono);font-size:11px;color:var(--faint);">${isZh ? '引用章节' : 'SURVEY CROSS-REF'}</span><br/>${esc(p.sections.join(', '))}</div>
  `;

  document.getElementById('modalBibtex').textContent = p.bibtex;
  document.getElementById('btnModalCopyBib').onclick = () => copyPaperBib(p.id);

  const linkEl = document.getElementById('modalUrlLink');
  if (p.url) { linkEl.href = p.url; linkEl.style.display = 'inline-flex'; }
  else linkEl.style.display = 'none';

  document.getElementById('btnModalCopyBib').textContent = isZh ? '复制 BibTeX' : 'Copy BibTeX';
  const saveBtn = document.getElementById('btnModalToggleSave');
  saveBtn.dataset.pid = p.id;
  saveBtn.textContent = state.savedIds.has(p.id) ? (CURRENT_LANG === 'zh' ? '✓ 已加入阅读清单' : '✓ Saved in Reading List') : (CURRENT_LANG === 'zh' ? '+ 加入阅读清单' : '+ Save to Reading List');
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
  canvas.width = 88;
  canvas.height = 64;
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

  document.querySelectorAll('[data-alt]').forEach(img => { img.alt = dict[img.dataset.alt]; });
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
    const [pRes, tRes] = await Promise.all([fetch('data/papers.json?v=pac-14-v1'), fetch('data/tables.json?v=pac-14-v1')]);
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
  ['dataTabs', 'reprTabs', 'evalTabs'].forEach(id => {
    const wrap = document.getElementById(id);
    const btns = wrap.querySelectorAll('.sel-btn');
    btns.forEach(btn => btn.addEventListener('click', () => {
      btns.forEach(b => {
        b.classList.toggle('active', b === btn);
        b.setAttribute('aria-pressed', String(b === btn));
      });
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
      lbImg.alt = el.querySelector('img').alt;
      document.getElementById('lightboxCap').textContent = el.dataset.caption || el.closest('figure')?.querySelector('figcaption')?.innerText || lbImg.alt;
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

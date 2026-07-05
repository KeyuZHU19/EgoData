#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import glob
import json
import os
import subprocess

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak,
    HRFlowable, KeepTogether,
)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "outputs")
REPORT = os.path.join(HERE, "report")
ASSETS = os.path.join(REPORT, "assets")
os.makedirs(ASSETS, exist_ok=True)

FONTS = os.path.join(REPORT, "fonts")
_fang = os.path.join(FONTS, "simfang.ttf")
_body = _fang if os.path.exists(_fang) else os.path.join(FONTS, "SimSun.ttf")
_head = os.path.join(FONTS, "SimHei.ttf")
try:
    pdfmetrics.registerFont(TTFont("CN", _body))
    pdfmetrics.registerFont(TTFont("CNk", _head))
except Exception:
    pdfmetrics.registerFont(TTFont("CN", "/usr/share/fonts/truetype/arphic/uming.ttc", subfontIndex=0))
    pdfmetrics.registerFont(TTFont("CNk", "/usr/share/fonts/truetype/arphic/ukai.ttc", subfontIndex=0))
BODY_F, HEAD_F = "CN", "CNk"

VIDEOS = ["short1", "short2", "long1", "long2", "long3"]
REPO = "https://github.com/KeyuZHU19/EgoData"

def styles():
    ss = getSampleStyleSheet()
    s = {}
    s["title"] = ParagraphStyle("title", parent=ss["Title"], fontName=HEAD_F,
                                fontSize=21, leading=27, alignment=TA_CENTER)
    s["author"] = ParagraphStyle("author", fontName=BODY_F, fontSize=11.5,
                                  leading=16, alignment=TA_CENTER, spaceBefore=6)
    s["affil"] = ParagraphStyle("affil", fontName=BODY_F, fontSize=9.5, leading=13,
                                alignment=TA_CENTER, textColor=colors.HexColor("#555"))
    s["abshead"] = ParagraphStyle("abshead", fontName=HEAD_F, fontSize=11,
                                  leading=15, textColor=colors.HexColor("#1a3c6e"),
                                  spaceBefore=4, spaceAfter=3)
    s["abstract"] = ParagraphStyle("abstract", fontName=BODY_F, fontSize=10,
                                   leading=16.5, alignment=TA_LEFT,
                                   leftIndent=12, rightIndent=12)
    s["kw"] = ParagraphStyle("kw", fontName=BODY_F, fontSize=10, leading=15.5,
                             alignment=TA_LEFT, leftIndent=12, rightIndent=12,
                             spaceBefore=5)
    s["h1"] = ParagraphStyle("h1", fontName=HEAD_F, fontSize=14.5, leading=20,
                             spaceBefore=13, spaceAfter=6, textColor=colors.HexColor("#14315c"))
    s["h2"] = ParagraphStyle("h2", fontName=HEAD_F, fontSize=12, leading=17,
                             spaceBefore=9, spaceAfter=4, textColor=colors.HexColor("#2a5599"))
    s["body"] = ParagraphStyle("body", fontName=BODY_F, fontSize=10.5, leading=17.5,
                               alignment=TA_LEFT, spaceAfter=7, firstLineIndent=21,
                               wordSpace=0)
    s["cap"] = ParagraphStyle("cap", fontName=BODY_F, fontSize=8.6, leading=12,
                              alignment=TA_CENTER, textColor=colors.HexColor("#555"), spaceBefore=3)
    s["meta"] = ParagraphStyle("meta", fontName=BODY_F, fontSize=9.5, leading=14,
                               alignment=TA_CENTER, textColor=colors.HexColor("#333"))
    s["ref"] = ParagraphStyle("ref", fontName=BODY_F, fontSize=9, leading=13,
                              leftIndent=14, firstLineIndent=-14, spaceAfter=2, alignment=TA_LEFT)
    return s

def P(t, st):
    return Paragraph(t, st)

def fig(path, w_cm, cap, S, max_h_cm=None):
    items = []
    if os.path.exists(path):
        from PIL import Image as PImage
        iw, ih = PImage.open(path).size
        w = w_cm * cm
        h = w * ih / iw
        if max_h_cm and h > max_h_cm * cm:
            h = max_h_cm * cm
            w = h * iw / ih
        items.append(Image(path, width=w, height=h))
        if cap:
            items.append(P(cap, S["cap"]))
    return items

def extract_frame(video, t, dst):
    if os.path.exists(dst):
        return dst
    try:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t),
                        "-i", video, "-frames:v", "1", dst], check=True)
        return dst if os.path.exists(dst) else None
    except Exception:
        return None

def load_annotations():
    data = {}
    for v in VIDEOS:
        p = os.path.join(OUT, v, "annotation.json")
        if os.path.exists(p):
            data[v] = json.load(open(p, encoding="utf-8"))
    return data

def load_eval():
    p = os.path.join(REPORT, "eval_metrics.json")
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else {"per_video": [], "aggregate": {}}

def build():
    S = styles()
    ann = load_annotations()
    ev = load_eval()
    B = S["body"]
    story = []

    story += [Spacer(1, 0.2 * cm)]
    story += [P("EgoHand：以“手部操作状态”为主干信号的<br/>第一视角操作视频多任务标注管线", S["title"])]
    story += [P("Zhu Keyu（朱柯宇）", S["author"])]
    story += [P(f'代码：<a href="{REPO}"><font color="#1a5fb4">{REPO}</font></a>（private）', S["affil"])]
    story += [Spacer(1, 0.3 * cm)]
    story += [HRFlowable(width="100%", thickness=0.6, color=colors.HexColor("#bbbbbb"))]

    story += [P("摘要", S["abshead"])]
    story += [P(
        "第一视角（egocentric）人类操作视频记录了与机器人执行时高度一致的观测与手–物交互，是模仿学习与"
        "具身智能的重要数据来源；然而，把一段原始视频转化为可训练的标注代价高昂，且相机随头部运动、双手"
        "频繁进出画面、并夹杂大量无操作片段，使自动标注面临困难。本文提出 EgoHand——一套面向第一视角操作"
        "视频的多任务自动标注管线。其核心思想是：视频标注所需回答的若干问题——何时发生了有意义的操作、"
        "操作在语义上是什么、手的几何状态如何、以及如何迁移到机器人本体——都可以从同一束以手部操作状态为"
        "核心的信号中导出。据此，我们只以一次手部感知从视频中提取贯穿全流程的主干信号，再由时序切分、语言"
        "描述、几何提取与机械臂重定向四项任务共享它，从而在保持一致性的同时，用可测量的运动学量为语言描述"
        "提供事实约束。在给定的五段样例视频上，本方法取得了切分稳定性 0.998、手部覆盖率 0.947、描述运动学"
        "接地率 0.975 与机械臂轨迹相似度 0.956 的结果，并在正文给出时序切分与语言描述的具体实例，同时如实"
        "讨论单目深度歧义等固有局限。", S["abstract"])]
    story += [P("关键词：第一视角视频；视频自动标注；多层级时序切分；视觉语言模型；手部姿态与网格；具身重定向",
                S["kw"])]
    story += [Spacer(1, 0.35 * cm)]

    main_fig = os.path.join(REPORT, "pipeline_main.png")
    if not os.path.exists(main_fig):
        main_fig = os.path.join(REPORT, "pipeline_zh.png")
    story += fig(main_fig, 16.5, None, S, max_h_cm=10.5)
    story += [P("图 1：EgoHand 总体框架。输入第一视角操作视频后，管线先逐帧提取“操作状态主干信息”"
                "（States、Kinematics、Grasp、Scene 四类通道），再由四条链路各取所需地复用同一束信号，"
                "完成时序切分、多粒度描述、手部几何与机械臂重定向，最终汇总为结构化标注与可视化输出。", S["cap"])]
    story += [PageBreak()]

    story += [P("1　引言", S["h1"])]
    story += [P(
        "从人类演示中自动获取结构化标注，是连接海量第一视角视频与下游模仿学习、机器人操作的关键环节。"
        "相比第三人称视频，第一视角视频的视角更贴近机器人执行时的观测，并天然聚焦于双手与被操作物体之间的"
        "交互，因而尤其适合用作具身策略的学习素材[1]。然而，一段未经处理的操作视频本身并不能直接用于训练："
        "我们需要先回答四个层层递进的问题——视频中何时真正发生了操作、这些操作在语义上是什么、手在每一时刻的"
        "几何状态如何、以及这些人手运动应如何迁移到具体的机器人本体之上。长期以来，这四个问题往往由彼此独立的"
        "模型分别处理，既缺乏相互一致性，也难以彼此校验。", B)]
    story += [P(
        "本文的出发点是一个朴素的观察：上述四个问题的答案并非相互孤立，而是都可以从同一束刻画“手部操作状态”"
        "的信号中导出。一旦我们逐帧地知道每只手处于何种操作状态、位于何处、如何开合、以及所处环境如何，那么"
        "“何时切分”便只需在这束信号上寻找变点，“做了什么”可由它提供动词层面的事实并据以约束视觉语言模型，"
        "“几何如何”可由手腕轨迹与手部尺度恢复，而“怎样重定向”则可将其末端轨迹与抓握信号直接映射到机械臂。"
        "基于这一观察，我们设计了 EgoHand：先以一次手部感知提取贯穿全流程的操作状态主干信号，再让四项下游"
        "任务按需复用它。这种“单主干、多任务”的结构带来三方面收益：其一是一致性，所有任务都锚定同一组事实而"
        "不致相互矛盾；其二是可校验性，语言描述由可测量的运动学量接地，从而显著抑制视觉语言模型对动作的幻觉；"
        "其三是效率，代价最高的感知只需进行一次。", B)]
    story += [P(
        "综上，本文的贡献可概括为三点。第一，我们提出以运动学状态机产生的离散操作状态为核心、并整合手腕"
        "运动学、抓握构型与场景上下文的统一表示，作为所有下游标注任务的共同输入。第二，我们在同一主干之上"
        "一体化地实现了四项任务：基于变点检测的多层级时序切分与有效片段过滤、融合视觉语言模型与运动学接地的"
        "多粒度语言描述、包含 MANO 手部网格的几何提取，以及面向 Franka 机械臂的轨迹重定向。第三，我们在五段"
        "样例视频上给出系统的定量与定性评估，包含时序切分与语言描述的具体实例，并如实界定了单目深度歧义等"
        "方法固有的边界。", B)]

    story += [P("2　相关工作", S["h1"])]
    story += [P(
        "在第一视角视频理解方面，Ego4D 等大规模数据集推动了动作检测与时序切分的发展[1]，但通用的镜头切分大多"
        "依赖画面外观变化，难以刻画“手究竟在做什么”。我们转而在手部操作信号上进行变点检测[6]，从而获得与操作"
        "语义对齐的多层级边界。在视频描述方面，Qwen2.5-VL 等视觉语言模型已具备强大的开放域描述能力[3]，"
        "Video ReCap 则提出对长视频进行递归式的分层描述[5]；然而这类模型对“动作”的判断易于臆造，为此我们在"
        "其之上引入运动学接地，将可测量的手部状态作为事实约束融入描述。在手部姿态与几何方面，MediaPipe 提供"
        "实时的手部关键点[2]，WiLoR 可从单张 RGB 图像回归度量级的 MANO 手部网格[4]。在具身重定向方面，我们"
        "借助 mink 的微分逆运动学[8]在 MuJoCo 物理引擎[9]中驱动 Franka 机械臂，并以 Umeyama 相似变换[10]"
        "度量人手与机器人轨迹之间的形状一致性。", B)]

    story += [P("3　方法", S["h1"])]
    story += [P(
        "EgoHand 以单个视频路径为输入，输出一份结构化标注与一组可视化。整体流程遵循“输入 → 主干信号 → 四项"
        "任务 → 汇总输出”的组织方式（图 1）。下文先介绍作为全流程基础的操作状态主干信号（3.1），再依次说明"
        "建立于其上的四项下游任务（3.2 至 3.5）。", B)]

    story += [P("3.1　手部追踪与操作状态主干信号", S["h2"])]
    story += [P(
        "我们采用 MediaPipe 手部关键点检测器[2]，以视频模式逐帧定位至多两只手的二十一个关键点。为应对遮挡"
        "造成的逐帧丢失，我们加入抗遮挡的时序跟踪：以常速卡尔曼滤波预测手的位置，在短暂遮挡时借助 Lucas–Kanade"
        "光流进行桥接，并在手重新出现时完成重关联，从而得到连续稳定的手部轨迹。在关键点之上，我们运行一个自"
        "标定的运动学状态机，将每一帧、每只手归入五种操作基元之一——伸手、抓取、搬运、原位操作与放开；其中"
        "抓握的判定采用滞回阈值，而阈值由每只手自身的“拇指与食指间距相对手掌尺度”的分布自适应确定，因而能对"
        "不同的相机、被试与任务自动校准，避免依赖脆弱的全局常数。", B)]
    story += [P(
        "在实现上，该主干信号是一束逐帧、逐手的多通道张量，可自然地归纳为四类语义通道：操作语义通道给出离散"
        "状态、手部在场与整体活动强度，回答“手在做什么”；运动学通道给出手腕的位置与速度，回答“在哪里、动得"
        "多快”；抓握构型通道给出开合、张开度与手部尺度，回答“握没握、张多开”；场景上下文通道则由亮度、运动"
        "能量与颜色特征刻画环境。至关重要的是，这束信号只计算一次，随后被四项下游任务按各自需要读取，从而"
        "构成全流程的共同基础。", B)]

    story += [P("3.2　多层级时序切分与有效片段过滤（任务一）", S["h2"])]
    story += [P(
        "时序切分在本质上是一维信号上的变点检测：在不预设片段时长的前提下，将时间轴划分为若干段内一致、段间"
        "差异显著的区间。我们据此构造三个相互嵌套的层级。最粗的场景层在 CLIP 图像特征[7]上做核变点检测[6]，"
        "用以定位工作台或活动阶段的切换；中间的子任务层以“手在场、画面足够明亮且活动度超过阈值”的连续操作段"
        "为单位，并将被短暂间隙分隔的相邻段加以合并；最细的动作基元层则对应主干状态保持不变的最小连续片段。"
        "在此之上，我们进一步施加有效片段过滤：只有足够长、手部在场比例足够高且亮度足够的片段才被标记为有效"
        "并导出为可用剪辑，从而自动剔除转场与无操作内容，满足题目对“保留有效片段”的要求。", B)]
    story += [P(
        "以 short1（室内打开公文包）为例，管线将整段视频判为一个场景之下的单个有效子任务（0.00 至 9.97 秒），"
        "并进一步拆分为十四个动作基元；其状态序列在“原位操作”与“搬运”之间交替往复，忠实还原了抓住袋子、在"
        "工作区间搬动、再原位拉动拉链的完整过程。这样的切分对采样率并不敏感：当我们把检测帧率减半后重新切分，"
        "所得边界与原切分的时序交并比平均高达 0.998（表 1），表明结果稳定可靠。", B)]

    story += [P("3.3　多粒度语言描述（任务二）", S["h2"])]
    story += [P(
        "多粒度语言描述的本质是一种跨模态的事实对齐：把连续的像素与运动压缩为忠于事实的自然语言。这里真正"
        "的难点并不在于生成通顺的句子——视觉语言模型早已擅长此事——而在于抑制它对“动作”的臆造。为此我们采用"
        "双通道约束：由本地部署的 Qwen2.5-VL[3]负责回答“看到了什么”，即场景、任务、关键物体与交互关系；由"
        "主干信号负责提供“做了什么”这一不可臆造的事实，包括参与的是单手还是双手、抓取与放开的次数、运动的"
        "类型、持续时长以及动作基元的序列。二者融合之后，既保留了视觉语言模型的语义丰富性，又以运动学量将其"
        "牢牢锚定在真实发生的动作之上。", B)]
    story += [P(
        "我们在三个粒度上产出描述：整段视频级、子任务级与动作基元级。其中视频级摘要并非独立生成，而是仿照"
        "Video ReCap 的思路[5]，由下层的子任务描述自底向上递归归纳，使上层结论始终以下层描述为证据。以 long1"
        "（厨房场景）为例，在其 2.1 至 8.6 秒的一个子任务中，视觉语言模型识别出场景为厨房、任务为倒水、涉及"
        "水壶等物体，而主干信号同时测得双手参与、发生两次抓取、持续 6.52 秒；二者融合为“在厨房，双手倒水"
        "（水壶、洗碗机）——伸向物体，2 次抓取，共 6.52 秒”这样一句既具语义又有事实支撑的描述。在视频级，"
        "管线进一步由三十个这样的子任务描述归纳出整段的总体目标为“在厨房准备食材”。我们以运动学接地率——"
        "即成功生成核心语义字段的有效子任务所占比例——衡量描述质量，五段视频平均达到 0.975。当视觉语言模型"
        "不可用时，管线能够优雅降级为纯运动学模板句，从而始终保证有可用的输出。", B)]

    story += [P("3.4　手部几何提取（任务三）", S["h2"])]
    story += [P(
        "几何输出包括每帧二十一个关键点的姿态、经过平滑与插补的二维手腕轨迹，以及度量级的三维手腕轨迹与"
        "六自由度手腕朝向。三维轨迹利用“手的视觉尺度与深度成反比”这一单目线索，结合针孔相机先验与手部的"
        "标准长度，将图像坐标与尺度抬升为相机系下的三维位置；朝向则由掌心坐标系构造。为获得更可靠的三维手部，"
        "我们在独立环境中运行 WiLoR[4]回归 MANO 手部，得到二十一个三维关节、全局朝向、十五个手指关节以及"
        "七百七十八个顶点的手部网格，取代早期粗糙的凸包近似。此外，针对第一视角相机随头部运动而使静止的手在"
        "画面中“漂移”的问题，我们以背景 ORB 特征（并掩去手部区域）估计逐帧相机运动，按子任务补偿，且仅在确"
        "有相机运动、且补偿能够降低轨迹抖动时才启用，因而不会“帮倒忙”。", B)]
    story += [P(
        "这里需要如实说明方法的边界。单目 RGB 的绝对深度在原理上不可解：同一幅二维手可对应无穷多的三维手，"
        "WiLoR 所预测的相机深度同样存在尺度歧义。我们借助尺度先验取其一个合理解，因此给出的是相对深度与相对"
        "轨迹，而非精确的米制绝对深度——这是问题本身的病态性，而非工程上的疏漏。得益于稳定的手部定位，五段视频"
        "的手部覆盖率平均为 0.947，而绝对深度则仅以平滑加以缓解。", B)]

    story += [P("3.5　面向 Franka 机械臂的轨迹重定向（任务四）", S["h2"])]
    story += [P(
        "对两段桌面短视频，我们在 MuJoCo[9]中将手部轨迹重定向到 Franka 机械臂。具体而言，先把相机系下的手腕"
        "轨迹旋转到机器人坐标系、去中心，并以工作空间盒作为上界按固定增益缩放，从而保持人手运动的形状；再以"
        "阻尼最小二乘的微分逆运动学（mink[8]）驱动末端逐帧跟随目标；同时把接触信号映射为夹爪的开合，使抓取"
        "与放开事件一并迁移到机器人。两段视频均为双手任务，故对左右手各做一次重定向。", B)]
    story += [P(
        "在评估重定向质量时，我们注意到单纯的“末端与目标之间的跟踪误差”只反映逆运动学的收敛程度，并不能说明"
        "机器人的运动是否真正“像”人手。为此我们做了两点改进。其一，考虑到单目深度是最不可靠的通道、且恰好对应"
        "机器人的前后轴，我们对该通道额外施加重度低通与次一增益，使系统更信赖可观测的图像平面运动、而不追随"
        "深度噪声；这一处理把 short2 的最坏逆运动学误差从 75.5 毫米降至 28.3 毫米，消除了明显的前后抖动。其二，"
        "我们引入人–机轨迹相似度：在图像平面上以 Umeyama 相似变换[10]对齐人手腕轨迹与机器人末端轨迹，并报告"
        "对齐后的形状一致度。最终 short1 与 short2 的相似度分别为 0.982 与 0.930，平均 0.956（表 2），这才是"
        "真正回答“两者轨迹是否接近”的度量。", B)]

    story += [P("4　实验", S["h1"])]
    story += [P(
        "样例数据包含两段桌面操作短视频（short1 为室内打开公文包，short2 为拼装毛毡玩具）与三段厨房长视频"
        "（long1 与 long2 为台面与洗涤操作，long3 含暗场转场）。短视频采用高时间分辨率预设（三十帧每秒检测），"
        "长视频采用注重吞吐的预设（二十帧每秒）；视觉语言模型为本地部署的 Qwen2.5-VL-3B（半精度，单张 "
        "RTX 4090），WiLoR 与主管线分处两个 Python 环境。我们采用四项互补的指标衡量标注质量。切分稳定性以"
        "“将检测帧率减半后重算切分、再与原切分求时序交并比”定义，在缺乏人工标签时作为切分鲁棒性的代理；手部"
        "覆盖率为有效子任务中手部被成功定位的帧所占比例；描述接地率为成功生成核心语义字段的有效子任务比例；"
        "重定向轨迹相似度则为图像平面上的 Umeyama 形状一致度。各视频的结果汇总于表 1，机械臂重定向的保真度"
        "见表 2。", B)]

    story += [_results_table(ann, ev, S)]
    story += [P("表 1：各样例视频的自动标注结果概览（由 annotation.json 与 eval_metrics.json 汇总）。"
                "覆盖为手部覆盖率，稳定为半帧率下的切分稳定性交并比，接地为描述运动学接地率。", S["cap"])]
    story += [Spacer(1, 0.25 * cm)]
    story += [_embodiment_table(ann, S)]
    story += [P("表 2：short1 与 short2 的机械臂重定向保真度。相似度为人手腕轨迹与机器人末端轨迹在图像平面上的"
                "Umeyama 形状一致度，逐轴相关括号内依次为深度、纵向与横向，IK 误差为末端跟踪残差。", S["cap"])]
    story += [P(
        "从结果看，切分稳定性平均达到 0.998，说明多层级切分几乎不受采样率影响；手部覆盖率 0.947 与描述接地率"
        "0.975 表明主干信号既能稳定地定位手部，又能为语言描述提供可靠的事实支撑；重定向轨迹相似度 0.956，且"
        "深度鲁棒化显著降低了最坏情形下的逆运动学误差。long2 的接地率略低（0.875），原因是个别片段中视觉语言"
        "模型对精细的在手操作返回了空语义，此时描述会自动回退为纯运动学的模板句，从而不影响整体可用性。", B)]

    story += [PageBreak()]
    story += [P("4.1　定性结果", S["h2"])]
    s1 = os.path.join(OUT, "short1")
    ov_frame = os.path.join(ASSETS, "short1_overlay.jpg")
    extract_frame(os.path.join(s1, "viz_overlay.mp4"), 6, ov_frame)
    mano_jpg = os.path.join(ASSETS, "short1_mano_mesh.jpg")
    extract_frame(os.path.join(s1, "wilor_mesh_overlay.mp4"), 5, mano_jpg)
    rt_frame = os.path.join(ASSETS, "short2_franka.jpg")
    extract_frame(os.path.join(OUT, "short2", "retarget_franka.mp4"), 6, rt_frame)

    story += [P(
        "图 2 至图 7 给出若干代表性的可视化结果，与前述定量指标相互印证。图 2 是 short1 的多层级切分时间线，"
        "可见场景、子任务与动作基元三个层级与底层主干信号在时间上的对应关系；图 3 为标注叠加在原视频上的"
        "效果；图 4 呈现双手手腕的二维与三维轨迹；图 5 为 WiLoR 回归并投影回画面的 MANO 手部网格；图 6 与"
        "图 7 则展示机械臂重定向中人手目标轨迹与 Franka 末端实现轨迹的对比。", B)]
    story += fig(os.path.join(s1, "viz_timeline.png"), 16,
                 "图 2：short1 的多层级切分时间线（场景 / 子任务 / 动作基元）与底层主干信号"
                 "（出现 / 活动度 / 速度 / 抓握开合）。", S)
    if os.path.exists(ov_frame):
        story += fig(ov_frame, 12,
                     "图 3：标注叠加可视化——二十一关键点骨架、手腕轨迹、当前动作状态及其所属有效片段。", S)
    story += [PageBreak()]
    story += fig(os.path.join(s1, "viz_trajectory.png"), 16,
                 "图 4：short1 双手手腕的二维图像轨迹与度量级三维轨迹。", S)
    if os.path.exists(mano_jpg):
        story += fig(mano_jpg, 12,
                     "图 5：WiLoR 回归的 MANO 手部网格（七百七十八顶点）投影到画面，作为几何与网格的三维骨干。", S)
    cols = []
    if os.path.exists(os.path.join(s1, "viz_retarget.png")):
        cols += fig(os.path.join(s1, "viz_retarget.png"), 16,
                    "图 6：short1 重定向——人手目标轨迹与 Franka 末端实现轨迹的对比，及跟踪误差与夹爪曲线。", S)
    if os.path.exists(rt_frame):
        cols += fig(rt_frame, 11,
                    "图 7：MuJoCo 中 Franka 跟随人手轨迹（红为人手目标点，绿为机械臂末端）。", S)
    story += cols

    story += [P("5　结论与局限", S["h1"])]
    story += [P(
        "本文提出 EgoHand，以“手部操作状态”为统一主干信号，驱动第一视角操作视频上的四项标注任务，在给定"
        "样例上取得了稳定的切分、可接地的多粒度描述、可用的手部几何与形状相近的机械臂重定向。“单主干、多任务”"
        "的设计使得四项任务在一致性、可校验性与效率上均获益。", B)]
    story += [P(
        "本方法亦有明确的局限。首先，单目绝对深度在原理上不可解，故几何与重定向给出的均为相对量，引入多视角"
        "或深度传感有望获得米制精度。其次，语言描述在极精细的在手操作上偶尔返回空语义，可通过更强的视觉语言"
        "模型或针对性的重采样加以改进。最后，当前的重定向停留在运动学层面，尚未考虑接触动力学与力控。这些"
        "方向留待后续工作。", B)]

    story += [P("参考文献", S["h1"])]
    for r in _references():
        story += [P(r, S["ref"])]

    story += [Spacer(1, 0.25 * cm)]
    story += [HRFlowable(width="100%", thickness=0.4, color=colors.HexColor("#cccccc"))]
    story += [P(f'作者：Zhu Keyu　|　代码仓库：<a href="{REPO}">{REPO}</a>（private）', S["meta"])]

    doc = SimpleDocTemplate(
        os.path.join(REPORT, "ZhuKeyu.pdf"), pagesize=A4,
        leftMargin=2.0 * cm, rightMargin=2.0 * cm, topMargin=1.8 * cm, bottomMargin=1.6 * cm,
        title="EgoHand：第一视角操作视频多任务标注管线", author="Zhu Keyu")
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    print("wrote", os.path.join(REPORT, "ZhuKeyu.pdf"))

def _results_table(ann, ev, S):
    per = {r["video"]: r for r in ev.get("per_video", [])}
    head = ["视频", "时长(s)", "场景", "有效子任务", "动作基元", "覆盖", "稳定", "接地"]
    rows = [head]
    for v in VIDEOS:
        a = ann.get(v)
        if not a:
            continue
        seg = a["segmentation"]
        n_valid = sum(1 for x in seg["activities"] if x["valid"])
        m = per.get(v, {})
        rows.append([
            v, f"{a['video']['duration_s']:.0f}", str(len(seg["scenes"])),
            str(n_valid), str(len(seg["primitives"])),
            f"{m.get('hand_coverage', 0):.2f}",
            f"{m.get('seg_stability_iou@halffps', 0):.3f}",
            f"{m.get('caption_grounded_frac', 0):.2f}",
        ])
    agg = ev.get("aggregate", {})
    rows.append(["平均", "", "", "", "",
                 f"{agg.get('mean_hand_coverage', 0):.3f}",
                 f"{agg.get('mean_seg_stability_iou', 0):.3f}",
                 f"{agg.get('mean_caption_grounded_frac', 0):.3f}"])
    t = Table(rows, colWidths=[1.9*cm, 1.5*cm, 1.2*cm, 2.1*cm, 1.9*cm, 1.4*cm, 1.5*cm, 1.4*cm])
    t.setStyle(_tstyle(nrows=len(rows), agg_row=True))
    return t

def _embodiment_table(ann, S):
    head = ["视频", "重定向手", "轨迹相似度（图像平面）", "逐轴相关(深度,y,z)", "IK 误差(mm)"]
    rows = [head]
    for v in ("short1", "short2"):
        a = ann.get(v)
        if not a:
            continue
        rt = a.get("retarget", {})
        ss = rt.get("shape_similarity")
        ac = rt.get("axis_corr")
        rows.append([
            v, rt.get("hand_used", "-"),
            f"{ss:.3f}" if ss is not None else "-",
            ("[" + ", ".join(f"{x:.2f}" for x in ac) + "]") if ac else "-",
            f"{rt.get('mean_track_err_mm', '-')}",
        ])
    t = Table(rows, colWidths=[1.9*cm, 1.9*cm, 3.8*cm, 3.4*cm, 2.2*cm])
    t.setStyle(_tstyle(nrows=len(rows)))
    return t

def _tstyle(nrows, agg_row=False):
    st = [
        ("FONTNAME", (0, 0), (-1, -1), BODY_F),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#14315c")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#aaaaaa")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef3fb")]),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if agg_row:
        st.append(("BACKGROUND", (0, nrows - 1), (-1, nrows - 1), colors.HexColor("#dce6f5")))
        st.append(("FONTNAME", (0, nrows - 1), (-1, nrows - 1), HEAD_F))
    return TableStyle(st)

def _references():
    return [
        "[1] K. Grauman, et al. Ego4D: Around the World in 3,000 Hours of Egocentric Video. CVPR, 2022.",
        "[2] F. Zhang, et al. MediaPipe Hands: On-device Real-time Hand Tracking. CVPR Workshops, 2020.",
        "[3] Qwen Team. Qwen2.5-VL Technical Report. arXiv, 2025.",
        "[4] R. A. Potamias, et al. WiLoR: End-to-end 3D Hand Localization and Reconstruction in-the-wild. 2024.",
        "[5] M. M. Islam, et al. Video ReCap: Recursive Captioning of Hour-Long Videos. CVPR, 2024.",
        "[6] C. Truong, L. Oudre, N. Vayatis. Selective review of offline change point detection methods (ruptures). "
        "Signal Processing, 2020.",
        "[7] A. Radford, et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML, 2021.",
        "[8] K. Zakka. mink: Differential Inverse Kinematics for MuJoCo. 2024.",
        "[9] E. Todorov, T. Erez, Y. Tassa. MuJoCo: A physics engine for model-based control. IROS, 2012.",
        "[10] S. Umeyama. Least-squares estimation of transformation parameters between two point patterns. "
        "IEEE TPAMI, 1991.",
    ]

def _footer(canvas, doc):
    canvas.saveState()
    canvas.setFont(BODY_F, 8)
    canvas.setFillColor(colors.HexColor("#999999"))
    canvas.drawCentredString(A4[0] / 2, 1.0 * cm,
                             f"EgoHand · 第一视角操作视频多任务标注管线 · 第 {doc.page} 页")
    canvas.restoreState()

if __name__ == "__main__":
    build()

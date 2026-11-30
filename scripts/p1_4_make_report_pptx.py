import json, os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR

FP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(FP, "data", "output")
SRC = os.path.join(FP, "report", "Assignment_3D_motiondata.pptx")
DST = os.path.join(FP, "report", "Assignment_3D_motiondata_report.pptx")

BLUE = RGBColor(0x00, 0x6C, 0xB8)
INK = RGBColor(0x26, 0x26, 0x26)
MUTED = RGBColor(0x5F, 0x5F, 0x5F)
TINT = RGBColor(0xEE, 0xF4, 0xFA)
C_PROV = RGBColor(0xEB, 0x68, 0x34)
C_OURS = RGBColor(0x1B, 0xAF, 0x7A)

m = json.load(open(os.path.join(OUT, "metrics.json")))
J = "Jitter (mean |accel|, m/s^2)"; B = "Bone length CV (%)"
F = "Foot joints clamped to 0 (% frames)"; H = "Hip vertical jitter (m/s^2)"

prs = Presentation(SRC)


def clear_instructions(slide):
    for sh in list(slide.shapes):
        if sh.name in ("TextBox 33", "TextBox 2", "TextBox 3"):
            sh._element.getparent().remove(sh._element)


def text(slide, x, y, w, h, paras, size=13, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    first = True
    for item in paras:
        if isinstance(item, str):
            item = (item, 0, {})
        content, level, o = item
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.space_after = Pt(o.get("after", 4))
        p._p.get_or_add_pPr().set("latinLnBrk", "0")
        p._p.get_or_add_pPr().set("eaLnBrk", "0")
        runs = content if isinstance(content, list) else [(content, {})]
        prefix = ""
        if o.get("bullet"):
            prefix = "• " if level == 0 else "– "
        for i, (t, ro) in enumerate(runs):
            r = p.add_run()
            r.text = (prefix if i == 0 else "") + t
            f = r.font
            f.size = Pt(ro.get("size", o.get("size", size)))
            f.bold = ro.get("bold", o.get("bold", False))
            f.color.rgb = ro.get("color", o.get("color", INK))
            r._r.get_or_add_rPr().set("lang", "ko-KR")
            r._r.get_or_add_rPr().set("altLang", "en-US")
        if level:
            p.level = level
    return tb


def card(slide, x, y, w, h, fill=TINT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.fill.background()
    s.shadow.inherit = False
    return s


def pic(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(os.path.join(OUT, path), Inches(x), Inches(y),
                                    Inches(w) if w else None, Inches(h) if h else None)


def head(t):
    return (t, 0, {"bold": True, "color": BLUE, "size": 15, "after": 3})


def bul(t, lvl=0, size=12.5):
    return (t, lvl, {"bullet": True, "size": size if lvl == 0 else size - 1, "after": 3})


S = prs.slides
for i in (1, 2, 3, 4):
    clear_instructions(S[i])

for sh in S[0].shapes:
    if sh.has_text_frame and sh.text_frame.text.strip() == "Assignment 02":
        runs = sh.text_frame.paragraphs[0].runs
        runs[0].text = "Assignment 03"
        for r in runs[1:]:
            r.text = ""

s = S[1]
pic(s, "fig0_video_frames.png", 0.5, 1.5, w=6.1)
text(s, 0.5, 3.45, 6.1, 4.0, [
    head("1. 데이터 추출"),
    bul([("영상: ", {"bold": True}), ("YouTube Shorts \"running + jump\" (달려와서 점프, 정면, 1080×1920, 29.9 fps, 8.2초, 245프레임)", {})]),
    bul([("도구: ", {"bold": True}), ("MediaPipe BlazePose (model_complexity=2)로 프레임마다 33개 관절의 3D 좌표(x, y, z, visibility) 추출 → .npz 저장", {})]),
    bul("245프레임 중 244프레임 검출 (0번 프레임 누락)"),
    head("2. 원본 데이터의 문제점"),
    bul([("지면·전역 이동 없음: ", {"bold": True}), ("골반 중심 좌표(골반 ≈ 0)라서 발이 y ≈ −0.8 m에 떠 있고 점프 높이가 보이지 않음 (a)", {})]),
    bul([("뼈 길이 불안정: ", {"bold": True}), ("정강이 23–47 cm, 평균 변동계수 13.4% (b)", {})]),
    bul([("떨림·이상치: ", {"bold": True}), ("평균 가속도 48 m/s², 손목에서 1000 m/s² 이상 튀는 값 (c)", {})]),
    bul([("가림(occlusion): ", {"bold": True}), ("발 관절 visibility < 0.5인 프레임 63개 (시작: 멀리 있음, 끝: 발이 화면 밖) (d)", {})]),
], size=12.5)
pic(s, "fig1_problems.png", 6.85, 1.45, w=6.0)
pic(s, "fig2_raw_skeleton.png", 6.85, 4.85, w=6.0)
text(s, 6.85, 6.95, 6.0, 0.4, [("원본 3D 스켈레톤 (골반 중심, 지면 없음). 코드: scripts/p1_create_raw_keypoints.py",
                                0, {"size": 10, "color": MUTED})])

s = S[2]
card(s, 0.5, 1.5, 6.0, 5.85)
text(s, 0.7, 1.6, 5.6, 2.9, [
    head("수업 제공 방법  (p1_2_post_processing.py)"),
    bul("프레임마다 지면 높이 = min(왼발끝 y, 오른발끝 y)"),
    bul("모든 관절에서 이 값을 빼서 가장 낮은 발끝을 y = 0에 맞춤"),
    bul("모든 관절을 y ≥ 0으로 자름(clamp)"),
    ([("발견한 부작용", {"bold": True, "color": C_PROV})], 0, {"size": 13, "after": 2}),
    bul("발끝 노이즈가 몸 전체로 옮겨감: 골반 위아래 떨림 0.1 → 18.4 m/s²"),
    bul("점프 중 무릎을 접으면 몸이 가라앉음: 골반 높이 0.8 → 0.3 m"),
    bul("발끝보다 낮은 뒤꿈치·발목이 0으로 잘림 (전체 프레임의 20%)"),
    bul("떨림과 뼈 길이 문제는 그대로 남음"),
], size=12)
pic(s, "fig3_provided_effect.png", 0.65, 4.75, w=5.7)

text(s, 6.85, 1.5, 6.0, 0.4, [head("보너스: 추가 후처리  (p1_3_analysis_and_bonus.py)")], name="bonus_title")
steps = [
    ("1  누락 보간 + 이상치 제거",
     "visibility < 0.5 구간(대부분 보이는 관절만)과 속도 이상치(중앙값 + 6·MAD)를 NaN 처리 후 시간축 선형 보간"),
    ("2  지연 없는 스무딩",
     "4차 Butterworth 저역통과 필터 (차단 주파수 6 Hz), filtfilt로 시간 지연 제거"),
    ("3  뼈 길이 정규화",
     "골반부터 관절 트리를 따라가며 각 뼈를 시퀀스 중앙값 길이로 고정 (방향은 유지)"),
    ("4  clamp 없는 지면 정렬",
     "발 6개 점(발목·뒤꿈치·발끝) 중 가장 낮은 점을 y = 0으로 맞춰 발 모양 보존"),
]
y = 2.05
for t, d in steps:
    card(s, 6.85, y, 6.0, 1.05)
    text(s, 7.0, y + 0.08, 5.7, 1.0, [
        ([(t, {"bold": True, "color": C_OURS})], 0, {"size": 13.5, "after": 2}),
        (d, 0, {"size": 12}),
    ])
    y += 1.2
text(s, 6.85, 6.95, 6.0, 0.35, [("출력: data/processed/*_target.csv (수업 방법), *_bonus.csv (보너스) → Unity",
                               0, {"size": 10, "color": MUTED})])

s = S[3]
pic(s, "fig4_skeleton_compare.png", 0.45, 1.45, w=7.4)
text(s, 8.1, 1.5, 4.8, 3.2, [
    head("후처리 전후 비교"),
    bul([("수업 방법(provided): ", {"bold": True, "color": C_PROV}), ("발은 땅에 붙지만 몸이 계속 흔들리고 점프 때 골반이 0.3 m까지 가라앉음 (160프레임)", {})]),
    bul([("보너스(ours): ", {"bold": True, "color": C_OURS}), ("움직임이 부드럽고 팔다리 길이가 일정함. 가라앉음도 줄지만(최저 0.47 m) 완전히 없어지지는 않음", {})]),
    bul([("손목 x: ", {"bold": True}), ("고주파 노이즈와 튀는 값만 제거되고 동작 모양은 유지", {})]),
    bul([("정강이 길이: ", {"bold": True}), ("23–47 cm → 37 cm로 일정", {})]),
], size=12.5)
pic(s, "fig5_trajectory_compare.png", 1.0, 4.5, w=11.3)

s = S[4]
pic(s, "fig6_metrics.png", 0.5, 1.45, w=12.3)

def pct(a, b):
    return (b - a) / a * 100

cols = [
    ("수업 제공 방법", C_PROV, [
        "지면 문제 해결: 땅 아래로 내려간 발 0%",
        f"하지만 떨림은 오히려 증가: {m['raw'][J]:.1f} → {m['provided'][J]:.1f} m/s² (+{pct(m['raw'][J], m['provided'][J]):.0f}%). 프레임마다 발끝 노이즈가 몸 전체를 움직이기 때문",
        f"clamp 때문에 {m['provided'][F]:.0f}% 프레임에서 발이 납작해짐",
    ]),
    ("보너스 (ours)", C_OURS, [
        f"떨림 {m['raw'][J]:.1f} → {m['ours'][J]:.1f} m/s² ({pct(m['raw'][J], m['ours'][J]):.0f}%)",
        f"뼈 길이 변동계수 {m['raw'][B]:.1f}% → 0%",
        f"골반 위아래 떨림 {m['provided'][H]:.1f} → {m['ours'][H]:.1f} m/s² (수업 방법 대비 −{-pct(m['provided'][H], m['ours'][H]):.0f}%), clamp 없음",
        "한계: 좌표가 골반 중심이라 실제 점프 높이와 달려오는 이동은 복원 못 함 → 2D 관절 + 카메라 모델로 전역 이동 추정 필요",
    ]),
]
x = 0.5
for title, color, items in cols:
    card(s, x, 4.75, 3.95, 2.6)
    text(s, x + 0.12, 4.83, 3.7, 2.45,
         [([(title, {"bold": True, "color": color})], 0, {"size": 14, "after": 4})] +
         [bul(t, size=11.5) for t in items])
    x += 4.17

card(s, x, 4.75, 3.95, 2.6)
text(s, x + 0.12, 4.83, 3.7, 0.4,
     [([("시각화 개선 (보너스)", {"bold": True, "color": BLUE})], 0, {"size": 14, "after": 0})])
pic(s, "compare.gif", x + 0.12, 5.22, w=3.7)
text(s, x + 0.12, 6.86, 3.7, 0.45,
     [("원본·수업 방법·보너스 동시 재생 (슬라이드쇼에서 재생). 3D 뷰어: p1_5_visualize.py (viser)",
       0, {"size": 9.5, "color": MUTED})])

prs.save(DST)
print("saved", DST)

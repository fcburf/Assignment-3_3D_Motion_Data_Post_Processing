import os
import sys
import json
from glob import glob

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.signal import butter, filtfilt

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from scripts.p1_2_post_processing import create_height_corrected_target, export_unity_csv
from utils.viser_test import POSE_CONNECTIONS

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
FIG_DIR = os.path.join(ROOT, "data", "output")
os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

FPS = 30.0
VIS_THRESHOLD = 0.5
CUTOFF_HZ = 6.0

C_RAW, C_PROV, C_OURS = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

FOOT_POINTS = [27, 28, 29, 30, 31, 32]
BONES = {
    "L upper arm": (11, 13), "L forearm": (13, 15),
    "R upper arm": (12, 14), "R forearm": (14, 16),
    "L thigh": (23, 25), "L shin": (25, 27),
    "R thigh": (24, 26), "R shin": (26, 28),
    "L foot": (27, 31), "R foot": (28, 32),
}
PARENT = {24: 23, 11: 23, 12: 24,
          13: 11, 15: 13, 17: 15, 19: 15, 21: 15,
          14: 12, 16: 14, 18: 16, 20: 16, 22: 16,
          25: 23, 27: 25, 29: 27, 31: 27,
          26: 24, 28: 26, 30: 28, 32: 28}
FACE = list(range(0, 11))


def load_raw_with_frames(npz_path):
    data = np.load(npz_path, allow_pickle=True)["data"].astype(float)
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    frames, pts, vis = [], [], []
    for f, g in df.groupby("frame"):
        g = g.sort_values("landmark")
        frames.append(int(f))
        pts.append(g[["x", "y", "z"]].values)
        vis.append(g["visibility"].values)
    return np.array(frames), np.array(pts), np.array(vis)


MIN_GOOD_RATIO = 0.5
OUTLIER_K = 6.0


def fill_gaps(frames, pts, vis, n_frames, verbose=True):
    seq = np.full((n_frames, 33, 3), np.nan)
    seq[frames] = pts
    v = np.zeros((n_frames, 33))
    v[frames] = vis
    good_ratio = (v[frames] >= VIS_THRESHOLD).mean(axis=0)
    low = (v < VIS_THRESHOLD) & (good_ratio >= MIN_GOOD_RATIO)[None, :]
    low[np.setdiff1d(np.arange(n_frames), frames)] = False
    seq[low] = np.nan

    speed = np.linalg.norm(np.diff(seq, axis=0), axis=2)
    med = np.nanmedian(speed, axis=0)
    mad = np.nanmedian(np.abs(speed - med), axis=0) + 1e-6
    spike = speed > med + OUTLIER_K * 1.4826 * mad
    out = np.zeros((n_frames, 33), bool)
    out[1:-1] = spike[:-1] & spike[1:]
    seq[out] = np.nan

    if verbose:
        skipped = [j for j in range(33) if good_ratio[j] < MIN_GOOD_RATIO]
        print(f"  bonus: low-visibility samples removed={int(low.sum())}, "
              f"speed outliers removed={int(out.sum())}, "
              f"joints kept despite low visibility={skipped}")

    t = np.arange(n_frames)
    for j in range(33):
        for k in range(3):
            y = seq[:, j, k]
            ok = ~np.isnan(y)
            seq[:, j, k] = np.interp(t, t[ok], y[ok])
    return seq, v


def lowpass(seq, fps=FPS, cutoff=CUTOFF_HZ, order=4):
    b, a = butter(order, cutoff / (fps / 2), btype="low")
    return filtfilt(b, a, seq, axis=0)


def normalize_bone_lengths(seq):
    out = seq.copy()
    for child, parent in PARENT.items():
        L = np.median(np.linalg.norm(seq[:, child] - seq[:, parent], axis=1))
        d = seq[:, child] - seq[:, parent]
        d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
        out[:, child] = out[:, parent] + d * L
    shift = (out[:, 11] + out[:, 12]) / 2 - (seq[:, 11] + seq[:, 12]) / 2
    out[:, FACE] = seq[:, FACE] + shift[:, None]
    return out


def ground_align(seq):
    out = seq.copy()
    ground = out[:, FOOT_POINTS, 1].min(axis=1)
    out[:, :, 1] -= ground[:, None]
    return out


def bonus_post_processing(frames, pts, vis, n_frames):
    seq, v = fill_gaps(frames, pts, vis, n_frames)
    seq = lowpass(seq)
    seq = normalize_bone_lengths(seq)
    seq = ground_align(seq)
    return seq


def bone_lengths(seq):
    return {n: np.linalg.norm(seq[:, c] - seq[:, p], axis=1) for n, (p, c) in BONES.items()}


def metrics(seq, has_ground=True):
    body = list(range(11, 33))
    acc = np.diff(seq[:, body], n=2, axis=0) * FPS ** 2
    jitter = np.linalg.norm(acc, axis=2).mean()
    bl = bone_lengths(seq)
    bone_cv = np.mean([np.std(v) / np.mean(v) * 100 for v in bl.values()])
    below = (seq[:, FOOT_POINTS, 1] < -0.01).any(axis=1).mean() * 100
    flat = ((np.abs(seq[:, FOOT_POINTS, 1]) < 1e-9).sum(axis=1) >= 2).mean() * 100
    if not has_ground:
        below = flat = np.nan
    hip_y = (seq[:, 23, 1] + seq[:, 24, 1]) / 2
    hip_jitter = np.abs(np.diff(hip_y, n=2)).mean() * FPS ** 2
    return {
        "Jitter (mean |accel|, m/s^2)": jitter,
        "Bone length CV (%)": bone_cv,
        "Foot below ground (% frames)": below,
        "Foot joints clamped to 0 (% frames)": flat,
        "Hip vertical jitter (m/s^2)": hip_jitter,
    }


def style(ax, title=None, xlabel=None, ylabel=None):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK, fontweight="bold")
    if xlabel:
        ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    if ylabel:
        ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def draw_skeleton(ax, pts, color, lw=2):
    for a, b in POSE_CONNECTIONS:
        ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 2], pts[b, 2]], [pts[a, 1], pts[b, 1]],
                color=color, lw=lw, solid_capstyle="round")
    ax.scatter(pts[11:, 0], pts[11:, 2], pts[11:, 1], s=6, color=color)
    ax.scatter(pts[0, 0], pts[0, 2], pts[0, 1], s=30, color=color)


def setup_3d(ax, ylim, title=None):
    ax.set_xlim(-0.6, 0.6); ax.set_ylim(-0.6, 0.6); ax.set_zlim(*ylim)
    ax.set_box_aspect((1.2, 1.2, ylim[1] - ylim[0]))
    ax.view_init(elev=8, azim=-75)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax.xaxis.pane.fill = ax.yaxis.pane.fill = ax.zaxis.pane.fill = False
    if title:
        ax.set_title(title, fontsize=10, color=INK)


def ground_plane(ax, y=0.0):
    g = np.linspace(-0.6, 0.6, 7)
    for v in g:
        ax.plot([v, v], [-0.6, 0.6], [y, y], color=GRID, lw=0.8)
        ax.plot([-0.6, 0.6], [v, v], [y, y], color=GRID, lw=0.8)


def fig_video_frames(video_path, key_frames, out):
    import cv2
    cap = cv2.VideoCapture(video_path)
    ims = []
    for f in key_frames:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            ims.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    cap.release()
    fig, axes = plt.subplots(1, len(ims), figsize=(2.0 * len(ims), 3.6))
    for ax, im, f in zip(axes, ims, key_frames):
        ax.imshow(im); ax.set_axis_off()
        ax.set_title(f"{f}프레임", fontsize=10, color=INK)
    plt.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


def fig_problems(raw, raw_vis, frames, n_frames, out):
    t_raw = frames / FPS
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.6))

    ax = axes[0, 0]
    ax.plot(t_raw, raw[:, 31, 1], color=C_RAW, lw=1.6, label="왼발끝 (31)")
    ax.plot(t_raw, raw[:, 32, 1], color=C_PROV, lw=1.6, label="오른발끝 (32)")
    style(ax, "(a) 원본 발끝 높이: 지면 없음, 노이즈 큼", "시간 (s)", "y (m, 골반 = 0)")
    ax.legend(frameon=False, fontsize=9)

    ax = axes[0, 1]
    bl = bone_lengths(raw)
    for name, ko, c in [("L shin", "왼쪽 정강이", C_RAW), ("R forearm", "오른쪽 아래팔", C_PROV), ("L foot", "왼발", C_OURS)]:
        ax.plot(t_raw, bl[name] * 100, color=c, lw=1.6, label=ko)
    style(ax, "(b) 뼈 길이가 매 프레임 변함", "시간 (s)", "길이 (cm)")
    ax.legend(frameon=False, fontsize=9, ncol=3)

    ax = axes[1, 0]
    acc = np.linalg.norm(np.diff(raw[:, 16], n=2, axis=0), axis=1) * FPS ** 2
    ax.plot(t_raw[1:-1], acc, color=C_RAW, lw=1.4)
    style(ax, "(c) 떨림: 오른손목 가속도 튐", "시간 (s)", "|가속도| (m/s²)")

    ax = axes[1, 1]
    ax.plot(t_raw, raw_vis[:, 31], color=C_RAW, lw=1.6, label="왼발끝")
    ax.plot(t_raw, raw_vis[:, 32], color=C_PROV, lw=1.6, label="오른발끝")
    ax.axhline(VIS_THRESHOLD, color=INK2, lw=1, ls="--")
    ax.text(0.05, VIS_THRESHOLD + 0.03, f"기준값 {VIS_THRESHOLD}", color=INK2, fontsize=8)
    style(ax, "(d) 발 visibility 하락 (멀리 있을 때·발이 화면 밖)", "시간 (s)", "visibility")
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9, loc="lower left")

    plt.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


def fig_skeletons(seqs, labels, colors, key_frames, out, ylims):
    n = len(seqs)
    fig = plt.figure(figsize=(2.3 * len(key_frames), 2.9 * n))
    for r, (seq, lab, c, yl) in enumerate(zip(seqs, labels, colors, ylims)):
        for i, f in enumerate(key_frames):
            ax = fig.add_subplot(n, len(key_frames), r * len(key_frames) + i + 1, projection="3d")
            setup_3d(ax, yl, f"{lab} · {f}프레임" if i == 0 else f"{f}프레임")
            if yl[0] >= -0.05:
                ground_plane(ax)
            draw_skeleton(ax, seq[f], c)
    plt.subplots_adjust(left=0, right=1, top=0.95, bottom=0, wspace=0, hspace=0.1)
    fig.savefig(out, dpi=150); plt.close(fig)


def fig_provided(raw_grid, prov, out):
    t = np.arange(len(prov)) / FPS
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))
    ax = axes[0]
    hip_raw = (raw_grid[:, 23, 1] + raw_grid[:, 24, 1]) / 2
    hip_prov = (prov[:, 23, 1] + prov[:, 24, 1]) / 2
    ax.plot(t, hip_raw - np.nanmean(hip_raw) + np.nanmean(hip_prov), color=C_RAW, lw=1.6, label="원본 (높이 보정)")
    ax.plot(t, hip_prov, color=C_PROV, lw=1.6, label="수업 방법")
    style(ax, "골반 높이: 발끝 노이즈로 몸 전체가 흔들림 (점프 때 가라앉음)", "시간 (s)", "y (m)")
    ax.legend(frameon=False, fontsize=9)
    ax = axes[1]
    ax.plot(t, prov[:, 29, 1] * 100, color=C_RAW, lw=1.6, label="왼쪽 뒤꿈치 (29)")
    ax.plot(t, prov[:, 27, 1] * 100, color=C_PROV, lw=1.6, label="왼쪽 발목 (27)")
    style(ax, "수업 방법: clamp로 뒤꿈치가 0에 고정됨", "시간 (s)", "높이 (cm)")
    ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


def fig_compare_traj(raw_grid, prov, ours, out):
    t = np.arange(len(ours)) / FPS
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    items = [
        (16, 0, "오른손목 x 좌표"),
        (27, 1, "왼쪽 발목 높이"),
        (None, None, "왼쪽 정강이 길이"),
    ]
    for ax, (j, k, title) in zip(axes, items):
        if j is None:
            for s, c, l in [(prov, C_PROV, "원본 = 수업 방법"), (ours, C_OURS, "보너스")]:
                ax.plot(t, np.linalg.norm(s[:, 27] - s[:, 25], axis=1) * 100, color=c, lw=1.6, label=l)
            style(ax, title, "시간 (s)", "cm")
        else:
            off = 0 if k == 0 else np.nanmean(prov[:, j, k]) - np.nanmean(raw_grid[:, j, k])
            ax.plot(t, (raw_grid[:, j, k] + off) * 100, color=C_RAW, lw=1.4, label="원본" + (" (높이 보정)" if k else ""))
            ax.plot(t, prov[:, j, k] * 100, color=C_PROV, lw=1.6, label="수업 방법")
            ax.plot(t, ours[:, j, k] * 100, color=C_OURS, lw=2.0, label="보너스")
            style(ax, title, "시간 (s)", "cm")
        ax.legend(frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


def fig_metrics(m, out):
    keys = [k for k in m["raw"] if not k.startswith("Foot below")]
    fig, axes = plt.subplots(1, len(keys), figsize=(12, 3.0))
    names = ["raw", "provided", "ours"]
    ko_names = {"raw": "원본", "provided": "수업 방법", "ours": "보너스"}
    ko_titles = {
        "Jitter (mean |accel|, m/s^2)": "떨림 (평균 |가속도|, m/s²)",
        "Bone length CV (%)": "뼈 길이 변동계수 (%)",
        "Foot joints clamped to 0 (% frames)": "발 관절 0으로 잘림 (% 프레임)",
        "Hip vertical jitter (m/s^2)": "골반 위아래 떨림 (m/s²)",
    }
    cols = [C_RAW, C_PROV, C_OURS]
    for ax, k in zip(axes, keys):
        keep = [i for i, n in enumerate(names) if not np.isnan(m[n][k])]
        vals = [m[names[i]][k] for i in keep]
        bars = ax.bar([ko_names[names[i]] for i in keep], vals, color=[cols[i] for i in keep],
                      width=0.6, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.2f}",
                    ha="center", va="bottom", fontsize=9, color=INK)
        style(ax, None)
        ax.set_title(ko_titles.get(k, k), fontsize=9.5, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, np.nanmax(vals) * 1.2 + 1e-6)
    plt.tight_layout()
    fig.savefig(out, dpi=160); plt.close(fig)


def gif_compare(raw_grid, prov, ours, out, step=2):
    fig = plt.figure(figsize=(9, 4))
    axes = [fig.add_subplot(1, 3, i + 1, projection="3d") for i in range(3)]
    data = [(raw_grid, "원본 (골반 중심)", C_RAW, (-1.0, 0.9)),
            (prov, "수업 방법", C_PROV, (-0.05, 1.85)),
            (ours, "보너스", C_OURS, (-0.05, 1.85))]

    def update(f):
        for ax, (s, title, c, yl) in zip(axes, data):
            ax.cla()
            setup_3d(ax, yl, f"{title}\n{f}프레임")
            if yl[0] >= -0.05:
                ground_plane(ax)
            draw_skeleton(ax, s[f], c)
        return []

    plt.subplots_adjust(left=0, right=1, top=0.92, bottom=0, wspace=0)
    start = int(np.argmax(~np.isnan(raw_grid[:, 0, 0])))
    anim = FuncAnimation(fig, update, frames=range(start, len(ours), step))
    anim.save(out, writer=PillowWriter(fps=FPS / step))
    plt.close(fig)


def main():
    import cv2
    path = sorted(glob(f"{RAW_KEYPOINTS_DIR}/*.npz"))[0]
    base = os.path.basename(path).replace(".npz", "")
    video = os.path.join(RAW_VIDEO_DIR, base + ".mp4")
    cap = cv2.VideoCapture(video)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    global FPS
    FPS = cap.get(cv2.CAP_PROP_FPS) or FPS
    cap.release()

    frames, raw, vis = load_raw_with_frames(path)
    print(f"{base}: video frames={n_frames}, detected={len(frames)}, fps={FPS:.2f}")
    missing = sorted(set(range(n_frames)) - set(frames.tolist()))
    low_vis = (vis[:, FOOT_POINTS] < VIS_THRESHOLD).any(axis=1)
    print(f"  missing frames: {missing}")
    print(f"  frames with a low-visibility foot joint: {low_vis.sum()} "
          f"({frames[low_vis].min() if low_vis.any() else '-'}~{frames[low_vis].max() if low_vis.any() else '-'})")

    raw_grid = np.full((n_frames, 33, 3), np.nan)
    raw_grid[frames] = raw

    prov_seq = create_height_corrected_target(raw)
    prov = np.full((n_frames, 33, 3), np.nan)
    prov[frames] = prov_seq
    clamped = (raw[:, :, 1] - np.minimum(raw[:, 31, 1], raw[:, 32, 1])[:, None] < 0)
    print(f"  provided: joints clamped to y=0 in {clamped.any(axis=1).mean() * 100:.1f}% of frames, "
          f"most often joint {np.bincount(np.where(clamped)[1]).argmax()}")

    ours = bonus_post_processing(frames, raw, vis, n_frames)

    m = {"raw": metrics(raw, has_ground=False), "provided": metrics(prov_seq), "ours": metrics(ours)}
    df = pd.DataFrame(m).round(3)
    print(df.to_string())
    df.to_csv(os.path.join(FIG_DIR, "metrics.csv"), encoding="utf-8")
    with open(os.path.join(FIG_DIR, "metrics.json"), "w") as f:
        json.dump({k: {kk: (None if np.isnan(vv) else float(vv)) for kk, vv in v.items()} for k, v in m.items()},
                  f, indent=2)

    np.save(os.path.join(PROCESSED_DIR, f"{base}_raw.npy"), raw)
    np.save(os.path.join(PROCESSED_DIR, f"{base}_target.npy"), prov_seq)
    np.save(os.path.join(PROCESSED_DIR, f"{base}_bonus.npy"), ours)
    export_unity_csv(prov_seq, os.path.join(PROCESSED_DIR, f"{base}_target.csv"))
    export_unity_csv(ours, os.path.join(PROCESSED_DIR, f"{base}_bonus.csv"))

    key = [30, 100, 139, 160, 200, 240]
    fig_video_frames(video, key, os.path.join(FIG_DIR, "fig0_video_frames.png"))
    fig_problems(raw, vis, frames, n_frames, os.path.join(FIG_DIR, "fig1_problems.png"))
    fig_skeletons([raw_grid], ["원본"], [C_RAW], key,
                  os.path.join(FIG_DIR, "fig2_raw_skeleton.png"), [(-1.0, 0.9)])
    fig_provided(raw_grid, prov, os.path.join(FIG_DIR, "fig3_provided_effect.png"))
    fig_skeletons([prov, ours], ["수업 방법", "보너스"], [C_PROV, C_OURS], key,
                  os.path.join(FIG_DIR, "fig4_skeleton_compare.png"), [(-0.05, 1.85)] * 2)
    fig_compare_traj(raw_grid, prov, ours, os.path.join(FIG_DIR, "fig5_trajectory_compare.png"))
    fig_metrics(m, os.path.join(FIG_DIR, "fig6_metrics.png"))
    gif_compare(raw_grid, prov, ours, os.path.join(FIG_DIR, "compare.gif"))
    print(f"Figures saved to {FIG_DIR}")


if __name__ == "__main__":
    main()

import os
import re
import csv
import math
from datetime import datetime
from collections import defaultdict, deque

import cv2
import numpy as np
import easyocr
from ultralytics import YOLO

VIDEO_IN = "video.mp4"
VIDEO_OUT = "output_speed.mp4"
LOG_CSV = "speed_log.csv"
VIOLATION_CSV = "violation_log.csv"
VIOLATION_DIR = "violations"

MODEL_PATH = "yolov8n.pt"

VEHICLE_CLASSES = {1: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

LANE_WIDTH_M = 3.75
NUM_LANES_LEFT = 5
NUM_LANES_RIGHT = 3
ROAD_WIDTH_L_M = LANE_WIDTH_M * NUM_LANES_LEFT
ROAD_WIDTH_R_M = LANE_WIDTH_M * NUM_LANES_RIGHT

BEV_SCALE = 10
VISIBLE_LENGTH_M = 70

SRC_ROAD_L = np.float32([
    [155, 415],
    [600, 395],
    [845, 1079],
    [0, 1079],
])

SRC_ROAD_R = np.float32([
    [660, 395],
    [1140, 395],
    [1919, 1079],
    [1120, 1079],
])

MIN_TRACK_FRAMES = 8
HISTORY_LEN = 15
MAX_PLAUSIBLE_KPH = 180
MIN_PLAUSIBLE_KPH = 1

SPEED_GREEN = 60
SPEED_YELLOW = 100

# Parameter Deteksi Pelanggaran E-TLE
RESTRICTED_HEAVY_LANES_L = {NUM_LANES_LEFT - 1}  # Lajur paling kanan di sisi kiri (lajur cepat)
RESTRICTED_HEAVY_LANES_R = {0}                   # Lajur paling kiri di sisi kanan (lajur cepat)
WRONG_WAY_MIN_DISP_PX = 15                       # Ambang pergeseran BEV Y (px) untuk lawan arah
VIRTUAL_LOOP_Y_RANGE_M = (25.0, 35.0)            # Zona virtual loop (meter dari batas jauh BEV)
VIRTUAL_LOOP_MAX_STOP_FRAMES = 45                # Maksimal frame berhenti di dalam virtual loop
PLATE_REGEX = re.compile(r"^[A-Z]{1,2}\s?\d{1,4}\s?[A-Z]{1,3}$")


def build_bev_transform(src_pts, road_width_m, visible_len_m, scale):
    bev_w = int(road_width_m * scale)
    bev_h = int(visible_len_m * scale)
    dst = np.float32([
        [0, 0],
        [bev_w, 0],
        [bev_w, bev_h],
        [0, bev_h],
    ])
    M = cv2.getPerspectiveTransform(src_pts, dst)
    Minv = cv2.getPerspectiveTransform(dst, src_pts)
    return M, Minv, bev_w, bev_h


def get_loop_polygon(Minv, bev_w, y_range_m, scale):
    y1_px = y_range_m[0] * scale
    y2_px = y_range_m[1] * scale
    pts_bev = np.float32([
        [[0, y1_px]],
        [[bev_w, y1_px]],
        [[bev_w, y2_px]],
        [[0, y2_px]],
    ])
    pts_img = cv2.perspectiveTransform(pts_bev, Minv)
    return np.int32(pts_img)


def to_bev(M, pt):
    p = np.float32([[[pt[0], pt[1]]]])
    t = cv2.perspectiveTransform(p, M)
    return float(t[0, 0, 0]), float(t[0, 0, 1])


def bev_dist_to_metres(dx_px, dy_px, scale):
    return math.hypot(dx_px, dy_px) / scale


def speed_color(kph):
    if kph < SPEED_GREEN:
        return (0, 230, 0)
    elif kph < SPEED_YELLOW:
        return (0, 200, 255)
    else:
        return (0, 50, 255)


def draw_label(frame, text, pos, color, font_scale=0.6, thickness=2):
    x, y = int(pos[0]), int(pos[1])
    (tw, th), baseline = cv2.getTextSize(
        text, cv2.FONT_HERSHEY_DUPLEX, font_scale, thickness
    )
    pad = 4
    cv2.rectangle(
        frame,
        (x - pad, y - th - pad),
        (x + tw + pad, y + baseline + pad),
        (20, 20, 20),
        -1,
    )
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_DUPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def read_plate_text(reader, frame, box):
    x1, y1, x2, y2 = map(int, box)
    h = y2 - y1
    w = x2 - x1
    if h <= 0 or w <= 0:
        return "UNREADABLE", None

    roi_y1 = max(0, y1 + int(h * 0.50))
    roi_y2 = min(frame.shape[0], y2)
    roi_x1 = max(0, x1)
    roi_x2 = min(frame.shape[1], x2)
    plate_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

    if plate_roi.size == 0:
        return "UNREADABLE", None

    gray = cv2.cvtColor(plate_roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    results = reader.readtext(gray, detail=0)

    candidates = []
    for text in results:
        clean = re.sub(r"[^A-Z0-9 ]", "", text.upper()).strip()
        if PLATE_REGEX.match(clean):
            return clean, plate_roi
        if len(clean) >= 4:
            candidates.append(clean)

    if candidates:
        return "".join(candidates)[:12], plate_roi
    return "UNREADABLE", plate_roi


def save_evidence(
    reader,
    captured_violations,
    violation_records,
    frame,
    frame_idx,
    tid,
    cls_name,
    violation_type,
    kph,
    lane_num,
    box,
):
    key = (tid, violation_type)
    if key in captured_violations:
        return
    captured_violations.add(key)

    evidence = frame.copy()
    _, w_img = evidence.shape[:2]
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(evidence, (x1, y1), (x2, y2), (0, 0, 255), 3)

    plate_text, plate_roi = read_plate_text(reader, frame, box)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    info_lines = [
        f"TIME      : {timestamp}",
        f"VIOLATION : {violation_type}",
        f"VEHICLE   : {cls_name} (ID: {tid})",
        f"SPEED     : {kph:.1f} km/h | LANE: {lane_num}",
        f"PLATE     : {plate_text}",
    ]

    cv2.rectangle(evidence, (10, 10), (470, 155), (15, 15, 15), -1)
    cv2.rectangle(evidence, (10, 10), (470, 155), (0, 0, 255), 2)
    for idx, line in enumerate(info_lines):
        cv2.putText(
            evidence,
            line,
            (20, 35 + idx * 25),
            cv2.FONT_HERSHEY_DUPLEX,
            0.58,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )

    if plate_roi is not None and plate_roi.size > 0:
        thumb_w, thumb_h = 220, 110
        plate_thumb = cv2.resize(plate_roi, (thumb_w, thumb_h))
        tx1 = w_img - thumb_w - 15
        ty1 = 15
        if tx1 > 480:
            evidence[ty1 : ty1 + thumb_h, tx1 : tx1 + thumb_w] = plate_thumb
            cv2.rectangle(
                evidence,
                (tx1, ty1),
                (tx1 + thumb_w, ty1 + thumb_h),
                (0, 255, 255),
                2,
            )

    safe_plate = re.sub(r"[^A-Z0-9]", "_", plate_text)
    filename = f"ID{tid}_{violation_type}_{safe_plate}.jpg"
    filepath = os.path.join(VIOLATION_DIR, filename)
    cv2.imwrite(filepath, evidence)

    violation_records.append([
        timestamp,
        frame_idx,
        tid,
        cls_name,
        violation_type,
        round(kph, 1),
        lane_num,
        plate_text,
        filepath,
    ])


def main():
    os.makedirs(VIOLATION_DIR, exist_ok=True)

    cap = cv2.VideoCapture(VIDEO_IN)
    if not cap.isOpened():
        raise FileNotFoundError(
            f"Cannot open '{VIDEO_IN}'. Make sure it is in the same folder as this script."
        )

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(
        f"Video: {width}x{height} @ {fps:.1f} fps | {total} frame "
        f"({total / fps:.1f} s)"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps / 2, (width, height))

    ML, MinvL, bev_wL, _ = build_bev_transform(
        SRC_ROAD_L, ROAD_WIDTH_L_M, VISIBLE_LENGTH_M, BEV_SCALE
    )
    MR, MinvR, bev_wR, _ = build_bev_transform(
        SRC_ROAD_R, ROAD_WIDTH_R_M, VISIBLE_LENGTH_M, BEV_SCALE
    )

    loop_poly_L = get_loop_polygon(MinvL, bev_wL, VIRTUAL_LOOP_Y_RANGE_M, BEV_SCALE)
    loop_poly_R = get_loop_polygon(MinvR, bev_wR, VIRTUAL_LOOP_Y_RANGE_M, BEV_SCALE)

    model = YOLO(MODEL_PATH)
    print(f"Model loaded: {MODEL_PATH}")

    reader = easyocr.Reader(["en"], gpu=False)
    print("EasyOCR loaded.")

    bev_history = defaultdict(lambda: deque(maxlen=HISTORY_LEN + 1))
    speed_smooth = defaultdict(lambda: deque(maxlen=HISTORY_LEN))
    track_frames = defaultdict(int)
    track_class = {}
    track_max_kph = defaultdict(float)
    track_kph_sum = defaultdict(float)
    track_kph_cnt = defaultdict(int)

    track_start_side = {}
    loop_stop_frames = defaultdict(int)
    captured_violations = set()
    violation_records = []

    frame_idx = 0
    dt = 1.0 / fps

    print("Processing frames....")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % 30 == 0:
            pct = frame_idx / total * 100
            print(f" {frame_idx}/{total} frames ({pct:.0f}%)")
        if frame_idx % 2 != 0:
            continue

        # Gambar zona Virtual Loop pada kedua ruas jalan
        cv2.polylines(frame, [loop_poly_L], True, (255, 200, 0), 2)
        cv2.polylines(frame, [loop_poly_R], True, (255, 200, 0), 2)

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=list(VEHICLE_CLASSES.keys()),
            imgsz=640,
            conf=0.45,
            iou=0.50,
            verbose=False,
        )

        if results[0].boxes is None or results[0].boxes.id is None:
            out.write(frame)
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().numpy()
        clss = results[0].boxes.cls.int().cpu().numpy()

        for box, tid, cls_id in zip(boxes, ids, clss):
            tid = int(tid)
            cls_id = int(cls_id)
            cls_name = VEHICLE_CLASSES.get(cls_id, "Vehicle")
            track_class[tid] = cls_name
            track_frames[tid] += 1

            x1, y1, x2, y2 = box

            cx = (x1 + x2) / 2.0
            bottom_y = y2
            use_left = cx < (width / 2 + 80)
            M_use = ML if use_left else MR
            scale_use = BEV_SCALE

            bx, by = to_bev(M_use, (cx, bottom_y))
            bev_history[tid].append((bx, by, frame_idx))

            kph = None
            current_kph = 0.0
            if len(bev_history[tid]) >= 2:
                bx0, by0, f0 = bev_history[tid][0]
                bx1, by1, f1 = bev_history[tid][-1]
                d_frames = f1 - f0
                if d_frames > 0:
                    dist_m = bev_dist_to_metres(bx1 - bx0, by1 - by0, scale_use)
                    elapsed_s = d_frames * dt
                    raw_kph = (dist_m / elapsed_s) * 3.6
                    current_kph = raw_kph

                    if MIN_PLAUSIBLE_KPH < raw_kph < MAX_PLAUSIBLE_KPH:
                        speed_smooth[tid].append(raw_kph)
                        kph = float(np.mean(speed_smooth[tid]))
                        track_kph_sum[tid] += kph
                        track_kph_cnt[tid] += 1
                        track_max_kph[tid] = max(track_max_kph[tid], kph)

            # 1. Hitung posisi lajur dari koordinat BEV X
            max_lanes = NUM_LANES_LEFT if use_left else NUM_LANES_RIGHT
            lane_idx = int(max(0, min(max_lanes - 1, (bx / scale_use) // LANE_WIDTH_M)))
            lane_num = lane_idx + 1

            # 2. Deteksi Lawan Arah (Wrong-Way) dari vektor pergerakan BEV Y
            is_wrong_way = False
            if len(bev_history[tid]) >= 5:
                _, by_start, _ = bev_history[tid][0]
                _, by_now, _ = bev_history[tid][-1]
                dy_bev = by_now - by_start
                if (use_left and dy_bev < -WRONG_WAY_MIN_DISP_PX) or (
                    not use_left and dy_bev > WRONG_WAY_MIN_DISP_PX
                ):
                    is_wrong_way = True

            # 3. Deteksi Pelanggaran Lajur (Kendaraan berat di lajur terlarang)
            restricted_lanes = (
                RESTRICTED_HEAVY_LANES_L if use_left else RESTRICTED_HEAVY_LANES_R
            )
            is_lane_violation = (
                track_frames[tid] >= MIN_TRACK_FRAMES
                and cls_name in ("Bus", "Truck")
                and lane_idx in restricted_lanes
            )

            # 4. Deteksi Pelanggaran Loop (Berhenti di zona virtual loop atau putar balik lintas jalur)
            if tid not in track_start_side:
                track_start_side[tid] = use_left

            by_m = by / scale_use
            in_virtual_loop = VIRTUAL_LOOP_Y_RANGE_M[0] <= by_m <= VIRTUAL_LOOP_Y_RANGE_M[1]
            if in_virtual_loop and current_kph < 3.0:
                loop_stop_frames[tid] += 1
            else:
                loop_stop_frames[tid] = 0

            is_uturn_loop = (
                track_frames[tid] >= MIN_TRACK_FRAMES
                and track_start_side[tid] != use_left
            )
            is_loop_violation = (
                loop_stop_frames[tid] >= VIRTUAL_LOOP_MAX_STOP_FRAMES or is_uturn_loop
            )

            # 5. Auto-Capture Bukti & Pembacaan Pelat Nomor untuk Setiap Pelanggaran
            show_speed = kph is not None and track_frames[tid] >= MIN_TRACK_FRAMES
            measured_kph = kph if kph is not None else current_kph
            active_violations = []

            if show_speed and kph > SPEED_YELLOW:
                active_violations.append("OVERSPEED")
                save_evidence(
                    reader,
                    captured_violations,
                    violation_records,
                    frame,
                    frame_idx,
                    tid,
                    cls_name,
                    "OVERSPEED",
                    measured_kph,
                    lane_num,
                    box,
                )

            if is_wrong_way:
                active_violations.append("WRONG WAY")
                save_evidence(
                    reader,
                    captured_violations,
                    violation_records,
                    frame,
                    frame_idx,
                    tid,
                    cls_name,
                    "WRONG_WAY",
                    measured_kph,
                    lane_num,
                    box,
                )

            if is_lane_violation:
                active_violations.append("LANE VIOLATION")
                save_evidence(
                    reader,
                    captured_violations,
                    violation_records,
                    frame,
                    frame_idx,
                    tid,
                    cls_name,
                    "LANE_VIOLATION",
                    measured_kph,
                    lane_num,
                    box,
                )

            if is_loop_violation:
                active_violations.append("LOOP VIOLATION")
                save_evidence(
                    reader,
                    captured_violations,
                    violation_records,
                    frame,
                    frame_idx,
                    tid,
                    cls_name,
                    "LOOP_VIOLATION",
                    measured_kph,
                    lane_num,
                    box,
                )

            if active_violations:
                color = (0, 0, 255)
            elif show_speed:
                color = speed_color(kph)
            else:
                color = (180, 180, 180)

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            if show_speed:
                label = f"{cls_name} ({kph:.0f} km/h) L{lane_num}"
            else:
                label = f"{cls_name} L{lane_num}"

            if active_violations:
                label = f"{label} | {' & '.join(active_violations)}"

            draw_label(frame, label, (x1, y1 - 6), color)

            if show_speed:
                bar_max = SPEED_YELLOW
                bar_frac = min(kph / bar_max, 1.0)
                bar_len = int((x2 - x1) * bar_frac)
                bar_y = int(y2) + 4
                cv2.rectangle(
                    frame,
                    (int(x1), bar_y),
                    (int(x1) + bar_len, bar_y + 5),
                    color,
                    -1,
                )

        for i, (label, colour) in enumerate([
            ("< 60 km/h", (0, 230, 0)),
            ("60-100 km/h", (0, 200, 255)),
            ("> 100 km/h / VIOLATION", (0, 50, 255)),
        ]):
            y_leg = height - 80 + i * 26
            cv2.rectangle(frame, (12, y_leg - 14), (32, y_leg + 4), colour, -1)
            cv2.putText(
                frame,
                label,
                (38, y_leg),
                cv2.FONT_HERSHEY_DUPLEX,
                0.55,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

        out.write(frame)

    cap.release()
    out.release()
    print(f"\nDone! Output saved -> {VIDEO_OUT}")

    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", "class", "frames_tracked", "avg_kph", "max_kph"])
        for tid in sorted(track_frames):
            if track_kph_cnt[tid] == 0:
                continue
            avg_kph = track_kph_sum[tid] / track_kph_cnt[tid]
            writer.writerow([
                tid,
                track_class.get(tid, "Unknown"),
                track_frames[tid],
                round(avg_kph, 1),
                round(track_max_kph[tid], 1),
            ])
    print(f"Speed log saved -> {LOG_CSV}")

    with open(VIOLATION_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "frame",
            "track_id",
            "class",
            "violation",
            "speed_kph",
            "lane",
            "plate_number",
            "evidence_file",
        ])
        writer.writerows(violation_records)
    print(f"Violation log saved -> {VIOLATION_CSV} ({len(violation_records)} violations)")


if __name__ == "__main__":
    main()
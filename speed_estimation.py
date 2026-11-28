import os
import re
import csv
import json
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
SUMMARY_JSON = "traffic_summary.json"
VIOLATION_DIR = "violations"

MODEL_PATH = "yolov8n.pt"
FRAME_SKIP = 2

# COCO Class IDs: 2=Car, 3=Motorcycle, 5=Bus, 7=Truck
VEHICLE_CLASSES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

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

MIN_TRACK_FRAMES = 5
HISTORY_LEN = 12
MAX_PLAUSIBLE_KPH = 180
MIN_PLAUSIBLE_KPH = 1

SPEED_GREEN = 60
SPEED_YELLOW = 100

# Parameter Deteksi Pelanggaran E-TLE
RESTRICTED_HEAVY_LANES_L = {NUM_LANES_LEFT - 1}  # Lajur cepat sisi kiri
RESTRICTED_HEAVY_LANES_R = {0}                   # Lajur cepat sisi kanan
WRONG_WAY_MIN_DISP_PX = 18                       # Ambang pergeseran BEV Y (px)
VIRTUAL_LOOP_Y_RANGE_M = (25.0, 35.0)            # Zona virtual loop (meter)
VIRTUAL_LOOP_MAX_STOP_SEC = 3.0                  # Maksimal waktu berhenti di loop (detik)
COUNTING_LINE_Y_M = 35.0                         # Posisi garis hitung lalu lintas (meter)
TAILGATE_MIN_GAP_M = 8.0                         # Jarak aman minimal antar kendaraan (meter)
TAILGATE_MIN_HEADWAY_S = 1.0                     # Time headway minimal (detik)
TAILGATE_MIN_SPEED_KPH = 40.0                    # Kecepatan minimal evaluasi tailgating
WEAVING_MIN_LANES = 3                            # Minimal lajur berbeda untuk flag zig-zag

PLATE_REGEX = re.compile(r"\b([A-Z]{1,2})\s*(\d{1,4})\s*([A-Z]{1,3})\b")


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


def is_inside_bev(bx, by, bev_w, bev_h, margin_px=15):
    return (
        -margin_px <= bx <= bev_w + margin_px
        and -margin_px <= by <= bev_h + margin_px
    )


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


def get_counting_line_img(Minv, bev_w, y_m, scale):
    y_px = y_m * scale
    pts_bev = np.float32([[[0, y_px]], [[bev_w, y_px]]])
    pts_img = cv2.perspectiveTransform(pts_bev, Minv)
    return tuple(map(int, pts_img[0, 0])), tuple(map(int, pts_img[1, 0]))


def get_lane_lines_img(Minv, num_lanes, lane_width_m, visible_len_m, scale):
    lines = []
    bev_h = visible_len_m * scale
    for i in range(1, num_lanes):
        x_px = i * lane_width_m * scale
        pts_bev = np.float32([[[x_px, 0]], [[x_px, bev_h]]])
        pts_img = cv2.perspectiveTransform(pts_bev, Minv)
        lines.append((tuple(map(int, pts_img[0, 0])), tuple(map(int, pts_img[1, 0]))))
    return lines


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


def draw_label(frame, text, pos, color, font_scale=0.55, thickness=2):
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


def draw_hud_dashboard(frame, traffic_counts, active_vehicles, total_violations):
    h, w = frame.shape[:2]
    panel_w, panel_h = 370, 205
    x1 = w - panel_w - 15
    y1 = 15

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x1 + panel_w, y1 + panel_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x1 + panel_w, y1 + panel_h), (0, 200, 255), 2)

    if active_vehicles < 8:
        density_label, density_color = "LANCAR", (0, 230, 0)
    elif active_vehicles <= 16:
        density_label, density_color = "PADAT", (0, 200, 255)
    else:
        density_label, density_color = "MACET", (0, 50, 255)

    left_total = sum(traffic_counts["LEFT"].values())
    right_total = sum(traffic_counts["RIGHT"].values())

    cv2.putText(
        frame,
        "E-TLE TRAFFIC MONITOR",
        (x1 + 12, y1 + 26),
        cv2.FONT_HERSHEY_DUPLEX,
        0.62,
        (0, 200, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.line(frame, (x1 + 10, y1 + 35), (x1 + panel_w - 10, y1 + 35), (90, 90, 90), 1)

    lines = [
        (f"Arus Kiri / Kanan : {left_total} / {right_total} kend.", (235, 235, 235)),
        (
            f"Car: {traffic_counts['LEFT']['Car'] + traffic_counts['RIGHT']['Car']} | "
            f"Motor: {traffic_counts['LEFT']['Motorcycle'] + traffic_counts['RIGHT']['Motorcycle']}",
            (210, 210, 210),
        ),
        (
            f"Bus: {traffic_counts['LEFT']['Bus'] + traffic_counts['RIGHT']['Bus']} | "
            f"Truck: {traffic_counts['LEFT']['Truck'] + traffic_counts['RIGHT']['Truck']}",
            (210, 210, 210),
        ),
        (f"Kepadatan Zona    : {density_label} ({active_vehicles} akt.)", density_color),
        (f"Total Pelanggaran : {total_violations}", (0, 80, 255)),
    ]

    for idx, (text, col) in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (x1 + 12, y1 + 60 + idx * 27),
            cv2.FONT_HERSHEY_DUPLEX,
            0.52,
            col,
            1,
            cv2.LINE_AA,
        )


def read_plate_text(reader, frame, box):
    x1, y1, x2, y2 = map(int, box)
    h = y2 - y1
    w = x2 - x1
    if h <= 0 or w <= 0:
        return "UNREADABLE", None, False

    roi_y1 = max(0, y1 + int(h * 0.45))
    roi_y2 = min(frame.shape[0], y2)
    roi_x1 = max(0, x1)
    roi_x2 = min(frame.shape[1], x2)
    plate_roi = frame[roi_y1:roi_y2, roi_x1:roi_x2]

    if plate_roi.size == 0:
        return "UNREADABLE", None, False

    # Upscale & CLAHE untuk memperjelas karakter pelat nomor kecil
    upscaled = cv2.resize(plate_roi, None, fx=2.5, fy=2.5, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(upscaled, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    enhanced = cv2.bilateralFilter(enhanced, 9, 15, 15)

    results = reader.readtext(
        enhanced,
        detail=0,
        allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ",
    )

    cleaned_parts = []
    for text in results:
        clean = re.sub(r"[^A-Z0-9 ]", "", text.upper()).strip()
        if clean:
            cleaned_parts.append(clean)
            m = PLATE_REGEX.search(clean)
            if m:
                formatted = f"{m.group(1)} {m.group(2)} {m.group(3)}"
                return formatted, plate_roi, True

    combined = " ".join(cleaned_parts)
    m_comb = PLATE_REGEX.search(combined)
    if m_comb:
        formatted = f"{m_comb.group(1)} {m_comb.group(2)} {m_comb.group(3)}"
        return formatted, plate_roi, True

    compact = re.sub(r"\s+", "", combined)
    if len(compact) >= 4:
        return compact[:10], plate_roi, False

    return "UNREADABLE", plate_roi, False


def save_evidence(
    reader,
    best_evidence_scores,
    violation_records_map,
    frame,
    frame_idx,
    tid,
    cls_name,
    violation_type,
    kph,
    lane_num,
    box,
):
    x1, y1, x2, y2 = map(int, box)
    box_area = max(1, (x2 - x1) * (y2 - y1))
    key = (tid, violation_type)

    prev_score = best_evidence_scores.get(key, -1.0)
    # Lewati jika sudah punya tangkapan dengan area lebih besar (kendaraan lebih dekat)
    if box_area <= prev_score * 1.15 and prev_score > 0:
        return

    plate_text, plate_roi, is_valid_plate = read_plate_text(reader, frame, box)
    score = float(box_area) + (50000.0 if is_valid_plate else 0.0)
    if score <= prev_score:
        return

    best_evidence_scores[key] = score

    evidence = frame.copy()
    _, w_img = evidence.shape[:2]
    cv2.rectangle(evidence, (x1, y1), (x2, y2), (0, 0, 255), 3)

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
        tx1 = 10
        ty1 = 165
        if ty1 + thumb_h < evidence.shape[0] and tx1 + thumb_w < w_img:
            evidence[ty1 : ty1 + thumb_h, tx1 : tx1 + thumb_w] = plate_thumb
            cv2.rectangle(
                evidence,
                (tx1, ty1),
                (tx1 + thumb_w, ty1 + thumb_h),
                (0, 255, 255),
                2,
            )

    safe_plate = re.sub(r"[^A-Z0-9]", "_", plate_text)
    # Hapus file bukti lama jika diperbarui dengan tangkapan jarak lebih dekat
    if key in violation_records_map:
        old_path = violation_records_map[key][-1]
        if old_path != f"{VIOLATION_DIR}/ID{tid}_{violation_type}_{safe_plate}.jpg" and os.path.exists(old_path):
            os.remove(old_path)

    filename = f"ID{tid}_{violation_type}_{safe_plate}.jpg"
    filepath = os.path.join(VIOLATION_DIR, filename)
    cv2.imwrite(filepath, evidence)

    violation_records_map[key] = [
        timestamp,
        frame_idx,
        tid,
        cls_name,
        violation_type,
        round(kph, 1),
        lane_num,
        plate_text,
        filepath,
    ]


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
    out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps / FRAME_SKIP, (width, height))

    ML, MinvL, bev_wL, bev_hL = build_bev_transform(
        SRC_ROAD_L, ROAD_WIDTH_L_M, VISIBLE_LENGTH_M, BEV_SCALE
    )
    MR, MinvR, bev_wR, bev_hR = build_bev_transform(
        SRC_ROAD_R, ROAD_WIDTH_R_M, VISIBLE_LENGTH_M, BEV_SCALE
    )

    loop_poly_L = get_loop_polygon(MinvL, bev_wL, VIRTUAL_LOOP_Y_RANGE_M, BEV_SCALE)
    loop_poly_R = get_loop_polygon(MinvR, bev_wR, VIRTUAL_LOOP_Y_RANGE_M, BEV_SCALE)
    count_line_L = get_counting_line_img(MinvL, bev_wL, COUNTING_LINE_Y_M, BEV_SCALE)
    count_line_R = get_counting_line_img(MinvR, bev_wR, COUNTING_LINE_Y_M, BEV_SCALE)
    lane_lines_L = get_lane_lines_img(MinvL, NUM_LANES_LEFT, LANE_WIDTH_M, VISIBLE_LENGTH_M, BEV_SCALE)
    lane_lines_R = get_lane_lines_img(MinvR, NUM_LANES_RIGHT, LANE_WIDTH_M, VISIBLE_LENGTH_M, BEV_SCALE)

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
    loop_stop_seconds = defaultdict(float)
    lane_history = defaultdict(list)
    counted_ids = set()
    traffic_counts = {
        "LEFT": {v: 0 for v in VEHICLE_CLASSES.values()},
        "RIGHT": {v: 0 for v in VEHICLE_CLASSES.values()},
    }

    best_evidence_scores = {}
    violation_records_map = {}

    frame_idx = 0
    dt = 1.0 / fps
    step_dt = dt * FRAME_SKIP

    print("Processing frames....")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if frame_idx % 30 == 0:
            pct = frame_idx / total * 100
            print(f" {frame_idx}/{total} frames ({pct:.0f}%)")
        if frame_idx % FRAME_SKIP != 0:
            continue

        # Gambar batas poligon jalan, garis lajur, virtual loop, dan garis hitung
        cv2.polylines(frame, [np.int32(SRC_ROAD_L)], True, (100, 180, 100), 1)
        cv2.polylines(frame, [np.int32(SRC_ROAD_R)], True, (100, 180, 100), 1)
        for p1, p2 in lane_lines_L + lane_lines_R:
            cv2.line(frame, p1, p2, (90, 90, 90), 1)
        cv2.polylines(frame, [loop_poly_L], True, (255, 200, 0), 2)
        cv2.polylines(frame, [loop_poly_R], True, (255, 200, 0), 2)
        cv2.line(frame, count_line_L[0], count_line_L[1], (255, 0, 255), 2)
        cv2.line(frame, count_line_R[0], count_line_R[1], (255, 0, 255), 2)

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
            draw_hud_dashboard(frame, traffic_counts, 0, len(violation_records_map))
            out.write(frame)
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().numpy()
        clss = results[0].boxes.cls.int().cpu().numpy()

        # Pass 1: Hitung posisi BEV, kecepatan, dan kelompokkan kendaraan per lajur untuk cek tailgating
        frame_vehicles = []
        lane_occupants = defaultdict(list)
        active_in_zone = 0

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
            bev_w_use = bev_wL if use_left else bev_wR
            bev_h_use = bev_hL if use_left else bev_hR
            scale_use = BEV_SCALE

            bx, by = to_bev(M_use, (cx, bottom_y))
            inside_zone = is_inside_bev(bx, by, bev_w_use, bev_h_use)
            if inside_zone:
                active_in_zone += 1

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

            max_lanes = NUM_LANES_LEFT if use_left else NUM_LANES_RIGHT
            lane_idx = int(max(0, min(max_lanes - 1, (bx / scale_use) // LANE_WIDTH_M)))
            lane_num = lane_idx + 1

            if inside_zone:
                lane_occupants[(use_left, lane_idx)].append((tid, by, kph or current_kph))

            frame_vehicles.append({
                "box": box,
                "tid": tid,
                "cls_name": cls_name,
                "use_left": use_left,
                "bx": bx,
                "by": by,
                "inside_zone": inside_zone,
                "kph": kph,
                "current_kph": current_kph,
                "lane_idx": lane_idx,
                "lane_num": lane_num,
            })

        # Identifikasi kendaraan yang melanggar jarak aman (Tailgating) per lajur
        tailgating_ids = set()
        for (is_left_side, _), occupants in lane_occupants.items():
            if len(occupants) < 2:
                continue
            # Urutkan dari kendaraan paling depan ke paling belakang sesuai arah arus
            occupants.sort(key=lambda item: item[1], reverse=is_left_side)
            for idx_occ in range(1, len(occupants)):
                lead_tid, lead_by, _ = occupants[idx_occ - 1]
                rear_tid, rear_by, rear_kph = occupants[idx_occ]
                gap_m = abs(lead_by - rear_by) / BEV_SCALE
                if rear_kph >= TAILGATE_MIN_SPEED_KPH:
                    headway_s = gap_m / (rear_kph / 3.6)
                    if gap_m < TAILGATE_MIN_GAP_M or headway_s < TAILGATE_MIN_HEADWAY_S:
                        tailgating_ids.add(rear_tid)

        # Pass 2: Evaluasi seluruh aturan pelanggaran & gambar anotasi
        for v in frame_vehicles:
            box = v["box"]
            tid = v["tid"]
            cls_name = v["cls_name"]
            use_left = v["use_left"]
            by = v["by"]
            inside_zone = v["inside_zone"]
            kph = v["kph"]
            current_kph = v["current_kph"]
            lane_idx = v["lane_idx"]
            lane_num = v["lane_num"]
            x1, y1, x2, y2 = box

            by_m = by / BEV_SCALE

            # Traffic Counting saat melintasi garis virtual
            if inside_zone and tid not in counted_ids and len(bev_history[tid]) >= 2:
                prev_by_m = bev_history[tid][-2][1] / BEV_SCALE
                crossed_left = use_left and prev_by_m < COUNTING_LINE_Y_M <= by_m
                crossed_right = (not use_left) and prev_by_m > COUNTING_LINE_Y_M >= by_m
                if crossed_left or crossed_right:
                    counted_ids.add(tid)
                    direction_key = "LEFT" if use_left else "RIGHT"
                    traffic_counts[direction_key][cls_name] += 1

            # 1. Deteksi Lawan Arah (Wrong-Way)
            is_wrong_way = False
            if inside_zone and len(bev_history[tid]) >= 5:
                _, by_start, _ = bev_history[tid][0]
                _, by_now, _ = bev_history[tid][-1]
                dy_bev = by_now - by_start
                if (use_left and dy_bev < -WRONG_WAY_MIN_DISP_PX) or (
                    not use_left and dy_bev > WRONG_WAY_MIN_DISP_PX
                ):
                    is_wrong_way = True

            # 2. Deteksi Pelanggaran Lajur Kendaraan Berat
            restricted_lanes = (
                RESTRICTED_HEAVY_LANES_L if use_left else RESTRICTED_HEAVY_LANES_R
            )
            is_lane_violation = (
                inside_zone
                and track_frames[tid] >= MIN_TRACK_FRAMES
                and cls_name in ("Bus", "Truck")
                and lane_idx in restricted_lanes
            )

            # 3. Deteksi Pelanggaran Virtual Loop & Putar Balik Lintas Jalur
            if inside_zone and tid not in track_start_side:
                track_start_side[tid] = use_left

            in_virtual_loop = (
                inside_zone
                and VIRTUAL_LOOP_Y_RANGE_M[0] <= by_m <= VIRTUAL_LOOP_Y_RANGE_M[1]
            )
            if in_virtual_loop and current_kph < 3.0:
                loop_stop_seconds[tid] += step_dt
            else:
                loop_stop_seconds[tid] = 0.0

            is_uturn_loop = (
                inside_zone
                and tid in track_start_side
                and track_frames[tid] >= MIN_TRACK_FRAMES
                and track_start_side[tid] != use_left
            )
            is_loop_violation = (
                loop_stop_seconds[tid] >= VIRTUAL_LOOP_MAX_STOP_SEC or is_uturn_loop
            )

            # 4. Deteksi Berkendara Zig-Zag (Weaving)
            if inside_zone and track_frames[tid] >= MIN_TRACK_FRAMES:
                if not lane_history[tid] or lane_history[tid][-1] != lane_num:
                    lane_history[tid].append(lane_num)
            is_weaving = len(set(lane_history[tid])) >= WEAVING_MIN_LANES

            # 5. Deteksi Tailgating
            is_tailgating = (
                inside_zone
                and track_frames[tid] >= MIN_TRACK_FRAMES
                and tid in tailgating_ids
            )

            show_speed = kph is not None and track_frames[tid] >= MIN_TRACK_FRAMES
            measured_kph = kph if kph is not None else current_kph
            active_violations = []

            if show_speed and kph > SPEED_YELLOW:
                active_violations.append("OVERSPEED")
            if is_wrong_way:
                active_violations.append("WRONG_WAY")
            if is_lane_violation:
                active_violations.append("LANE_VIOLATION")
            if is_loop_violation:
                active_violations.append("LOOP_VIOLATION")
            if is_tailgating:
                active_violations.append("TAILGATING")
            if is_weaving:
                active_violations.append("ZIGZAG_WEAVING")

            for v_type in active_violations:
                save_evidence(
                    reader,
                    best_evidence_scores,
                    violation_records_map,
                    frame,
                    frame_idx,
                    tid,
                    cls_name,
                    v_type,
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
                label = f"#{tid} {cls_name} ({kph:.0f} km/h) L{lane_num}"
            else:
                label = f"#{tid} {cls_name} L{lane_num}"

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

        draw_hud_dashboard(
            frame, traffic_counts, active_in_zone, len(violation_records_map)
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

    all_avg_speeds = []
    with open(LOG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["track_id", "class", "frames_tracked", "avg_kph", "max_kph"])
        for tid in sorted(track_frames):
            if track_kph_cnt[tid] == 0:
                continue
            avg_kph = track_kph_sum[tid] / track_kph_cnt[tid]
            all_avg_speeds.append(avg_kph)
            writer.writerow([
                tid,
                track_class.get(tid, "Unknown"),
                track_frames[tid],
                round(avg_kph, 1),
                round(track_max_kph[tid], 1),
            ])
    print(f"Speed log saved -> {LOG_CSV}")

    sorted_violations = sorted(violation_records_map.values(), key=lambda r: r[1])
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
        writer.writerows(sorted_violations)
    print(f"Violation log saved -> {VIOLATION_CSV} ({len(sorted_violations)} violations)")

    violation_breakdown = defaultdict(int)
    for row in sorted_violations:
        violation_breakdown[row[4]] += 1

    summary_data = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "video_source": VIDEO_IN,
        "traffic_counts": traffic_counts,
        "total_counted_vehicles": sum(traffic_counts["LEFT"].values())
        + sum(traffic_counts["RIGHT"].values()),
        "overall_avg_speed_kph": round(float(np.mean(all_avg_speeds)), 1)
        if all_avg_speeds
        else 0.0,
        "total_violations": len(sorted_violations),
        "violations_by_type": dict(violation_breakdown),
    }
    with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)
    print(f"Traffic summary saved -> {SUMMARY_JSON}")


if __name__ == "__main__":
    main()
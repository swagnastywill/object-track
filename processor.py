import cv2
import numpy as np
import os
import uuid
import math


def process_video(input_path, output_dir, settings):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Could not open video")

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_name = f"{uuid.uuid4().hex}.mp4"
    out_path = os.path.join(output_dir, out_name)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    show_flow = settings.get("optical_flow", True)
    show_edges = settings.get("edge_detection", True)
    show_tracks = settings.get("point_tracking", True)
    show_grid = settings.get("motion_grid", True)
    show_contours = settings.get("contour_detection", True)
    dark_mode = settings.get("dark_mode", True)
    overlay_opacity = settings.get("overlay_opacity", 0.35)

    # colors — cyan/green/magenta/white palette
    CYAN = (255, 255, 0)
    GREEN = (0, 255, 0)
    MAGENTA = (255, 0, 255)
    WHITE = (255, 255, 255)
    YELLOW = (0, 255, 255)
    RED = (0, 80, 255)

    # point tracking state
    track_params = dict(maxCorners=200, qualityLevel=0.05, minDistance=15, blockSize=7)
    lk_params = dict(winSize=(21, 21), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    tracks = []
    track_colors = []
    refresh_interval = int(fps * 2) if fps > 0 else 60

    ret, prev_frame = cap.read()
    if not ret:
        raise ValueError("Could not read first frame")

    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    if show_tracks:
        pts = cv2.goodFeaturesToTrack(prev_gray, **track_params)
        if pts is not None:
            tracks = [[(p[0][0], p[0][1])] for p in pts]
            track_colors = [_random_color() for _ in pts]

    frame_idx = 0
    _draw_frame(out, prev_frame, None, prev_gray, tracks, track_colors, [],
                show_flow, show_edges, show_tracks, show_grid, show_contours,
                dark_mode, overlay_opacity, w, h, frame_idx, total_frames, fps)
    frame_idx += 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # optical flow
        flow = None
        if show_flow or show_grid:
            flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                                 0.5, 3, 15, 3, 5, 1.2, 0)

        # point tracking
        if show_tracks and len(tracks) > 0:
            old_pts = np.array([t[-1] for t in tracks], dtype=np.float32).reshape(-1, 1, 2)
            new_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, gray, old_pts, None, **lk_params)
            new_tracks = []
            new_colors = []
            if new_pts is not None:
                for i, (new, st) in enumerate(zip(new_pts, status)):
                    if st[0] == 1:
                        x, y = new.ravel()
                        if 0 <= x < w and 0 <= y < h:
                            trail = tracks[i].copy()
                            trail.append((float(x), float(y)))
                            if len(trail) > 40:
                                trail = trail[-40:]
                            new_tracks.append(trail)
                            new_colors.append(track_colors[i])
            tracks = new_tracks
            track_colors = new_colors

            if frame_idx % refresh_interval == 0:
                pts = cv2.goodFeaturesToTrack(gray, **track_params)
                if pts is not None:
                    existing = set()
                    for t in tracks:
                        ex, ey = t[-1]
                        existing.add((int(ex) // 10, int(ey) // 10))
                    for p in pts:
                        px, py = p[0]
                        key = (int(px) // 10, int(py) // 10)
                        if key not in existing:
                            tracks.append([(float(px), float(py))])
                            track_colors.append(_random_color())

        # contours
        contours = []
        if show_contours:
            diff = cv2.absdiff(prev_gray, gray)
            _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            thresh = cv2.dilate(thresh, None, iterations=2)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contours = [c for c in contours if cv2.contourArea(c) > 500]

        _draw_frame(out, frame, flow, gray, tracks, track_colors, contours,
                    show_flow, show_edges, show_tracks, show_grid, show_contours,
                    dark_mode, overlay_opacity, w, h, frame_idx, total_frames, fps)

        prev_gray = gray
        frame_idx += 1

    cap.release()
    out.release()

    # re-encode with ffmpeg for browser compatibility
    final_path = out_path.replace(".mp4", "_web.mp4")
    os.system(f'ffmpeg -y -i "{out_path}" -c:v libx264 -preset fast -crf 20 -pix_fmt yuv420p -movflags +faststart "{final_path}" 2>/dev/null')
    if os.path.exists(final_path):
        os.remove(out_path)
        return os.path.basename(final_path)
    return out_name


def _random_color():
    palette = [
        (255, 255, 0),    # cyan
        (0, 255, 0),      # green
        (255, 0, 255),    # magenta
        (0, 255, 255),    # yellow
        (255, 200, 0),    # light blue
        (200, 255, 200),  # light green
    ]
    return palette[np.random.randint(0, len(palette))]


def _draw_frame(out, frame, flow, gray, tracks, track_colors, contours,
                show_flow, show_edges, show_tracks, show_grid, show_contours,
                dark_mode, overlay_opacity, w, h, frame_idx, total_frames, fps):
    if dark_mode:
        base = (frame * overlay_opacity).astype(np.uint8)
    else:
        base = frame.copy()

    overlay = base.copy()

    CYAN = (255, 255, 0)
    GREEN = (0, 255, 0)
    MAGENTA = (255, 0, 255)
    WHITE = (200, 200, 200)

    # edge detection
    if show_edges:
        edges = cv2.Canny(gray, 50, 150)
        edge_colored = np.zeros_like(frame)
        edge_colored[edges > 0] = (180, 120, 0) if dark_mode else (100, 60, 0)
        overlay = cv2.add(overlay, edge_colored)

    # optical flow as colored streaks
    if show_flow and flow is not None:
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        step = 12
        for y in range(0, h, step):
            for x in range(0, w, step):
                fx, fy = flow[y, x]
                m = mag[y, x]
                if m > 1.5:
                    intensity = min(255, int(m * 15))
                    color = (intensity, int(intensity * 0.8), 0)
                    end_x = int(x + fx * 2)
                    end_y = int(y + fy * 2)
                    cv2.line(overlay, (x, y), (end_x, end_y), color, 1, cv2.LINE_AA)

    # motion grid
    if show_grid and flow is not None:
        grid_step = 40
        for y in range(grid_step, h, grid_step):
            for x in range(grid_step, w, grid_step):
                region = flow[max(0,y-10):y+10, max(0,x-10):x+10]
                fx = np.mean(region[..., 0])
                fy = np.mean(region[..., 1])
                m = math.sqrt(fx*fx + fy*fy)
                if m > 0.8:
                    scale = min(m * 3, 30)
                    end_x = int(x + fx / m * scale)
                    end_y = int(y + fy / m * scale)
                    intensity = min(255, int(m * 30))
                    cv2.arrowedLine(overlay, (x, y), (end_x, end_y),
                                    (0, intensity, 0), 1, cv2.LINE_AA, tipLength=0.3)
                    cv2.circle(overlay, (x, y), 2, (0, 80, 0), -1)
                else:
                    cv2.circle(overlay, (x, y), 1, (0, 40, 0), -1)

    # point tracks
    if show_tracks:
        for trail, color in zip(tracks, track_colors):
            if len(trail) > 1:
                for i in range(1, len(trail)):
                    alpha = i / len(trail)
                    c = tuple(int(v * alpha) for v in color)
                    thickness = 1 if alpha < 0.5 else 2
                    pt1 = (int(trail[i-1][0]), int(trail[i-1][1]))
                    pt2 = (int(trail[i][0]), int(trail[i][1]))
                    cv2.line(overlay, pt1, pt2, c, thickness, cv2.LINE_AA)
            if trail:
                cx, cy = int(trail[-1][0]), int(trail[-1][1])
                cv2.circle(overlay, (cx, cy), 3, color, -1, cv2.LINE_AA)
                cv2.circle(overlay, (cx, cy), 6, color, 1, cv2.LINE_AA)

    # contour outlines
    if show_contours and contours:
        for c in contours:
            cv2.drawContours(overlay, [c], -1, MAGENTA, 1, cv2.LINE_AA)
            x, y, cw, ch = cv2.boundingRect(c)
            cv2.rectangle(overlay, (x, y), (x+cw, y+ch), MAGENTA, 1, cv2.LINE_AA)
            area = cv2.contourArea(c)
            label = f"{area:.0f}px"
            cv2.putText(overlay, label, (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, MAGENTA, 1, cv2.LINE_AA)

    # scanlines
    if dark_mode:
        for y in range(0, h, 3):
            overlay[y, :] = (overlay[y, :] * 0.85).astype(np.uint8)

    # HUD elements
    _draw_hud(overlay, w, h, frame_idx, total_frames, fps)

    out.write(overlay)


def _draw_hud(frame, w, h, frame_idx, total_frames, fps):
    CYAN = (255, 255, 0)
    GREEN = (0, 200, 0)
    WHITE = (180, 180, 180)

    # frame counter
    ts = frame_idx / fps if fps > 0 else 0
    minutes = int(ts // 60)
    seconds = ts % 60
    time_str = f"{minutes:02d}:{seconds:05.2f}"
    cv2.putText(frame, f"FRM {frame_idx:06d}", (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, GREEN, 1, cv2.LINE_AA)
    cv2.putText(frame, time_str, (15, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, CYAN, 1, cv2.LINE_AA)

    # progress bar
    if total_frames > 0:
        bar_w = 120
        bar_h = 4
        bx, by = 15, 55
        progress = frame_idx / total_frames
        cv2.rectangle(frame, (bx, by), (bx + bar_w, by + bar_h), (40, 40, 40), -1)
        cv2.rectangle(frame, (bx, by), (bx + int(bar_w * progress), by + bar_h), CYAN, -1)

    # crosshairs at center
    cx, cy = w // 2, h // 2
    size = 15
    cv2.line(frame, (cx - size, cy), (cx + size, cy), (60, 60, 60), 1, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - size), (cx, cy + size), (60, 60, 60), 1, cv2.LINE_AA)

    # corner brackets
    blen = 20
    bt = 1
    bc = (80, 80, 80)
    cv2.line(frame, (5, 5), (5 + blen, 5), bc, bt)
    cv2.line(frame, (5, 5), (5, 5 + blen), bc, bt)
    cv2.line(frame, (w - 5, 5), (w - 5 - blen, 5), bc, bt)
    cv2.line(frame, (w - 5, 5), (w - 5, 5 + blen), bc, bt)
    cv2.line(frame, (5, h - 5), (5 + blen, h - 5), bc, bt)
    cv2.line(frame, (5, h - 5), (5, h - 5 - blen), bc, bt)
    cv2.line(frame, (w - 5, h - 5), (w - 5 - blen, h - 5), bc, bt)
    cv2.line(frame, (w - 5, h - 5), (w - 5, h - 5 - blen), bc, bt)

    # label
    cv2.putText(frame, "OBJECT-TRACK v1.0", (w - 180, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 60, 60), 1, cv2.LINE_AA)

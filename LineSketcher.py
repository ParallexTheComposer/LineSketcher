import ctypes
from ctypes import wintypes
from dataclasses import dataclass, field
import json
import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import pygame


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(BASE_DIR, "show_config.json")


@dataclass
class ShowConfig:
    camera_index: int = 0
    speed: float = 6.0
    trail_fade_rate: float = 0.25
    region_fade_rate: float = 0.25

    def to_dict(self) -> dict:
        return {
            "camera_index": int(self.camera_index),
            "speed": float(self.speed),
            "trail_fade_rate": float(self.trail_fade_rate),
            "region_fade_rate": float(self.region_fade_rate),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ShowConfig":
        return cls(
            camera_index=max(0, int(data.get("camera_index", 0))),
            speed=max(1.0, min(30.0, float(data.get("speed", 6.0)))),
            trail_fade_rate=max(0.0, min(5.0, float(data.get("trail_fade_rate", 0.25)))),
            region_fade_rate=max(0.0, min(5.0, float(data.get("region_fade_rate", 0.25)))),
        )

    def save_to_file(self, path: str = DEFAULT_CONFIG_PATH) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load_from_file(cls, path: str = DEFAULT_CONFIG_PATH) -> "ShowConfig":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


@dataclass
class EnclosedShape:
    interior: np.ndarray      # uint8 mask (H, W), 255 inside shape
    perimeter: np.ndarray     # uint8 mask (H, W), 255 along bounding line
    peak_alpha: int           # initial line alpha when shape closed
    visibility: float = 1.0   # 1.0 = full video, 0.0 = completely faded out


@dataclass
class SliderControl:
    key: str
    label: str
    min_val: float
    max_val: float
    value: float
    step: float = 0.01
    track_rect: pygame.Rect = field(default_factory=lambda: pygame.Rect(0, 0, 1, 1))

    def set_from_mouse_x(self, mx: int) -> float:
        if self.track_rect.width <= 1:
            return self.value
        ratio = (mx - self.track_rect.left) / float(self.track_rect.width)
        ratio = max(0.0, min(1.0, ratio))
        raw = self.min_val + ratio * (self.max_val - self.min_val)
        if self.step > 0:
            raw = round(raw / self.step) * self.step
        clamped = max(self.min_val, min(self.max_val, raw))
        self.value = round(clamped, 4)
        return self.value

    def knob_x(self) -> int:
        span = self.max_val - self.min_val
        if span <= 0 or self.track_rect.width <= 1:
            return self.track_rect.left
        ratio = (self.value - self.min_val) / span
        ratio = max(0.0, min(1.0, ratio))
        return int(round(self.track_rect.left + ratio * self.track_rect.width))


@dataclass
class ScreenRectifier:
    """Holds per-screen perspective rectification quad and cached warp matrix."""
    src_quad: np.ndarray | None = None
    cached_matrix: np.ndarray | None = None
    cached_size: tuple[int, int, int, int] | None = None

    def get_matrix(self, src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
        size_key = (src_w, src_h, dst_w, dst_h)
        if self.cached_matrix is not None and self.cached_size == size_key:
            return self.cached_matrix

        if self.src_quad is not None and self.src_quad.shape == (4, 2):
            src_pts = self.src_quad.astype(np.float32)
        else:
            src_pts = np.float32([
                [0.0, 0.0],
                [float(src_w - 1), 0.0],
                [float(src_w - 1), float(src_h - 1)],
                [0.0, float(src_h - 1)],
            ])

        dst_pts = np.float32([
            [0.0, 0.0],
            [float(max(1, dst_w - 1)), 0.0],
            [float(max(1, dst_w - 1)), float(max(1, dst_h - 1))],
            [0.0, float(max(1, dst_h - 1))],
        ])

        self.cached_matrix = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self.cached_size = size_key
        return self.cached_matrix

    def rectify_and_fill(self, cam_rgb: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
        """Rectify camera perspective and fill (dst_w, dst_h) completely."""
        if dst_w <= 0 or dst_h <= 0:
            return np.zeros((max(1, dst_h), max(1, dst_w), 3), dtype=np.uint8)
        if cam_rgb is None or cam_rgb.size == 0:
            return np.zeros((dst_h, dst_w, 3), dtype=np.uint8)

        src_h, src_w = cam_rgb.shape[:2]
        matrix = self.get_matrix(src_w, src_h, dst_w, dst_h)
        return cv2.warpPerspective(
            cam_rgb,
            matrix,
            (dst_w, dst_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )


def open_pre_launch_config_dialog(initial_cfg: ShowConfig) -> tuple[ShowConfig | None, bool]:
    """Pre-launch dialog for camera index and line/blur parameters."""
    root = tk.Tk()
    root.title("Pre-Launch Setup")
    root.geometry("560x360")
    root.resizable(False, False)

    result: tuple[ShowConfig | None, bool] = (None, False)

    cam_var = tk.StringVar(value=str(initial_cfg.camera_index))
    speed_var = tk.DoubleVar(value=initial_cfg.speed)
    line_blur_var = tk.DoubleVar(value=initial_cfg.trail_fade_rate)
    video_blur_var = tk.DoubleVar(value=initial_cfg.region_fade_rate)
    status_var = tk.StringVar(value="Ready to start show (F1 toggles camera video)")

    def collect_config() -> ShowConfig:
        try:
            cam_i = max(0, int(cam_var.get().strip()))
        except ValueError:
            cam_i = 0
        return ShowConfig(
            camera_index=cam_i,
            speed=max(1.0, min(30.0, float(speed_var.get()))),
            trail_fade_rate=max(0.0, min(5.0, float(line_blur_var.get()))),
            region_fade_rate=max(0.0, min(5.0, float(video_blur_var.get()))),
        )

    def apply_config_to_fields(cfg: ShowConfig) -> None:
        cam_var.set(str(cfg.camera_index))
        speed_var.set(cfg.speed)
        line_blur_var.set(cfg.trail_fade_rate)
        video_blur_var.set(cfg.region_fade_rate)

    def save_config_dialog() -> None:
        cfg = collect_config()
        target = filedialog.asksaveasfilename(
            parent=root,
            title="Save Show Configuration",
            initialdir=BASE_DIR,
            initialfile="show_config.json",
            defaultextension=".json",
            filetypes=[("JSON Config", "*.json"), ("All Files", "*.*")],
        )
        if target:
            try:
                cfg.save_to_file(target)
                status_var.set(f"Saved config -> {os.path.basename(target)}")
                messagebox.showinfo("Saved", f"Configuration saved to:\n{target}", parent=root)
            except Exception as exc:
                messagebox.showerror("Save Error", str(exc), parent=root)

    def load_config_dialog() -> None:
        source = filedialog.askopenfilename(
            parent=root,
            title="Load Show Configuration",
            initialdir=BASE_DIR,
            filetypes=[("JSON Config", "*.json"), ("All Files", "*.*")],
        )
        if source:
            try:
                loaded = ShowConfig.load_from_file(source)
                apply_config_to_fields(loaded)
                status_var.set(f"Loaded config <- {os.path.basename(source)}")
            except Exception as exc:
                messagebox.showerror("Load Error", str(exc), parent=root)

    def start_show() -> None:
        nonlocal result
        result = (collect_config(), True)
        root.destroy()

    def cancel_launch() -> None:
        nonlocal result
        result = (None, False)
        root.destroy()

    pad = {"padx": 12, "pady": 6}

    cam_frame = ttk.LabelFrame(root, text="Camera")
    cam_frame.pack(fill="x", **pad)
    ttk.Label(cam_frame, text="Camera Index:").grid(row=0, column=0, sticky="w", padx=8, pady=6)
    ttk.Entry(cam_frame, textvariable=cam_var, width=10).grid(row=0, column=1, sticky="w", pady=6)

    motion_frame = ttk.LabelFrame(root, text="Line & Blur Parameters (F1 Video, F12 Sliders)")
    motion_frame.pack(fill="x", **pad)

    def add_scale_row(row_idx: int, title: str, var: tk.DoubleVar, lo: float, hi: float) -> None:
        ttk.Label(motion_frame, text=title, width=18).grid(row=row_idx, column=0, sticky="w", padx=8, pady=5)
        scale = ttk.Scale(motion_frame, from_=lo, to=hi, variable=var, orient="horizontal", length=280)
        scale.grid(row=row_idx, column=1, columnspan=2, sticky="ew", padx=6, pady=5)
        val_lbl = ttk.Label(motion_frame, text=f"{var.get():.2f}", width=8)
        val_lbl.grid(row=row_idx, column=3, sticky="e", padx=8, pady=5)
        var.trace_add("write", lambda *_a, v=var, lbl=val_lbl: lbl.config(text=f"{v.get():.2f}"))

    add_scale_row(0, "Line Speed:", speed_var, 1.0, 30.0)
    add_scale_row(1, "Line Blur Rate:", line_blur_var, 0.0, 5.0)
    add_scale_row(2, "Video Blur Rate:", video_blur_var, 0.0, 5.0)

    ttk.Label(root, textvariable=status_var, relief="sunken", anchor="w").pack(
        fill="x", padx=12, pady=(4, 2)
    )

    action_frame = ttk.Frame(root)
    action_frame.pack(fill="x", padx=12, pady=10)

    ttk.Button(action_frame, text="Save Config...", command=save_config_dialog).pack(side="left", padx=4)
    ttk.Button(action_frame, text="Load Config...", command=load_config_dialog).pack(side="left", padx=4)

    ttk.Button(action_frame, text="Start Show", command=start_show).pack(side="right", padx=4)
    ttk.Button(action_frame, text="Cancel", command=cancel_launch).pack(side="right", padx=4)

    root.protocol("WM_DELETE_WINDOW", cancel_launch)
    root.mainloop()
    return result


def enable_windows_dpi_awareness() -> None:
    """Ensure Windows reports physical pixel dimensions across multi-DPI displays."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        return
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


def get_windows_virtual_desktop() -> tuple[int, int, int, int, list[pygame.Rect]]:
    """
    Query Windows for the full virtual desktop bounds (left, top, width, height)
    and all connected display rectangles shifted into canvas coordinates (0..W, 0..H).
    """
    if sys.platform != "win32":
        pygame.display.init()
        sizes = pygame.display.get_desktop_sizes() or [(1280, 720)]
        rects = []
        cursor_x = 0
        for w, h in sizes:
            rects.append(pygame.Rect(cursor_x, 0, w, h))
            cursor_x += w
        total_w = max(r.right for r in rects)
        total_h = max(r.bottom for r in rects)
        return 0, 0, total_w, total_h, rects

    user32 = ctypes.windll.user32
    sm_xvirtualscreen = 76
    sm_yvirtualscreen = 77
    sm_cxvirtualscreen = 78
    sm_cyvirtualscreen = 79

    virt_left = int(user32.GetSystemMetrics(sm_xvirtualscreen))
    virt_top = int(user32.GetSystemMetrics(sm_yvirtualscreen))
    virt_w = int(user32.GetSystemMetrics(sm_cxvirtualscreen))
    virt_h = int(user32.GetSystemMetrics(sm_cyvirtualscreen))

    raw_rects: list[tuple[int, int, int, int]] = []
    monitor_enum_proc = ctypes.WINFUNCTYPE(
        ctypes.c_int,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    def _enum_callback(hmonitor, hdc, lprc, lparam):
        r = lprc.contents
        raw_rects.append((int(r.left), int(r.top), int(r.right), int(r.bottom)))
        return 1

    user32.EnumDisplayMonitors(0, 0, monitor_enum_proc(_enum_callback), 0)

    if virt_w <= 0 or virt_h <= 0:
        if raw_rects:
            virt_left = min(r[0] for r in raw_rects)
            virt_top = min(r[1] for r in raw_rects)
            virt_right = max(r[2] for r in raw_rects)
            virt_bottom = max(r[3] for r in raw_rects)
            virt_w = max(1, virt_right - virt_left)
            virt_h = max(1, virt_bottom - virt_top)
        else:
            virt_left, virt_top, virt_w, virt_h = 0, 0, 1280, 720

    shifted_rects: list[pygame.Rect] = []
    for l, t, r, b in raw_rects:
        sx = l - virt_left
        sy = t - virt_top
        sw = max(1, r - l)
        sh = max(1, b - t)
        shifted_rects.append(pygame.Rect(sx, sy, sw, sh))

    if not shifted_rects:
        shifted_rects.append(pygame.Rect(0, 0, virt_w, virt_h))

    return virt_left, virt_top, virt_w, virt_h, shifted_rects


def position_window_on_virtual_desktop(
    virt_left: int, virt_top: int, width: int, height: int
) -> None:
    """Position the Pygame borderless window over the full Windows virtual desktop."""
    if sys.platform != "win32":
        return
    try:
        hwnd = pygame.display.get_wm_info().get("window")
        if hwnd:
            hwnd_top = 0
            swp_noactivate = 0x0010
            swp_showwindow = 0x0040
            ctypes.windll.user32.SetWindowPos(
                hwnd,
                hwnd_top,
                virt_left,
                virt_top,
                width,
                height,
                swp_noactivate | swp_showwindow,
            )
    except Exception:
        pass


def build_per_screen_rectified_fill(
    cam_rgb: np.ndarray,
    canvas_w: int,
    canvas_h: int,
    monitor_rects: list[pygame.Rect],
    rectifiers: list[ScreenRectifier],
) -> np.ndarray:
    """Rectify and fill each screen independently inside its monitor rectangle."""
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    for idx, rect in enumerate(monitor_rects):
        rectifier = rectifiers[idx]
        filled_tile = rectifier.rectify_and_fill(cam_rgb, rect.width, rect.height)

        x1 = max(0, rect.left)
        y1 = max(0, rect.top)
        x2 = min(canvas_w, rect.right)
        y2 = min(canvas_h, rect.bottom)
        if x2 <= x1 or y2 <= y1:
            continue

        tx1 = x1 - rect.left
        ty1 = y1 - rect.top
        tx2 = tx1 + (x2 - x1)
        ty2 = ty1 + (y2 - y1)
        canvas[y1:y2, x1:x2] = filled_tile[ty1:ty2, tx1:tx2]

    return canvas


def prune_faded_trail_pixels(trail_surface: pygame.Surface, min_alpha: int = 4) -> None:
    """Snap near-zero alpha to 0 and clear RGB on transparent pixels to avoid dark fringes."""
    alpha_px = pygame.surfarray.pixels_alpha(trail_surface)
    rgb_px = pygame.surfarray.pixels3d(trail_surface)

    faint_mask = alpha_px <= min_alpha
    if np.any(faint_mask):
        alpha_px[faint_mask] = 0

    zero_mask = alpha_px == 0
    if np.any(zero_mask):
        rgb_px[zero_mask] = 0

    del alpha_px
    del rgb_px


def draw_slider_panel(
    surface: pygame.Surface,
    panel_rect: pygame.Rect,
    sliders: list[SliderControl],
    font: pygame.font.Font,
    small_font: pygame.font.Font,
    camera_video_enabled: bool,
) -> None:
    """Draw the live parameter slider overlay on the Pygame display."""
    panel_bg = pygame.Surface((panel_rect.width, panel_rect.height), pygame.SRCALPHA)
    panel_bg.fill((18, 22, 30, 230))
    surface.blit(panel_bg, panel_rect.topleft)
    pygame.draw.rect(surface, (80, 140, 220), panel_rect, width=2, border_radius=8)

    title_surf = font.render("Live Parameters (F12 to Hide)", True, (240, 246, 255))
    surface.blit(title_surf, (panel_rect.left + 18, panel_rect.top + 14))

    cam_state_txt = "ON" if camera_video_enabled else "OFF"
    cam_surf = small_font.render(f"Camera Video (F1): {cam_state_txt}", True, (125, 211, 252))
    surface.blit(cam_surf, (panel_rect.left + 18, panel_rect.top + 38))

    for slider in sliders:
        label_y = slider.track_rect.top - 22
        val_text = f"{slider.value:.2f}" if slider.step < 1 else f"{int(round(slider.value))}"
        label_surf = small_font.render(f"{slider.label}: {val_text}", True, (210, 220, 235))
        surface.blit(label_surf, (slider.track_rect.left, label_y))

        pygame.draw.rect(surface, (55, 65, 82), slider.track_rect, border_radius=4)

        kx = slider.knob_x()
        active_w = max(0, kx - slider.track_rect.left)
        if active_w > 0:
            active_rect = pygame.Rect(
                slider.track_rect.left,
                slider.track_rect.top,
                active_w,
                slider.track_rect.height,
            )
            pygame.draw.rect(surface, (56, 189, 248), active_rect, border_radius=4)

        knob_center = (kx, slider.track_rect.centery)
        pygame.draw.circle(surface, (255, 255, 255), knob_center, 9)
        pygame.draw.circle(surface, (14, 116, 144), knob_center, 9, width=2)


def run_app(cfg: ShowConfig):
    enable_windows_dpi_awareness()
    pygame.init()
    pygame.font.init()

    camera = cv2.VideoCapture(cfg.camera_index)
    if not camera.isOpened():
        print(f"Could not open camera {cfg.camera_index}.")
        pygame.quit()
        return

    virt_left, virt_top, width, height, monitor_rects = get_windows_virtual_desktop()
    rectifiers = [ScreenRectifier() for _ in monitor_rects]

    screen = pygame.display.set_mode((width, height), pygame.NOFRAME)
    position_window_on_virtual_desktop(virt_left, virt_top, width, height)
    pygame.display.set_caption(
        f"Windows Multi-Display Line Fill ({len(monitor_rects)} displays)"
    )

    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Segoe UI", 18, bold=True)
    small_font = pygame.font.SysFont("Consolas", 15)

    trail_surface = pygame.Surface((width, height), pygame.SRCALPHA)
    line_mask = np.zeros((height, width), dtype=np.uint8)
    region_mask = np.zeros((height, width), dtype=np.uint8)

    line_color = (255, 0, 0, 255)
    line_width = 4

    active_shapes: list[EnclosedShape] = []
    k_size = max(3, line_width + 2)
    perimeter_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))

    start_rect = monitor_rects[0]
    x = float(start_rect.left + 20)
    y = float(max(start_rect.top, start_rect.bottom - 20))
    angle = -45.0

    speed = cfg.speed
    trail_fade_rate = cfg.trail_fade_rate
    region_fade_rate = cfg.region_fade_rate
    fade_drop_tolerance = 5
    trail_fade_accum = 0.0

    panel_w = 360
    panel_h = 250
    panel_x = max(20, min(width - panel_w - 20, start_rect.left + 30))
    panel_y = max(20, min(height - panel_h - 20, start_rect.top + 30))
    panel_rect = pygame.Rect(panel_x, panel_y, panel_w, panel_h)

    sliders = [
        SliderControl(
            key="speed",
            label="Line Speed",
            min_val=1.0,
            max_val=30.0,
            value=speed,
            step=0.5,
            track_rect=pygame.Rect(panel_x + 20, panel_y + 84, panel_w - 40, 8),
        ),
        SliderControl(
            key="trail_fade_rate",
            label="Line Blur Rate",
            min_val=0.0,
            max_val=5.0,
            value=trail_fade_rate,
            step=0.05,
            track_rect=pygame.Rect(panel_x + 20, panel_y + 144, panel_w - 40, 8),
        ),
        SliderControl(
            key="region_fade_rate",
            label="Video Blur Rate",
            min_val=0.0,
            max_val=5.0,
            value=region_fade_rate,
            step=0.05,
            track_rect=pygame.Rect(panel_x + 20, panel_y + 204, panel_w - 40, 8),
        ),
    ]

    show_camera_video = True
    show_sliders = False
    active_slider: SliderControl | None = None

    def sync_parameters_from_sliders() -> None:
        nonlocal speed, trail_fade_rate, region_fade_rate
        for s in sliders:
            if s.key == "speed":
                speed = s.value
            elif s.key == "trail_fade_rate":
                trail_fade_rate = s.value
            elif s.key == "region_fade_rate":
                region_fade_rate = s.value

    def find_hit_slider(pos: tuple[int, int]) -> SliderControl | None:
        px, py = pos
        for s in sliders:
            hit_box = s.track_rect.inflate(16, 26)
            if hit_box.collidepoint(px, py):
                return s
        return None

    def get_line_strength(alpha_grid: np.ndarray, perim_mask: np.ndarray) -> int:
        vals = alpha_grid[perim_mask > 0]
        visible_vals = vals[vals > 0]
        if visible_vals.size == 0:
            return 0
        return int(np.percentile(visible_vals, 75))

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_F1:
                    show_camera_video = not show_camera_video
                elif event.key == pygame.K_F12:
                    show_sliders = not show_sliders
                    if not show_sliders:
                        active_slider = None
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if show_sliders:
                    hit = find_hit_slider(event.pos)
                    if hit is not None:
                        active_slider = hit
                        active_slider.set_from_mouse_x(event.pos[0])
                        sync_parameters_from_sliders()
            elif event.type == pygame.MOUSEMOTION and show_sliders and active_slider is not None:
                active_slider.set_from_mouse_x(event.pos[0])
                sync_parameters_from_sliders()
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                active_slider = None

        camera_surface: pygame.Surface | None = None
        if show_camera_video:
            success, frame = camera.read()
            if not success:
                clock.tick(60)
                continue
            cam_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            wall_rgb = build_per_screen_rectified_fill(
                cam_rgb, width, height, monitor_rects, rectifiers
            )
            wall_rgb = np.ascontiguousarray(wall_rgb)
            camera_surface = pygame.surfarray.make_surface(
                wall_rgb.swapaxes(0, 1)
            ).convert_alpha()

        previous_x, previous_y = x, y
        direction = pygame.math.Vector2(1, 0).rotate(angle)
        x += direction.x * speed
        y += direction.y * speed

        if x < 0.0:
            x = 0.0
            angle = 180.0 - angle
        elif x > float(width - 1):
            x = float(width - 1)
            angle = 180.0 - angle

        if y < 0.0:
            y = 0.0
            angle = -angle
        elif y > float(height - 1):
            y = float(height - 1)
            angle = -angle

        if trail_fade_rate > 0:
            trail_fade_accum += trail_fade_rate
            trail_step = int(trail_fade_accum)
            if trail_step > 0:
                trail_fade_accum -= trail_step
                trail_surface.fill(
                    (0, 0, 0, trail_step),
                    special_flags=pygame.BLEND_RGBA_SUB,
                )
                prune_faded_trail_pixels(trail_surface, min_alpha=4)
                line_mask = np.clip(
                    line_mask.astype(np.int16) - trail_step, 0, 255
                ).astype(np.uint8)

        pygame.draw.line(
            trail_surface,
            line_color,
            (previous_x, previous_y),
            (x, y),
            width=line_width,
        )
        cv2.line(
            line_mask,
            (int(previous_x), int(previous_y)),
            (int(x), int(y)),
            255,
            thickness=line_width,
        )

        trail_alpha = pygame.surfarray.array_alpha(trail_surface).T
        line_mask[trail_alpha == 0] = 0

        contours, hierarchy = cv2.findContours(
            line_mask,
            cv2.RETR_CCOMP,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        if hierarchy is not None:
            combined_new_interior = np.zeros((height, width), dtype=np.uint8)

            for i, contour in enumerate(contours):
                parent = hierarchy[0][i][3]
                if parent != -1 and cv2.contourArea(contour) > 10:
                    interior = np.zeros((height, width), dtype=np.uint8)
                    cv2.drawContours(interior, contours, i, 255, thickness=cv2.FILLED)

                    dilated = cv2.dilate(interior, perimeter_kernel, iterations=1)
                    eroded = cv2.erode(interior, perimeter_kernel, iterations=1)
                    perimeter = cv2.subtract(dilated, eroded)

                    strength = get_line_strength(trail_alpha, perimeter)
                    if strength == 0:
                        continue

                    active_shapes.append(
                        EnclosedShape(
                            interior=interior,
                            perimeter=perimeter,
                            peak_alpha=strength,
                            visibility=1.0,
                        )
                    )
                    combined_new_interior = np.maximum(combined_new_interior, interior)

            if np.any(combined_new_interior > 0):
                line_mask[combined_new_interior > 0] = 0

        region_decay_per_frame = region_fade_rate / 255.0
        region_mask.fill(0)
        remaining_shapes: list[EnclosedShape] = []

        for shape in active_shapes:
            current_strength = get_line_strength(trail_alpha, shape.perimeter)

            if current_strength < (shape.peak_alpha - fade_drop_tolerance):
                if region_decay_per_frame > 0:
                    shape.visibility = max(0.0, shape.visibility - region_decay_per_frame)
                else:
                    shape.visibility = 0.0

            if shape.visibility > 0.0:
                alpha_val = int(round(255 * shape.visibility))
                shape_contribution = np.where(shape.interior > 0, alpha_val, 0).astype(np.uint8)
                region_mask = np.maximum(region_mask, shape_contribution)
                remaining_shapes.append(shape)

        active_shapes = remaining_shapes

        screen.fill((0, 0, 0))
        if show_camera_video and camera_surface is not None:
            masked_video = camera_surface.copy()
            alpha_view = pygame.surfarray.pixels_alpha(masked_video)
            alpha_view[:] = region_mask.T
            del alpha_view
            screen.blit(masked_video, (0, 0))

        screen.blit(trail_surface, (0, 0))

        for rect in monitor_rects:
            pygame.draw.rect(screen, (50, 58, 70), rect, 1)

        if show_sliders:
            draw_slider_panel(
                screen, panel_rect, sliders, font, small_font, show_camera_video
            )

        pygame.display.flip()
        clock.tick(60)

    camera.release()
    pygame.quit()


if __name__ == "__main__":
    start_cfg = ShowConfig()
    if os.path.exists(DEFAULT_CONFIG_PATH):
        try:
            start_cfg = ShowConfig.load_from_file(DEFAULT_CONFIG_PATH)
        except Exception:
            pass

    if len(sys.argv) > 1 and sys.argv[1].isdigit():
        start_cfg.camera_index = int(sys.argv[1])

    chosen_cfg, should_start = open_pre_launch_config_dialog(start_cfg)
    if should_start and chosen_cfg is not None:
        run_app(chosen_cfg)
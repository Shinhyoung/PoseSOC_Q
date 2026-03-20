"""
settings_gui.py — 시작 설정 다이얼로그 (tkinter)
"""
import tkinter as tk
from tkinter import ttk


def show_settings_dialog(cameras: list) -> dict:
    """카메라/OSC 설정 다이얼로그 표시
    Returns: dict with keys: ok, camera, ip, port, use_ir, dot_off
    """
    result = {"ok": False}

    root = tk.Tk()
    root.title("PoseOSC 설정")
    root.resizable(False, False)

    frame = ttk.Frame(root, padding=15)
    frame.grid()

    # ── 카메라 선택 ──
    ttk.Label(frame, text="카메라 선택:").grid(row=0, column=0, sticky="w", pady=3)
    cam_names = [c["name"] for c in cameras] if cameras else ["(카메라 없음)"]
    cam_var = tk.StringVar(value=cam_names[0] if cam_names else "")
    cam_combo = ttk.Combobox(frame, textvariable=cam_var, values=cam_names,
                             state="readonly", width=35)
    cam_combo.grid(row=0, column=1, pady=3, padx=5)

    # ── OSC 설정 ──
    ttk.Label(frame, text="OSC IP:").grid(row=1, column=0, sticky="w", pady=3)
    ip_var = tk.StringVar(value="127.0.0.1")
    ttk.Entry(frame, textvariable=ip_var, width=20).grid(row=1, column=1,
                                                          sticky="w", pady=3, padx=5)

    ttk.Label(frame, text="OSC Port:").grid(row=2, column=0, sticky="w", pady=3)
    port_var = tk.StringVar(value="9000")
    ttk.Entry(frame, textvariable=port_var, width=10).grid(row=2, column=1,
                                                            sticky="w", pady=3, padx=5)

    # ── 입력 소스 ──
    ttk.Label(frame, text="입력 소스:").grid(row=3, column=0, sticky="w", pady=3)
    input_var = tk.StringVar(value="Color")
    input_frame = ttk.Frame(frame)
    input_frame.grid(row=3, column=1, sticky="w", padx=5)
    ttk.Radiobutton(input_frame, text="Color", variable=input_var,
                    value="Color").pack(side="left")
    ttk.Radiobutton(input_frame, text="IR", variable=input_var,
                    value="IR").pack(side="left", padx=10)

    # ── 도트 프로젝터 ──
    dot_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(frame, text="도트 프로젝터 OFF", variable=dot_var).grid(
        row=4, column=0, columnspan=2, sticky="w", pady=3)

    def on_cam_change(*_):
        sel = cam_var.get()
        cam = next((c for c in cameras if c["name"] == sel), None)
        is_rs = cam and cam["type"] == "realsense"
        for w in input_frame.winfo_children():
            w.configure(state="normal" if is_rs else "disabled")
        if not is_rs:
            input_var.set("Color")

    cam_combo.bind("<<ComboboxSelected>>", on_cam_change)
    on_cam_change()

    # ── 전송 모드 (엔진 선택) ──
    ttk.Label(frame, text="전송 모드:").grid(row=5, column=0, sticky="w", pady=3)
    engine_var = tk.StringVar(value="Unity")
    engine_combo = ttk.Combobox(frame, textvariable=engine_var,
                                values=["3D 좌표", "Unity", "Unreal"],
                                state="readonly", width=15)
    engine_combo.grid(row=5, column=1, sticky="w", pady=3, padx=5)

    # ── Mirror 모드 ──
    mirror_var = tk.BooleanVar(value=False)
    ttk.Checkbutton(frame, text="Mirror (거울 모드: 좌우 반전)",
                    variable=mirror_var).grid(
        row=6, column=0, columnspan=2, sticky="w", pady=3)

    # ── 회전 공간 (World / Local) ──
    ttk.Label(frame, text="회전 공간:").grid(row=7, column=0, sticky="w", pady=3)
    rot_space_var = tk.StringVar(value="World")
    rot_space_frame = ttk.Frame(frame)
    rot_space_frame.grid(row=7, column=1, sticky="w", padx=5)
    rot_world_rb = ttk.Radiobutton(rot_space_frame, text="World",
                                   variable=rot_space_var, value="World")
    rot_world_rb.pack(side="left")
    rot_local_rb = ttk.Radiobutton(rot_space_frame, text="Local",
                                   variable=rot_space_var, value="Local")
    rot_local_rb.pack(side="left", padx=10)

    def on_engine_change(*_):
        is_rot = engine_var.get() in ("Unity", "Unreal")
        st = "normal" if is_rot else "disabled"
        rot_world_rb.configure(state=st)
        rot_local_rb.configure(state=st)
        if not is_rot:
            rot_space_var.set("World")

    engine_combo.bind("<<ComboboxSelected>>", on_engine_change)
    on_engine_change()

    # ── 버튼 ──
    btn_frame = ttk.Frame(frame)
    btn_frame.grid(row=8, column=0, columnspan=2, pady=10)

    def on_start():
        sel_name = cam_var.get()
        cam = next((c for c in cameras if c["name"] == sel_name), None)
        if not cam:
            return
        try:
            port = int(port_var.get())
        except ValueError:
            port = 9000
        result.update({
            "ok": True,
            "camera": cam,
            "ip": ip_var.get().strip() or "127.0.0.1",
            "port": port,
            "use_ir": input_var.get() == "IR",
            "dot_off": dot_var.get(),
            "engine": {"3D 좌표": "raw", "Unity": "unity",
                       "Unreal": "unreal"}.get(engine_var.get(), "unity"),
            "rotation_space": rot_space_var.get().lower(),
            "mirror": mirror_var.get(),
        })
        root.destroy()

    def on_cancel():
        root.destroy()

    ttk.Button(btn_frame, text="시작", command=on_start, width=12).pack(
        side="left", padx=5)
    ttk.Button(btn_frame, text="취소", command=on_cancel, width=12).pack(
        side="left", padx=5)

    root.mainloop()
    return result

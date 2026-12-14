import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button

# ==============================================================================
# 1. UTILITAS ALJABAR LINEAR & TRANSFORMASI 3D (NUMPY)
# Urutan transformasi standar: Scale -> Rotate -> Translate (kolom vektor [x,y,z,1]^T)
# ==============================================================================

def mat_identity():
    return np.eye(4, dtype=float)

def mat_translate(tx, ty, tz):
    return np.array([
        [1.0, 0.0, 0.0, tx],
        [0.0, 1.0, 0.0, ty],
        [0.0, 0.0, 1.0, tz],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

def mat_scale(sx, sy, sz):
    return np.array([
        [sx,  0.0, 0.0, 0.0],
        [0.0, sy,  0.0, 0.0],
        [0.0, 0.0, sz,  0.0],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

def mat_rotate_z(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [c,   -s,  0.0, 0.0],
        [s,    c,  0.0, 0.0],
        [0.0,  0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
    ], dtype=float)

def mat_rotate_x(angle_rad):
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.array([
        [1.0, 0.0,  0.0, 0.0],
        [0.0, c,   -s,   0.0],
        [0.0, s,    c,   0.0],
        [0.0, 0.0,  0.0, 1.0]
    ], dtype=float)

def compose_srt(scale_xyz=(1.0, 1.0, 1.0), rot_x=0.0, rot_z=0.0, trans_xyz=(0.0, 0.0, 0.0)):
    """Menggabungkan Scale -> Rotate -> Translate."""
    S = mat_scale(*scale_xyz)
    Rx = mat_rotate_x(rot_x)
    Rz = mat_rotate_z(rot_z)
    T = mat_translate(*trans_xyz)
    return T @ Rz @ Rx @ S

def transform_points(mat4, pts_nx3):
    """Mentransformasi array titik (N, 3) menggunakan matriks homogen 4x4."""
    n = pts_nx3.shape[0]
    ones = np.ones((n, 1), dtype=float)
    hom = np.hstack([pts_nx3, ones])
    out = (mat4 @ hom.T).T
    return out[:, :3]

def transform_grid(mat4, X, Y, Z):
    """Mentransformasi meshgrid (M, N)."""
    pts = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    tpts = transform_points(mat4, pts)
    return (
        tpts[:, 0].reshape(X.shape),
        tpts[:, 1].reshape(Y.shape),
        tpts[:, 2].reshape(Z.shape),
    )


# ==============================================================================
# 2. PRIMITIF GEOMETRI SEDERHANA (BOLA, SILINDER, LINGKARAN ORBIT)
# ==============================================================================

def make_sphere_grid(radius=1.0, u_res=18, v_res=12):
    u = np.linspace(0.0, 2.0 * np.pi, u_res)
    v = np.linspace(0.0, np.pi, v_res)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))
    return x, y, z

def make_cylinder_grid(radius=0.2, height=1.0, res=12):
    theta = np.linspace(0.0, 2.0 * np.pi, res)
    z_vals = np.linspace(-height / 2.0, height / 2.0, 2)
    T, Z = np.meshgrid(theta, z_vals)
    X = radius * np.cos(T)
    Y = radius * np.sin(T)
    return X, Y, Z

def make_orbit_ring(semi_major, semi_minor=None, z_offset=0.0, steps=120):
    if semi_minor is None:
        semi_minor = semi_major
    ang = np.linspace(0.0, 2.0 * np.pi, steps)
    x = semi_major * np.cos(ang)
    y = semi_minor * np.sin(ang)
    z = np.full_like(x, z_offset)
    return np.column_stack([x, y, z])


# ==============================================================================
# 3. KELAS NODE HIERARKI OBJEK (PARENT -> CHILD)
# ==============================================================================

class SceneNode:
    def __init__(self, name, local_mat=None, parent=None):
        self.name = name
        self.local_mat = local_mat if local_mat is not None else mat_identity()
        self.parent = parent
        self.children = []
        if parent is not None:
            parent.children.append(self)

    def world_matrix(self):
        if self.parent is None:
            return self.local_mat
        return self.parent.world_matrix() @ self.local_mat


# ==============================================================================
# 4. APLIKASI VISUALISASI 3D TATA SURYA (STUDI KASUS 3)
# ==============================================================================

class SolarScienceApp:
    def __init__(self, base_dir=None):
        self.base_dir = base_dir if base_dir is not None else os.getcwd()
        self.paused = False
        self.show_orbits = True
        self.speed_idx = 1
        self.speeds = [0.5, 1.0, 2.5, 5.0]

        self.init_elev = 24.0
        self.init_azim = -55.0
        self.proj_mode = "persp"

        self.theta_earth_rev = 0.4
        self.theta_earth_rot = 0.0
        self.theta_moon_rev = 0.8
        self.theta_mars_rev = 2.1
        self.theta_sat_rev = 1.3

        self.r_earth_orbit = 6.5
        self.r_mars_orbit = 9.5
        self.r_moon_orbit = 1.55
        self.r_sat_orbit = 1.15

        self.surfaces = {}
        self.anim = None

        self._setup_hierarchy()
        self._setup_figure()
        self._init_artists()
        self._update_scene(0.0)

    def _setup_hierarchy(self):
        self.root = SceneNode("Root", mat_identity())
        self.sun_node = SceneNode("Matahari", mat_identity(), parent=self.root)
        self.earth_sys_node = SceneNode("Sistem_Bumi", mat_identity(), parent=self.root)
        self.earth_node = SceneNode("Bumi", mat_identity(), parent=self.earth_sys_node)
        self.moon_sys_node = SceneNode("Sistem_Bulan", mat_identity(), parent=self.earth_sys_node)
        self.moon_node = SceneNode("Bulan", mat_identity(), parent=self.moon_sys_node)
        self.sat_node = SceneNode("Satelit_Buatan", mat_identity(), parent=self.earth_sys_node)
        self.mars_node = SceneNode("Mars", mat_identity(), parent=self.root)
        self.probe_node = SceneNode(
            "Wahana_Pengamat",
            compose_srt(scale_xyz=(1.0, 1.0, 1.0), rot_x=0.0, rot_z=0.6, trans_xyz=(11.8, -6.5, 2.2)),
            parent=self.root
        )

    def _setup_figure(self):
        self.fig = plt.figure(figsize=(12.5, 8.2))
        self.ax = self.fig.add_axes([0.04, 0.14, 0.71, 0.82], projection="3d")

        limit = 12.5
        self.ax.set_xlim(-limit, limit)
        self.ax.set_ylim(-limit, limit)
        self.ax.set_zlim(-5.0, 5.0)
        self.ax.set_box_aspect([1.0, 1.0, 0.42])
        self.ax.set_xlabel("X (satuan scene)")
        self.ax.set_ylabel("Y (satuan scene)")
        self.ax.set_zlabel("Z (satuan scene)")
        self.ax.view_init(elev=self.init_elev, azim=self.init_azim)

        info_text = (
            "OBJEK UTAMA (6+):\n"
            "1. Matahari (majemuk)\n"
            "2. Bumi (majemuk + sumbu)\n"
            "3. Bulan (orbit Bumi)\n"
            "4. Mars (planet lain)\n"
            "5. Satelit Buatan (majemuk)\n"
            "6. Wahana Pengamat\n\n"
            "KONTROL KEYBOARD / TOMBOL:\n"
            "• Drag mouse : Orbit kamera\n"
            "• [P] : Toggle Persp / Ortho\n"
            "• [R] : Reset kamera\n"
            "• [Space] : Jeda / Lanjut\n"
            "• [V] : Ubah kecepatan\n"
            "• [O] : Toggle lintasan orbit\n"
            "• [S] : Simpan screenshot uji"
        )
        self.fig.text(
            0.77, 0.22, info_text,
            fontsize=9, family="monospace",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#F4F6F9", edgecolor="#8899AA")
        )
        self.status_label = self.fig.text(
            0.77, 0.87, "",
            fontsize=9.5, fontweight="bold", color="#1A365D"
        )

        ax_pause = self.fig.add_axes([0.05, 0.03, 0.14, 0.055])
        ax_proj = self.fig.add_axes([0.21, 0.03, 0.18, 0.055])
        ax_reset = self.fig.add_axes([0.41, 0.03, 0.15, 0.055])
        ax_spd = self.fig.add_axes([0.58, 0.03, 0.16, 0.055])

        self.btn_pause = Button(ax_pause, "Jeda / Lanjut")
        self.btn_proj = Button(ax_proj, "Proyeksi: Persp")
        self.btn_reset = Button(ax_reset, "Reset Kamera")
        self.btn_spd = Button(ax_spd, "Kecepatan: 1.0x")

        self.btn_pause.on_clicked(lambda event: self.toggle_pause())
        self.btn_proj.on_clicked(lambda event: self.toggle_projection())
        self.btn_reset.on_clicked(lambda event: self.reset_camera())
        self.btn_spd.on_clicked(lambda event: self.cycle_speed())

        self._apply_projection()
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    def _init_artists(self):
        self.meshes = {
            "sun": (*make_sphere_grid(1.45, 20, 14), "#F59E0B", "#B45309"),
            "earth": (*make_sphere_grid(0.58, 16, 12), "#2563EB", "#1E3A8A"),
            "moon": (*make_sphere_grid(0.22, 12, 10), "#9CA3AF", "#4B5563"),
            "mars": (*make_sphere_grid(0.42, 14, 10), "#DC2626", "#7F1D1D"),
            "sat": (*make_cylinder_grid(0.10, 0.35, 10), "#10B981", "#065F46"),
            "probe": (*make_cylinder_grid(0.18, 0.65, 10), "#8B5CF6", "#4C1D95"),
        }

        for key, (X, Y, Z, color, edge) in self.meshes.items():
            self.surfaces[key] = self.ax.plot_surface(
                X, Y, Z, color=color, edgecolor=edge, linewidth=0.25, alpha=0.95
            )

        self.axis_line, = self.ax.plot([], [], [], color="#111827", linewidth=2.0)

        earth_orb = make_orbit_ring(self.r_earth_orbit)
        mars_orb = make_orbit_ring(self.r_mars_orbit)
        self.line_earth_orb, = self.ax.plot(
            earth_orb[:, 0], earth_orb[:, 1], earth_orb[:, 2],
            linestyle="--", color="#3B82F6", alpha=0.55, linewidth=1.1
        )
        self.line_mars_orb, = self.ax.plot(
            mars_orb[:, 0], mars_orb[:, 1], mars_orb[:, 2],
            linestyle=":", color="#EF4444", alpha=0.55, linewidth=1.1
        )

        self.moon_orb_base = make_orbit_ring(self.r_moon_orbit)
        self.line_moon_orb, = self.ax.plot(
            [], [], [], linestyle="-.", color="#6B7280", alpha=0.65, linewidth=1.0
        )

    def _update_surface(self, key, mat4):
        X, Y, Z, color, edge = self.meshes[key]
        TX, TY, TZ = transform_grid(mat4, X, Y, Z)
        old = self.surfaces[key]
        old.remove()
        self.surfaces[key] = self.ax.plot_surface(
            TX, TY, TZ, color=color, edgecolor=edge, linewidth=0.25, alpha=0.95
        )

    def _update_scene(self, dt):
        if not self.paused and dt > 0:
            spd = self.speeds[self.speed_idx]
            self.theta_earth_rev += 0.35 * spd * dt
            self.theta_earth_rot += 2.60 * spd * dt
            self.theta_moon_rev += 1.40 * spd * dt
            self.theta_mars_rev += 0.20 * spd * dt
            self.theta_sat_rev += 2.20 * spd * dt

        ex = self.r_earth_orbit * np.cos(self.theta_earth_rev)
        ey = self.r_earth_orbit * np.sin(self.theta_earth_rev)
        self.earth_sys_node.local_mat = compose_srt(
            scale_xyz=(1.0, 1.0, 1.0), rot_x=0.0, rot_z=0.0, trans_xyz=(ex, ey, 0.0)
        )

        self.earth_node.local_mat = compose_srt(
            scale_xyz=(1.0, 1.0, 1.0), rot_x=0.35, rot_z=self.theta_earth_rot, trans_xyz=(0.0, 0.0, 0.0)
        )

        mx = self.r_moon_orbit * np.cos(self.theta_moon_rev)
        my = self.r_moon_orbit * np.sin(self.theta_moon_rev)
        self.moon_node.local_mat = compose_srt(
            scale_xyz=(1.0, 1.0, 1.0), rot_x=0.0, rot_z=0.0,
            trans_xyz=(mx, my, 0.15 * np.sin(self.theta_moon_rev))
        )

        sx = self.r_sat_orbit * np.cos(self.theta_sat_rev)
        sy = self.r_sat_orbit * np.sin(self.theta_sat_rev)
        self.sat_node.local_mat = compose_srt(
            scale_xyz=(1.0, 1.0, 1.0), rot_x=0.45, rot_z=self.theta_sat_rev, trans_xyz=(sx, sy, 0.25)
        )

        rsx = self.r_mars_orbit * np.cos(self.theta_mars_rev)
        rsy = self.r_mars_orbit * np.sin(self.theta_mars_rev)
        self.mars_node.local_mat = compose_srt(
            scale_xyz=(1.0, 1.0, 1.0), rot_x=0.0, rot_z=self.theta_mars_rev * 1.5,
            trans_xyz=(rsx, rsy, 0.0)
        )

        self._update_surface("sun", self.sun_node.world_matrix())
        self._update_surface("earth", self.earth_node.world_matrix())
        self._update_surface("moon", self.moon_node.world_matrix())
        self._update_surface("sat", self.sat_node.world_matrix())
        self._update_surface("mars", self.mars_node.world_matrix())
        self._update_surface("probe", self.probe_node.world_matrix())

        axis_local = np.array([[0.0, 0.0, -1.05], [0.0, 0.0, 1.05]])
        axis_world = transform_points(self.earth_node.world_matrix(), axis_local)
        self.axis_line.set_data(axis_world[:, 0], axis_world[:, 1])
        self.axis_line.set_3d_properties(axis_world[:, 2])

        if self.show_orbits:
            moon_orb_world = transform_points(self.earth_sys_node.world_matrix(), self.moon_orb_base)
            self.line_moon_orb.set_data(moon_orb_world[:, 0], moon_orb_world[:, 1])
            self.line_moon_orb.set_3d_properties(moon_orb_world[:, 2])
            self.line_earth_orb.set_visible(True)
            self.line_mars_orb.set_visible(True)
            self.line_moon_orb.set_visible(True)
        else:
            self.line_earth_orb.set_visible(False)
            self.line_mars_orb.set_visible(False)
            self.line_moon_orb.set_visible(False)

        state_str = "DIJEDA" if self.paused else "BERJALAN"
        orb_str = "ON" if self.show_orbits else "OFF"
        self.status_label.set_text(
            f"Status: {state_str} | Kecepatan: {self.speeds[self.speed_idx]}x\n"
            f"Proyeksi: {self.proj_mode.upper()} | Orbit: {orb_str}"
        )

    def _apply_projection(self):
        try:
            self.ax.set_proj_type(self.proj_mode)
        except Exception:
            pass
        if hasattr(self, "btn_proj"):
            self.btn_proj.label.set_text(
                f"Proyeksi: {'Persp' if self.proj_mode == 'persp' else 'Ortho'}"
            )
        if hasattr(self, "fig"):
            self.fig.canvas.draw_idle()

    def toggle_projection(self):
        self.proj_mode = "ortho" if self.proj_mode == "persp" else "persp"
        self._apply_projection()

    def reset_camera(self):
        self.proj_mode = "persp"
        self._apply_projection()
        self.ax.view_init(elev=self.init_elev, azim=self.init_azim)
        self.fig.canvas.draw_idle()

    def toggle_pause(self):
        self.paused = not self.paused
        self._update_scene(0.0)
        self.fig.canvas.draw_idle()

    def cycle_speed(self):
        self.speed_idx = (self.speed_idx + 1) % len(self.speeds)
        self.btn_spd.label.set_text(f"Kecepatan: {self.speeds[self.speed_idx]}x")
        self._update_scene(0.0)
        self.fig.canvas.draw_idle()

    def toggle_orbits(self):
        self.show_orbits = not self.show_orbits
        self._update_scene(0.0)
        self.fig.canvas.draw_idle()

    def save_screenshot(self):
        out_dir = os.path.join(self.base_dir, "bukti_uji")
        os.makedirs(out_dir, exist_ok=True)
        fname = os.path.join(
            out_dir,
            f"uji_{self.proj_mode}_{'paused' if self.paused else 'run'}.png"
        )
        self.fig.savefig(fname, dpi=150)
        print(f"[INFO] Screenshot tersimpan di: {fname}")

    def _on_key(self, event):
        key = (event.key or "").lower()
        if key == "p":
            self.toggle_projection()
        elif key == "r":
            self.reset_camera()
        elif key == " ":
            self.toggle_pause()
        elif key == "v":
            self.cycle_speed()
        elif key == "o":
            self.toggle_orbits()
        elif key == "s":
            self.save_screenshot()

    def run(self):
        self.anim = FuncAnimation(
            self.fig,
            lambda frame: self._update_scene(0.05),
            interval=60,
            blit=False,
            cache_frame_data=False
        )
        plt.show()


# Simpan referensi global agar animasi di Jupyter tidak terhapus garbage collector
app = SolarScienceApp(base_dir=r"c:\tgs_grafkom_tatasurya")
app.run()
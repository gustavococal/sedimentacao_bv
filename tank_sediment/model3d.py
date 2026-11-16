"""3D model of the tank, its sediment bed and the liquid above it."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geometry import N_BINS
from .text import fmt


@dataclass
class Mesh:
    name: str
    vertices: np.ndarray  # (n, 3) metres
    faces: np.ndarray  # (m, 3) vertex indices
    colour: tuple[float, float, float] = (0.6, 0.6, 0.6)
    opacity: float = 1.0
    intensity: np.ndarray | None = None  # optional per-vertex value for colouring


@dataclass
class TankModel:
    """A vertical cylindrical tank with a sediment bed of uneven height."""

    diameter: float  # metres
    height: float  # shell height, metres
    fill_height: float  # liquid surface above the floor, metres
    wall_height: np.ndarray  # sediment height at the wall, one value per degree (m)
    measured: np.ndarray  # which degrees were seen in a photo
    views: list[dict] = field(default_factory=list)  # camera positions, for display
    n_radial: int = 28  # rings used for the volume integral
    mesh_step_deg: int = 3  # angular resolution of the exported meshes
    mesh_rings: int = 14

    # ---- sediment bed ----------------------------------------------------

    @property
    def radius(self) -> float:
        return self.diameter / 2

    def bed_height(self, r: np.ndarray, phi: np.ndarray) -> np.ndarray:
        """Sediment height at radius r (m) and angle phi (rad).

        Photos only show the bed where it touches the wall. Inside the tank
        the bed is taken as the smoothest surface that meets those wall
        heights (a soap film stretched over them). Its average height
        equals the average of the wall heights.
        """
        coef = np.fft.rfft(self.wall_height) / N_BINS
        rho = np.clip(np.asarray(r) / self.radius, 0, 1)
        phi = np.asarray(phi)
        out = np.full(np.broadcast(rho, phi).shape, coef[0].real)
        k_max = min(len(coef) - 1, 40)
        for k in range(1, k_max + 1):
            out = out + 2 * rho**k * (coef[k].real * np.cos(k * phi) - coef[k].imag * np.sin(k * phi))
        return np.clip(out, 0.0, self.fill_height)

    def _grid(self, rings: int | None = None, step_deg: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = np.linspace(0, self.radius, (rings or self.n_radial) + 1)
        phi = np.radians(np.arange(0, N_BINS, step_deg))
        rr, pp = np.meshgrid(r, phi, indexing="ij")
        return rr, pp, self.bed_height(rr, pp)

    # ---- volumes ---------------------------------------------------------

    @property
    def capacity(self) -> float:
        return np.pi * self.radius**2 * self.height

    @property
    def contents_volume(self) -> float:
        return np.pi * self.radius**2 * self.fill_height

    @property
    def sediment_volume(self) -> float:
        rr, _, z = self._grid()
        dr = self.radius / self.n_radial
        dphi = 2 * np.pi / N_BINS
        # integrate ring by ring, each ring at its mid radius
        z_mid = 0.5 * (z[:-1] + z[1:])
        r_mid = 0.5 * (rr[:-1] + rr[1:])
        return float((z_mid * r_mid).sum() * dr * dphi)

    @property
    def liquid_volume(self) -> float:
        return max(self.contents_volume - self.sediment_volume, 0.0)

    def summary(self) -> dict:
        sed, liq = self.sediment_volume, self.liquid_volume
        wall = self.wall_height
        return {
            "diameter_m": self.diameter,
            "shell_height_m": self.height,
            "fill_height_m": round(float(self.fill_height), 2),
            "fill_pct_of_shell_height": round(100 * float(self.fill_height) / self.height, 1),
            "capacity_m3": round(self.capacity, 2),
            "sediment_volume_m3": round(sed, 2),
            "liquid_volume_m3": round(liq, 2),
            "sediment_pct_of_contents": round(100 * sed / max(sed + liq, 1e-9), 1),
            "liquid_pct_of_contents": round(100 * liq / max(sed + liq, 1e-9), 1),
            "sediment_pct_of_capacity": round(100 * sed / self.capacity, 1),
            "sediment_height_mean_m": round(float(wall.mean()), 2),
            "sediment_height_min_m": round(float(wall[self.measured].min()), 2),
            "sediment_height_max_m": round(float(wall[self.measured].max()), 2),
            "wall_measured_deg": int(self.measured.sum()),
        }

    # ---- meshes ----------------------------------------------------------

    def _ring(self, z: np.ndarray | float, step_deg: int = 1) -> np.ndarray:
        phi = np.radians(np.arange(0, N_BINS, step_deg))
        z = np.broadcast_to(z, phi.shape)
        return np.column_stack([self.radius * np.cos(phi), self.radius * np.sin(phi), z])

    @staticmethod
    def _strip(n: int, lower: int, upper: int) -> np.ndarray:
        """Triangles joining two rings of n vertices that start at the given offsets."""
        i = np.arange(n)
        j = (i + 1) % n
        return np.vstack(
            [np.column_stack([lower + i, lower + j, upper + j]), np.column_stack([lower + i, upper + j, upper + i])]
        )

    def _disc(self, rr: np.ndarray, pp: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Surface over a polar grid. Arrays have shape (rings + 1, n angles)."""
        rings, n = rr.shape[0] - 1, rr.shape[1]
        verts = [np.array([[0.0, 0.0, float(z[0].mean())]])]
        for i in range(1, rings + 1):
            verts.append(np.column_stack([rr[i] * np.cos(pp[i]), rr[i] * np.sin(pp[i]), z[i]]))
        k = np.arange(n)
        faces = [np.column_stack([np.zeros(n, int), 1 + k, 1 + (k + 1) % n])]
        for i in range(1, rings):
            # reversed so every face of the disc points up, like the centre fan
            faces.append(self._strip(n, 1 + (i - 1) * n, 1 + i * n)[:, ::-1])
        return np.vstack(verts), np.vstack(faces)

    def meshes(self) -> list[Mesh]:
        step = self.mesh_step_deg
        rr, pp, bed = self._grid(self.mesh_rings, step)
        n = rr.shape[1]
        wall = bed[-1]

        # sediment: bed surface, skirt down the wall, floor
        top_v, top_f = self._disc(rr, pp, bed)
        floor_v, floor_f = self._disc(rr, pp, np.zeros_like(bed))
        n_top = len(top_v)
        rim_top = n_top - n  # last ring of the bed surface
        rim_floor = n_top + len(floor_v) - n
        sediment = Mesh(
            "sedimento",
            np.vstack([top_v, floor_v]),
            np.vstack([top_f, floor_f[:, ::-1] + n_top, self._strip(n, rim_floor, rim_top)]),
            colour=(0.55, 0.38, 0.20),
            intensity=np.r_[top_v[:, 2], np.zeros(len(floor_v))],
        )

        # liquid: from the bed up to the liquid surface
        surface_v, surface_f = self._disc(rr, pp, np.full_like(bed, self.fill_height))
        liquid = Mesh(
            "liquido",
            np.vstack([surface_v, self._ring(wall, step)]),
            np.vstack([surface_f, self._strip(n, len(surface_v), len(surface_v) - n)]),
            colour=(0.20, 0.50, 0.85),
            opacity=0.28,
        )

        # shell
        shell = Mesh(
            "costado",
            np.vstack([self._ring(0.0, step), self._ring(self.height, step)]),
            self._strip(n, 0, n),
            colour=(0.75, 0.78, 0.80),
            opacity=0.10,
        )
        return [sediment, liquid, shell]

    # ---- export ----------------------------------------------------------

    def write_obj(self, path: str | Path) -> None:
        """Save the model as Wavefront OBJ with a material file beside it."""
        path = Path(path)
        mtl = path.with_suffix(".mtl")
        offset = 1
        lines = [f"mtllib {mtl.name}"]
        materials = []
        for mesh in self.meshes():
            lines += [f"o {mesh.name}", f"usemtl {mesh.name}"]
            lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in mesh.vertices]
            lines += [f"f {a + offset} {b + offset} {c + offset}" for a, b, c in mesh.faces]
            offset += len(mesh.vertices)
            r, g, b = mesh.colour
            materials += [f"newmtl {mesh.name}", f"Kd {r:.3f} {g:.3f} {b:.3f}", f"d {mesh.opacity:.2f}", ""]
        path.write_text("\n".join(lines) + "\n")
        mtl.write_text("\n".join(materials))

    def figure(self, title: str | None = None):
        """Interactive Plotly figure of the tank."""
        import plotly.graph_objects as go

        fig = go.Figure()
        sediment, liquid, shell = self.meshes()

        def rgb(c: tuple[float, float, float]) -> str:
            return "rgb({:.0f},{:.0f},{:.0f})".format(*(255 * np.array(c)))

        fig.add_trace(
            go.Mesh3d(
                x=sediment.vertices[:, 0], y=sediment.vertices[:, 1], z=sediment.vertices[:, 2],
                i=sediment.faces[:, 0], j=sediment.faces[:, 1], k=sediment.faces[:, 2],
                intensity=sediment.intensity,
                colorscale=[[0, "#4a2f14"], [0.5, "#8a5a2b"], [1, "#d9a441"]],
                cmin=0, cmax=max(float(sediment.intensity.max()), 1e-6),
                colorbar=dict(title="Altura do<br>sedimento (m)", len=0.55, x=1.0),
                name="Sedimento", showlegend=True, flatshading=False,
                lighting=dict(ambient=0.6, diffuse=0.7, specular=0.05, roughness=0.9,
                              vertexnormalsepsilon=0, facenormalsepsilon=0),
                hovertemplate="altura do sedimento %{z:.2f} m<extra></extra>",
            )
        )
        for mesh, label in ((liquid, "Líquido"), (shell, "Costado do tanque")):
            fig.add_trace(
                go.Mesh3d(
                    x=mesh.vertices[:, 0], y=mesh.vertices[:, 1], z=mesh.vertices[:, 2],
                    i=mesh.faces[:, 0], j=mesh.faces[:, 1], k=mesh.faces[:, 2],
                    color=rgb(mesh.colour), opacity=mesh.opacity, name=label,
                    showlegend=True, hoverinfo="skip",
                    lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0),
                )
            )

        # shell outline
        ring = np.vstack([self._ring(0.0), self._ring(0.0)[:1]])
        for z, width in ((0.0, 3), (self.height, 3)):
            fig.add_trace(
                go.Scatter3d(x=ring[:, 0], y=ring[:, 1], z=np.full(len(ring), z), mode="lines",
                             line=dict(color="#5b6770", width=width), showlegend=False, hoverinfo="skip")
            )
        for deg in range(0, 360, 30):
            a = np.radians(deg)
            fig.add_trace(
                go.Scatter3d(x=[self.radius * np.cos(a)] * 2, y=[self.radius * np.sin(a)] * 2, z=[0, self.height],
                             mode="lines", line=dict(color="#9aa5ad", width=1), showlegend=False, hoverinfo="skip")
            )

        # sediment line on the wall: solid where a photo saw it, dotted where filled in
        phi = np.radians(np.arange(N_BINS + 1) % N_BINS)
        wall = self.wall_height[np.arange(N_BINS + 1) % N_BINS]
        seen = self.measured[np.arange(N_BINS + 1) % N_BINS]
        rr = self.radius * 1.004
        for mask, colour, dash, label in (
            (seen, "#e4002b", "solid", "Linha de sedimento (medida)"),
            (~seen, "#e4002b", "dot", "Linha de sedimento (estimada)"),
        ):
            if not mask.any():
                continue
            z = np.where(mask, wall, np.nan)
            fig.add_trace(
                go.Scatter3d(x=rr * np.cos(phi), y=rr * np.sin(phi), z=z, mode="lines", connectgaps=False,
                             line=dict(color=colour, width=7 if dash == "solid" else 3, dash=dash), name=label,
                             hovertemplate="%{z:.2f} m<extra>" + label + "</extra>")
            )

        # camera positions
        for n, view in enumerate(self.views, 1):
            a = np.radians(view.get("azimuth_deg", 0.0))
            d = view.get("distance_m") or 1.8 * self.radius
            d = min(max(d, 1.35 * self.radius), 2.2 * self.radius)
            cam = np.array([d * np.cos(a), d * np.sin(a), 0.15 * self.height])
            aim = np.array([self.radius * np.cos(a), self.radius * np.sin(a), 0.35 * self.height])
            fig.add_trace(
                go.Scatter3d(x=[cam[0], aim[0]], y=[cam[1], aim[1]], z=[cam[2], aim[2]], mode="lines+markers+text",
                             line=dict(color="#222", width=3), marker=dict(size=[6, 0], color="#222"),
                             text=[view.get("label", f"Foto {n}"), ""], textposition="top center",
                             showlegend=False, hoverinfo="skip")
            )

        # open the view on the side the first photo was taken from
        look = np.radians((self.views[0].get("azimuth_deg", 0.0) if self.views else 0.0) - 35.0)
        s = self.summary()
        headline = (
            f"Sedimento {fmt(s['sediment_pct_of_contents'], 1)}% do conteúdo "
            f"({fmt(s['sediment_volume_m3'], 1)} m³) · Líquido {fmt(s['liquid_pct_of_contents'], 1)}% "
            f"({fmt(s['liquid_volume_m3'], 1)} m³)"
        )
        fig.update_layout(
            title=dict(text=(title + "<br>" if title else "") + f"<sup>{headline}</sup>", x=0.02),
            scene=dict(
                aspectmode="data",
                xaxis=dict(title="m", backgroundcolor="rgba(0,0,0,0)"),
                yaxis=dict(title="m", backgroundcolor="rgba(0,0,0,0)"),
                zaxis=dict(title="altura (m)", backgroundcolor="rgba(0,0,0,0)"),
                camera=dict(eye=dict(x=2.05 * np.cos(look), y=2.05 * np.sin(look), z=0.9)),
            ),
            legend=dict(orientation="h", yanchor="bottom", y=0.0, x=0.02),
            margin=dict(l=0, r=0, t=70, b=0),
            height=640,
            separators=",.",
        )
        return fig

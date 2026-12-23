"""Packs Apollo's visual meshes into one small file for the web page, simplified and grouped by
body.
"""

import json
import struct
import sys
from pathlib import Path

import fast_simplification
import mujoco
import numpy as np
import pymeshlab
import trimesh

AREA_TOLERANCE = 0.1
TRIANGLES = 150000  # before hidden ones are dropped
source, target = Path(sys.argv[1]), Path(sys.argv[2])
model = mujoco.MjModel.from_xml_path(str(source / "apptronik_apollo.xml"))


def outer_shell(vertices, faces, directions=80, samples=400000, pixel=0.002, tolerance=0.004):
    """Drops triangles that no viewpoint outside the part can see, such as ribs and bosses inside a
    cover.
    """
    corners = vertices[faces]
    areas = 0.5 * np.linalg.norm(
        np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
    )
    random = np.random.default_rng(1)
    owner = np.concatenate(
        [np.arange(len(faces)), random.choice(len(faces), samples, parameters=areas / areas.sum())]
    )
    weights = random.dirichlet((1, 1, 1), len(owner))
    points = np.einsum("ij,ijk->ik", weights, corners[owner])
    seen = np.zeros(len(faces), bool)
    for step in range(directions):
        height = 1 - 2 * (step + 0.5) / directions
        turn = step * np.pi * (3 - np.sqrt(5))
        toward = np.array(
            [np.sqrt(1 - height**2) * np.cos(turn), np.sqrt(1 - height**2) * np.sin(turn), height]
        )
        across = np.cross(toward, [0.3, 0.5, 0.81])
        across /= np.linalg.norm(across)
        column, row = points @ across, points @ np.cross(toward, across)
        depth = points @ toward
        column = ((column - column.min()) / pixel).astype(int)
        row = ((row - row.min()) / pixel).astype(int)
        cell = column * (row.max() + 1) + row
        nearest = np.full(cell.max() + 1, -np.inf)
        np.maximum.at(nearest, cell, depth)
        seen[owner[depth > nearest[cell] - tolerance]] = True
    return faces[seen]


parts = []
for geom in range(model.ngeom):
    mesh = model.geom_dataid[geom]
    if model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH or mesh < 0:
        continue
    first, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
    face, faces = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
    shape = trimesh.Trimesh(
        model.mesh_vert[first : first + count], model.mesh_face[face : face + faces], process=True
    )
    rotation = np.zeros(9)
    mujoco.mju_quat2Mat(rotation, model.geom_quat[geom])
    shape.vertices = shape.vertices @ rotation.reshape(3, 3).T + model.geom_pos[geom]
    parts.append(
        (model.body(model.geom_bodyid[geom]).name, bool(model.geom_rgba[geom][0] > 0.5), shape)
    )

# Large and intricate parts keep the most triangles.
size = np.array([np.sqrt(shape.area) * len(shape.faces) ** 0.45 for *_, shape in parts])
budget = TRIANGLES * size / size.sum()
groups, positions, triangles = [], [], []
for (body, light, shape), share in zip(parts, budget):
    keep = min(1.0, max(share, 60) / len(shape.faces))
    vertices, faces = shape.vertices.astype(np.float32), shape.faces
    if keep < 1:
        workspace = pymeshlab.MeshSet()
        workspace.add_mesh(pymeshlab.Mesh(vertices.astype(np.float64), faces.astype(np.int32)))
        workspace.meshing_merge_close_vertices()
        workspace.meshing_decimation_quadric_edge_collapse(
            targetfacenum=int(max(share, 60)),
            qualitythr=0.4,
            preserveboundary=True,
            preservenormal=True,
            planarquadric=True,
            autoclean=True,
        )
        simple = trimesh.Trimesh(
            workspace.current_mesh().vertex_matrix(), workspace.current_mesh().face_matrix()
        )
        if abs(simple.area / shape.area - 1) < AREA_TOLERANCE:
            vertices, faces = simple.vertices, simple.faces
        else:
            # Covers full of small holes collapse into spikes under the quadric method. This one stops sooner.
            vertices, faces = fast_simplification.simplify(
                vertices.astype(np.float32), faces.astype(np.int32), target_reduction=0.88, agg=3
            )
    shell = trimesh.Trimesh(vertices, outer_shell(vertices, faces), process=False)
    shell.remove_unreferenced_vertices()
    vertices, faces = shell.vertices.astype(np.float32), shell.faces
    groups.append(
        {"body": body, "light": light, "vertices": len(vertices), "triangles": len(faces)}
    )
    positions.append(vertices)
    triangles.append(faces)

points = np.concatenate(positions)
scale = float(np.abs(points).max() / 32767)
header = json.dumps({"scale": scale, "groups": groups}).encode()
header += b" " * (-len(header) % 4)
with open(target, "wb") as out:
    out.write(struct.pack("<I", len(header)))
    out.write(header)
    quantized = np.round(points / scale).astype("<i2").tobytes()
    out.write(quantized + b"\0" * (-len(quantized) % 4))
    out.write(np.concatenate(triangles).astype("<u2").tobytes())
print(
    len(groups),
    "parts,",
    sum(g["triangles"] for g in groups),
    "triangles,",
    target.stat().st_size // 1024,
    "kB",
)
assert max(g["vertices"] for g in groups) < 65536

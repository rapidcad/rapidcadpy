#!/usr/bin/env python3
"""
Visualize CalculiX results from .frd files using PyVista.

Usage:
    python visualize_calculix.py inp_files/00004968.frd
    python visualize_calculix.py inp_files/00004968.frd --field vonmises
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pyvista as pv


def read_frd_file(frd_path: Path):
    """
    Read CalculiX .frd result file.

    Returns mesh and result fields.
    """
    try:
        # Try using ccx2paraview if available
        from ccx2paraview import Converter

        converter = Converter(str(frd_path))
        converter.read_frd()

        # Get mesh
        mesh = converter.to_unstructured_grid()
        return mesh

    except ImportError:
        print("ccx2paraview not found, trying manual parsing...")
        return read_frd_manual(frd_path)


def read_frd_manual(frd_path: Path):
    """
    Manually parse .frd file (basic implementation).
    """
    nodes = {}
    elements = []
    displacements = {}
    stresses = {}

    with open(frd_path, "r") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        # Read nodes
        if line.startswith("2C") or "NODE" in line:
            # Node format: node_id, x, y, z
            i += 1
            while i < len(lines):
                line = lines[i]
                if line.startswith("-1") or line.startswith("3C"):
                    break

                try:
                    parts = line.split()
                    if len(parts) >= 4:
                        node_id = int(parts[0])
                        x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                        nodes[node_id] = [x, y, z]
                except:
                    pass
                i += 1
            continue

        # Read elements
        if line.startswith("3C") or "ELEMENT" in line:
            i += 1
            while i < len(lines):
                line = lines[i]
                if line.startswith("-1") or line.startswith("100C"):
                    break

                try:
                    parts = line.split()
                    if len(parts) >= 5:
                        # Element format: elem_id, type, n1, n2, n3, n4
                        elem_nodes = [
                            int(parts[j]) for j in range(2, min(6, len(parts)))
                        ]
                        elements.append(elem_nodes)
                except:
                    pass
                i += 1
            continue

        # Read displacements
        if "DISP" in line or line.startswith("100C"):
            i += 1
            while i < len(lines):
                line = lines[i]
                if (
                    line.startswith("-1")
                    or line.startswith("100C")
                    or line.startswith("1PSTEP")
                ):
                    break

                try:
                    parts = line.split()
                    if len(parts) >= 4:
                        node_id = int(parts[0])
                        ux, uy, uz = float(parts[1]), float(parts[2]), float(parts[3])
                        displacements[node_id] = [ux, uy, uz]
                except:
                    pass
                i += 1
            continue

        # Read stresses
        if "STRESS" in line:
            i += 1
            while i < len(lines):
                line = lines[i]
                if line.startswith("-1") or line.startswith("1PSTEP"):
                    break

                try:
                    parts = line.split()
                    if len(parts) >= 7:
                        node_id = int(parts[0])
                        # Stress components: sxx, syy, szz, sxy, syz, sxz
                        stress = [float(parts[j]) for j in range(1, 7)]
                        stresses[node_id] = stress
                except:
                    pass
                i += 1
            continue

        i += 1

    if not nodes or not elements:
        raise ValueError("Failed to parse .frd file - no nodes or elements found")

    # Create PyVista mesh
    # Convert nodes dict to array
    node_ids = sorted(nodes.keys())
    node_array = np.array([nodes[nid] for nid in node_ids])

    # Map original node IDs to array indices
    node_id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}

    # Convert elements to VTK format
    cells = []
    for elem in elements:
        # Convert node IDs to indices
        elem_indices = [node_id_to_idx[nid] for nid in elem if nid in node_id_to_idx]
        if len(elem_indices) == 4:  # Tetrahedron
            cells.append(4)
            cells.extend(elem_indices)

    cells = np.array(cells)
    cell_types = np.full(len(elements), 10, dtype=np.uint8)  # VTK_TETRA

    mesh = pv.UnstructuredGrid(cells, cell_types, node_array)

    # Add displacement field
    if displacements:
        disp_array = np.zeros((len(node_ids), 3))
        for nid, idx in node_id_to_idx.items():
            if nid in displacements:
                disp_array[idx] = displacements[nid]
        mesh["displacement"] = disp_array
        mesh["displacement_magnitude"] = np.linalg.norm(disp_array, axis=1)

    # Add stress field and von Mises
    if stresses:
        stress_array = np.zeros((len(node_ids), 6))
        for nid, idx in node_id_to_idx.items():
            if nid in stresses:
                stress_array[idx] = stresses[nid]

        # Calculate von Mises stress
        sxx = stress_array[:, 0]
        syy = stress_array[:, 1]
        szz = stress_array[:, 2]
        sxy = stress_array[:, 3]
        syz = stress_array[:, 4]
        sxz = stress_array[:, 5]

        von_mises = np.sqrt(
            0.5
            * (
                (sxx - syy) ** 2
                + (syy - szz) ** 2
                + (szz - sxx) ** 2
                + 6 * (sxy**2 + syz**2 + sxz**2)
            )
        )

        mesh["stress"] = stress_array
        mesh["vonmises"] = von_mises

    return mesh


def visualize_results(
    frd_path: Path, field: str = "vonmises", scale_factor: float = 1.0
):
    """
    Visualize CalculiX results interactively.
    """
    print(f"Reading {frd_path}...")
    mesh = read_frd_file(frd_path)

    print(f"Mesh loaded: {mesh.n_points} nodes, {mesh.n_cells} elements")
    print(f"Available fields: {list(mesh.array_names)}")

    # Create plotter
    plotter = pv.Plotter()

    # Check if field exists
    if field not in mesh.array_names:
        print(f"Warning: Field '{field}' not found, using first available field")
        if mesh.array_names:
            field = mesh.array_names[0]
        else:
            field = None

    # Add mesh with field
    if field:
        plotter.add_mesh(
            mesh,
            scalars=field,
            show_edges=True,
            cmap="turbo",
            scalar_bar_args={"title": field.upper()},
        )
    else:
        plotter.add_mesh(mesh, show_edges=True, color="lightgray")

    # Add deformed shape if displacement available
    if "displacement" in mesh.array_names:
        warped = mesh.warp_by_vector("displacement", factor=scale_factor)
        plotter.add_mesh(
            warped,
            scalars=field if field else None,
            opacity=0.7,
            cmap="turbo",
            show_edges=False,
        )
        print(f"Showing deformed shape (scale factor: {scale_factor})")

    plotter.add_axes()
    plotter.show_grid()
    plotter.add_text(f"CalculiX Results: {frd_path.name}", position="upper_left")

    plotter.show()


def main():
    parser = argparse.ArgumentParser(description="Visualize CalculiX .frd results")
    parser.add_argument("frd_file", type=Path, help="Path to .frd file")
    parser.add_argument(
        "--field",
        "-f",
        default="vonmises",
        help="Field to visualize (default: vonmises)",
    )
    parser.add_argument(
        "--scale",
        "-s",
        type=float,
        default=1.0,
        help="Deformation scale factor (default: 1.0)",
    )
    parser.add_argument(
        "--export",
        "-e",
        type=Path,
        default=None,
        help="Export to VTK file instead of interactive visualization",
    )

    args = parser.parse_args()

    if not args.frd_file.exists():
        print(f"Error: File not found: {args.frd_file}", file=sys.stderr)
        sys.exit(1)

    mesh = read_frd_file(args.frd_file)

    if args.export:
        print(f"Exporting to {args.export}...")
        mesh.save(str(args.export))
        print("Done!")
    else:
        visualize_results(args.frd_file, field=args.field, scale_factor=args.scale)


if __name__ == "__main__":
    main()

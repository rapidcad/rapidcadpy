#!/usr/bin/env python3
"""
Helper script to run CalculiX simulations, convert results, and visualize.

Usage:
    # Run single file
    python run_calculix.py inp_files/00004968.inp

    # Run multiple files
    python run_calculix.py inp_files/*.inp

    # Run without visualization
    python run_calculix.py inp_files/00004968.inp --no-viz

    # Export PNG screenshot
    python run_calculix.py inp_files/00004968.inp --screenshot results.png
"""

import argparse
import subprocess
import sys
import os
from pathlib import Path
import shutil
import numpy as np
import pyvista as pv
from typing import Optional

# Configure PyVista for offscreen rendering (no display required)
pv.OFF_SCREEN = True
os.environ["PYVISTA_OFF_SCREEN"] = "true"
os.environ["PYVISTA_USE_PANEL"] = "false"


def read_frd_file(frd_path: Path) -> Optional[pv.UnstructuredGrid]:
    """Read CalculiX .frd result file and return PyVista mesh."""
    nodes = {}
    elements = []
    displacements = {}
    stresses = {}

    if not frd_path.exists():
        print(f"Error: Result file not found: {frd_path}", file=sys.stderr)
        return None

    with open(frd_path, "r") as f:
        lines = f.readlines()

    i = 0
    in_disp_block = False
    in_stress_block = False

    while i < len(lines):
        line = lines[i]

        # Read nodes (format: " -1" + node_id (10 chars) + x + y + z)
        if line.startswith("    2C"):
            i += 1
            while i < len(lines):
                line = lines[i]
                if line.startswith(" -3") or line.startswith("    3C"):
                    break

                if line.startswith(" -1"):
                    try:
                        # Fixed width format: node_id starts at column 3
                        node_id = int(line[3:13].strip())
                        x = float(line[13:25].strip())
                        y = float(line[25:37].strip())
                        z = float(line[37:49].strip())
                        nodes[node_id] = [x, y, z]
                    except (ValueError, IndexError):
                        pass
                i += 1
            continue

        # Read elements
        if line.startswith("    3C"):
            i += 1
            elem_nodes_pending = None
            while i < len(lines):
                line = lines[i]
                if line.startswith(" -3") or line.startswith("  100C"):
                    break

                if line.startswith(" -1"):
                    # First line of element: -1, elem_id, type, ??, ??
                    elem_nodes_pending = []
                elif line.startswith(" -2") and elem_nodes_pending is not None:
                    # Second line: node IDs
                    try:
                        parts = line.split()
                        # Skip first element (-2) and get node IDs
                        for j in range(1, len(parts)):
                            elem_nodes_pending.append(int(parts[j]))

                        if len(elem_nodes_pending) == 4:  # Tetrahedron
                            elements.append(elem_nodes_pending)
                        elem_nodes_pending = None
                    except (ValueError, IndexError):
                        pass
                i += 1
            continue

        # Check for DISP block start
        if "  100CL" in line:
            i += 1
            # Check next few lines for DISP or STRESS
            for j in range(i, min(i + 10, len(lines))):
                if "DISP" in lines[j]:
                    in_disp_block = True
                    in_stress_block = False
                    break
                elif "STRESS" in lines[j]:
                    in_stress_block = True
                    in_disp_block = False
                    break
            continue

        # Read data lines in DISP block
        if in_disp_block and line.startswith(" -1"):
            try:
                node_id = int(line[3:13].strip())
                ux = float(line[13:25].strip())
                uy = float(line[25:37].strip())
                uz = float(line[37:49].strip())
                displacements[node_id] = [ux, uy, uz]
            except (ValueError, IndexError):
                pass

        # Read data lines in STRESS block
        if in_stress_block and line.startswith(" -1"):
            try:
                node_id = int(line[3:13].strip())
                sxx = float(line[13:25].strip())
                syy = float(line[25:37].strip())
                szz = float(line[37:49].strip())
                sxy = float(line[49:61].strip())
                syz = float(line[61:73].strip())
                sxz = float(line[73:85].strip())
                stresses[node_id] = [sxx, syy, szz, sxy, syz, sxz]
            except (ValueError, IndexError):
                pass

        # End of data block
        if line.startswith(" -3"):
            in_disp_block = False
            in_stress_block = False

        i += 1

    if not nodes or not elements:
        print(f"Warning: No geometry found in {frd_path}", file=sys.stderr)
        return None

    # Create PyVista mesh
    node_ids = sorted(nodes.keys())
    node_array = np.array([nodes[nid] for nid in node_ids])
    node_id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}

    # Convert elements to VTK format
    cells = []
    for elem in elements:
        elem_indices = [node_id_to_idx[nid] for nid in elem if nid in node_id_to_idx]
        if len(elem_indices) == 4:
            cells.append(4)
            cells.extend(elem_indices)

    if not cells:
        print(f"Warning: No valid elements found in {frd_path}", file=sys.stderr)
        return None

    cells = np.array(cells)
    cell_types = np.full(len(elements), 10, dtype=np.uint8)
    mesh = pv.UnstructuredGrid(cells, cell_types, node_array)

    # Add displacement
    if displacements:
        disp_array = np.zeros((len(node_ids), 3))
        for nid, idx in node_id_to_idx.items():
            if nid in displacements:
                disp_array[idx] = displacements[nid]
        mesh["displacement"] = disp_array
        mesh["displacement_magnitude"] = np.linalg.norm(disp_array, axis=1)

    # Add stress and von Mises
    if stresses:
        stress_array = np.zeros((len(node_ids), 6))
        for nid, idx in node_id_to_idx.items():
            if nid in stresses:
                stress_array[idx] = stresses[nid]

        sxx, syy, szz = stress_array[:, 0], stress_array[:, 1], stress_array[:, 2]
        sxy, syz, sxz = stress_array[:, 3], stress_array[:, 4], stress_array[:, 5]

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


def run_calculix(inp_file: Path, run_dir: Path) -> bool:
    """
    Run CalculiX on the given .inp file.

    Creates a run directory, copies the input file, runs ccx, and returns results.
    """
    inp_file = inp_file.resolve()

    if not inp_file.exists():
        print(f"Error: Input file not found: {inp_file}", file=sys.stderr)
        return False

    # Create run directory
    run_dir.mkdir(parents=True, exist_ok=True)

    # Copy inp file to run directory
    inp_copy = run_dir / inp_file.name
    shutil.copy2(inp_file, inp_copy)

    # Base name without extension
    base_name = inp_file.stem

    print(f"Running CalculiX on {inp_file.name}...")

    # Run CalculiX
    try:
        result = subprocess.run(
            ["ccx", base_name],
            cwd=run_dir,
            capture_output=True,
            text=True,
            timeout=300,  # 5 minute timeout
        )

        # Check for errors
        if result.returncode != 0:
            print(
                f"CalculiX failed with return code {result.returncode}", file=sys.stderr
            )
            print("STDERR:", result.stderr, file=sys.stderr)
            return False

        # Check for error messages in output
        if "ERROR" in result.stdout:
            print("CalculiX encountered errors:", file=sys.stderr)
            for line in result.stdout.split("\n"):
                if "ERROR" in line:
                    print(f"  {line}", file=sys.stderr)
            return False

        # Check if result file exists
        frd_file = run_dir / f"{base_name}.frd"
        if not frd_file.exists():
            print(f"Error: Result file not created: {frd_file}", file=sys.stderr)
            return False

        print(f"✓ CalculiX completed successfully")
        print(f"  Result file: {frd_file}")

        return True

    except subprocess.TimeoutExpired:
        print("Error: CalculiX timed out after 5 minutes", file=sys.stderr)
        return False
    except FileNotFoundError:
        print("Error: ccx command not found. Is CalculiX installed?", file=sys.stderr)
        return False
    except Exception as e:
        print(f"Error running CalculiX: {e}", file=sys.stderr)
        return False


def visualize_results(
    frd_path: Path, screenshot: Optional[Path] = None, interactive: bool = True
) -> None:
    """Visualize CalculiX results with PyVista."""
    print(f"Loading results from {frd_path}...")
    mesh = read_frd_file(frd_path)

    if mesh is None:
        print("Failed to load results", file=sys.stderr)
        return

    print(f"✓ Mesh loaded: {mesh.n_points} nodes, {mesh.n_cells} elements")
    print(f"  Available fields: {list(mesh.array_names)}")

    # Determine field to visualize
    field = "vonmises" if "vonmises" in mesh.array_names else None

    # Create plotter - always offscreen if no display or screenshot mode
    # Check if we have a display
    has_display = os.environ.get("DISPLAY", "") != "" and not screenshot

    if interactive and has_display:
        try:
            plotter = pv.Plotter()
        except:
            print("No display available, using offscreen rendering")
            plotter = pv.Plotter(off_screen=True)
            interactive = False
    else:
        plotter = pv.Plotter(off_screen=True)

    # Original mesh (wireframe)
    plotter.add_mesh(
        mesh,
        style="wireframe",
        color="gray",
        opacity=0.3,
        line_width=1,
    )

    # Deformed mesh with stress
    if "displacement" in mesh.array_names and field:
        # Auto-scale deformation for visibility
        disp_mag = mesh["displacement_magnitude"]
        max_disp = np.max(disp_mag) if np.max(disp_mag) > 0 else 1.0
        bounds = np.array(mesh.bounds)
        bbox_size = np.linalg.norm(bounds[1::2] - bounds[0::2])
        scale_factor = bbox_size * 0.1 / max_disp if max_disp > 0 else 1.0

        warped = mesh.warp_by_vector("displacement", factor=scale_factor)
        plotter.add_mesh(
            warped,
            scalars=field,
            cmap="turbo",
            show_edges=True,
            scalar_bar_args={
                "title": "Von Mises Stress (MPa)",
                "vertical": True,
                "position_x": 0.85,
            },
        )
        print(f"  Deformation scale: {scale_factor:.2f}x")
        print(f"  Max displacement: {max_disp:.6f} mm")
        print(f"  Max von Mises: {np.max(mesh[field]):.2f} MPa")
    elif field:
        plotter.add_mesh(
            mesh,
            scalars=field,
            cmap="turbo",
            show_edges=True,
        )
    else:
        plotter.add_mesh(mesh, show_edges=True, color="lightblue")

    # Add labels
    plotter.add_axes()
    plotter.add_text(
        f"CalculiX Results: {frd_path.stem}",
        position="upper_left",
        font_size=12,
    )

    # Camera view
    plotter.camera_position = "iso"
    plotter.camera.zoom(1.3)

    # Export VTU file for ParaView
    vtu_file = frd_path.parent / f"{frd_path.stem}_results.vtu"
    print(f"Exporting VTU for ParaView: {vtu_file}...")
    mesh.save(str(vtu_file))
    if vtu_file.exists():
        print(f"✓ VTU exported: {vtu_file}")

    # Screenshot or interactive
    if screenshot:
        screenshot = screenshot.resolve()  # Convert to absolute path
        print(f"Saving screenshot to {screenshot}...")
        plotter.screenshot(str(screenshot))
        plotter.close()
        if screenshot.exists():
            print(f"✓ Screenshot saved: {screenshot}")
        else:
            print(f"✗ Failed to save screenshot to {screenshot}", file=sys.stderr)
    elif interactive and has_display:
        plotter.show()
    else:
        # No display, just save to default location
        if not screenshot:
            default_screenshot = (
                frd_path.parent / f"{frd_path.stem}_result.png"
            ).resolve()
            print(f"No display available, saving screenshot to {default_screenshot}...")
            plotter.screenshot(str(default_screenshot))
            if default_screenshot.exists():
                print(f"✓ Screenshot saved: {default_screenshot}")
            else:
                print(f"✗ Failed to save screenshot", file=sys.stderr)
        plotter.close()


def main():
    parser = argparse.ArgumentParser(
        description="Run CalculiX and visualize results",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_calculix.py inp_files/00004968.inp
  python run_calculix.py inp_files/*.inp --no-viz
  python run_calculix.py inp_files/00004968.inp --screenshot result.png
        """,
    )

    parser.add_argument(
        "inp_files", type=Path, nargs="+", help="Input .inp file(s) to run"
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Run directory (default: inp_files/run_FILENAME)",
    )
    parser.add_argument("--no-viz", action="store_true", help="Skip visualization")
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="Save screenshot instead of interactive view",
    )

    args = parser.parse_args()

    # Process each input file
    for inp_file in args.inp_files:
        inp_file = Path(inp_file).resolve()

        if not inp_file.exists():
            print(f"Skipping {inp_file}: file not found", file=sys.stderr)
            continue

        print(f"\n{'='*60}")
        print(f"Processing: {inp_file.name}")
        print(f"{'='*60}")

        # Determine run directory
        if args.run_dir:
            run_dir = args.run_dir
        else:
            run_dir = inp_file.parent / f"run_{inp_file.stem}"

        # Run CalculiX
        success = run_calculix(inp_file, run_dir)

        if not success:
            print(f"Failed to run CalculiX on {inp_file.name}")
            continue

        # Visualize results
        if not args.no_viz:
            frd_file = run_dir / f"{inp_file.stem}.frd"

            if args.screenshot:
                # Save screenshot in run directory
                if len(args.inp_files) > 1:
                    # Add file stem to screenshot name
                    screenshot_path = (
                        run_dir / f"{inp_file.stem}_{args.screenshot.name}"
                    )
                else:
                    screenshot_path = run_dir / args.screenshot.name

                visualize_results(
                    frd_file, screenshot=screenshot_path, interactive=False
                )
            else:
                visualize_results(frd_file, interactive=True)

    print(f"\n{'='*60}")
    print("All done!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

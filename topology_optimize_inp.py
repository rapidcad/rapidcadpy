#!/usr/bin/env python3
"""
Run topology optimization on CalculiX .inp files using torch-fem.

Usage:
    python topology_optimize_inp.py inp_files/00004968.inp
    python topology_optimize_inp.py inp_files/00004968.inp --volume-fraction 0.3 --iterations 50
"""

import argparse
import sys
from pathlib import Path
import os

# Set verbose mode
os.environ["RCADPY_VERBOSE"] = "1"

from rapidcadpy.fea.inp_parser import INPParser
from rapidcadpy.fea.kernels.torch_fem_kernel import TorchFEMKernel
from rapidcadpy.fea.materials import MaterialProperties
import torch


def main():
    parser = argparse.ArgumentParser(
        description="Run topology optimization on CalculiX INP files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python topology_optimize_inp.py inp_files/00004968.inp
  python topology_optimize_inp.py inp_files/00004968.inp --volume-fraction 0.3
  python topology_optimize_inp.py inp_files/00004968.inp --iterations 100 --filter-radius 3.0
        """,
    )

    parser.add_argument("inp_file", type=Path, help="Input .inp file")
    parser.add_argument(
        "--volume-fraction",
        "-v",
        type=float,
        default=0.5,
        help="Target volume fraction (default: 0.5)",
    )
    parser.add_argument(
        "--iterations",
        "-n",
        type=int,
        default=50,
        help="Number of optimization iterations (default: 50)",
    )
    parser.add_argument(
        "--filter-radius",
        "-f",
        type=float,
        default=2.0,
        help="Sensitivity filter radius (default: 2.0)",
    )
    parser.add_argument(
        "--penalization",
        "-p",
        type=float,
        default=3.0,
        help="SIMP penalization factor (default: 3.0)",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=None,
        help="Output directory (default: inp_files/topo_FILENAME)",
    )
    parser.add_argument(
        "--device",
        "-d",
        type=str,
        default="auto",
        help="Device: cpu, cuda, or auto (default: auto)",
    )

    args = parser.parse_args()

    if not args.inp_file.exists():
        print(f"Error: File not found: {args.inp_file}", file=sys.stderr)
        sys.exit(1)

    print(f"{'='*80}")
    print(f"TOPOLOGY OPTIMIZATION FROM INP FILE")
    print(f"{'='*80}")
    print(f"Input: {args.inp_file}")
    print(f"Volume fraction: {args.volume_fraction}")
    print(f"Iterations: {args.iterations}")
    print(f"Filter radius: {args.filter_radius}")
    print()

    # Parse INP file
    print("Parsing INP file...")
    inp = INPParser(args.inp_file)
    print(inp.summary())
    print()

    # Get mesh tensors
    print("Converting to torch tensors...")
    nodes, elements, node_id_to_idx = inp.get_mesh_tensors()
    print(f"✓ Nodes: {nodes.shape}")
    print(f"✓ Elements: {elements.shape}")
    print()

    # Get loads and constraints
    print("Extracting boundary conditions...")
    loads, constraints = inp.convert_to_rapidcad_loads_and_constraints(node_id_to_idx)
    print(f"✓ Loads: {len(loads)}")
    print(f"✓ Constraints: {len(constraints)}")
    print()

    # Get material
    material = inp.get_material()
    print(f"Material: {material.name}")
    print(f"  E = {material.youngs_modulus} MPa")
    print(f"  ν = {material.poisson_ratio}")
    print(f"  ρ = {material.density} kg/m³")
    print()

    # Create FEM kernel
    print("Initializing torch-fem kernel...")
    kernel = TorchFEMKernel(device=args.device, mesher="netgen")
    print()

    # Create Solid model from tensors
    print("Creating FEM model from mesh...")
    from torchfem import Solid
    from torchfem.materials import IsotropicElasticity3D

    # Apply torch-fem element reordering
    elements = elements[:, [1, 0, 2, 3]]

    model = Solid(
        nodes,
        elements,
        IsotropicElasticity3D(E=material.youngs_modulus, nu=material.poisson_ratio),
    )
    print(f"✓ Model created: {model.n_nod} nodes, {model.n_elem} elements")
    print()

    # Run optimization
    print("Running topology optimization...")
    print(f"{'='*80}")

    result = kernel.optimize(
        shape=model,
        material=material,
        loads=loads,
        constraints=constraints,
        mesh_size=1.0,  # Not used since we have the mesh
        element_type="tet4",
        volume_fraction=args.volume_fraction,
        num_iterations=args.iterations,
        penalization=args.penalization,
        filter_radius=args.filter_radius,
        move_limit=0.2,
        rho_min=1e-3,
        use_autograd=False,
    )

    print(f"{'='*80}")
    print("OPTIMIZATION COMPLETE")
    print(f"{'='*80}")

    # Determine output directory
    if args.output:
        output_dir = args.output
    else:
        output_dir = args.inp_file.parent / f"topo_{args.inp_file.stem}"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Save results
    print(f"\nSaving results to {output_dir}/...")

    # Save density field as VTU
    vtu_path = output_dir / f"{args.inp_file.stem}_topo.vtu"
    result.save_vtu(str(vtu_path))
    print(f"✓ Density field: {vtu_path}")

    # Save compliance history plot
    import matplotlib

    matplotlib.use("Agg")  # Non-interactive backend
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Compliance history
    ax1.plot(result.compliance_history, "b-", linewidth=2)
    ax1.set_xlabel("Iteration")
    ax1.set_ylabel("Compliance")
    ax1.set_title("Compliance History")
    ax1.grid(True, alpha=0.3)

    # Density histogram
    density_np = result.final_density.cpu().numpy()
    ax2.hist(density_np, bins=50, edgecolor="black")
    ax2.set_xlabel("Density")
    ax2.set_ylabel("Number of Elements")
    ax2.set_title(f"Final Density Distribution (target={args.volume_fraction})")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = output_dir / f"{args.inp_file.stem}_history.png"
    plt.savefig(plot_path, dpi=150)
    print(f"✓ History plot: {plot_path}")

    # Save optimized mesh visualization
    print(f"\nGenerating visualization...")
    import pyvista as pv

    pv.OFF_SCREEN = True

    plotter = pv.Plotter(off_screen=True)

    # Show elements above threshold
    threshold = 0.3
    mask = density_np > threshold

    nodes_np = result.nodes.cpu().numpy()
    elements_np = result.elements.cpu().numpy()

    # Filter elements
    filtered_elements = []
    filtered_density = []
    for i, keep in enumerate(mask):
        if keep:
            filtered_elements.append(elements_np[i])
            filtered_density.append(density_np[i])

    if filtered_elements:
        import numpy as np

        filtered_elements = np.array(filtered_elements)
        filtered_density = np.array(filtered_density)

        # Create VTK cells
        n_cells = len(filtered_elements)
        cells = np.hstack(
            [np.full((n_cells, 1), 4, dtype=np.int64), filtered_elements]
        ).ravel()

        cell_types = np.full(n_cells, 10, dtype=np.uint8)
        mesh = pv.UnstructuredGrid(cells, cell_types, nodes_np)

        # Map element density to cell data
        mesh["density"] = filtered_density

        plotter.add_mesh(
            mesh,
            scalars="density",
            cmap="viridis",
            show_edges=True,
            scalar_bar_args={"title": "Density"},
        )

    plotter.add_axes()
    plotter.add_text(
        f"Topology Optimization\nVolume Fraction: {args.volume_fraction}\nThreshold: {threshold}",
        position="upper_left",
        font_size=10,
    )
    plotter.camera_position = "iso"
    plotter.camera.zoom(1.3)

    screenshot_path = output_dir / f"{args.inp_file.stem}_optimized.png"
    plotter.screenshot(str(screenshot_path))
    plotter.close()
    print(f"✓ Visualization: {screenshot_path}")

    print(f"\n{'='*80}")
    print("ALL DONE!")
    print(f"{'='*80}")
    print(f"Results saved to: {output_dir}/")
    print(f"\nTo view in ParaView:")
    print(f"  paraview {vtu_path}")


if __name__ == "__main__":
    main()

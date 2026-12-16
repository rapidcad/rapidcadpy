#!/usr/bin/env python3
"""
Demo: Export FEAAnalyzer configuration to CalculiX INP format.

This script shows how to:
1. Load a STEP file
2. Configure loads and constraints using RapidCAD's API
3. Export to INP format for CalculiX or topology optimization
"""

from pathlib import Path
from rapidcadpy.fea.kernels.base import FEAAnalyzer
from rapidcadpy.fea.materials import MaterialProperties
from rapidcadpy.fea.boundary_conditions import FixedConstraint
from rapidcadpy.fea.loads import PointLoad

# Define material
aluminum = MaterialProperties(
    name="Aluminum_6061",
    youngs_modulus=69000.0,  # MPa
    poisson_ratio=0.33,
    density=2700.0,  # kg/m³
)

# Load STEP file
step_file = "/mnt/data/deepcad_step/0000/00004968.step"

# Create FEA analyzer
analyzer = FEAAnalyzer(
    shape=step_file,
    material=aluminum,
    kernel="torch-fem",
    mesh_size=2.0,
    element_type="tet4",
)

# Add boundary conditions
analyzer.add_constraint(FixedConstraint(location="bottom", tolerance=1.0))

# Add loads
analyzer.add_load(PointLoad(location="top", force=[0, 0, -1000], tolerance=1.0))

# Export to INP file
output_dir = Path("inp_files")
output_dir.mkdir(exist_ok=True)

inp_file = analyzer.to_inp(output_dir / "test_export.inp")

print(f"\n✅ INP file created: {inp_file}")
print(f"\nTo run with CalculiX:")
print(f"  cd {output_dir}")
print(f"  ccx test_export")
print(f"\nTo run topology optimization:")
print(f"  python topology_optimize_inp.py {inp_file}")

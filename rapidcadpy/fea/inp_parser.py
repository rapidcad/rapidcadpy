"""
Parse CalculiX .inp files and convert to RapidCAD FEA classes.

This allows running topology optimization on existing CalculiX models.
"""

import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Set
import numpy as np

from .materials import MaterialProperties
from .boundary_conditions import (
    FixedConstraint,
    BoundaryCondition,
)
from .loads import PointLoad, PressureLoad, Load


class INPParser:
    """Parse CalculiX .inp files into RapidCAD FEA components."""

    def __init__(self, inp_path: Path):
        self.inp_path = Path(inp_path)
        self.nodes: Dict[int, np.ndarray] = {}
        self.elements: Dict[int, List[int]] = {}
        self.node_sets: Dict[str, Set[int]] = {}
        self.element_sets: Dict[str, Set[int]] = {}
        self.materials: Dict[str, MaterialProperties] = {}
        self.constraints: List[BoundaryCondition] = []
        self.loads: List[Load] = []

        self._parse()

    def _parse(self):
        """Parse the entire INP file."""
        with open(self.inp_path, "r") as f:
            lines = f.readlines()

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # Skip comments and empty lines
            if not line or line.startswith("**"):
                i += 1
                continue

            # Parse sections
            if line.upper().startswith("*NODE"):
                i = self._parse_nodes(lines, i)
            elif line.upper().startswith("*ELEMENT"):
                i = self._parse_elements(lines, i)
            elif line.upper().startswith("*NSET"):
                i = self._parse_node_set(lines, i)
            elif line.upper().startswith("*ELSET"):
                i = self._parse_element_set(lines, i)
            elif line.upper().startswith("*MATERIAL"):
                i = self._parse_material(lines, i)
            elif line.upper().startswith("*BOUNDARY"):
                i = self._parse_boundary(lines, i)
            elif line.upper().startswith("*CLOAD"):
                i = self._parse_cload(lines, i)
            elif line.upper().startswith("*DLOAD"):
                i = self._parse_dload(lines, i)
            else:
                i += 1

    def _parse_nodes(self, lines: List[str], start_idx: int) -> int:
        """Parse *NODE section."""
        header = lines[start_idx].strip()

        # Extract node set name if specified
        nset_name = None
        if "NSET=" in header.upper():
            match = re.search(r"NSET=([^,\s]+)", header, re.IGNORECASE)
            if match:
                nset_name = match.group(1)
                self.node_sets[nset_name] = set()

        i = start_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("**"):
                i += 1
                continue
            if line.startswith("*"):
                break

            # Parse node: node_id, x, y, z
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                node_id = int(parts[0])
                coords = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
                self.nodes[node_id] = coords

                if nset_name:
                    self.node_sets[nset_name].add(node_id)

            i += 1

        return i

    def _parse_elements(self, lines: List[str], start_idx: int) -> int:
        """Parse *ELEMENT section."""
        header = lines[start_idx].strip()

        # Extract element set name
        elset_name = None
        if "ELSET=" in header.upper():
            match = re.search(r"ELSET=([^,\s]+)", header, re.IGNORECASE)
            if match:
                elset_name = match.group(1)
                self.element_sets[elset_name] = set()

        i = start_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("**"):
                i += 1
                continue
            if line.startswith("*"):
                break

            # Parse element: elem_id, n1, n2, n3, n4, ...
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                elem_id = int(parts[0])
                node_ids = [int(p) for p in parts[1:]]
                self.elements[elem_id] = node_ids

                if elset_name:
                    self.element_sets[elset_name].add(elem_id)

            i += 1

        return i

    def _parse_node_set(self, lines: List[str], start_idx: int) -> int:
        """Parse *NSET section."""
        header = lines[start_idx].strip()

        # Extract set name
        match = re.search(r"NSET=([^,\s]+)", header, re.IGNORECASE)
        if not match:
            return start_idx + 1

        nset_name = match.group(1)
        if nset_name not in self.node_sets:
            self.node_sets[nset_name] = set()

        i = start_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("**"):
                i += 1
                continue
            if line.startswith("*"):
                break

            # Parse node IDs (can be comma-separated or ranges)
            parts = line.replace(" ", "").split(",")
            for part in parts:
                if not part:
                    continue
                if "-" in part:
                    # Range: start-end
                    start, end = map(int, part.split("-"))
                    self.node_sets[nset_name].update(range(start, end + 1))
                else:
                    self.node_sets[nset_name].add(int(part))

            i += 1

        return i

    def _parse_element_set(self, lines: List[str], start_idx: int) -> int:
        """Parse *ELSET section."""
        header = lines[start_idx].strip()

        match = re.search(r"ELSET=([^,\s]+)", header, re.IGNORECASE)
        if not match:
            return start_idx + 1

        elset_name = match.group(1)
        if elset_name not in self.element_sets:
            self.element_sets[elset_name] = set()

        i = start_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("**"):
                i += 1
                continue
            if line.startswith("*"):
                break

            parts = line.replace(" ", "").split(",")
            for part in parts:
                if not part:
                    continue
                if "-" in part:
                    start, end = map(int, part.split("-"))
                    self.element_sets[elset_name].update(range(start, end + 1))
                else:
                    self.element_sets[elset_name].add(int(part))

            i += 1

        return i

    def _parse_material(self, lines: List[str], start_idx: int) -> int:
        """Parse *MATERIAL section."""
        header = lines[start_idx].strip()

        # Extract material name
        match = re.search(r"NAME=([^,\s]+)", header, re.IGNORECASE)
        if not match:
            return start_idx + 1

        mat_name = match.group(1)

        # Default values
        youngs_modulus = 210000.0  # MPa (steel)
        poisson_ratio = 0.3
        density = 7850.0  # kg/m³ (steel)

        i = start_idx + 1
        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("**"):
                i += 1
                continue
            if (
                line.startswith("*")
                and not line.upper().startswith("*ELASTIC")
                and not line.upper().startswith("*DENSITY")
            ):
                break

            # Parse elastic properties
            if line.upper().startswith("*ELASTIC"):
                i += 1
                if i < len(lines):
                    elastic_line = lines[i].strip()
                    parts = [p.strip() for p in elastic_line.split(",")]
                    if len(parts) >= 2:
                        youngs_modulus = float(parts[0])
                        poisson_ratio = float(parts[1])

            # Parse density
            elif line.upper().startswith("*DENSITY"):
                i += 1
                if i < len(lines):
                    density_line = lines[i].strip()
                    parts = [p.strip() for p in density_line.split(",")]
                    if len(parts) >= 1:
                        density = float(parts[0])

            i += 1

        # Create MaterialProperties
        self.materials[mat_name] = MaterialProperties(
            name=mat_name,
            youngs_modulus=youngs_modulus,
            poisson_ratio=poisson_ratio,
            density=density,
        )

        return i

    def _parse_boundary(self, lines: List[str], start_idx: int) -> int:
        """Parse *BOUNDARY section (fixed constraints)."""
        i = start_idx + 1

        constraint_nodes: Set[int] = set()

        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("**"):
                i += 1
                continue
            if line.startswith("*"):
                break

            # Format: node_or_nset, first_dof, last_dof, value
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                node_or_set = parts[0]

                # Check if it's a node set
                if node_or_set in self.node_sets:
                    constraint_nodes.update(self.node_sets[node_or_set])
                else:
                    try:
                        constraint_nodes.add(int(node_or_set))
                    except ValueError:
                        pass

            i += 1

        # Create FixedConstraint for these nodes
        if constraint_nodes:
            # Convert node IDs to indices (will be mapped later)
            self.constraints.append(
                {
                    "type": "fixed",
                    "nodes": constraint_nodes,
                }
            )

        return i

    def _parse_cload(self, lines: List[str], start_idx: int) -> int:
        """Parse *CLOAD section (concentrated loads)."""
        i = start_idx + 1

        load_data: Dict[int, np.ndarray] = {}

        while i < len(lines):
            line = lines[i].strip()
            if not line or line.startswith("**"):
                i += 1
                continue
            if line.startswith("*"):
                break

            # Format: node_or_nset, dof, magnitude
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                node_or_set = parts[0]
                dof = int(parts[1])  # 1=X, 2=Y, 3=Z
                magnitude = float(parts[2])

                # Get nodes
                nodes = set()
                if node_or_set in self.node_sets:
                    nodes.update(self.node_sets[node_or_set])
                else:
                    try:
                        nodes.add(int(node_or_set))
                    except ValueError:
                        pass

                # Add force to each node
                for node_id in nodes:
                    if node_id not in load_data:
                        load_data[node_id] = np.zeros(3)
                    load_data[node_id][dof - 1] += magnitude

            i += 1

        # Create PointLoad for these nodes
        if load_data:
            self.loads.append(
                {
                    "type": "point",
                    "data": load_data,
                }
            )

        return i

    def _parse_dload(self, lines: List[str], start_idx: int) -> int:
        """Parse *DLOAD section (distributed loads/pressure)."""
        i = start_idx + 1

        # TODO: Implement pressure load parsing
        # This is more complex as it requires face identification

        while i < len(lines):
            line = lines[i].strip()
            if line.startswith("*"):
                break
            i += 1

        return i

    def get_mesh_tensors(self):
        """
        Convert nodes and elements to torch tensors.

        Returns:
            nodes: (N, 3) tensor of node coordinates
            elements: (E, 4) tensor of element node indices
            node_id_to_idx: Dict mapping original node IDs to array indices
        """
        import torch

        # Sort nodes by ID for consistent indexing
        node_ids = sorted(self.nodes.keys())
        node_id_to_idx = {nid: idx for idx, nid in enumerate(node_ids)}

        # Create node array
        nodes = torch.tensor([self.nodes[nid] for nid in node_ids], dtype=torch.float64)

        # Create element array (convert node IDs to indices)
        elements_list = []
        for elem_id in sorted(self.elements.keys()):
            node_ids_elem = self.elements[elem_id]
            # Convert to indices
            indices = [
                node_id_to_idx[nid] for nid in node_ids_elem if nid in node_id_to_idx
            ]
            if len(indices) == 4:  # Only tet4 elements
                elements_list.append(indices)

        elements = torch.tensor(elements_list, dtype=torch.long)

        return nodes, elements, node_id_to_idx

    def convert_to_rapidcad_loads_and_constraints(self, node_id_to_idx: Dict[int, int]):
        """
        Convert parsed loads and constraints to RapidCAD classes.

        Args:
            node_id_to_idx: Mapping from node IDs to array indices

        Returns:
            loads: List of Load objects
            constraints: List of BoundaryCondition objects
        """
        rapidcad_loads = []
        rapidcad_constraints = []

        # Convert constraints
        for constraint in self.constraints:
            if constraint["type"] == "fixed":
                node_indices = {
                    node_id_to_idx[nid]
                    for nid in constraint["nodes"]
                    if nid in node_id_to_idx
                }

                # Create a custom constraint that fixes these specific nodes
                class CustomFixedConstraint(BoundaryCondition):
                    def __init__(self, node_indices):
                        self.node_indices = node_indices

                    def apply(
                        self, model, nodes, elements, geometry_info=None, mesh_size=None
                    ):
                        import torch

                        for node_idx in self.node_indices:
                            model.constraints[node_idx] = torch.tensor(
                                [True, True, True], dtype=torch.bool
                            )
                        return len(self.node_indices)

                rapidcad_constraints.append(CustomFixedConstraint(node_indices))

        # Convert loads
        for load in self.loads:
            if load["type"] == "point":
                load_data = load["data"]

                # Create a custom point load
                class CustomPointLoad(Load):
                    def __init__(self, load_data, node_id_to_idx):
                        self.load_data = load_data
                        self.node_id_to_idx = node_id_to_idx

                    def apply(
                        self, model, nodes, elements, geometry_info=None, mesh_size=None
                    ):
                        import torch

                        count = 0
                        for node_id, force in self.load_data.items():
                            if node_id in self.node_id_to_idx:
                                idx = self.node_id_to_idx[node_id]
                                model.forces[idx] += torch.tensor(
                                    force, dtype=torch.float64
                                )
                                count += 1
                        return count

                rapidcad_loads.append(CustomPointLoad(load_data, node_id_to_idx))

        return rapidcad_loads, rapidcad_constraints

    def get_material(self) -> MaterialProperties:
        """Get the first material defined in the file."""
        if self.materials:
            return list(self.materials.values())[0]

        # Return default steel material
        return MaterialProperties(
            name="Steel",
            youngs_modulus=210000.0,
            poisson_ratio=0.3,
            density=7850.0,
        )

    def summary(self) -> str:
        """Return a summary of the parsed INP file."""
        lines = [
            f"INP File: {self.inp_path.name}",
            f"Nodes: {len(self.nodes)}",
            f"Elements: {len(self.elements)}",
            f"Node Sets: {len(self.node_sets)} ({', '.join(self.node_sets.keys())})",
            f"Element Sets: {len(self.element_sets)} ({', '.join(self.element_sets.keys())})",
            f"Materials: {len(self.materials)} ({', '.join(self.materials.keys())})",
            f"Constraints: {len(self.constraints)}",
            f"Loads: {len(self.loads)}",
        ]
        return "\n".join(lines)

#!/usr/bin/env python3
"""
Render Abaqus .inp files showing:
- Design space (mesh)
- Loaded nodes
- Fixed nodes

Output: PNG image or glTF file for web visualization
"""

import argparse
import numpy as np
import struct
import base64
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple


def parse_inp_file(inp_path: Path) -> Dict:
    """
    Parse an Abaqus .inp file to extract mesh, boundary conditions, and loads.
    
    Returns:
        Dictionary with:
        - nodes: Dict[int, np.ndarray] - node_id -> [x, y, z]
        - elements: List[List[int]] - list of element connectivity
        - fixed_nodes: Set[int] - nodes with boundary conditions
        - loaded_nodes: Set[int] - nodes with loads applied
        - pressure_nodes: Set[int] - nodes with pressure loads
    """
    nodes = {}
    elements = []
    fixed_nodes = set()
    loaded_nodes = set()
    pressure_nodes = set()
    
    # Temporary storage for node sets
    node_sets = {}
    current_nset = None
    
    # Parsing state
    reading_nodes = False
    reading_elements = False
    reading_nset = False
    
    with open(inp_path, 'r') as f:
        for line in f:
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith('**'):
                continue
            
            # Check for keywords (start with *)
            if line.startswith('*'):
                line_upper = line.upper()
                
                # Node definition
                if line_upper.startswith('*NODE'):
                    reading_nodes = True
                    reading_elements = False
                    reading_nset = False
                    continue
                
                # Element definition
                elif line_upper.startswith('*ELEMENT'):
                    reading_nodes = False
                    reading_elements = True
                    reading_nset = False
                    continue
                
                # Node set definition
                elif line_upper.startswith('*NSET'):
                    reading_nodes = False
                    reading_elements = False
                    reading_nset = True
                    
                    # Extract NSET name
                    for part in line.split(','):
                        if 'NSET=' in part.upper():
                            current_nset = part.split('=')[1].strip()
                            node_sets[current_nset] = set()
                            break
                    continue
                
                # Boundary condition
                elif line_upper.startswith('*BOUNDARY'):
                    reading_nodes = False
                    reading_elements = False
                    reading_nset = False
                    continue
                
                # Load definition (CLOAD, DLOAD, etc.)
                elif line_upper.startswith('*CLOAD') or line_upper.startswith('*DLOAD'):
                    reading_nodes = False
                    reading_elements = False
                    reading_nset = False
                    continue
                
                # Any other keyword stops current reading
                else:
                    reading_nodes = False
                    reading_elements = False
                    reading_nset = False
                    continue
            
            # Parse node data
            if reading_nodes:
                try:
                    parts = [p.strip() for p in line.split(',')]
                    node_id = int(parts[0])
                    coords = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
                    nodes[node_id] = coords
                except (ValueError, IndexError):
                    pass
            
            # Parse element data
            elif reading_elements:
                try:
                    parts = [p.strip() for p in line.split(',')]
                    elem_id = int(parts[0])
                    connectivity = [int(p) for p in parts[1:]]
                    elements.append(connectivity)
                except (ValueError, IndexError):
                    pass
            
            # Parse node set data
            elif reading_nset and current_nset:
                try:
                    # Node sets can span multiple lines
                    node_ids = [int(p.strip()) for p in line.split(',') if p.strip()]
                    node_sets[current_nset].update(node_ids)
                except (ValueError, IndexError):
                    pass
    
    # Now process node sets to identify fixed and loaded nodes
    # Look for constraint/boundary node sets
    for nset_name, nset_nodes in node_sets.items():
        name_upper = nset_name.upper()
        if 'CONSTRAINT' in name_upper or 'FIXED' in name_upper or 'BOUNDARY' in name_upper:
            fixed_nodes.update(nset_nodes)
        elif 'PRESSURE' in name_upper or 'LOAD' in name_upper or 'FORCE' in name_upper:
            pressure_nodes.update(nset_nodes)
            loaded_nodes.update(nset_nodes)
    
    print(f"Parsed INP file:")
    print(f"  Nodes: {len(nodes)}")
    print(f"  Elements: {len(elements)}")
    print(f"  Fixed nodes: {len(fixed_nodes)}")
    print(f"  Loaded nodes: {len(loaded_nodes)}")
    
    return {
        'nodes': nodes,
        'elements': elements,
        'fixed_nodes': fixed_nodes,
        'loaded_nodes': loaded_nodes,
        'pressure_nodes': pressure_nodes,
    }


def render_inp_file(
    inp_path: Path,
    output_path: Path,
    width: int = 1920,
    height: int = 1080,
    show_mesh: bool = True,
    camera_position: str = 'iso',
):
    """
    Render an Abaqus .inp file showing mesh, fixed nodes, and loaded nodes.
    
    Args:
        inp_path: Path to .inp file
        output_path: Path to save PNG output
        width: Image width in pixels
        height: Image height in pixels
        show_mesh: Whether to show mesh edges
        camera_position: Camera view ('iso', 'xy', 'xz', 'yz')
    """
    try:
        import pyvista as pv
    except ImportError:
        raise ImportError(
            "PyVista is required for rendering. Install with: pip install pyvista"
        )
    
    # Parse the .inp file
    data = parse_inp_file(inp_path)
    nodes = data['nodes']
    elements = data['elements']
    fixed_nodes = data['fixed_nodes']
    loaded_nodes = data['loaded_nodes']
    
    if not nodes or not elements:
        raise ValueError("No mesh data found in .inp file")
    
    # Create PyVista mesh from nodes and elements
    # Convert to arrays
    node_ids = sorted(nodes.keys())
    node_id_to_index = {nid: idx for idx, nid in enumerate(node_ids)}
    
    points = np.array([nodes[nid] for nid in node_ids])
    
    # Convert elements to PyVista format
    # For tetrahedral elements (C3D4), each element is: [4, n1, n2, n3, n4]
    cells = []
    for elem_conn in elements:
        if len(elem_conn) == 4:  # Tet4
            cell = [4] + [node_id_to_index[nid] for nid in elem_conn]
            cells.extend(cell)
        elif len(elem_conn) == 8:  # Hex8
            cell = [8] + [node_id_to_index[nid] for nid in elem_conn]
            cells.extend(cell)
        elif len(elem_conn) == 10:  # Tet10
            # Use only corner nodes for visualization
            cell = [4] + [node_id_to_index[nid] for nid in elem_conn[:4]]
            cells.extend(cell)
        elif len(elem_conn) == 20:  # Hex20
            # Use only corner nodes
            cell = [8] + [node_id_to_index[nid] for nid in elem_conn[:8]]
            cells.extend(cell)
    
    cells = np.array(cells)
    
    # Determine cell types (5 = tetrahedron, 12 = hexahedron in VTK)
    cell_types = []
    for elem_conn in elements:
        if len(elem_conn) == 4 or len(elem_conn) == 10:
            cell_types.append(10)  # VTK_TETRA
        elif len(elem_conn) == 8 or len(elem_conn) == 20:
            cell_types.append(12)  # VTK_HEXAHEDRON
    
    cell_types = np.array(cell_types)
    
    # Create unstructured grid
    mesh = pv.UnstructuredGrid(cells, cell_types, points)
    
    # Create plotter with off-screen rendering
    pv.OFF_SCREEN = True
    plotter = pv.Plotter(window_size=[width, height], off_screen=True)
    plotter.set_background('white')
    
    # Add mesh with light gray color and semi-transparent
    plotter.add_mesh(
        mesh,
        color='lightgray',
        opacity=0.3 if (fixed_nodes or loaded_nodes) else 0.8,
        show_edges=show_mesh,
        edge_color='gray',
        line_width=0.5,
        lighting=True,
        smooth_shading=True,
    )
    
    # Add fixed nodes (red spheres)
    if fixed_nodes:
        fixed_indices = [node_id_to_index[nid] for nid in fixed_nodes if nid in node_id_to_index]
        fixed_points = points[fixed_indices]
        
        fixed_cloud = pv.PolyData(fixed_points)
        plotter.add_mesh(
            fixed_cloud,
            color='red',
            point_size=12,
            render_points_as_spheres=True,
            label='Fixed Nodes',
        )
    
    # Add loaded nodes (blue spheres)
    if loaded_nodes:
        loaded_indices = [node_id_to_index[nid] for nid in loaded_nodes if nid in node_id_to_index]
        loaded_points = points[loaded_indices]
        
        loaded_cloud = pv.PolyData(loaded_points)
        plotter.add_mesh(
            loaded_cloud,
            color='blue',
            point_size=12,
            render_points_as_spheres=True,
            label='Loaded Nodes',
        )
    
    # Add legend
    if fixed_nodes or loaded_nodes:
        plotter.add_legend(
            labels=[
                ['Fixed Nodes (Boundary Conditions)', 'red'],
                ['Loaded Nodes (Applied Forces/Pressure)', 'blue'],
            ],
            bcolor='white',
            face='circle',
            size=[0.15, 0.15],
        )
    
    # Set camera position
    if camera_position == 'iso':
        plotter.camera_position = 'iso'
    elif camera_position == 'xy':
        plotter.view_xy()
    elif camera_position == 'xz':
        plotter.view_xz()
    elif camera_position == 'yz':
        plotter.view_yz()
    else:
        plotter.camera_position = 'iso'
    
    # Smart zoom: reset camera to fit all objects with margin
    plotter.reset_camera()
    
    # Calculate bounding box to determine appropriate zoom
    bounds = mesh.bounds
    x_range = bounds[1] - bounds[0]
    y_range = bounds[3] - bounds[2]
    z_range = bounds[5] - bounds[4]
    max_range = max(x_range, y_range, z_range)
    
    # Zoom out slightly (0.85) to ensure nothing is cut off
    # For larger objects, zoom out more
    if max_range > 10:
        zoom_factor = 0.75
    elif max_range > 5:
        zoom_factor = 0.8
    else:
        zoom_factor = 0.9
    
    plotter.camera.zoom(zoom_factor)
    
    # Add axes
    plotter.add_axes(
        xlabel='X',
        ylabel='Y',
        zlabel='Z',
        line_width=3,
    )
    
    # Save to file
    plotter.screenshot(str(output_path))
    plotter.close()
    
    print(f"\nRendered to: {output_path}")


def inp_to_gltf(
    inp_path: Path,
    output_path: Path,
    include_boundary_conditions: bool = True,
):
    """
    Convert an Abaqus .inp file to glTF format for web-based visualization.
    
    Args:
        inp_path: Path to .inp file
        output_path: Path to save glTF output
        include_boundary_conditions: Whether to include fixed/loaded nodes as separate objects
    """
    # Parse the .inp file
    data = parse_inp_file(inp_path)
    nodes = data['nodes']
    elements = data['elements']
    fixed_nodes = data['fixed_nodes']
    loaded_nodes = data['loaded_nodes']
    
    if not nodes or not elements:
        raise ValueError("No mesh data found in .inp file")
    
    # Convert to arrays
    node_ids = sorted(nodes.keys())
    node_id_to_index = {nid: idx for idx, nid in enumerate(node_ids)}
    
    positions = np.array([nodes[nid] for nid in node_ids], dtype=np.float32)
    
    # Build triangle indices from elements
    # For tet elements, each has 4 triangular faces
    # For hex elements, each face needs to be triangulated
    indices = []
    
    for elem_conn in elements:
        if len(elem_conn) == 4 or len(elem_conn) == 10:  # Tet
            # Convert node IDs to indices
            n = [node_id_to_index[nid] for nid in elem_conn[:4]]
            # 4 triangular faces of a tetrahedron
            indices.extend([n[0], n[2], n[1]])  # Face 0-2-1
            indices.extend([n[0], n[1], n[3]])  # Face 0-1-3
            indices.extend([n[0], n[3], n[2]])  # Face 0-3-2
            indices.extend([n[1], n[2], n[3]])  # Face 1-2-3
        
        elif len(elem_conn) == 8 or len(elem_conn) == 20:  # Hex
            n = [node_id_to_index[nid] for nid in elem_conn[:8]]
            # 6 quadrilateral faces, each split into 2 triangles
            # Bottom face (0-1-2-3)
            indices.extend([n[0], n[1], n[2]])
            indices.extend([n[0], n[2], n[3]])
            # Top face (4-5-6-7)
            indices.extend([n[4], n[6], n[5]])
            indices.extend([n[4], n[7], n[6]])
            # Front face (0-1-5-4)
            indices.extend([n[0], n[5], n[1]])
            indices.extend([n[0], n[4], n[5]])
            # Back face (2-3-7-6)
            indices.extend([n[2], n[3], n[7]])
            indices.extend([n[2], n[7], n[6]])
            # Left face (0-3-7-4)
            indices.extend([n[0], n[3], n[7]])
            indices.extend([n[0], n[7], n[4]])
            # Right face (1-2-6-5)
            indices.extend([n[1], n[6], n[2]])
            indices.extend([n[1], n[5], n[6]])
    
    indices = np.array(indices, dtype=np.uint32)
    
    # Compute normals for smooth shading
    normals = np.zeros_like(positions)
    for i in range(0, len(indices), 3):
        i0, i1, i2 = indices[i:i+3]
        v0, v1, v2 = positions[i0], positions[i1], positions[i2]
        
        # Compute face normal
        edge1 = v1 - v0
        edge2 = v2 - v0
        normal = np.cross(edge1, edge2)
        norm = np.linalg.norm(normal)
        if norm > 0:
            normal = normal / norm
        
        # Accumulate to vertex normals
        normals[i0] += normal
        normals[i1] += normal
        normals[i2] += normal
    
    # Normalize vertex normals
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    norms[norms == 0] = 1
    normals = (normals / norms).astype(np.float32)
    
    # Create glTF structure
    gltf = {
        "asset": {
            "version": "2.0",
            "generator": "RapidCADPy INP to glTF Converter"
        },
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1
                        },
                        "indices": 2,
                        "material": 0
                    }
                ]
            }
        ],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.8, 0.8, 0.8, 1.0],
                    "metallicFactor": 0.1,
                    "roughnessFactor": 0.5
                },
                "name": "MeshMaterial"
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,  # FLOAT
                "count": len(positions),
                "type": "VEC3",
                "min": positions.min(axis=0).tolist(),
                "max": positions.max(axis=0).tolist()
            },
            {
                "bufferView": 1,
                "componentType": 5126,  # FLOAT
                "count": len(normals),
                "type": "VEC3",
                "min": normals.min(axis=0).tolist(),
                "max": normals.max(axis=0).tolist()
            },
            {
                "bufferView": 2,
                "componentType": 5125,  # UNSIGNED_INT
                "count": len(indices),
                "type": "SCALAR"
            }
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": positions.nbytes,
                "target": 34962  # ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": positions.nbytes,
                "byteLength": normals.nbytes,
                "target": 34962  # ARRAY_BUFFER
            },
            {
                "buffer": 0,
                "byteOffset": positions.nbytes + normals.nbytes,
                "byteLength": indices.nbytes,
                "target": 34963  # ELEMENT_ARRAY_BUFFER
            }
        ],
        "buffers": [
            {
                "byteLength": positions.nbytes + normals.nbytes + indices.nbytes
            }
        ]
    }
    
    # Create binary buffer
    buffer_data = b''
    buffer_data += positions.tobytes()
    buffer_data += normals.tobytes()
    buffer_data += indices.tobytes()
    
    # Encode buffer as base64 data URI
    buffer_base64 = base64.b64encode(buffer_data).decode('ascii')
    gltf['buffers'][0]['uri'] = f'data:application/octet-stream;base64,{buffer_base64}'
    
    # Add boundary condition markers if requested
    if include_boundary_conditions and (fixed_nodes or loaded_nodes):
        node_count = 1
        mesh_count = 1
        accessor_count = 3
        buffer_view_count = 3
        material_count = 1
        
        # Add fixed nodes as red spheres
        if fixed_nodes:
            fixed_indices = [node_id_to_index[nid] for nid in fixed_nodes if nid in node_id_to_index]
            fixed_positions = positions[fixed_indices].astype(np.float32)
            
            if len(fixed_positions) > 0:
                # Create point cloud mesh
                gltf['nodes'].append({"mesh": mesh_count})
                gltf['scenes'][0]['nodes'].append(node_count)
                node_count += 1
                
                gltf['meshes'].append({
                    "primitives": [{
                        "attributes": {"POSITION": accessor_count},
                        "mode": 0,  # POINTS
                        "material": material_count
                    }]
                })
                mesh_count += 1
                
                gltf['materials'].append({
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [1.0, 0.0, 0.0, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 1.0
                    },
                    "name": "FixedNodes"
                })
                material_count += 1
                
                gltf['accessors'].append({
                    "bufferView": buffer_view_count,
                    "componentType": 5126,
                    "count": len(fixed_positions),
                    "type": "VEC3",
                    "min": fixed_positions.min(axis=0).tolist(),
                    "max": fixed_positions.max(axis=0).tolist()
                })
                accessor_count += 1
                
                offset = len(buffer_data)
                gltf['bufferViews'].append({
                    "buffer": 0,
                    "byteOffset": offset,
                    "byteLength": fixed_positions.nbytes,
                    "target": 34962
                })
                buffer_view_count += 1
                
                buffer_data += fixed_positions.tobytes()
        
        # Add loaded nodes as blue spheres
        if loaded_nodes:
            loaded_indices = [node_id_to_index[nid] for nid in loaded_nodes if nid in node_id_to_index]
            loaded_positions = positions[loaded_indices].astype(np.float32)
            
            if len(loaded_positions) > 0:
                gltf['nodes'].append({"mesh": mesh_count})
                gltf['scenes'][0]['nodes'].append(node_count)
                
                gltf['meshes'].append({
                    "primitives": [{
                        "attributes": {"POSITION": accessor_count},
                        "mode": 0,  # POINTS
                        "material": material_count
                    }]
                })
                
                gltf['materials'].append({
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [0.0, 0.0, 1.0, 1.0],
                        "metallicFactor": 0.0,
                        "roughnessFactor": 1.0
                    },
                    "name": "LoadedNodes"
                })
                
                gltf['accessors'].append({
                    "bufferView": buffer_view_count,
                    "componentType": 5126,
                    "count": len(loaded_positions),
                    "type": "VEC3",
                    "min": loaded_positions.min(axis=0).tolist(),
                    "max": loaded_positions.max(axis=0).tolist()
                })
                
                offset = len(buffer_data)
                gltf['bufferViews'].append({
                    "buffer": 0,
                    "byteOffset": offset,
                    "byteLength": loaded_positions.nbytes,
                    "target": 34962
                })
                
                buffer_data += loaded_positions.tobytes()
        
        # Update buffer with boundary condition data
        buffer_base64 = base64.b64encode(buffer_data).decode('ascii')
        gltf['buffers'][0]['uri'] = f'data:application/octet-stream;base64,{buffer_base64}'
        gltf['buffers'][0]['byteLength'] = len(buffer_data)
    
    # Write glTF file
    with open(output_path, 'w') as f:
        json.dump(gltf, f, indent=2)
    
    print(f"\nConverted to glTF: {output_path}")
    print(f"  Vertices: {len(positions)}")
    print(f"  Triangles: {len(indices) // 3}")
    if include_boundary_conditions:
        if fixed_nodes:
            print(f"  Fixed nodes: {len(fixed_nodes)}")
        if loaded_nodes:
            print(f"  Loaded nodes: {len(loaded_nodes)}")


def main():
    parser = argparse.ArgumentParser(
        description='Render Abaqus .inp files showing mesh, fixed nodes, and loaded nodes'
    )
    parser.add_argument(
        'inp_file',
        type=Path,
        help='Path to input .inp file'
    )
    parser.add_argument(
        '-o', '--output',
        type=Path,
        help='Output PNG file path (default: <inp_file>.png)'
    )
    parser.add_argument(
        '-w', '--width',
        type=int,
        default=1920,
        help='Image width in pixels (default: 1920)'
    )
    parser.add_argument(
        '-H', '--height',
        type=int,
        default=1080,
        help='Image height in pixels (default: 1080)'
    )
    parser.add_argument(
        '--no-mesh',
        action='store_true',
        help='Hide mesh edges'
    )
    parser.add_argument(
        '-c', '--camera',
        choices=['iso', 'xy', 'xz', 'yz'],
        default='iso',
        help='Camera position (default: iso)'
    )
    parser.add_argument(
        '--gltf',
        action='store_true',
        help='Export to glTF format instead of PNG'
    )
    parser.add_argument(
        '--no-bc',
        action='store_true',
        help='Exclude boundary conditions from glTF output'
    )
    
    args = parser.parse_args()
    
    # Validate input file
    if not args.inp_file.exists():
        print(f"Error: Input file not found: {args.inp_file}")
        return 1
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        if args.gltf:
            output_path = args.inp_file.with_suffix('.gltf')
        else:
            output_path = args.inp_file.with_suffix('.png')
    
    # Process the file
    try:
        if args.gltf:
            # Export to glTF
            inp_to_gltf(
                inp_path=args.inp_file,
                output_path=output_path,
                include_boundary_conditions=not args.no_bc,
            )
        else:
            # Render to PNG
            render_inp_file(
                inp_path=args.inp_file,
                output_path=output_path,
                width=args.width,
                height=args.height,
                show_mesh=not args.no_mesh,
                camera_position=args.camera,
            )
        return 0
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == '__main__':
    import sys
    sys.exit(main())

#!/usr/bin/env python3
"""
Warren Truss Bridge Example - Translation from CadQuery to RapidCADPy

Creates a simple truss bridge with:
- Top chord (horizontal beam at top)
- Bottom chord (horizontal beam at bottom)
- Vertical members
- Diagonal members forming triangular trusses
"""

from rapidcadpy.integrations.ocp.app import OpenCascadeOcpApp
import math

# Parameters
L = 1000          # span length (x)
W = 200           # width (y)
H = 100           # height (z)
chord_size = 10   # chord beam cross-section
diagonal_size = 8  # diagonal member cross-section
num_panels = 10   # number of truss panels

# Create app
app = OpenCascadeOcpApp()

# Create top chord (horizontal beam at top)
# In CadQuery: workplane(offset=H).moveTo(0, W/2).box(L, chord_size, chord_size)
top_chord = app.work_plane("XY").box(L, chord_size, chord_size, centered=True)
top_chord.translate(x=0, y=W/2, z=H)

# Create bottom chord (horizontal beam at bottom)
# In CadQuery: moveTo(0, W/2).box(L, chord_size, chord_size)
bottom_chord = app.work_plane("XY").box(L, chord_size, chord_size, centered=True)
bottom_chord.translate(x=0, y=W/2, z=0)

# Start with union of top and bottom chords
result = top_chord.union(bottom_chord)

# Create vertical and diagonal members
panel_length = L / num_panels

for i in range(num_panels + 1):
    x_pos = i * panel_length - L/2
    
    # Vertical member
    vertical = app.work_plane("XY").box(diagonal_size, diagonal_size, H, centered=False)
    vertical.translate(
        x=x_pos - diagonal_size/2, 
        y=W/2 - diagonal_size/2, 
        z=0
    )
    result = result.union(vertical)
    
    # Diagonal member (if not last panel)
    if i < num_panels:
        # Calculate diagonal geometry
        x_start = x_pos
        x_end = x_pos + panel_length
        z_start = chord_size/2
        z_end = H - chord_size/2
        
        # Calculate diagonal length and angle
        dx = x_end - x_start
        dz = z_end - z_start
        diagonal_length = math.sqrt(dx**2 + dz**2)
        angle = math.atan2(dz, dx)
        
        # Create diagonal beam as a box then rotate and translate
        diagonal = app.work_plane("XY").box(
            diagonal_length, 
            diagonal_size, 
            diagonal_size, 
            centered=False
        )
        
        # Rotate around Y axis to align with diagonal direction
        from OCP.gp import gp_Ax1, gp_Pnt, gp_Dir, gp_Trsf
        from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
        
        # Create rotation transformation
        rotation_axis = gp_Ax1(gp_Pnt(0, 0, 0), gp_Dir(0, 1, 0))
        trsf = gp_Trsf()
        trsf.SetRotation(rotation_axis, angle)
        
        # Apply rotation
        transform = BRepBuilderAPI_Transform(diagonal.obj, trsf, False)
        diagonal.obj = transform.Shape()
        
        # Translate to position
        diagonal.translate(
            x=x_start,
            y=W/2 - diagonal_size/2,
            z=z_start
        )
        
        result = result.union(diagonal)

# Export the result
result.to_step("truss_bridge.step")
result.to_stl("truss_bridge.stl")

print(f"Truss bridge created successfully!")
print(f"  Span: {L}mm")
print(f"  Width: {W}mm")
print(f"  Height: {H}mm")
print(f"  Panels: {num_panels}")
print(f"  Volume: {result.volume():.2f} cubic mm")

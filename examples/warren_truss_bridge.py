#!/usr/bin/env python3
"""
Warren Truss Bridge Example - Translation from CadQuery to RapidCADPy

Creates a bridge with:
- A deck (floor)
- Two truss sides with triangular Warren-style cutouts
- Proper assembly using union operations

This demonstrates:
- Creating boxes
- Drawing polylines and closing them
- Extrusion operations
- Cut operations
- Mirror transformations
- Union operations
"""

from rapidcadpy.integrations.ocp.app import OpenCascadeOcpApp

# --- 1. Parameters (Change these to resize the bridge) ---
length = 100.0       # Total length of the bridge
width = 20.0         # Total width of the bridge
height = 15.0        # Height of the truss
thickness = 2.0      # Thickness of the truss members
deck_thickness = 1.0 # Thickness of the floor
num_bays = 6         # Number of triangular sections (must be even for symmetry)

# --- 2. Create the Bridge Deck ---
# A simple box representing the floor
app = OpenCascadeOcpApp()
deck = app.work_plane("XY").box(length, width, deck_thickness, centered=True)

# --- 3. Define the Truss Profile (The Logic) ---
# We calculate the dimensions of the triangular "cutouts"
bay_width = length / num_bays
cutout_height = height - (2 * thickness)  # Height of the empty space
cutout_width = bay_width - (2 * thickness)  # Width of the empty space at the widest point


def create_truss_side(app_instance):
    """Create one side of the truss with triangular cutouts."""
    # Start with a solid wall
    wall = app_instance.work_plane("XZ").box(length, height, thickness, centered=True)
    
    # Create the cutouts
    # We move to the start of the bridge (left side)
    current_x = -length / 2 + bay_width / 2
    
    for i in range(num_bays):
        # Define points for a triangle to CUT out of the wall
        # This creates a "Warren Truss" style zig-zag
        
        # Depending on if it's an even or odd bay, flip the triangle
        if i % 2 == 0:
            pts = [
                (round(current_x - bay_width/2 + thickness, 2), round(-cutout_height/2, 2)),
                (round(current_x, 2), round(cutout_height/2, 2)),
                (round(current_x + bay_width/2 - thickness, 2), round(-cutout_height/2, 2))
            ]
        else:
            pts = [
                (round(current_x - bay_width/2 + thickness, 2), round(cutout_height/2, 2)),
                (round(current_x, 2), round(-cutout_height/2, 2)),
                (round(current_x + bay_width/2 - thickness, 2), round(cutout_height/2, 2))
            ]
        
        # Create the triangular cutout shape to subtract
        # Start at first point and draw lines to create the triangle
        wp = app_instance.work_plane("XZ")
        wp = wp.move_to(pts[0][0], pts[0][1])
        wp = wp.line_to(pts[1][0], pts[1][1])
        wp = wp.line_to(pts[2][0], pts[2][1])
        sketch = wp.close()
        
        # Extrude the triangle through the wall thickness (non-symmetric)
        # Extrude in +Y direction, then translate back to center on the wall
        cutout = sketch.extrude(thickness * 2)
        
        if cutout is not None:
            # Translate the cutout to center it on the wall (Y=0)
            # The extrusion goes from Y=0 to Y=thickness*2, so translate by -thickness
            cutout.translate(0, -thickness, 0)
            
            # Perform the cut operation
            wall = wall.cut(cutout)
        
        # Move to the next bay
        current_x += bay_width
    
    return wall


# --- 4. Assembly ---

# Create the Right Truss
right_truss = create_truss_side(app)
right_truss.translate(0, width/2 - thickness/2, height/2 - deck_thickness/2)

# Create the Left Truss (Mirror the right one)
# Since RapidCADPy doesn't have a direct mirror method yet, we'll create it manually
# by creating another truss and translating it to the opposite side
left_truss = create_truss_side(app)
left_truss.translate(0, -(width/2 - thickness/2), height/2 - deck_thickness/2)

# Combine everything
bridge = deck.union(right_truss).union(left_truss)

# --- 5. Export/View ---
bridge.to_step('warren_truss_bridge.step')
bridge.to_stl('warren_truss_bridge.stl')

print("Warren Truss Bridge geometry created successfully.")
print(f"  Length: {length}mm")
print(f"  Width: {width}mm")
print(f"  Height: {height}mm")
print(f"  Number of bays: {num_bays}")
print(f"  Truss thickness: {thickness}mm")
print(f"  Deck thickness: {deck_thickness}mm")
print(f"  Total volume: {bridge.volume():.2f} cubic mm")

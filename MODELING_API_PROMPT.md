# RapidCADPy Geometric Modeling API Reference

## Core Architecture
RapidCADPy uses a fluent API with OpenCASCADE backend for CAD operations.

**Key Classes:**
- `OpenCascadeOcpApp()` - Main application class
- `Workplane` - 2D coordinate system for sketching
- `Sketch2D` - Closed/open 2D profiles
- `Shape` - 3D solid geometry

## Basic Workflow
```python
from rapidcadpy.integrations.ocp.app import OpenCascadeOcpApp

app = OpenCascadeOcpApp()
# 1. Create workplane → 2. Sketch 2D profile → 3. Extrude to 3D → 4. Boolean ops
```

## Workplanes
```python
wp = app.work_plane("XY")  # Standard planes: "XY", "XZ", "YZ"
wp = app.work_plane("XY", offset=10)  # Offset along normal
```

**Local coordinates:**
- XY plane: X=right, Y=forward, Z=up (normal)
- XZ plane: X=right, Z=up, Y=forward (normal)
- YZ plane: Y=right, Z=up, X=forward (normal)

## 2D Sketching (Fluent API)
```python
# Rectangle (auto-closed)
sketch = wp.rect(width=100, height=50, centered=True)

# Circle
sketch = wp.circle(radius=25)

# Polyline (manual close)
sketch = (wp.move_to(0, 0)
           .line_to(100, 0)
           .line_to(100, 50)
           .line_to(0, 50)
           .close())  # Adds closing segment if needed

# Arc
sketch = (wp.move_to(0, 0)
           .line_to(50, 0)
           .three_point_arc((60, 10), (50, 20))
           .close())

# Open wire (no close)
wire = wp.move_to(0, 0).line_to(100, 50).finish()
```

## 3D Operations
```python
# Extrusion
box = sketch.extrude(distance=10)  # Along workplane normal
box = sketch.extrude(10, symmetric=True)  # ±distance/2 from plane

# Shorthand
box = wp.rect(10, 10).extrude(5)

# Primitives
box = wp.box(length=100, width=50, height=20, centered=True)

# Pipe (sweep along path)
pipe = wire.pipe(diameter=5)  # Creates circular swept solid
```

## Boolean Operations (In-Place)
```python
# Union - combines shapes
result = shape1.union(shape2)  # Modifies shape1
result = shape1.union([shape2, shape3])  # Multiple unions

# Cut - subtracts shapes
result = shape1.cut(shape2)  # Removes shape2 from shape1

# Intersection
result = shape1.intersect(shape2)
```

## Transformations (In-Place)
```python
shape.translate(dx=10, dy=0, dz=5)
shape.rotate(axis=(0, 0, 1), angle=math.radians(45), center=(0, 0, 0))
shape.scale(factor=2.0, center=(0, 0, 0))
```

## Export
```python
shape.to_step('output.step')
shape.to_stl('output.stl')
shape.to_obj('output.obj')

# Get properties
volume = shape.volume()  # cubic units
bbox = shape.bounding_box()
```

## Advanced: Cut Operations
```python
# For sketches, use operation parameter in extrude:
cutout = sketch.extrude(10, operation="Cut")  # Cuts from all existing shapes
joined = sketch.extrude(10, operation="JoinBodyFeatureOperation")  # Union with last shape

# For shapes, use cut() method:
wall = wp.box(100, 100, 2)
hole = wp.circle(10).extrude(5)
hole.translate(50, 50, 0)
wall.cut(hole)  # Modifies wall in-place
```

## Common Patterns

**Box on non-XY plane:**
```python
box = app.work_plane("XZ").box(100, 20, 2, centered=True)
# Creates box oriented in XZ plane
```

**Multiple cutouts:**
```python
wall = wp.box(100, 50, 2, centered=True)
for x in [-30, 0, 30]:
    hole = app.work_plane("XY").circle(5).extrude(10)
    hole.translate(x, 0, -5)
    wall.cut(hole)
```

**Assembly:**
```python
part1 = wp.box(10, 10, 10)
part2 = wp.box(5, 5, 20)
part2.translate(10, 0, 0)
assembly = part1.union(part2)
```

## Critical Best Practices

1. **Coordinate precision:** Round coordinates to avoid invalid geometry
   ```python
   # BAD: pts = [(x/3, y/3) for ...]  # Creates 3.333333...
   # GOOD: pts = [(round(x/3, 2), round(y/3, 2)) for ...]
   ```

2. **Workplane awareness:** Primitives respect their workplane orientation
   ```python
   box = app.work_plane("XZ").box(10, 10, 5)  # Oriented in XZ, not XY
   ```

3. **Method chaining:** Most methods return self for chaining
   ```python
   shape = (wp.rect(100, 50)
             .extrude(10)
             .translate(0, 0, 5))
   ```

4. **Boolean order matters:** Operations modify first shape in-place
   ```python
   big = wp.box(100, 100, 100)
   small = wp.box(10, 10, 10)
   big.cut(small)  # big is modified, small unchanged
   ```

5. **Silent failures:** By default, geometry errors fail silently
   ```python
   app = OpenCascadeOcpApp(silent_geometry_failures=False)  # Raise errors
   ```

## Error Handling
- Invalid geometry returns `None` (if silent_geometry_failures=True)
- Check for `None` after operations that might fail
- Common issues: unclosed sketches, self-intersecting profiles, precision errors

## Example: Complex Part
```python
app = OpenCascadeOcpApp()

# Base
base = app.work_plane("XY").rect(100, 50).extrude(10)

# Bosses
for x in [-30, 30]:
    boss = app.work_plane("XY", offset=10).circle(15).extrude(20)
    boss.translate(x, 0, 0)
    base.union(boss)

# Holes through bosses
for x in [-30, 30]:
    hole = app.work_plane("XY").circle(5).extrude(50)
    hole.translate(x, 0, -5)
    base.cut(hole)

base.to_step('part.step')
```

## Coordinate Systems Summary
- Sketches use local 2D coordinates (x, y)
- Extrusion follows workplane normal
- Transformations use global 3D coordinates (x, y, z)
- `_to_3d(x, y)` converts sketch coords to 3D (internal)

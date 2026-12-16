from rapidcadpy import OpenCascadeOcpApp

# Initialize Inventor application
app = OpenCascadeOcpApp(silent_geometry_failures=True)
app.new_document()

# Sketch 1
wp1 = app.work_plane("XY")

wp1.move_to(0.00, 0.00).line_to(0.00, 2.00).line_to(7.60, 2.00).line_to(
    7.60, 2.30
).line_to(7.76, 2.30).line_to(7.76, 2.15).line_to(8.15, 2.15).line_to(
    8.15, 1.80
).line_to(
    43.89, 1.80
).line_to(
    43.89, 1.60
).line_to(
    44.50, 1.60
).line_to(
    44.50, 0.00
).line_to(
    0.00, 0.00
)

# Revolve: Revolution1
wp1.revolve(angle=6.28, axis="X", operation="NewBodyFeatureOperation")

# Chamfer: Chamfer1
wp1.chamfer(x=0.00, radius=2.00, angle=2.35, distance=0.10)

# Sketch 2
wp2 = app.work_plane("XY")

wp2.move_to(7.60, 2.15).line_to(7.76, 2.15).line_to(7.76, 2.30).line_to(
    7.60, 2.30
).line_to(7.60, 2.15)

# Revolve: Revolution2
wp2.revolve(angle=6.28, axis="X", operation="Cut")

# Sketch 3
wp3 = app.work_plane("XY")

wp3.move_to(7.60, 2.00).line_to(7.76, 2.00).three_point_arc(
    p1=(7.76, 2.03), p2=(7.60, 2.00)
)

# Extrude: Extrusion1
wp3.extrude(distance=-0.20, operation="Cut")

# Sketch 4
wp4 = app.work_plane("XY")

wp4.move_to(8.15, 2.15).line_to(8.07, 2.05).line_to(8.07, 2.15).line_to(
    8.15, 2.15
).line_to(8.15, 2.15)

# Revolve: Revolution3
wp4.revolve(angle=6.28, axis="X", operation="Cut")

# Chamfer: Chamfer2
wp1.chamfer(x=7.76, radius=2.30, angle=2.35, distance=0.10)

# Sketch 5
wp5 = app.work_plane("XY", offset=2.00)

wp5.move_to(7.60, -0.75).line_to(7.96, -0.75).three_point_arc(
    p1=(8.06, 0.00), p2=(7.96, 0.75)
).line_to(7.60, 0.75).three_point_arc(p1=(7.49, 0.00), p2=(7.60, -0.75))

# Extrude: Extrusion2
wp5.extrude(distance=-1.00, operation="Cut")

# Sketch 6
wp6 = app.work_plane("XY")

wp6.move_to(8.15, 1.80).line_to(8.05, 1.70).line_to(8.05, 1.80).line_to(
    8.15, 1.80
).line_to(8.15, 1.80)

# Revolve: Revolution4
wp6.revolve(angle=6.28, axis="X", operation="Cut")

# Chamfer: Chamfer3
wp1.chamfer(x=44.50, radius=1.60, angle=2.35, distance=0.10)

# Sketch 7
wp7 = app.work_plane("XY")

wp7.move_to(43.89, 1.70).line_to(43.76, 1.70).line_to(43.76, 1.60).line_to(
    43.89, 1.60
).line_to(43.89, 1.70)

# Revolve: Revolution5
wp7.revolve(angle=6.28, axis="X", operation="Cut")

# Sketch 8
wp8 = app.work_plane("XY")

wp8.move_to(44.50, 1.60).line_to(44.41, 1.50).line_to(44.41, 1.60).line_to(
    44.50, 1.60
).line_to(44.50, 1.60)

# Revolve: Revolution6
wp8.revolve(angle=6.28, axis="X", operation="Cut")

# Sketch 9
wp9 = app.work_plane("XY")

wp9.move_to(0.00, 1.80).line_to(0.00, 1.60).line_to(0.00, 1.80).line_to(
    0.00, 1.80
).line_to(0.00, 1.60)

# Revolve: Revolution7
wp9.revolve(angle=6.28, axis="X", operation="Cut")

# Sketch 10
wp10 = app.work_plane("XY")

wp10.move_to(44.50, 1.60).line_to(44.57, 1.60).line_to(44.57, 1.60).line_to(
    44.50, 1.60
).line_to(44.50, 1.60)

# Revolve: Revolution8
wp10.revolve(angle=6.28, axis="X", operation="Cut")

# Chamfer: Chamfer4
wp1.chamfer(x=43.89, radius=1.80, angle=2.35, distance=0.10)

# Sketch 11
wp11 = app.work_plane("XY", offset=2.00)

wp11.move_to(43.89, -0.75).line_to(44.19, -0.75).three_point_arc(
    p1=(44.29, 0.00), p2=(44.19, 0.75)
).line_to(43.89, 0.75).three_point_arc(p1=(43.79, 0.00), p2=(43.89, -0.75))

# Extrude: Extrusion3
wp11.extrude(distance=-1.00, operation="Cut")

# Sketch 12
wp12 = app.work_plane("XY")

wp12.move_to(44.50, 1.60).line_to(44.41, 1.70).line_to(44.41, 1.60).line_to(
    44.50, 1.60
).line_to(44.50, 1.60)

# Revolve: Revolution9
wp12.revolve(angle=6.28, axis="X", operation="Cut")

app.to_stl("shaft_3_silent_fail.stl")

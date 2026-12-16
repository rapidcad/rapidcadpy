from rapidcadpy import OpenCascadeOcpApp

# Use the full shaft_3 script
app = OpenCascadeOcpApp()
app.new_document()

# Sketch 1
wp1 = app.work_plane("XY")
wp1.move_to(0.0, 0.0).line_to(0.0, 2.1).line_to(6.5, 2.1).line_to(6.5, 2.75).line_to(
    8.965, 2.75
).line_to(8.965, 3.25).line_to(34.065, 3.25).line_to(34.065, 2.75).line_to(
    38.33, 2.75
).line_to(
    38.33, 2.05
).line_to(
    39.33, 2.05
).line_to(
    39.33, 1.6
).line_to(
    40.93, 1.6
).line_to(
    40.93, 0.8
).line_to(
    46.53, 0.8
).line_to(
    46.53, 0.0
).line_to(
    0.0, 0.0
)
wp1.revolve(angle=6.2831, axis="X", operation="NewBodyFeatureOperation")

# Sketch 2
wp2 = app.work_plane("XY", offset=2.1)
wp2.move_to(1.6, -0.6).line_to(4.9, -0.6).three_point_arc(
    p1=(5.5, 0.0), p2=(4.9, 0.6)
).line_to(1.6, 0.6).three_point_arc(p1=(1.0, 0.0), p2=(1.6, -0.6))
wp2.extrude(distance=-0.5, operation="Cut")

# All other operations...
wp3 = app.work_plane("XY")
wp3.move_to(6.5, 2.3).line_to(6.5195, 2.1611).three_point_arc(
    p1=(6.5007, 2.0975), p2=(6.4403, 2.07)
).line_to(6.3725, 2.07).three_point_arc(
    p1=(6.3621, 2.0707), p2=(6.3518, 2.0727)
).line_to(
    6.25, 2.1
).line_to(
    6.25, 2.3
).line_to(
    6.5, 2.3
)
wp3.revolve(angle=6.2831, axis="X", operation="Cut")

app.chamfer_edge(x=0.0, radius=2.1, angle=2.3562, distance=0.1)

wp4 = app.work_plane("XY")
wp4.move_to(0.38, 1.975).line_to(0.565, 1.975).line_to(0.565, 2.1).line_to(
    0.38, 2.1
).line_to(0.38, 1.975)
wp4.revolve(angle=6.2831, axis="X", operation="Cut")

wp5 = app.work_plane("XY")
wp5.move_to(6.95, 2.6).line_to(7.165, 2.6).line_to(7.165, 2.75).line_to(
    6.95, 2.75
).line_to(6.95, 2.6)
wp5.revolve(angle=6.2831, axis="X", operation="Cut")

wp6 = app.work_plane("XY")
wp6.move_to(8.965, 2.95).line_to(8.9845, 2.8111).three_point_arc(
    p1=(8.9657, 2.7475), p2=(8.9053, 2.72)
).line_to(8.8375, 2.72).three_point_arc(
    p1=(8.8271, 2.7207), p2=(8.8168, 2.7227)
).line_to(
    8.715, 2.75
).line_to(
    8.715, 2.95
).line_to(
    8.965, 2.95
)
wp6.revolve(angle=6.2831, axis="X", operation="Cut")

app.chamfer_edge(x=6.5, radius=2.75, angle=2.3562, distance=0.1)

wp7 = app.work_plane("XY")
wp7.move_to(34.065, 2.95).line_to(34.0455, 2.8111).three_point_arc(
    p1=(34.0643, 2.7475), p2=(34.1247, 2.72)
).line_to(34.1925, 2.72).three_point_arc(
    p1=(34.2029, 2.7207), p2=(34.2132, 2.7227)
).line_to(
    34.315, 2.75
).line_to(
    34.315, 2.95
).line_to(
    34.065, 2.95
)
wp7.revolve(angle=6.2831, axis="X", operation="Cut")

# Thread
thread = app.add_thread(
    x=38.33,
    radius=2.75,
    y=0,
    z=0,
    designation="M55x2",
    thread_class="6H",
    thread_type="external",
    right_handed=True,
    thread_axis="-X",
    length=1.3,
    full_length=False,
    modeled=True,
)

wp8 = app.work_plane("XY", offset=2.75)
wp8.move_to(37.33, -0.45).line_to(38.33, -0.45).three_point_arc(
    p1=(38.78, 0.0), p2=(38.33, 0.45)
).line_to(37.33, 0.45).three_point_arc(p1=(36.88, 0.0), p2=(37.33, -0.45))
wp8.extrude(distance=-0.4, operation="Cut", symmetric=True)

app.chamfer_edge(x=40.93, radius=1.6, angle=1.9373, distance=0.15)

wp9 = app.work_plane("XY")
wp9.move_to(39.33, 1.8).line_to(39.3105, 1.6611).three_point_arc(
    p1=(39.3293, 1.5975), p2=(39.3897, 1.57)
).line_to(39.4575, 1.57).three_point_arc(
    p1=(39.4679, 1.5707), p2=(39.4782, 1.5727)
).line_to(
    39.58, 1.6
).line_to(
    39.58, 1.8
).line_to(
    39.33, 1.8
)
wp9.revolve(angle=6.2831, axis="X", operation="Cut")

wp10 = app.work_plane("XY", offset=0.8)
wp10.move_to(42.18, -0.25).line_to(45.28, -0.25).three_point_arc(
    p1=(45.53, 0.0), p2=(45.28, 0.25)
).line_to(42.18, 0.25).three_point_arc(p1=(41.93, 0.0), p2=(42.18, -0.25))
wp10.extrude(distance=-0.3, operation="Cut")

wp11 = app.work_plane("XY")
wp11.move_to(40.93, 0.89).line_to(40.9209, 0.8256).three_point_arc(
    p1=(40.9304, 0.7938), p2=(40.9606, 0.78)
).line_to(41.0501, 0.78).three_point_arc(
    p1=(41.0553, 0.7803), p2=(41.0604, 0.7814)
).line_to(
    41.13, 0.8
).line_to(
    41.13, 0.89
).line_to(
    40.93, 0.89
)
wp11.revolve(angle=6.2831, axis="X", operation="Cut")

app.chamfer_edge(x=46.53, radius=0.8, angle=2.3562, distance=0.1)

wp12 = app.work_plane("XY")
wp12.move_to(46.41, 0.76).line_to(46.3, 0.76).line_to(46.3, 0.8).line_to(
    46.41, 0.8
).line_to(46.41, 0.76)
wp12.revolve(angle=6.2831, axis="X", operation="Cut")

print(f"Total shapes: {len(app._shapes)}")

# Now test export
print("Exporting to STL...")
app.to_stl("full_shaft_test.stl")
print("Export completed")

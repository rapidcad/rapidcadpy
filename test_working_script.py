from rapidcadpy import OpenCascadeOcpApp

app = OpenCascadeOcpApp()
app.new_document()

wp1 = app.work_plane("XY")
wp1.move_to(0.0, 0.0).line_to(0.0, 3.15).line_to(7.0, 3.15).line_to(7.0, 4.0).line_to(
    9.995, 4.0
).line_to(9.995, 4.8).line_to(34.595, 4.8).line_to(34.595, 4.0).line_to(
    39.79, 4.0
).line_to(
    39.79, 3.4
).line_to(
    41.59, 3.4
).line_to(
    41.59, 2.75
).line_to(
    43.19, 2.75
).line_to(
    43.19, 2.1
).line_to(
    47.99, 2.1
).line_to(
    47.99, 0.0
).line_to(
    0.0, 0.0
)
wp1.revolve(angle=6.2831, axis="X", operation="NewBodyFeatureOperation")

wp2 = app.work_plane("XY", offset=3.15)
wp2.move_to(1.9, -0.9).line_to(5.1, -0.9).three_point_arc(
    p1=(6.0, 0.0), p2=(5.1, 0.9)
).line_to(1.9, 0.9).three_point_arc(p1=(1.0, 0.0), p2=(1.9, -0.9))
wp2.extrude(distance=-0.7, operation="Cut")

thread = app.add_thread(
    x=39.79,
    radius=4.0,
    y=0,
    z=0,
    designation="M80x2",
    thread_class="6H",
    thread_type="external",
    right_handed=True,
    thread_axis="-X",
    length=1.7,
    full_length=False,
    modeled=True,
)

wp8 = app.work_plane("XY", offset=4.0)
wp8.move_to(38.79, -0.55).line_to(39.79, -0.55).three_point_arc(
    p1=(40.34, 0.0), p2=(39.79, 0.55)
).line_to(38.79, 0.55).three_point_arc(p1=(38.24, 0.0), p2=(38.79, -0.55))
wp8.extrude(distance=-0.5, operation="Cut", symmetric=True)

print("Exporting to STL...")
app.to_stl("test_working.stl")
print("Export completed successfully!")

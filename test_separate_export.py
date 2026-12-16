from rapidcadpy import OpenCascadeOcpApp

app = OpenCascadeOcpApp()
app.new_document()

# Full shaft_3 script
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

print(f"Total shapes: {len(app._shapes)}")

# Export each shape separately
for i, shape in enumerate(app._shapes):
    shape.to_stl(f"shaft_3_shape_{i}.stl")
    print(f"Exported shape {i}")

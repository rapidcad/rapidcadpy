from rapidcadpy import OpenCascadeOcpApp
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_SOLID, TopAbs_FACE
from OCP.GProp import GProp_GProps
from OCP.BRepGProp import BRepGProp

app = OpenCascadeOcpApp()
app.new_document()

# Create simple shaft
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

print(f"After revolve: {len(app._shapes)} shapes")
for i, shape in enumerate(app._shapes):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.obj, props)
    print(f"  Shape {i}: Volume = {props.Mass()}")

# Add thread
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

print(f"\nAfter thread: {len(app._shapes)} shapes")
for i, shape in enumerate(app._shapes):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.obj, props)
    print(f"  Shape {i}: Volume = {props.Mass()}")

# Cut operation
wp8 = app.work_plane("XY", offset=2.75)
wp8.move_to(37.33, -0.45).line_to(38.33, -0.45).three_point_arc(
    p1=(38.78, 0.0), p2=(38.33, 0.45)
).line_to(37.33, 0.45).three_point_arc(p1=(36.88, 0.0), p2=(37.33, -0.45))
wp8.extrude(distance=-0.4, operation="Cut", symmetric=True)

print(f"\nAfter cut: {len(app._shapes)} shapes")
for i, shape in enumerate(app._shapes):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.obj, props)
    print(f"  Shape {i}: Volume = {props.Mass()}")

# Now test what happens during export (manually fuse)
print("\n=== Testing export fusion ===")
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.ShapeFix import ShapeFix_Shape

combined_obj = app._shapes[0].obj
print(f"Starting with shape 0, volume: {GProp_GProps()}")

for i, shape in enumerate(app._shapes[1:], 1):
    print(f"\nFusing with shape {i}...")
    if hasattr(shape, "obj"):
        fuse_builder = BRepAlgoAPI_Fuse(combined_obj, shape.obj)
        fuse_builder.SetFuzzyValue(1e-4)
        fuse_builder.Build()

        if fuse_builder.IsDone():
            combined_obj = fuse_builder.Shape()
            props = GProp_GProps()
            BRepGProp.VolumeProperties_s(combined_obj, props)
            print(f"  After fuse: Volume = {props.Mass()}")
        else:
            print(f"  Fuse FAILED")

print("\n=== Applying ShapeFix ===")
fixer = ShapeFix_Shape(combined_obj)
fixer.SetPrecision(1e-5)
fixer.SetMaxTolerance(0.1)
fixer.Perform()
fixed_obj = fixer.Shape()

props_before = GProp_GProps()
BRepGProp.VolumeProperties_s(combined_obj, props_before)
print(f"Before fix: Volume = {props_before.Mass()}")

props_after = GProp_GProps()
BRepGProp.VolumeProperties_s(fixed_obj, props_after)
print(f"After fix: Volume = {props_after.Mass()}")

# Check if shape is valid
from OCP.BRepCheck import BRepCheck_Analyzer

analyzer = BRepCheck_Analyzer(fixed_obj)
print(f"Is valid: {analyzer.IsValid()}")

# Count solids and faces
solid_count = 0
face_count = 0
solid_explorer = TopExp_Explorer(fixed_obj, TopAbs_SOLID)
while solid_explorer.More():
    solid_count += 1
    solid_explorer.Next()

face_explorer = TopExp_Explorer(fixed_obj, TopAbs_FACE)
while face_explorer.More():
    face_count += 1
    face_explorer.Next()

print(f"Solids: {solid_count}, Faces: {face_count}")

# Try export
print("\n=== Exporting ===")
app.to_stl("debug_shaft_export.stl")
print("Export completed")

from rapidcadpy import OpenCascadeOcpApp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
from OCP.ShapeFix import ShapeFix_Shape
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy

# Initialize app
app = OpenCascadeOcpApp()
app.new_document()

# Sketch 1 - Create main shaft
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

# Revolve: Revolution1
wp1.revolve(angle=6.2831, axis="X", operation="NewBodyFeatureOperation")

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

shape1 = app._shapes[0].obj
shape2 = app._shapes[1].obj

print("=== Method 1: Standard Fusion ===")
fuse_builder = BRepAlgoAPI_Fuse(shape1, shape2)
fuse_builder.Build()
fused_shape = fuse_builder.Shape()

# Count null triangulations
mesher = BRepMesh_IncrementalMesh(fused_shape, 1e-3, True, 0.1, True)
face_explorer = TopExp_Explorer(fused_shape, TopAbs_FACE)
null_count = 0
while face_explorer.More():
    face = TopoDS.Face_s(face_explorer.Current())
    location = TopLoc_Location()
    triangulation = BRep_Tool.Triangulation_s(face, location)
    if triangulation is None:
        null_count += 1
    face_explorer.Next()
print(f"Null triangulations: {null_count}")

print("\n=== Method 2: Fusion with ShapeFix ===")
fuse_builder2 = BRepAlgoAPI_Fuse(shape1, shape2)
fuse_builder2.Build()
fused_shape2 = fuse_builder2.Shape()

# Apply ShapeFix
fixer = ShapeFix_Shape(fused_shape2)
fixer.SetPrecision(1e-6)
fixer.SetMaxTolerance(1e-3)
fixer.Perform()
fixed_shape = fixer.Shape()

# Count null triangulations
mesher2 = BRepMesh_IncrementalMesh(fixed_shape, 1e-3, True, 0.1, True)
face_explorer2 = TopExp_Explorer(fixed_shape, TopAbs_FACE)
null_count2 = 0
while face_explorer2.More():
    face = TopoDS.Face_s(face_explorer2.Current())
    location = TopLoc_Location()
    triangulation = BRep_Tool.Triangulation_s(face, location)
    if triangulation is None:
        null_count2 += 1
    face_explorer2.Next()
print(f"Null triangulations after fix: {null_count2}")

print("\n=== Method 3: Fusion with refined mesh tolerance ===")
fuse_builder3 = BRepAlgoAPI_Fuse(shape1, shape2)
fuse_builder3.Build()
fused_shape3 = fuse_builder3.Shape()

# Use more aggressive meshing parameters
mesher3 = BRepMesh_IncrementalMesh(
    fused_shape3, 0.01, True, 0.5, True
)  # Coarser tolerance
face_explorer3 = TopExp_Explorer(fused_shape3, TopAbs_FACE)
null_count3 = 0
while face_explorer3.More():
    face = TopoDS.Face_s(face_explorer3.Current())
    location = TopLoc_Location()
    triangulation = BRep_Tool.Triangulation_s(face, location)
    if triangulation is None:
        null_count3 += 1
    face_explorer3.Next()
print(f"Null triangulations with coarser mesh: {null_count3}")

print("\n=== Method 4: SimplifyFuse ===")
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

fuse_builder4 = BRepAlgoAPI_Fuse(shape1, shape2)
fuse_builder4.SetFuzzyValue(1e-5)  # Set fuzzy tolerance
fuse_builder4.Build()
fused_shape4 = fuse_builder4.Shape()

# Apply ShapeFix
fixer4 = ShapeFix_Shape(fused_shape4)
fixer4.SetPrecision(1e-5)
fixer4.SetMaxTolerance(0.01)
fixer4.Perform()
fixed_shape4 = fixer4.Shape()

mesher4 = BRepMesh_IncrementalMesh(fixed_shape4, 1e-3, True, 0.1, True)
face_explorer4 = TopExp_Explorer(fixed_shape4, TopAbs_FACE)
null_count4 = 0
while face_explorer4.More():
    face = TopoDS.Face_s(face_explorer4.Current())
    location = TopLoc_Location()
    triangulation = BRep_Tool.Triangulation_s(face, location)
    if triangulation is None:
        null_count4 += 1
    face_explorer4.Next()
print(f"Null triangulations with fuzzy+fix: {null_count4}")

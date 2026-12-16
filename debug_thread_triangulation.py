from rapidcadpy import OpenCascadeOcpApp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool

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

print(f"Number of shapes after revolve: {len(app._shapes)}")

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

print(f"Number of shapes after add_thread: {len(app._shapes)}")
print(f"Thread object: {thread}")
print(f"Thread has obj: {hasattr(thread, 'obj') if thread else 'None'}")

# Check triangulation of each shape
tolerance = 1e-3
angular_tolerance = 0.1

for i, shape in enumerate(app._shapes):
    print(f"\n=== Shape {i} ===")
    if not hasattr(shape, "obj"):
        print("  No obj attribute")
        continue

    # Try to mesh the shape
    mesher = BRepMesh_IncrementalMesh(
        shape.obj, tolerance, True, angular_tolerance, True
    )

    # Count faces and check triangulation
    face_explorer = TopExp_Explorer(shape.obj, TopAbs_FACE)
    face_count = 0
    null_triangulation_count = 0

    while face_explorer.More():
        face = TopoDS.Face_s(face_explorer.Current())
        face_count += 1

        # Get triangulation
        from OCP.TopLoc import TopLoc_Location

        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)

        if triangulation is None:
            null_triangulation_count += 1
            print(f"  Face {face_count}: NULL TRIANGULATION")
        else:
            print(f"  Face {face_count}: {triangulation.NbTriangles()} triangles")

        face_explorer.Next()

    print(f"  Total faces: {face_count}")
    print(f"  Faces with null triangulation: {null_triangulation_count}")

print("\n=== Attempting STL export ===")
app.to_stl("debug_shaft.stl")
print("STL export completed")

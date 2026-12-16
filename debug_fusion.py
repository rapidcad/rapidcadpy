from rapidcadpy import OpenCascadeOcpApp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.TopExp import TopExp_Explorer
from OCP.TopAbs import TopAbs_FACE
from OCP.TopoDS import TopoDS
from OCP.BRep import BRep_Tool
from OCP.TopLoc import TopLoc_Location
from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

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

print(f"Number of shapes: {len(app._shapes)}")

# Manually fuse the shapes
shape1 = app._shapes[0].obj
shape2 = app._shapes[1].obj

print("\n=== Fusing shapes ===")
fuse_builder = BRepAlgoAPI_Fuse(shape1, shape2)
fuse_builder.Build()

if fuse_builder.IsDone():
    print("Fusion successful")
    fused_shape = fuse_builder.Shape()

    # Try to mesh the fused shape
    print("\n=== Meshing fused shape ===")
    tolerance = 1e-3
    angular_tolerance = 0.1
    mesher = BRepMesh_IncrementalMesh(
        fused_shape, tolerance, True, angular_tolerance, True
    )

    # Count faces and check triangulation
    face_explorer = TopExp_Explorer(fused_shape, TopAbs_FACE)
    face_count = 0
    null_triangulation_count = 0
    degenerate_count = 0

    while face_explorer.More():
        face = TopoDS.Face_s(face_explorer.Current())
        face_count += 1

        # Check if face is degenerate
        from OCP.BRepCheck import BRepCheck_Analyzer

        checker = BRepCheck_Analyzer(face)
        is_valid = checker.IsValid()

        # Get triangulation
        location = TopLoc_Location()
        triangulation = BRep_Tool.Triangulation_s(face, location)

        if triangulation is None:
            null_triangulation_count += 1
            print(f"  Face {face_count}: NULL TRIANGULATION, valid={is_valid}")

            # Check face area
            from OCP.GProp import GProp_GProps
            from OCP.BRepGProp import BRepGProp

            props = GProp_GProps()
            BRepGProp.SurfaceProperties_s(face, props)
            area = props.Mass()
            print(f"    Area: {area}")
        else:
            if face_count <= 5 or triangulation.NbTriangles() < 10:
                print(
                    f"  Face {face_count}: {triangulation.NbTriangles()} triangles, valid={is_valid}"
                )

        face_explorer.Next()

    print(f"\n  Total faces: {face_count}")
    print(f"  Faces with null triangulation: {null_triangulation_count}")

    # Try exporting just the fused shape
    print("\n=== Exporting fused shape to STL ===")
    from OCP.StlAPI import StlAPI_Writer

    writer = StlAPI_Writer()
    writer.ASCIIMode = False
    writer.Write(fused_shape, "debug_fused.stl")
    print("STL export completed")
else:
    print("Fusion failed!")

#!/usr/bin/env python3
"""
Convert load case JSON files to CalculiX INP format.

This script reads load case JSON files (from experiments/load_cases/)
and converts them to CalculiX INP files that can be used for FEA analysis
or topology optimization.

Usage:
    python loadcase_to_inp.py experiments/load_cases/*.json
    python loadcase_to_inp.py --input-dir experiments/load_cases --output-dir inp_files/loadcases
"""

import argparse
import sys
from pathlib import Path
from typing import List
import os

# Add project root to path to enable proper module imports
project_root = Path(__file__).parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from experiments.load_case_parser import parse_load_case


def process_loadcase_file(
    json_path: Path, output_dir: Path, mesh_size: float = 2.0
) -> dict:
    """
    Process a single load case JSON file and convert to INP.

    Args:
        json_path: Path to the load case JSON file
        output_dir: Directory to save the INP file
        mesh_size: Target mesh size in mm

    Returns:
        Dictionary with processing results
    """
    result = {
        "json_file": json_path.name,
        "success": False,
        "error": None,
        "inp_file": None,
        "num_nodes": 0,
        "num_elements": 0,
        "num_constraints": 0,
        "num_loads": 0,
    }

    try:
        print(f"\n{'='*60}")
        print(f"Processing: {json_path.name}")
        print(f"{'='*60}")

        # Parse load case
        print("Parsing load case JSON...")
        load_case = parse_load_case(json_path)

        print(f"  Problem ID: {load_case.problem_id}")
        print(f"  Description: {load_case.description}")
        print(f"  Boundary conditions: {len(load_case.boundary_conditions)}")
        print(f"  Loads: {len(load_case.loads)}")

        # Get FEA analyzer
        print("Creating FEA analyzer...")
        analyzer = load_case.get_fea_analyzer(mesher="netgen")

        # Update mesh size
        analyzer.mesh_size = mesh_size

        print(f"  Material: {analyzer.material.name}")
        print(f"  Mesh size: {analyzer.mesh_size} mm")

        # Determine output filename
        base_name = json_path.stem
        inp_path = output_dir / f"{base_name}.inp"

        # Export to INP
        print("\nExporting to INP format...")
        analyzer.to_inp(inp_path)

        result["success"] = True
        result["inp_file"] = str(inp_path)
        result["num_constraints"] = len(analyzer.constraints)
        result["num_loads"] = len(analyzer.loads)

        print(f"\n✓ Successfully converted to: {inp_path}")

    except Exception as e:
        result["error"] = str(e)
        print(f"\n✗ Error processing {json_path.name}: {e}", file=sys.stderr)
        import traceback

        traceback.print_exc()

    return result


def main():
    parser = argparse.ArgumentParser(
        description="Convert load case JSON files to CalculiX INP format",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Convert all JSON files in a directory
  python loadcase_to_inp.py --input-dir experiments/load_cases

  # Convert specific files
  python loadcase_to_inp.py experiments/load_cases/00004968.json

  # Specify output directory and mesh size
  python loadcase_to_inp.py --input-dir experiments/load_cases \\
      --output-dir inp_files/from_loadcases \\
      --mesh-size 3.0
        """,
    )

    # Input options
    parser.add_argument(
        "json_files", nargs="*", type=Path, help="Load case JSON file(s) to convert"
    )
    parser.add_argument(
        "--input-dir", type=Path, help="Directory containing load case JSON files"
    )

    # Output options
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("inp_files/from_loadcases"),
        help="Output directory for INP files (default: inp_files/from_loadcases)",
    )

    # Mesh options
    parser.add_argument(
        "--mesh-size",
        type=float,
        default=2.0,
        help="Target mesh element size in mm (default: 2.0)",
    )

    args = parser.parse_args()

    # Validate that at least one input method is provided
    if not args.json_files and not args.input_dir:
        parser.error("Either provide JSON file(s) as arguments or use --input-dir")

    if args.json_files and args.input_dir:
        parser.error("Cannot use both positional arguments and --input-dir together")

    # Create output directory
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Find all JSON files to process
    json_files: List[Path] = []

    if args.input_dir:
        # Directory mode
        if not args.input_dir.exists():
            print(f"Error: Directory not found: {args.input_dir}", file=sys.stderr)
            sys.exit(1)

        json_files = list(args.input_dir.glob("*.json"))

        if not json_files:
            print(f"Warning: No JSON files found in {args.input_dir}", file=sys.stderr)
            sys.exit(1)

    else:
        # Individual files mode
        json_files = [f for f in args.json_files if f]

        # Check that files exist
        for f in json_files:
            if not f.exists():
                print(f"Error: File not found: {f}", file=sys.stderr)
                sys.exit(1)

    print(f"\n{'='*60}")
    print(f"LOAD CASE TO INP CONVERTER")
    print(f"{'='*60}")
    print(f"Found {len(json_files)} load case file(s)")
    print(f"Output directory: {args.output_dir}")
    print(f"Mesh size: {args.mesh_size} mm")
    print(f"{'='*60}")

    # Process each file
    results = []
    for i, json_file in enumerate(json_files, 1):
        print(f"\n[{i}/{len(json_files)}]")
        result = process_loadcase_file(json_file, args.output_dir, args.mesh_size)
        results.append(result)

    # Summary
    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful

    print(f"\n{'='*60}")
    print("CONVERSION COMPLETE")
    print(f"{'='*60}")
    print(f"  Successful: {successful}/{len(results)}")
    print(f"  Failed: {failed}/{len(results)}")
    print(f"  INP files: {args.output_dir}")
    print(f"{'='*60}")

    # List generated files
    if successful > 0:
        print("\nGenerated INP files:")
        for result in results:
            if result["success"]:
                print(f"  ✓ {result['inp_file']}")

    if failed > 0:
        print("\nFailed conversions:")
        for result in results:
            if not result["success"]:
                print(f"  ✗ {result['json_file']}: {result['error']}")
        sys.exit(1)


if __name__ == "__main__":
    main()

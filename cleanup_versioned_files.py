#!/usr/bin/env python3
"""
Script to clean up versioned files in a directory.

For files with naming pattern: BASENAME_VERSION.EXTENSION
- Finds the highest version for each base name
- Deletes all previous versions
- Renames the highest version by removing the version suffix

Example: 00004823_000001.step, 00004823_000002.step
         -> Keeps and renames 00004823_000002.step to 00004823.step
         -> Deletes 00004823_000001.step
"""

import os
import re
import argparse
from pathlib import Path
from collections import defaultdict


def parse_filename(filename):
    """
    Parse a versioned filename into base name, version, and extension.

    Args:
        filename: File name like '00004823_000002.step'

    Returns:
        Tuple of (base_name, version, extension) or None if pattern doesn't match
    """
    # Match pattern: BASENAME_VERSION.EXTENSION
    # BASENAME: one or more characters (non-underscore ending)
    # VERSION: underscore followed by digits
    # EXTENSION: dot followed by extension
    pattern = r"^(.+)_(\d+)(\.\w+)$"
    match = re.match(pattern, filename)

    if match:
        base_name = match.group(1)
        version = int(match.group(2))
        extension = match.group(3)
        return base_name, version, extension

    return None


def group_files_by_basename(directory):
    """
    Group files by their base name.

    Args:
        directory: Path to directory to process

    Returns:
        Dictionary mapping base_name to list of (version, filename, extension) tuples
    """
    grouped = defaultdict(list)

    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)

        # Skip directories
        if os.path.isdir(filepath):
            continue

        parsed = parse_filename(filename)
        if parsed:
            base_name, version, extension = parsed
            grouped[base_name].append((version, filename, extension))

    return grouped


def cleanup_versioned_files(directory, dry_run=True):
    """
    Clean up versioned files in a directory.

    Args:
        directory: Path to directory to process
        dry_run: If True, only print actions without executing them
    """
    directory = Path(directory).resolve()

    if not directory.exists():
        print(f"Error: Directory '{directory}' does not exist")
        return

    if not directory.is_dir():
        print(f"Error: '{directory}' is not a directory")
        return

    print(f"Processing directory: {directory}")
    print(f"Mode: {'DRY RUN' if dry_run else 'LIVE'}")
    print("-" * 80)

    grouped = group_files_by_basename(directory)

    # Track statistics
    stats = {
        "base_names": 0,
        "files_deleted": 0,
        "files_renamed": 0,
        "files_skipped": 0,
    }

    for base_name, versions in sorted(grouped.items()):
        stats["base_names"] += 1

        # Sort by version number to find the highest
        versions.sort(key=lambda x: x[0])
        highest_version, highest_filename, extension = versions[-1]

        print(f"\nBase name: {base_name}")
        print(f"  Highest version: {highest_filename} (version {highest_version})")

        # Delete all previous versions (if any)
        if len(versions) > 1:
            for version, filename, ext in versions[:-1]:
                filepath = directory / filename
                print(f"  DELETE: {filename} (version {version})")

                if not dry_run:
                    try:
                        os.remove(filepath)
                        stats["files_deleted"] += 1
                    except Exception as e:
                        print(f"    ERROR: Failed to delete {filename}: {e}")
                else:
                    stats["files_deleted"] += 1

        # Rename the highest version to remove version suffix
        old_path = directory / highest_filename
        new_filename = f"{base_name}{extension}"
        new_path = directory / new_filename

        print(f"  RENAME: {highest_filename} -> {new_filename}")

        if not dry_run:
            try:
                # Check if target file already exists
                if new_path.exists():
                    print(
                        f"    WARNING: Target file '{new_filename}' already exists, skipping rename"
                    )
                else:
                    os.rename(old_path, new_path)
                    stats["files_renamed"] += 1
            except Exception as e:
                print(f"    ERROR: Failed to rename {highest_filename}: {e}")
        else:
            stats["files_renamed"] += 1

    # Print summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Base names processed: {stats['base_names']}")
    print(f"Files deleted: {stats['files_deleted']}")
    print(f"Files renamed: {stats['files_renamed']}")
    print(
        f"Mode: {'DRY RUN - No changes made' if dry_run else 'LIVE - Changes applied'}"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Clean up versioned files by keeping only the highest version",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Dry run (default, no changes made)
  python cleanup_versioned_files.py /path/to/directory
  
  # Dry run (explicit)
  python cleanup_versioned_files.py /path/to/directory --dry-run
  
  # Actually perform the cleanup
  python cleanup_versioned_files.py /path/to/directory --no-dry-run
        """,
    )

    parser.add_argument(
        "directory", type=str, help="Directory containing versioned files"
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Perform a dry run without making changes (default)",
    )

    parser.add_argument(
        "--no-dry-run",
        dest="dry_run",
        action="store_false",
        help="Actually perform the cleanup (use with caution!)",
    )

    args = parser.parse_args()

    cleanup_versioned_files(args.directory, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
